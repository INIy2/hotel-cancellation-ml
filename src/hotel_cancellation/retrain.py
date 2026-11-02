"""Автоматическое переобучение: триггер -> данные -> обучение -> quality gate -> деплой.

Один цикл (`run_retrain_cycle`) соответствует схеме из Model_retrain_BPMN.md:

1. Сбор новых размеченных партий из ``data/incoming``.
2. Валидация каждой партии; брак уходит в ``data/quarantine``.
3. Проверка триггеров (объём новых данных, дрейф, возраст модели, ручной запуск).
4. Подготовка данных: история + новые партии, time-based split.
5. Обучение challenger-модели.
6. Оценка challenger и текущей production-модели (champion) на одном тесте.
7. Quality gate.
8. Регистрация версии в реестре.
9. Успех -> промоут в production + новые данные добавляются в историю.
   Провал -> версия помечается rejected, champion остаётся, данные ждут следующего цикла.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_cancellation.config import Config
from hotel_cancellation.data import read_bookings, time_based_split, write_bookings
from hotel_cancellation.drift import drift_report
from hotel_cancellation.features import BookingFeatureBuilder
from hotel_cancellation.quality_gate import evaluate_gate
from hotel_cancellation.registry import STATUS_REJECTED, ModelRegistry
from hotel_cancellation.schema import ARRIVAL_DATE
from hotel_cancellation.train import (
    build_metadata,
    describe_split,
    evaluate_pipeline,
    fit_pipeline,
    load_training_data,
    write_json,
)
from hotel_cancellation.validation import validate_bookings

logger = logging.getLogger(__name__)

STATUS_NO_DATA = "no_new_data"
STATUS_SKIPPED = "skipped"
STATUS_DEPLOYED = "deployed"
STATUS_GATE_FAILED = "rejected"

TRIGGER_VOLUME = "new_data_volume"
TRIGGER_DRIFT = "data_drift"
TRIGGER_AGE = "model_age"
TRIGGER_MANUAL = "manual"

CONSUMED_DIR = "_consumed"


@dataclass
class TriggerDecision:
    fired: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def should_retrain(self) -> bool:
        return bool(self.fired)


@dataclass
class RetrainOutcome:
    status: str
    batches: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    trigger: dict[str, Any] = field(default_factory=dict)
    version: str | None = None
    champion_version: str | None = None
    challenger_metrics: dict[str, float] | None = None
    champion_metrics: dict[str, float] | None = None
    quality_gate: dict[str, Any] | None = None
    report_path: str | None = None


# ----------------------------------------------------------------- шаги 1-2
def pending_batches(incoming_dir: Path) -> list[Path]:
    if not incoming_dir.exists():
        return []
    return sorted(incoming_dir.glob("*.csv"))


def collect_valid_batches(cfg: Config) -> tuple[list[Path], list[pd.DataFrame], list[str]]:
    """Читает новые партии, отправляет невалидные в карантин."""
    valid_paths: list[Path] = []
    frames: list[pd.DataFrame] = []
    quarantined: list[str] = []
    for path in pending_batches(cfg.paths.incoming):
        df = read_bookings(path)
        report = validate_bookings(df, require_target=True)
        if report.ok:
            valid_paths.append(path)
            frames.append(df)
            continue
        cfg.paths.quarantine.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), cfg.paths.quarantine / path.name)
        write_json(report.to_dict(), cfg.paths.quarantine / f"{path.stem}_validation.json")
        logger.error("Партия %s отправлена в карантин: %s", path.name, report.errors)
        quarantined.append(path.name)
    return valid_paths, frames, quarantined


# ------------------------------------------------------------------- шаг 3
def check_triggers(
    new_data: pd.DataFrame,
    reference: pd.DataFrame,
    production_meta: dict[str, Any] | None,
    cfg: Config,
    force: bool = False,
) -> TriggerDecision:
    decision = TriggerDecision()
    rules = cfg.retrain

    decision.details["new_rows"] = len(new_data)
    if len(new_data) >= rules.min_new_rows:
        decision.fired.append(TRIGGER_VOLUME)

    builder = BookingFeatureBuilder()
    psi = drift_report(
        builder.transform(reference), builder.transform(new_data), rules.drift_features
    )
    drifted = {name: value for name, value in psi.items() if value > rules.psi_threshold}
    decision.details["psi"] = psi
    drift_share = len(drifted) / len(psi) if psi else 0.0
    decision.details["drifted_features"] = drifted
    decision.details["drift_share"] = round(drift_share, 3)
    if drift_share >= rules.drift_share_threshold:
        decision.fired.append(TRIGGER_DRIFT)

    if production_meta is not None:
        data_end = pd.Timestamp(production_meta["data"]["data_end"])
        newest = pd.Timestamp(new_data[ARRIVAL_DATE].max())
        age_days = int((newest - data_end).days)
        decision.details["model_age_days"] = age_days
        if age_days >= rules.max_model_age_days:
            decision.fired.append(TRIGGER_AGE)

    if force:
        decision.fired.append(TRIGGER_MANUAL)
    return decision


# ---------------------------------------------------------------- цикл 1-9
def run_retrain_cycle(cfg: Config, force: bool = False) -> RetrainOutcome:
    registry = ModelRegistry(cfg.paths.registry)
    champion_version = registry.production_version()
    champion_meta = registry.metadata(champion_version) if champion_version else None

    paths, frames, quarantined = collect_valid_batches(cfg)
    outcome = RetrainOutcome(
        status=STATUS_NO_DATA,
        batches=[p.name for p in paths],
        quarantined=quarantined,
        champion_version=champion_version,
    )
    if not frames:
        logger.info("Новых валидных данных нет - переобучение не требуется")
        return _finish(cfg, outcome)

    history = load_training_data(cfg.paths.history)
    new_data = pd.concat(frames, ignore_index=True)
    trigger = check_triggers(new_data, history, champion_meta, cfg, force)
    outcome.trigger = {"fired": trigger.fired, **trigger.details}
    if not trigger.should_retrain:
        outcome.status = STATUS_SKIPPED
        logger.info("Триггеры не сработали (%d новых строк) - ждём больше данных", len(new_data))
        return _finish(cfg, outcome)
    logger.info("Сработали триггеры: %s", trigger.fired)

    # Шаг 4: подготовка данных
    combined = (
        pd.concat([history, new_data], ignore_index=True)
        .drop_duplicates()
        .sort_values(ARRIVAL_DATE, kind="stable")
    )
    train_df, test_df = time_based_split(combined, cfg.data.test_share)
    split_info = describe_split(train_df, test_df)

    # Шаги 5-6: обучение challenger и сравнение с champion на одном тесте
    challenger = fit_pipeline(train_df, cfg)
    outcome.challenger_metrics = evaluate_pipeline(challenger, test_df, cfg)
    if champion_version:
        champion = registry.load(champion_version)
        outcome.champion_metrics = evaluate_pipeline(champion, test_df, cfg)

    # Шаг 7: quality gate
    gate = evaluate_gate(outcome.challenger_metrics, cfg.quality_gate, outcome.champion_metrics)
    outcome.quality_gate = gate.to_dict()

    # Шаг 8: регистрация
    version = registry.register(
        challenger,
        build_metadata(
            cfg,
            split_info,
            outcome.challenger_metrics,
            trigger=trigger.fired,
            champion_version=champion_version,
            champion_metrics_on_same_test=outcome.champion_metrics,
            quality_gate=gate.to_dict(),
            batches=outcome.batches,
        ),
    )
    outcome.version = version

    # Шаг 9: деплой или откат
    if gate.passed:
        registry.promote(version)
        write_bookings(combined, cfg.paths.history)
        _mark_consumed(paths, cfg.paths.incoming)
        outcome.status = STATUS_DEPLOYED
        logger.info("Версия %s прошла quality gate и выведена в production", version)
    else:
        reasons = ", ".join(check.name for check in gate.failed_checks)
        registry.set_status(version, STATUS_REJECTED, reasons)
        outcome.status = STATUS_GATE_FAILED
        logger.warning(
            "ALERT: версия %s не прошла quality gate (%s). В production остаётся %s",
            version,
            reasons,
            champion_version,
        )
    return _finish(cfg, outcome)


def _mark_consumed(paths: list[Path], incoming_dir: Path) -> None:
    consumed = incoming_dir / CONSUMED_DIR
    consumed.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.move(str(path), consumed / path.name)


def _finish(cfg: Config, outcome: RetrainOutcome) -> RetrainOutcome:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    path = cfg.paths.reports / "retrain" / f"{stamp}_{outcome.status}.json"
    outcome.report_path = str(path.relative_to(cfg.paths.reports.parent))
    write_json(asdict(outcome), path)
    return outcome


# --------------------------------------------------------------- симуляция
def make_broken_batch(source: Path, dest: Path) -> None:
    """Партия с типичными дефектами выгрузки: потеряна колонка цены, таргет в виде строк."""
    df = read_bookings(source).head(500)
    df = df.drop(columns=["adr"])
    df["is_canceled"] = df["is_canceled"].map({0: "no", 1: "yes"})
    write_bookings(df, dest)


def simulate_stream(
    cfg: Config, months: int | None = None, broken_after: int | None = None
) -> list[tuple[str, RetrainOutcome]]:
    """Имитирует ежемесячное поступление размеченных данных и запускает цикл после каждой партии.

    ``broken_after`` - после партии с этим порядковым номером подмешать дефектную партию,
    чтобы продемонстрировать ветку "валидация не пройдена -> карантин".
    """
    stream_files = sorted(cfg.paths.stream.glob("*.csv"))[:months]
    if not stream_files:
        raise FileNotFoundError(f"Нет партий в {cfg.paths.stream}. Запустите `hotel-ml prepare`.")
    cfg.paths.incoming.mkdir(parents=True, exist_ok=True)

    timeline: list[tuple[str, RetrainOutcome]] = []
    for number, batch in enumerate(stream_files, start=1):
        shutil.copy(batch, cfg.paths.incoming / batch.name)
        if broken_after == number:
            make_broken_batch(batch, cfg.paths.incoming / f"{batch.stem}-broken-export.csv")
        logger.info("=== Поступила партия %s ===", batch.stem)
        timeline.append((batch.stem, run_retrain_cycle(cfg)))

    _write_timeline(cfg, timeline)
    return timeline


def _write_timeline(cfg: Config, timeline: list[tuple[str, RetrainOutcome]]) -> None:
    lines = [
        "# Журнал симуляции автоматического переобучения",
        "",
        "| Партия | Новых строк | Сработавшие триггеры | Champion | Challenger | "
        "ROC-AUC champion | ROC-AUC challenger | Brier champion | Brier challenger | Решение |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def fmt(metrics: dict[str, float] | None, key: str) -> str:
        return f"{metrics[key]:.4f}" if metrics else "-"

    for month, o in timeline:
        fired = ", ".join(o.trigger.get("fired", [])) or "-"
        if o.quarantined:
            fired += f" (в карантин: {', '.join(o.quarantined)})"
        lines.append(
            f"| {month} | {o.trigger.get('new_rows', 0)} | {fired} | {o.champion_version or '-'} | "
            f"{o.version or '-'} | {fmt(o.champion_metrics, 'roc_auc')} | "
            f"{fmt(o.challenger_metrics, 'roc_auc')} | {fmt(o.champion_metrics, 'brier')} | "
            f"{fmt(o.challenger_metrics, 'brier')} | **{o.status}** |"
        )
    path = cfg.paths.reports / "retrain_simulation.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_json(
        [{"month": month, **asdict(o)} for month, o in timeline],
        cfg.paths.reports / "retrain_simulation.json",
    )
