"""Командный интерфейс проекта: `hotel-ml <команда>`."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from hotel_cancellation.config import Config, load_config
from hotel_cancellation.data import (
    add_arrival_date,
    clean_bookings,
    download_raw,
    read_bookings,
    split_history_and_stream,
    write_bookings,
)
from hotel_cancellation.drift import drift_report
from hotel_cancellation.experiments import run_experiments
from hotel_cancellation.features import BookingFeatureBuilder
from hotel_cancellation.figures import build_figures
from hotel_cancellation.predict import run_predict
from hotel_cancellation.registry import ModelRegistry
from hotel_cancellation.report import build_excel_report
from hotel_cancellation.retrain import STATUS_GATE_FAILED, run_retrain_cycle, simulate_stream
from hotel_cancellation.schema import LEAKY_COLUMNS
from hotel_cancellation.train import run_compare, run_initial_training

logger = logging.getLogger("hotel_cancellation")


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def cmd_download(cfg: Config, args: argparse.Namespace) -> int:
    download_raw(cfg.data.source_url, cfg.paths.raw_data, force=args.force)
    return 0


def cmd_prepare(cfg: Config, args: argparse.Namespace) -> int:
    """Очистка + разбиение: история (до history_end) и помесячный поток "будущих" данных."""
    import pandas as pd

    raw = add_arrival_date(pd.read_csv(cfg.paths.raw_data))
    clean = clean_bookings(raw).drop(columns=LEAKY_COLUMNS, errors="ignore")
    history, batches = split_history_and_stream(clean, cfg.data.history_end)

    for directory in (cfg.paths.stream, cfg.paths.incoming, cfg.paths.quarantine):
        _reset_dir(directory)
    write_bookings(history, cfg.paths.history)
    for period, batch in batches.items():
        write_bookings(batch, cfg.paths.stream / f"{period}.csv")
    logger.info("История: %d строк -> %s", len(history), cfg.paths.history)
    logger.info("Поток: %d помесячных партий -> %s", len(batches), cfg.paths.stream)
    return 0


def cmd_compare(cfg: Config, args: argparse.Namespace) -> int:
    results = run_compare(cfg)
    for name, metrics in results.items():
        logger.info("%-8s ROC-AUC=%.4f  Brier=%.4f", name, metrics["roc_auc"], metrics["brier"])
    return 0


def cmd_experiments(cfg: Config, args: argparse.Namespace) -> int:
    run_experiments(cfg)
    logger.info("Таблица шагов: %s", cfg.paths.reports / "experiments.md")
    return 0


def cmd_report(cfg: Config, args: argparse.Namespace) -> int:
    build_figures(cfg)
    build_excel_report(cfg)
    return 0


def cmd_pipeline(cfg: Config, args: argparse.Namespace) -> int:
    """Весь сценарий в одном процессе (используется в Docker, где нет poe)."""
    steps: list[tuple[Callable[[Config, argparse.Namespace], int], dict[str, Any]]] = [
        (cmd_download, {"force": False}),
        (cmd_prepare, {}),
        (cmd_experiments, {}),
        (cmd_compare, {}),
        (cmd_train, {"fresh": True}),
        (cmd_predict, {"input": None, "output": None, "version": None}),
        (cmd_simulate, {"months": None, "broken_after": 4}),
        (cmd_status, {}),
        (cmd_report, {}),
    ]
    for func, params in steps:
        logger.info(">>> %s", func.__name__.removeprefix("cmd_"))
        code = func(cfg, argparse.Namespace(**params))
        if code:
            return code
    return 0


def cmd_train(cfg: Config, args: argparse.Namespace) -> int:
    if args.fresh:
        _reset_dir(cfg.paths.registry)
        _reset_dir(cfg.paths.reports / "retrain")
    run_initial_training(cfg)
    return 0


def cmd_predict(cfg: Config, args: argparse.Namespace) -> int:
    input_path = Path(args.input) if args.input else _first_stream_batch(cfg)
    output = Path(args.output) if args.output else cfg.paths.reports / "predictions.csv"
    run_predict(cfg, input_path, output, args.version)
    return 0


def cmd_drift(cfg: Config, args: argparse.Namespace) -> int:
    current_path = Path(args.input) if args.input else _first_stream_batch(cfg)
    builder = BookingFeatureBuilder()
    reference = builder.transform(read_bookings(cfg.paths.history))
    current = builder.transform(read_bookings(current_path))
    report = drift_report(reference, current, cfg.retrain.drift_features)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_retrain(cfg: Config, args: argparse.Namespace) -> int:
    outcome = run_retrain_cycle(cfg, force=args.force)
    logger.info("Результат цикла: %s (отчёт: %s)", outcome.status, outcome.report_path)
    return 1 if args.fail_on_reject and outcome.status == STATUS_GATE_FAILED else 0


def cmd_simulate(cfg: Config, args: argparse.Namespace) -> int:
    timeline = simulate_stream(cfg, args.months, args.broken_after)
    for month, outcome in timeline:
        logger.info("%s -> %s %s", month, outcome.status, outcome.version or "")
    logger.info("Журнал: %s", cfg.paths.reports / "retrain_simulation.md")
    return 0


def cmd_status(cfg: Config, args: argparse.Namespace) -> int:
    registry = ModelRegistry(cfg.paths.registry)
    production = registry.production_version()
    print(f"{'версия':<8}{'статус':<12}{'ROC-AUC':>9}{'Brier':>9}  данные (train)          триггер")
    for version in registry.versions():
        meta = registry.metadata(version)
        period = " … ".join(meta["data"]["train_period"])
        marker = " <- production" if version == production else ""
        trigger = ",".join(meta.get("trigger", []))
        metrics = meta["metrics"]
        print(
            f"{version:<8}{meta['status']:<12}{metrics['roc_auc']:>9.4f}"
            f"{metrics['brier']:>9.4f}  {period:<24}{trigger}{marker}"
        )
    return 0


def cmd_serve(cfg: Config, args: argparse.Namespace) -> int:
    import uvicorn

    from hotel_cancellation.api import create_app

    uvicorn.run(create_app(cfg), host=args.host, port=args.port)
    return 0


def _first_stream_batch(cfg: Config) -> Path:
    files = sorted(cfg.paths.stream.glob("*.csv"))
    if not files:
        raise FileNotFoundError("Нет данных для скоринга: укажите --input или запустите prepare")
    return files[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hotel-ml", description=__doc__)
    parser.add_argument("--config", default=None, help="Путь к YAML-конфигу")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="Скачать исходный датасет")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_download)

    sub.add_parser("prepare", help="Очистка и разбиение данных").set_defaults(func=cmd_prepare)
    sub.add_parser("compare", help="Сравнить модели-кандидаты").set_defaults(func=cmd_compare)
    sub.add_parser(
        "experiments", help="Пошаговое обучение: от бейзлайна к финальной модели"
    ).set_defaults(func=cmd_experiments)
    sub.add_parser("report", help="Собрать Excel-отчёт об истории модели").set_defaults(
        func=cmd_report
    )

    p = sub.add_parser("train", help="Обучить и вывести в production первую версию")
    p.add_argument("--fresh", action="store_true", help="Очистить реестр перед обучением")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="Скоринг бронирований")
    p.add_argument("--input", help="CSV с бронированиями")
    p.add_argument("--output", help="Куда сохранить результат")
    p.add_argument("--version", help="Версия модели (по умолчанию production)")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("drift", help="PSI-отчёт о дрейфе относительно истории")
    p.add_argument("--input", help="CSV с новыми бронированиями")
    p.set_defaults(func=cmd_drift)

    p = sub.add_parser("retrain", help="Один цикл автоматического переобучения")
    p.add_argument("--force", action="store_true", help="Ручной триггер")
    p.add_argument(
        "--fail-on-reject", action="store_true", help="Код выхода 1, если gate не пройден"
    )
    p.set_defaults(func=cmd_retrain)

    p = sub.add_parser("simulate", help="Симуляция ежемесячного поступления данных и переобучения")
    p.add_argument("--months", type=int, default=None)
    p.add_argument(
        "--broken-after",
        type=int,
        default=4,
        help="После какой партии подмешать дефектную (0 - нет)",
    )
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("serve", help="HTTP-сервис прогноза (FastAPI)")
    p.add_argument("--host", default="127.0.0.1", help="В Docker нужен 0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    sub.add_parser("status", help="Версии моделей в реестре").set_defaults(func=cmd_status)
    sub.add_parser("pipeline", help="Весь сценарий от загрузки данных до отчёта").set_defaults(
        func=cmd_pipeline
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    result: int = args.func(cfg, args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
