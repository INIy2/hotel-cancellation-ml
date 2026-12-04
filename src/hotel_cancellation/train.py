"""Обучение, оценка, сравнение моделей и регистрация первой версии."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from hotel_cancellation.config import Config
from hotel_cancellation.data import read_bookings, split_xy, time_based_split
from hotel_cancellation.metrics import bootstrap_intervals, compute_metrics, decision_threshold
from hotel_cancellation.model import SUPPORTED_MODELS, build_pipeline
from hotel_cancellation.quality_gate import evaluate_gate
from hotel_cancellation.registry import STATUS_REJECTED, ModelRegistry
from hotel_cancellation.schema import ARRIVAL_DATE, REQUIRED_INPUT_COLUMNS, TARGET
from hotel_cancellation.tracking import EXPERIMENT_MODELS, log_metrics, start_run
from hotel_cancellation.validation import validate_bookings

logger = logging.getLogger(__name__)


class DataValidationError(RuntimeError):
    pass


def load_training_data(path: Path) -> pd.DataFrame:
    df = read_bookings(path)
    report = validate_bookings(df, require_target=True, min_rows=100)
    if not report.ok:
        raise DataValidationError(f"Данные {path} не прошли валидацию: {report.errors}")
    for warning in report.warnings:
        logger.warning(warning)
    return df


def fit_pipeline(train_df: pd.DataFrame, cfg: Config, model_type: str | None = None) -> Pipeline:
    model_type = model_type or cfg.model.type
    params = dict(cfg.model.params.get(model_type, {}))
    pipeline = build_pipeline(model_type, params, cfg.seed)
    x_train, y_train = split_xy(train_df)
    pipeline.fit(x_train, y_train)
    return pipeline


def evaluate_pipeline(pipeline: Pipeline, test_df: pd.DataFrame, cfg: Config) -> dict[str, float]:
    x_test, y_test = split_xy(test_df)
    proba = pipeline.predict_proba(x_test)[:, 1]
    return compute_metrics(y_test, proba, cfg.business)


def describe_split(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    return {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_period": [
            str(train_df[ARRIVAL_DATE].min().date()),
            str(train_df[ARRIVAL_DATE].max().date()),
        ],
        "test_period": [
            str(test_df[ARRIVAL_DATE].min().date()),
            str(test_df[ARRIVAL_DATE].max().date()),
        ],
        "data_end": str(test_df[ARRIVAL_DATE].max().date()),
        "train_cancel_rate": round(float(train_df[TARGET].mean()), 4),
        "test_cancel_rate": round(float(test_df[TARGET].mean()), 4),
    }


def compute_feature_importance(
    pipeline: Pipeline, test_df: pd.DataFrame, seed: int, sample: int = 5000
) -> pd.DataFrame:
    """Permutation importance по исходным колонкам бронирования (падение ROC-AUC)."""
    subset = test_df.sample(n=min(sample, len(test_df)), random_state=seed)
    x, y = split_xy(subset)
    columns = [c for c in REQUIRED_INPUT_COLUMNS if c in x.columns]
    result = permutation_importance(
        pipeline, x[columns], y, scoring="roc_auc", n_repeats=3, random_state=seed, n_jobs=1
    )
    return (
        pd.DataFrame(
            {
                "feature": columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def build_metadata(
    cfg: Config,
    split_info: dict[str, Any],
    metrics: dict[str, float],
    model_type: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    model_type = model_type or cfg.model.type
    return {
        "model_type": model_type,
        "params": cfg.model.params.get(model_type, {}),
        "threshold": decision_threshold(cfg.business),
        "high_risk_threshold": cfg.business.high_risk_threshold,
        "sklearn_version": sklearn.__version__,
        "data": split_info,
        "metrics": metrics,
        **extra,
    }


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _fmt_ci(ci: dict[str, float], digits: int) -> str:
    return f"{ci['point']:.{digits}f} [{ci['low']:.{digits}f}; {ci['high']:.{digits}f}]"


def _track_comparison(
    results: dict[str, dict[str, float]],
    intervals: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Config,
) -> None:
    """Каждый кандидат - отдельный run MLflow; итоговая модель помечена тегом role=champion."""
    split = describe_split(train_df, test_df)
    for name, metrics in results.items():
        role = "champion" if name == cfg.model.type else "challenger"
        params = {"model": name, "hyperparams": cfg.model.params.get(name, {}), "split": split}
        with start_run(EXPERIMENT_MODELS, f"{role}-{name}", params=params, tags={"role": role}):
            log_metrics(metrics)
            for metric, ci in intervals["models"][name].items():
                log_metrics({f"{metric}_ci_low": ci["low"], f"{metric}_ci_high": ci["high"]})
            diff = intervals.get("differences", {}).get(f"{cfg.model.type} - {name}")
            if diff:
                log_metrics({f"champion_minus_this.{k}": v["point"] for k, v in diff.items()})


def run_compare(cfg: Config) -> dict[str, dict[str, float]]:
    """Сравнивает модели-кандидаты на одном и том же time-based split.

    Кроме точечных метрик считает 95% bootstrap-интервалы и интервалы для разницы
    итоговой модели с каждым кандидатом (парный bootstrap на одном тесте).
    """
    history = load_training_data(cfg.paths.history)
    train_df, test_df = time_based_split(history, cfg.data.test_share)
    x_test, y_test = split_xy(test_df)
    results: dict[str, dict[str, float]] = {}
    probas: dict[str, Any] = {}
    for model_type in SUPPORTED_MODELS:
        logger.info("Обучаю кандидата: %s", model_type)
        pipeline = fit_pipeline(train_df, cfg, model_type)
        probas[model_type] = pipeline.predict_proba(x_test)[:, 1]
        results[model_type] = compute_metrics(y_test, probas[model_type], cfg.business)

    logger.info("Считаю bootstrap-интервалы (%d повторов)", 1000)
    intervals = bootstrap_intervals(y_test, probas, cfg.business, seed=cfg.seed)
    _track_comparison(results, intervals, train_df, test_df, cfg)
    write_json(
        {
            "split": describe_split(train_df, test_df),
            "results": results,
            "confidence_intervals": intervals,
        },
        cfg.paths.reports / "model_comparison.json",
    )
    lines = [
        "| Модель | ROC-AUC [95% ДИ] | PR-AUC [95% ДИ] | Brier [95% ДИ] | Precision | Recall "
        "| F1 | Эффект, €/1000 броней [95% ДИ] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in results.items():
        ci = intervals["models"][name]
        lines.append(
            f"| {name} | {_fmt_ci(ci['roc_auc'], 3)} | {_fmt_ci(ci['pr_auc'], 3)} | "
            f"{_fmt_ci(ci['brier'], 3)} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} | {_fmt_ci(ci['net_benefit_per_1000_bookings_eur'], 0)} |"
        )
    lines += [
        "",
        "Разница итоговой модели с кандидатами (парный bootstrap, 95% ДИ). "
        "Если интервал не содержит 0, разница статистически значима.",
        "",
        "| Сравнение | Δ ROC-AUC | Δ Brier | Δ €/1000 броней |",
        "|---|---|---|---|",
    ]
    for pair, diff in intervals.get("differences", {}).items():
        lines.append(
            f"| {pair} | {_fmt_ci(diff['roc_auc'], 3)} | {_fmt_ci(diff['brier'], 3)} | "
            f"{_fmt_ci(diff['net_benefit_per_1000_bookings_eur'], 0)} |"
        )
    (cfg.paths.reports / "model_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    return results


def run_initial_training(cfg: Config) -> str:
    """Обучает первую версию модели на истории, проверяет quality gate и выводит в production."""
    history = load_training_data(cfg.paths.history)
    train_df, test_df = time_based_split(history, cfg.data.test_share)
    logger.info("Train: %d строк, test: %d строк", len(train_df), len(test_df))

    pipeline = fit_pipeline(train_df, cfg)
    x_test, y_test = split_xy(test_df)
    proba = pipeline.predict_proba(x_test)[:, 1]
    metrics = compute_metrics(y_test, proba, cfg.business)
    intervals = bootstrap_intervals(y_test, {cfg.model.type: proba}, cfg.business, seed=cfg.seed)
    roc_ci = intervals["models"][cfg.model.type]["roc_auc"]
    logger.info(
        "ROC-AUC=%.4f [95%% ДИ %.4f; %.4f], Brier=%.4f",
        metrics["roc_auc"], roc_ci["low"], roc_ci["high"], metrics["brier"],
    )  # fmt: skip

    importance = compute_feature_importance(pipeline, test_df, cfg.seed)
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    importance.to_csv(
        cfg.paths.reports / "feature_importance.csv", index=False, lineterminator="\n"
    )

    gate = evaluate_gate(metrics, cfg.quality_gate, champion=None)
    split_info = describe_split(train_df, test_df)
    registry = ModelRegistry(cfg.paths.registry)
    version = registry.register(
        pipeline,
        build_metadata(
            cfg, split_info, metrics, trigger=["initial_training"], quality_gate=gate.to_dict()
        ),
    )
    write_json(
        {
            "version": version,
            "data": split_info,
            "metrics": metrics,
            "confidence_intervals": intervals["models"][cfg.model.type],
            "quality_gate": gate.to_dict(),
        },
        cfg.paths.reports / "metrics.json",
    )

    if not gate.passed:
        reasons = ", ".join(check.name for check in gate.failed_checks)
        registry.set_status(version, STATUS_REJECTED, reasons)
        raise RuntimeError(f"Модель {version} не прошла quality gate: {reasons}")

    registry.promote(version)
    logger.info("Модель %s зарегистрирована и выведена в production", version)
    return version
