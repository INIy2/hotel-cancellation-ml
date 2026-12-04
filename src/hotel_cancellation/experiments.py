"""Пошаговое обучение модели: от бейзлайна к финальной версии.

Каждый шаг вносит ОДНО изменение (модель, набор признаков или гиперпараметры)
и сравнивается с лучшим принятым на данный момент шагом. Шаг принимается, только
если улучшает качество и не использует информацию, недоступную в момент бронирования.
Результат - таблица в ``reports/experiments.{json,md}`` и лист в Excel-отчёте.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.pipeline import Pipeline

from hotel_cancellation.config import Config
from hotel_cancellation.data import add_arrival_date, clean_bookings
from hotel_cancellation.features import BookingFeatureBuilder, build_preprocessor
from hotel_cancellation.metrics import compute_metrics
from hotel_cancellation.model import build_estimator
from hotel_cancellation.schema import (
    ARRIVAL_DATE,
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    MONTHS,
    NUMERIC_FEATURES,
    TARGET,
)
from hotel_cancellation.tracking import (
    EXPERIMENT_STEPS,
    log_artifact,
    log_disabled_reason,
    log_metrics,
    set_tags,
    start_run,
)
from hotel_cancellation.train import write_json

logger = logging.getLogger(__name__)

RAW_NUMERIC = NUMERIC_FEATURES
SEASONAL = ["arrival_month", "arrival_week_number"]
LEAKY_NUMERIC = ["booking_changes", "room_changed"]
LEAKY_CATEGORICAL = ["assigned_room_type"]

DECISION_BASELINE = "бейзлайн"
DECISION_ACCEPTED = "принято"
DECISION_REJECTED = "отклонено"
DECISION_LEAK = "отклонено (утечка)"
MIN_GAIN = 0.002
CV_TEST_BLOCKS = [(0.5, 0.65), (0.65, 0.8), (0.8, 1.0)]
REGULARIZED_PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 100,
    "l2_regularization": 5.0,
    "early_stopping": True,
}


@dataclass(frozen=True)
class Step:
    code: str
    title: str
    change: str
    hypothesis: str
    model: str
    categorical: list[str]
    numeric: list[str]
    params: dict[str, Any] = field(default_factory=dict)
    leaky: bool = False
    tune: bool = False


def define_steps(cfg: Config) -> list[Step]:
    hist_gb = cfg.model.params.get("hist_gb", {})
    logreg = cfg.model.params.get("logreg", {})
    cats, nums = CATEGORICAL_FEATURES, NUMERIC_FEATURES + ENGINEERED_FEATURES
    return [
        Step("S0", "Бейзлайн: доля отмен", "Всем бронированиям - средняя доля отмен",
             "Точка отсчёта: модель без знаний (ROC-AUC = 0.5)", "dummy", [], RAW_NUMERIC),
        Step("S1", "Логрег на сырых числовых", "LogisticRegression, 13 числовых колонок как есть",
             "Простые числовые признаки (lead_time, парковка, запросы) уже несут сигнал",
             "logreg", [], RAW_NUMERIC, logreg),
        Step("S2", "+ категориальные признаки", "One-hot: отель, сегмент, депозит, страна, агент…",
             "Канал продаж, тип депозита и страна сильно влияют на отмены",
             "logreg", cats, RAW_NUMERIC, logreg),
        Step("S3", "Градиентный бустинг",
             "HistGradientBoosting (параметры по умолчанию) вместо логрега",
             "Бустинг ловит нелинейности и взаимодействия признаков",
             "hist_gb", cats, RAW_NUMERIC, hist_gb),
        Step("S4", "+ инженерные признаки", "total_nights, total_guests, adr_per_guest, has_agent…",
             "Агрегаты описывают поездку лучше сырых колонок",
             "hist_gb", cats, nums, hist_gb),
        Step("S5", "+ сезонность (месяц, неделя)", "Добавлены arrival_month и arrival_week_number",
             "Сезон влияет на отмены", "hist_gb", cats, RAW_NUMERIC + SEASONAL, hist_gb),
        Step("S6", "+ booking_changes, assigned_room_type", "Признаки, известные только к заезду",
             'Проверка: что будет, если использовать данные "из будущего"',
             "hist_gb", cats + LEAKY_CATEGORICAL, RAW_NUMERIC + LEAKY_NUMERIC, hist_gb, leaky=True),
        Step("S7", "Регуляризация гиперпараметров",
             "max_leaf_nodes 31->15, min_samples_leaf 20->100, l2 0->5, learning_rate 0.1->0.05",
             "Более простые деревья лучше переносятся на будущий период",
             "hist_gb", cats, RAW_NUMERIC, REGULARIZED_PARAMS),
        Step("S8", "Подбор гиперпараметров (Optuna)",
             f"TPE-поиск, {cfg.tuning.n_trials} попыток; цель - ROC-AUC на фолдах 1-2",
             "Автоподбор найдёт параметры лучше значений по умолчанию",
             "hist_gb", cats, RAW_NUMERIC, hist_gb, tune=True),
    ]  # fmt: skip


def build_experiment_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Признаки финальной модели + "кандидаты" (сезонность, утечки) для экспериментов."""
    frame = BookingFeatureBuilder().transform(df)
    frame["arrival_month"] = df["arrival_date_month"].map(MONTHS).astype(float)
    frame["arrival_week_number"] = df["arrival_date_week_number"].astype(float)
    frame["booking_changes"] = df["booking_changes"].astype(float)
    frame["assigned_room_type"] = df["assigned_room_type"].astype(str)
    frame["room_changed"] = (df["assigned_room_type"] != df["reserved_room_type"]).astype(float)
    return frame


def _decide(step: Step, metrics: dict[str, float], best: dict[str, float] | None) -> str:
    """Решение по средним метрикам кросс-валидации.

    Для шага с подбором гиперпараметров фолды 1-2 участвовали в поиске и дают
    оптимистичную оценку, поэтому решение принимается по фолду 3 (holdout),
    который Optuna не видела.
    """
    if best is None:
        return DECISION_BASELINE
    if step.leaky:
        return DECISION_LEAK
    if step.tune:
        auc_key, brier_key = "holdout_roc_auc", "holdout_brier"
    else:
        auc_key, brier_key = "cv_roc_auc", "cv_brier"
    better_auc = metrics[auc_key] >= best[auc_key] + MIN_GAIN
    same_auc_better_brier = (
        metrics[auc_key] >= best[auc_key] - MIN_GAIN
        and metrics[brier_key] <= best[brier_key] - MIN_GAIN
    )
    return DECISION_ACCEPTED if better_auc or same_auc_better_brier else DECISION_REJECTED


SEARCH_KEYS = (
    "learning_rate",
    "max_iter",
    "max_leaf_nodes",
    "min_samples_leaf",
    "l2_regularization",
    "max_features",
)


def suggest_hist_gb_params(trial: optuna.trial.BaseTrial) -> dict[str, Any]:
    """Пространство поиска гиперпараметров градиентного бустинга."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 100, 600, step=50),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 127),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 200, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        "early_stopping": True,
    }


def param_importances(study: optuna.Study) -> dict[str, float]:
    """Вклад каждого гиперпараметра в разброс ROC-AUC между попытками (fANOVA, сумма = 1)."""
    try:
        importances = optuna.importance.get_param_importances(study, normalize=True)
    except (RuntimeError, ValueError) as exc:  # мало попыток или у всех одинаковый результат
        logger.warning("Важность гиперпараметров не посчитана: %s", exc)
        return {}
    return {name: round(float(value), 4) for name, value in importances.items()}


def tune_step(
    step: Step, frame: pd.DataFrame, target: pd.Series, cfg: Config
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, float]]:
    """Optuna (TPE) на фолдах 1-2; фолд 3 остаётся нетронутым для честной оценки."""
    tuning_folds = time_folds(len(frame))[:-1]

    def objective(trial: optuna.Trial) -> float:
        candidate = replace(step, params=suggest_hist_gb_params(trial))
        scores = [
            _fit_and_score(candidate, frame, target, cfg, start, end)["roc_auc"]
            for start, end in tuning_folds
        ]
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    # первая попытка - текущие параметры по умолчанию, чтобы поиск стартовал не хуже них
    study.enqueue_trial(
        {
            "learning_rate": 0.1,
            "max_iter": 100,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 1e-3,
            "max_features": 1.0,
        }
    )
    study.optimize(objective, n_trials=cfg.tuning.n_trials, timeout=cfg.tuning.timeout_seconds)
    best_params = suggest_hist_gb_params(optuna.trial.FixedTrial(study.best_params))
    trials = study.trials_dataframe(attrs=("number", "value", "params", "duration"))
    trials["duration"] = trials["duration"].dt.total_seconds().round(1)
    trials["best_so_far"] = trials["value"].cummax()
    logger.info(
        "Optuna: %d попыток, лучший ROC-AUC (фолды 1-2) = %.4f", len(study.trials), study.best_value
    )
    return best_params, trials, param_importances(study)


def _log_trials(trials: pd.DataFrame) -> None:
    """Каждая попытка Optuna - вложенный run внутри run шага S8."""
    param_columns = [c for c in trials.columns if c.startswith("params_")]
    for _, row in trials.iterrows():
        params = {c.removeprefix("params_"): row[c] for c in param_columns}
        with start_run(EXPERIMENT_STEPS, f"S8 trial {row['number']}", params=params, nested=True):
            log_metrics({"cv12_roc_auc": row["value"], "fit_seconds": row["duration"]})


def time_folds(n_rows: int) -> list[tuple[int, int]]:
    """Границы тестовых блоков (expanding window): обучение всегда на прошлом."""
    return [(int(n_rows * a), int(n_rows * b)) for a, b in CV_TEST_BLOCKS]


def _evaluate_step(
    step: Step, frame: pd.DataFrame, target: pd.Series, cfg: Config
) -> tuple[list[dict[str, float]], float]:
    started = time.perf_counter()
    fold_metrics = [
        _fit_and_score(step, frame, target, cfg, test_start, test_end)
        for test_start, test_end in time_folds(len(frame))
    ]
    return fold_metrics, time.perf_counter() - started


def _fit_and_score(
    step: Step, frame: pd.DataFrame, target: pd.Series, cfg: Config, test_start: int, test_end: int
) -> dict[str, float]:
    """Обучение на всём, что раньше test_start, оценка на блоке [test_start, test_end)."""
    pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor(step.model, step.categorical, step.numeric)),
            ("model", build_estimator(step.model, step.params, cfg.seed, len(step.categorical))),
        ]
    )
    pipeline.fit(frame.iloc[:test_start], target.iloc[:test_start])
    proba = pipeline.predict_proba(frame.iloc[test_start:test_end])[:, 1]
    return compute_metrics(target.iloc[test_start:test_end], proba, cfg.business)


def run_experiments(cfg: Config) -> list[dict[str, Any]]:
    raw = add_arrival_date(pd.read_csv(cfg.paths.raw_data))
    data = clean_bookings(raw)
    data = data[data[ARRIVAL_DATE] <= pd.Timestamp(cfg.data.history_end)]
    data = data.sort_values(ARRIVAL_DATE, kind="stable").reset_index(drop=True)
    frame, target = build_experiment_frame(data), data[TARGET].astype(int)

    rows: list[dict[str, Any]] = []
    best: dict[str, float] | None = None
    best_code = "-"
    importances: dict[str, float] = {}
    log_disabled_reason()
    for step in define_steps(cfg):
        run_params = {"model": step.model, "categorical": step.categorical,
                      "numeric": step.numeric, "hyperparams": step.params}  # fmt: skip
        with start_run(EXPERIMENT_STEPS, f"{step.code} {step.title}", params=run_params):
            row, metrics, step_importances = _run_step(step, frame, target, cfg, best, best_code)
        rows.append(row)
        importances = step_importances or importances
        if row["decision"] in (DECISION_BASELINE, DECISION_ACCEPTED):
            best, best_code = metrics, step.code

    folds_info = []
    for test_start, test_end in time_folds(len(data)):
        test_dates = data[ARRIVAL_DATE].iloc[test_start:test_end]
        folds_info.append(
            {
                "train_rows": test_start,
                "test_rows": test_end - test_start,
                "test_period": [str(test_dates.min().date()), str(test_dates.max().date())],
            }
        )
    write_json({"folds": folds_info, "steps": rows}, cfg.paths.reports / "experiments.json")
    _write_markdown(rows, folds_info, importances, cfg)
    return rows


TRACKED_METRICS = (
    "cv_roc_auc",
    "cv_roc_auc_std",
    "cv_brier",
    "delta_roc_auc",
    "holdout_roc_auc",
    "holdout_pr_auc",
    "holdout_brier",
    "holdout_f1",
    "holdout_precision",
    "holdout_recall",
    "net_benefit_per_1000",
    "fit_seconds",
)


def _run_step(
    step: Step,
    frame: pd.DataFrame,
    target: pd.Series,
    cfg: Config,
    best: dict[str, float] | None,
    best_code: str,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Один шаг: оценка на временных фолдах, решение и запись в активный run MLflow."""
    importances: dict[str, float] = {}
    if step.tune:
        tuned_params, trials, importances = tune_step(step, frame, target, cfg)
        step = replace(step, params=tuned_params)
        cfg.paths.reports.mkdir(parents=True, exist_ok=True)
        trials_path = cfg.paths.reports / "optuna_trials.csv"
        trials.to_csv(trials_path, index=False, lineterminator="\n")
        write_json(tuned_params, cfg.paths.reports / "best_params.json")
        write_json(importances, cfg.paths.reports / "optuna_param_importance.json")
        _log_trials(trials)
        log_artifact(trials_path)
        log_metrics({f"importance.{name}": value for name, value in importances.items()})
    folds, seconds = _evaluate_step(step, frame, target, cfg)
    holdout = folds[-1]  # последний фолд = тот же отложенный период, что в `train`
    auc = np.array([m["roc_auc"] for m in folds])
    brier = np.array([m["brier"] for m in folds])
    metrics = {
        "cv_roc_auc": float(auc.mean()),
        "cv_brier": float(brier.mean()),
        "holdout_roc_auc": holdout["roc_auc"],
        "holdout_brier": holdout["brier"],
    }
    decision = _decide(step, metrics, best)

    row: dict[str, Any] = {
        "step": step.code,
        "title": step.title,
        "change": step.change,
        "hypothesis": step.hypothesis,
        "model": step.model,
        "n_features": len(step.categorical) + len(step.numeric),
        "compared_with": best_code,
        "cv_roc_auc": metrics["cv_roc_auc"],
        "cv_roc_auc_std": float(auc.std()),
        "cv_brier": metrics["cv_brier"],
        "fold_roc_auc": [round(float(v), 4) for v in auc],
        "delta_roc_auc": metrics["cv_roc_auc"] - best["cv_roc_auc"] if best else 0.0,
        "delta_brier": metrics["cv_brier"] - best["cv_brier"] if best else 0.0,
        "holdout_roc_auc": holdout["roc_auc"],
        "holdout_pr_auc": holdout["pr_auc"],
        "holdout_brier": holdout["brier"],
        "holdout_f1": holdout["f1"],
        "holdout_precision": holdout["precision"],
        "holdout_recall": holdout["recall"],
        "net_benefit_per_1000": holdout["net_benefit_per_1000_bookings_eur"],
        "fit_seconds": round(seconds, 1),
        "params": step.params,
        "decision_basis": "holdout (фолд 3)" if step.tune else "среднее по 3 фолдам",
        "decision": decision,
    }
    set_tags({"decision": decision, "compared_with": best_code, "change": step.change})
    log_metrics({key: row[key] for key in TRACKED_METRICS})
    for fold, value in enumerate(auc, start=1):
        log_metrics({"fold_roc_auc": value}, step=fold)
    logger.info("%s %-38s CV ROC-AUC=%.4f±%.4f Brier=%.4f -> %s", step.code, step.title,
                auc.mean(), auc.std(), brier.mean(), decision)  # fmt: skip
    return row, metrics, importances


LESSONS: dict[str, str] = {
    "S0": "Любая полезная модель должна быть заметно выше 0.5.",
    "S1": "Даже линейная модель на сырых числах уже ранжирует брони: срок брони, парковка "
    "и особые запросы несут сильный сигнал.",
    "S2": "Самый большой прирост проекта: канал продаж, агентство, страна и тип депозита "
    "объясняют поведение гостя лучше чисел.",
    "S3": 'Бустинг улавливает взаимодействия (например, "онлайн-агрегатор + большой срок брони"), '
    "которые линейная модель не видит. Это итоговая конфигурация.",
    "S4": "Агрегаты (ночи, гости, цена на гостя) бустинг и так выводит из исходных колонок; "
    "прирост меньше порога значимости - оставляем модель проще.",
    "S5": "Месяц и неделя ухудшают качество: в истории ~1,5 года, и модель запоминает "
    "особенности конкретного года, а не устойчивую сезонность.",
    "S6": "Качество выше, но это самообман: признаки становятся известны только к заезду. "
    "В эксплуатации их не будет - шаг запрещён.",
    "S7": "Ручная регуляризация ничего не дала: базовая модель не переобучена.",
    "S8": "На фолдах подбора Optuna нашла +0.005 ROC-AUC, но на нетронутом периоде прироста нет: "
    "подбор подстроился под валидацию. Оставляем параметры по умолчанию.",
}


def _write_markdown(
    rows: list[dict[str, Any]],
    folds: list[dict[str, Any]],
    importances: dict[str, float],
    cfg: Config,
) -> None:
    fold_lines = [
        f"| {i} | {f['train_rows']} | {f['test_rows']} | {' … '.join(f['test_period'])} |"
        for i, f in enumerate(folds, start=1)
    ]
    lines = [
        "# Пошаговое обучение модели",
        "",
        "Модель строилась шагами: на каждом шаге **одно** изменение, гипотеза и проверка. "
        'Шаг сравнивается с лучшим **принятым** шагом (колонка "vs") и принимается, если '
        f"ROC-AUC растёт минимум на {MIN_GAIN} (или не падает, а Brier улучшается на {MIN_GAIN}).",
        "",
        "> Файл генерируется командой `poetry run poe experiments`.",
        "",
        "![Как менялась модель по шагам](figures/steps_roc_auc.png)",
        "",
        "## Сводная таблица",
        "",
        "| Шаг | Что изменили | Модель | Признаков | vs | CV ROC-AUC | Δ ROC-AUC | ROC-AUC фолд 3 "
        "| CV Brier | F1 | Эффект €/1000 | Решение |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['step']} | {r['title']} | {r['model']} | {r['n_features']} "
            f"| {r['compared_with']} "
            f"| {r['cv_roc_auc']:.4f} ± {r['cv_roc_auc_std']:.4f} | {r['delta_roc_auc']:+.4f} "
            f"| {r['holdout_roc_auc']:.4f} | {r['cv_brier']:.4f} | {r['holdout_f1']:.3f} "
            f"| {r['net_benefit_per_1000']:.0f} | **{r['decision']}** |"
        )
    lines += [
        "",
        "*CV ROC-AUC* - среднее по 3 временным фолдам ± std; *фолд 3* - самый поздний период "
        "(совпадает с отложенной выборкой команды `train`); *F1* и *эффект* - на фолде 3 "
        "при пороге решения 0.43.",
        "",
        "## Разбор шагов",
        "",
    ]
    for r in rows:
        lines += [
            f"### {r['step']}. {r['title']} - {r['decision']}",
            "",
            f"- **Изменение:** {r['change']}",
            f"- **Гипотеза:** {r['hypothesis']}",
            f"- **Результат:** ROC-AUC {r['cv_roc_auc']:.4f} (по фолдам: "
            f"{', '.join(f'{v:.4f}' for v in r['fold_roc_auc'])}), "
            f"Δ к {r['compared_with']}: {r['delta_roc_auc']:+.4f}; решение принято по: "
            f"{r['decision_basis']}",
            f"- **Вывод:** {LESSONS.get(r['step'], '')}",
            "",
        ]
    tuned = next((r for r in rows if r["step"] == "S8"), None)
    if tuned:
        params = ", ".join(
            f"`{k}={v:.4g}`" if isinstance(v, float) else f"`{k}={v}`"
            for k, v in tuned["params"].items()
        )
        lines += [
            "## Подбор гиперпараметров (Optuna)",
            "",
            "TPE-сэмплер, поиск по `learning_rate`, `max_iter`, `max_leaf_nodes`, "
            "`min_samples_leaf`, `l2_regularization`, `max_features`. Цель - средний ROC-AUC "
            "на фолдах 1-2; фолд 3 в подборе не участвует и служит честной проверкой. "
            "Первая попытка - параметры по умолчанию. История попыток: "
            "[`optuna_trials.csv`](optuna_trials.csv).",
            "",
            f"Лучшие найденные параметры: {params}.",
            "",
            "![История Optuna](figures/optuna_history.png)",
            "",
        ]
    if importances:
        lines += [
            "### Какой гиперпараметр важнее",
            "",
            "Доля разброса ROC-AUC между попытками Optuna, которую объясняет каждый "
            "гиперпараметр (fANOVA, в сумме 1). Файл: "
            "[`optuna_param_importance.json`](optuna_param_importance.json).",
            "",
            "| Гиперпараметр | Важность |",
            "|---|---|",
            *[f"| `{name}` | {value:.3f} |" for name, value in importances.items()],
            "",
        ]
    lines += [
        "## Временная кросс-валидация",
        "",
        "Expanding window: модель всегда обучается на прошлом и проверяется на следующем периоде.",
        "",
        "| Фолд | Обучение, строк | Тест, строк | Тестовый период |",
        "|---|---|---|---|",
        *fold_lines,
    ]
    path = cfg.paths.reports / "experiments.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
