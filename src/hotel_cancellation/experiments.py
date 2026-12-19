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
from hotel_cancellation.train import format_number, write_json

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


def tune_step(
    step: Step, frame: pd.DataFrame, target: pd.Series, cfg: Config
) -> tuple[dict[str, Any], pd.DataFrame]:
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
    return best_params, trials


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
    for step in define_steps(cfg):
        if step.tune:
            tuned_params, trials = tune_step(step, frame, target, cfg)
            step = replace(step, params=tuned_params)
            cfg.paths.reports.mkdir(parents=True, exist_ok=True)
            trials.to_csv(cfg.paths.reports / "optuna_trials.csv", index=False, lineterminator="\n")
            write_json(tuned_params, cfg.paths.reports / "best_params.json")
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

        rows.append(
            {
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
        )
        logger.info("%s %-38s CV ROC-AUC=%.4f±%.4f Brier=%.4f -> %s", step.code, step.title,
                    auc.mean(), auc.std(), brier.mean(), decision)  # fmt: skip
        if decision in (DECISION_BASELINE, DECISION_ACCEPTED):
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
    _write_markdown(rows, folds_info, cfg)
    return rows


STEP_LABELS = {
    "S0": "Средняя доля отмен",
    "S1": "Числовые признаки",
    "S2": "Категориальные признаки",
    "S3": "Градиентный бустинг",
    "S4": "Расчётные признаки",
    "S5": "Месяц и неделя заезда",
    "S6": "Проверка на утечку",
    "S7": "Регуляризация",
    "S8": "Подбор в Optuna",
}


def _write_markdown(rows: list[dict[str, Any]], folds: list[dict[str, Any]], cfg: Config) -> None:
    steps = {row["step"]: row for row in rows}
    last = next(
        r["step"] for r in reversed(rows) if r["decision"] in (DECISION_BASELINE, DECISION_ACCEPTED)
    )
    gain = format_number(MIN_GAIN, 3)
    lines = [
        "# Как выбирали модель",
        "",
        "Сначала проверили, сколько информации дают сами условия бронирования. "
        "Затем на тех же признаках сравнили логистическую регрессию с бустингом. "
        "В следующих экспериментах меняли состав признаков и параметры деревьев.",
        "",
        "![Средний ROC-AUC по трём временным периодам](figures/steps_roc_auc.png)",
        "",
        f"По итогам проверки выбрали вариант {last} «{STEP_LABELS[last]}». "
        "Каждый новый вариант сравнивали с последним принятым на тот момент шагом.",
        "",
        "## Результаты экспериментов",
        "",
        f"Изменение принимали, если ROC-AUC рос хотя бы на {gain}. "
        f"Также допускали снижение ROC-AUC в пределах {gain}, "
        f"если Brier уменьшался хотя бы на {gain}. "
        "Признаки, недоступные в момент прогноза, исключали при любом результате.",
        "",
        "| Шаг | Что проверяли | Признаков | ROC-AUC | Brier | Решение |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        code = row["step"]
        decision = "точка отсчёта" if code == "S0" else row["decision"]
        lines.append(
            f"| {code} | {STEP_LABELS[code]} | {row['n_features']} "
            f"| {format_number(row['cv_roc_auc'], 4)} ± {format_number(row['cv_roc_auc_std'], 4)} "
            f"| {format_number(row['cv_brier'], 4)} | {decision} |"
        )
    lines += [
        "",
        "В таблице приведены средние значения по трём периодам. Рядом с ROC-AUC указано "
        "стандартное отклонение. Для S8 решение принимали по третьему периоду, поскольку "
        "первые два использовались при подборе параметров.",
        "",
        "## От средней доли отмен к бустингу",
        "",
        "На шаге S0 всем броням присвоили одинаковую вероятность по доле отмен и незаездов "
        "в обучающей выборке. Алгоритм получил те же 13 колонок, что и на S1, но "
        "не использовал их значения. При таком прогнозе ROC-AUC равен 0,5.",
        "",
        "Для S1 взяли логистическую регрессию и числовые признаки, в том числе срок до "
        "заезда, цену за ночь и число пожеланий гостя. На шаге S2 добавили категории "
        "с помощью one-hot кодирования. Среди них были канал продаж, тип депозита и страна. "
        f"Средний ROC-AUC изменился с {format_number(steps['S1']['cv_roc_auc'], 4)} "
        f"до {format_number(steps['S2']['cv_roc_auc'], 4)}.",
        "",
        "На шаге S3 оставили те же признаки и обучили градиентный бустинг. "
        "Деревья позволяют учесть, например, что связь между сроком до заезда и риском "
        "отмены может зависеть от канала продаж.",
        "",
        "## Признаки и ограничения модели",
        "",
        "На шаге S4 рассчитали общее число ночей, размер группы, цену на гостя и другие "
        "характеристики поездки. Изменение среднего ROC-AUC относительно "
        f"{steps['S4']['compared_with']} составило "
        f"{format_number(steps['S4']['delta_roc_auc'], 4)}. "
        "На S5 отдельно проверили месяц и неделю заезда. "
        "История охватывает всего полтора года, поэтому для оценки сезонности мало наблюдений "
        "за одни и те же месяцы разных лет.",
        "",
        "Для S6 намеренно добавили итоговое число изменений брони, назначенный номер "
        "и признак замены номера. Эти сведения могут появиться уже после прогноза. "
        f"Поэтому результат S6 ({format_number(steps['S6']['cv_roc_auc'], 4)}) "
        "нельзя использовать при выборе рабочей модели.",
        "",
        "На шаге S7 уменьшили число листьев и скорость обучения, увеличили минимальный "
        "размер листа и добавили L2-регуляризацию. Так проверили, помогают ли более простые "
        "деревья на новых данных.",
        "",
        "## Подбор параметров в Optuna",
        "",
        "На шаге S8 алгоритм TPE подбирал скорость обучения, число итераций, размер деревьев, "
        "L2-регуляризацию и долю признаков. Целью был максимальный средний ROC-AUC "
        "на первых двух периодах.",
        "",
        "![История подбора и проверка на третьем периоде](figures/optuna_history.png)",
        "",
        "На третьем периоде ROC-AUC у базового бустинга составил "
        f"{format_number(steps['S3']['holdout_roc_auc'], 4)}, а после подбора "
        f"{format_number(steps['S8']['holdout_roc_auc'], 4)}. "
        + (
            "Поэтому выбрали параметры Optuna."
            if steps["S8"]["decision"] == DECISION_ACCEPTED
            else "Улучшения по правилам отбора не хватило для смены параметров."
        ),
        "",
        "[Параметры лучшего варианта](best_params.json) · "
        "[Все попытки Optuna](optuna_trials.csv)",
        "",
        "## Проверка по времени",
        "",
        "Брони отсортировали по дате заезда. Каждый раз расширяли обучающую выборку и "
        "проверяли модель на следующей части истории. Границы провели по числу строк, "
        "поэтому одна дата может встретиться по обе стороны границы.",
        "",
        "| Фолд | Обучение, строк | Проверка, строк | Даты заезда для проверки |",
        "|---|---:|---:|---|",
    ]
    for i, fold in enumerate(folds, start=1):
        start, end = fold["test_period"]
        lines.append(
            f"| {i} | {format_number(fold['train_rows'])} | {format_number(fold['test_rows'])} "
            f"| с {start} по {end} |"
        )
    lines += [
        "",
        "Третий фолд совпадает с выборкой для [сравнения моделей](model_comparison.md). "
        "Этот период участвовал и в оценке шагов с S0 по S7.",
        "",
        "<details>",
        "<summary>Метрики по периодам и эффект на третьем фолде</summary>",
        "",
        "| Шаг | ROC-AUC 1 | ROC-AUC 2 | ROC-AUC 3 | F1 | Эффект на 1 000 броней, € |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        scores = " | ".join(format_number(v, 4) for v in row["fold_roc_auc"])
        lines.append(
            f"| {row['step']} | {scores} | {format_number(row['holdout_f1'], 3)} "
            f"| {format_number(row['net_benefit_per_1000'])} |"
        )
    lines += [
        "",
        "F1 и [расчётный эффект](../README.md#экономический-эффект) относятся к третьему "
        "фолду. Полные результаты и параметры доступны в [experiments.json](experiments.json).",
        "",
        "</details>",
    ]
    path = cfg.paths.reports / "experiments.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
