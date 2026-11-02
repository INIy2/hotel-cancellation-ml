"""Технические и бизнес-метрики качества модели."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hotel_cancellation.config import BusinessConfig


def decision_threshold(business: BusinessConfig) -> float:
    """Порог, при котором вмешательство окупается: p·benefit > (1 - p)·cost.

    Для откалиброванных вероятностей это оптимальный по ожидаемой прибыли порог;
    он не подбирается на тестовой выборке, поэтому не завышает оценку качества.
    """
    benefit = business.benefit_per_true_positive
    cost = business.cost_per_false_positive
    return cost / (benefit + cost)


def net_benefit(
    y_true: ArrayLike, proba: ArrayLike, threshold: float, business: BusinessConfig
) -> float:
    """Экономический эффект: выгода от пойманных отмен минус стоимость ложных тревог (€)."""
    y = np.asarray(y_true).astype(int)
    flagged = np.asarray(proba) >= threshold
    true_pos = int(np.sum(flagged & (y == 1)))
    false_pos = int(np.sum(flagged & (y == 0)))
    return (
        true_pos * business.benefit_per_true_positive - false_pos * business.cost_per_false_positive
    )


def compute_metrics(
    y_true: ArrayLike, proba: ArrayLike, business: BusinessConfig
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    threshold = decision_threshold(business)
    pred = (p >= threshold).astype(int)
    n = len(y)
    benefit = net_benefit(y, p, threshold, business)
    return {
        "n_rows": float(n),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "actual_cancel_rate": float(y.mean()),
        "predicted_cancel_rate": float(p.mean()),
        "net_benefit_eur": float(benefit),
        "net_benefit_per_1000_bookings_eur": float(benefit / n * 1000) if n else 0.0,
    }


CI_METRICS: tuple[str, ...] = ("roc_auc", "pr_auc", "brier", "net_benefit_per_1000_bookings_eur")


def _ci_point_metrics(
    y: np.ndarray, p: np.ndarray, threshold: float, business: BusinessConfig
) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "net_benefit_per_1000_bookings_eur": net_benefit(y, p, threshold, business) / len(y) * 1000,
    }


def bootstrap_intervals(
    y_true: ArrayLike,
    probas: dict[str, ArrayLike],
    business: BusinessConfig,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Интервальные оценки метрик методом bootstrap (percentile).

    Тестовая выборка ``n_boot`` раз пересэмплируется с возвращением, на каждой копии
    метрики пересчитываются, а границы интервала - квантили полученного распределения.
    Если моделей несколько, все они оцениваются на **одних и тех же** копиях (парный
    bootstrap), поэтому дополнительно считается интервал для разницы метрик
    каждой модели с первой: если он не содержит 0, разница статистически значима.
    """
    y = np.asarray(y_true).astype(int)
    preds = {name: np.asarray(p, dtype=float) for name, p in probas.items()}
    threshold = decision_threshold(business)
    rng = np.random.default_rng(seed)
    samples: dict[str, dict[str, list[float]]] = {
        name: {m: [] for m in CI_METRICS} for name in preds
    }
    n = len(y)
    done = 0
    while done < n_boot:
        idx = rng.integers(0, n, n)
        y_b = y[idx]
        if y_b.min() == y_b.max():  # в копии один класс - ROC-AUC не определён
            continue
        for name, p in preds.items():
            for metric, value in _ci_point_metrics(y_b, p[idx], threshold, business).items():
                samples[name][metric].append(value)
        done += 1

    alpha = (1 - level) / 2

    def interval(values: np.ndarray) -> dict[str, float]:
        return {
            "low": float(np.quantile(values, alpha)),
            "high": float(np.quantile(values, 1 - alpha)),
        }

    result: dict[str, Any] = {
        "method": "bootstrap",
        "n_boot": n_boot,
        "level": level,
        "models": {
            name: {
                metric: {
                    "point": _ci_point_metrics(y, preds[name], threshold, business)[metric],
                    **interval(np.asarray(values)),
                }
                for metric, values in metrics.items()
            }
            for name, metrics in samples.items()
        },
    }
    names = list(preds)
    if len(names) > 1:
        base = names[0]
        result["differences"] = {
            f"{base} - {other}": {
                metric: {
                    "point": result["models"][base][metric]["point"]
                    - result["models"][other][metric]["point"],
                    **interval(
                        np.asarray(samples[base][metric]) - np.asarray(samples[other][metric])
                    ),
                }
                for metric in CI_METRICS
            }
            for other in names[1:]
        }
    return result
