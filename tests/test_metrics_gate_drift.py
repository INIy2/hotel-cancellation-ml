from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hotel_cancellation.config import BusinessConfig, Config
from hotel_cancellation.drift import drift_report, psi_categorical, psi_numeric
from hotel_cancellation.metrics import (
    bootstrap_intervals,
    compute_metrics,
    decision_threshold,
    net_benefit,
)
from hotel_cancellation.quality_gate import evaluate_gate

BUSINESS = BusinessConfig(
    benefit_per_true_positive=40, cost_per_false_positive=30, high_risk_threshold=0.75
)


def test_decision_threshold_is_break_even() -> None:
    assert decision_threshold(BUSINESS) == pytest.approx(30 / 70)


def test_net_benefit() -> None:
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.2])  # 1 TP, 1 FP при пороге 0.5
    assert net_benefit(y, proba, 0.5, BUSINESS) == 40 - 30


def test_bootstrap_intervals_cover_point_and_detect_difference() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    good = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 2000), 0, 1)  # хорошо разделяет классы
    noise = rng.uniform(0, 1, 2000)  # случайная модель
    ci = bootstrap_intervals(y, {"good": good, "noise": noise}, BUSINESS, n_boot=200)
    roc = ci["models"]["good"]["roc_auc"]
    assert roc["low"] <= roc["point"] <= roc["high"]
    assert roc["high"] - roc["low"] < 0.05
    noise_roc = ci["models"]["noise"]["roc_auc"]
    assert noise_roc["low"] < 0.5 < noise_roc["high"]
    diff = ci["differences"]["good - noise"]["roc_auc"]
    assert diff["low"] > 0  # интервал разницы не содержит 0 -> разница значима


def test_compute_metrics_perfect_model() -> None:
    y = np.array([0, 0, 1, 1])
    metrics = compute_metrics(y, np.array([0.0, 0.1, 0.9, 1.0]), BUSINESS)
    assert metrics["roc_auc"] == 1.0
    assert metrics["recall"] == 1.0
    assert 0 <= metrics["brier"] < 0.01


def _metrics(roc_auc: float, brier: float, n_rows: float = 1000) -> dict[str, float]:
    return {"roc_auc": roc_auc, "brier": brier, "n_rows": n_rows}


def test_gate_passes_good_model(cfg: Config) -> None:
    assert evaluate_gate(_metrics(0.86, 0.14), cfg.quality_gate, _metrics(0.85, 0.14)).passed


def test_gate_blocks_degradation(cfg: Config) -> None:
    result = evaluate_gate(_metrics(0.84, 0.14), cfg.quality_gate, champion=_metrics(0.86, 0.14))
    assert not result.passed
    assert [c.name for c in result.failed_checks] == ["no_roc_auc_degradation"]


def test_gate_blocks_suspected_leakage(cfg: Config) -> None:
    result = evaluate_gate(_metrics(0.999, 0.01), cfg.quality_gate)
    assert "max_roc_auc" in [c.name for c in result.failed_checks]


def test_gate_blocks_small_test(cfg: Config) -> None:
    result = evaluate_gate(_metrics(0.86, 0.14, n_rows=10), cfg.quality_gate)
    assert "min_test_rows" in [c.name for c in result.failed_checks]


def test_psi_is_zero_for_same_distribution() -> None:
    rng = np.random.default_rng(0)
    values = pd.Series(rng.normal(size=5000))
    assert psi_numeric(values, values) == pytest.approx(0, abs=1e-6)


def test_psi_detects_shift() -> None:
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 5000))
    shifted = pd.Series(rng.normal(1.5, 1, 5000))
    assert psi_numeric(reference, shifted) > 0.2


def test_psi_categorical_new_category() -> None:
    reference = pd.Series(["a"] * 90 + ["b"] * 10)
    current = pd.Series(["a"] * 50 + ["c"] * 50)
    assert psi_categorical(reference, current) > 0.2


def test_drift_report_skips_unknown_features() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "c": ["a", "b", "a"]})
    report = drift_report(df, df, ["x", "c", "missing"])
    assert set(report) == {"x", "c"}
