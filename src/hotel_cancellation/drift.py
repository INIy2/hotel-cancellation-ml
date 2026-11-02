"""Мониторинг дрейфа данных через Population Stability Index (PSI)."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.clip(expected, EPS, None)
    actual = np.clip(actual, EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI по квантильным бинам эталонного распределения."""
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref, edges)[0] / len(ref)
    cur_share = np.histogram(cur, edges)[0] / len(cur)
    return _psi(ref_share, cur_share)


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    ref_share = reference.astype(str).value_counts(normalize=True)
    cur_share = current.astype(str).value_counts(normalize=True)
    categories = ref_share.index.union(cur_share.index)
    return _psi(
        ref_share.reindex(categories, fill_value=0).to_numpy(),
        cur_share.reindex(categories, fill_value=0).to_numpy(),
    )


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str]
) -> dict[str, float]:
    """PSI по каждому признаку.

    Интерпретация: < 0.1 - стабильно, 0.1-0.2 - умеренный сдвиг, > 0.2 - дрейф.
    """
    report: dict[str, float] = {}
    for feature in features:
        if feature not in reference.columns or feature not in current.columns:
            continue
        if pd.api.types.is_numeric_dtype(reference[feature]):
            report[feature] = round(psi_numeric(reference[feature], current[feature]), 4)
        else:
            report[feature] = round(psi_categorical(reference[feature], current[feature]), 4)
    return report
