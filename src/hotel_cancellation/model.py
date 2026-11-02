"""Сборка sklearn-пайплайна модели."""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from hotel_cancellation.features import BookingFeatureBuilder, build_preprocessor
from hotel_cancellation.schema import CATEGORICAL_FEATURES

# Кандидаты для сравнения (`hotel-ml compare`); первый - итоговая модель.
SUPPORTED_MODELS = ("hist_gb", "random_forest", "logreg")


def build_estimator(
    model_type: str, params: dict[str, Any], seed: int, n_categorical: int | None = None
) -> Any:
    if model_type == "hist_gb":
        n_cat = len(CATEGORICAL_FEATURES) if n_categorical is None else n_categorical
        categorical_mask = list(range(n_cat)) or None
        return HistGradientBoostingClassifier(
            categorical_features=categorical_mask, random_state=seed, **params
        )
    if model_type == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    if model_type == "logreg":
        return LogisticRegression(random_state=seed, **params)
    if model_type == "dummy":
        return DummyClassifier(strategy="prior")
    raise ValueError(f"Неизвестный тип модели: {model_type}. Доступны: {SUPPORTED_MODELS}")


def build_pipeline(model_type: str, params: dict[str, Any], seed: int) -> Pipeline:
    """Полный пайплайн: сырые колонки -> признаки -> препроцессинг -> модель."""
    return Pipeline(
        [
            ("features", BookingFeatureBuilder()),
            ("preprocess", build_preprocessor(model_type)),
            ("model", build_estimator(model_type, params, seed)),
        ]
    )
