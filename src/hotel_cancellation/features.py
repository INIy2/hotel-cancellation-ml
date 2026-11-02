"""Построение признаков и препроцессинг."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from hotel_cancellation.schema import (
    BUILDER_OUTPUT,
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    MONTHS,
    NUMERIC_FEATURES,
)


class BookingFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless-трансформер: сырые колонки бронирования -> признаки модели.

    Использует только информацию, известную в момент бронирования, поэтому
    одинаково применим при обучении и в эксплуатации.
    """

    def fit(self, x: pd.DataFrame, y: Any = None) -> BookingFeatureBuilder:
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        df = x.copy()
        children = df["children"].fillna(0)
        month = df["arrival_date_month"].map(MONTHS)
        arrival = pd.to_datetime(
            {
                "year": df["arrival_date_year"],
                "month": month,
                "day": df["arrival_date_day_of_month"],
            },
            errors="coerce",
        )

        out = pd.DataFrame(index=df.index)
        for col in CATEGORICAL_FEATURES:
            out[col] = df[col].astype("string").fillna("none").astype(str)
        out["agent"] = df["agent"].map(lambda v: "none" if pd.isna(v) else str(int(v)))

        total_guests = df["adults"] + children + df["babies"]
        total_nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

        out["lead_time"] = df["lead_time"]
        out["arrival_weekday"] = arrival.dt.weekday
        out["stays_in_weekend_nights"] = df["stays_in_weekend_nights"]
        out["stays_in_week_nights"] = df["stays_in_week_nights"]
        out["total_nights"] = total_nights
        out["adults"] = df["adults"]
        out["children"] = children
        out["babies"] = df["babies"]
        out["total_guests"] = total_guests
        out["is_family"] = ((children + df["babies"]) > 0).astype(int)
        out["is_repeated_guest"] = df["is_repeated_guest"]
        out["previous_cancellations"] = df["previous_cancellations"]
        out["previous_bookings_not_canceled"] = df["previous_bookings_not_canceled"]
        out["days_in_waiting_list"] = df["days_in_waiting_list"]
        out["adr"] = df["adr"]
        out["adr_per_guest"] = df["adr"] / total_guests.replace(0, np.nan)
        out["required_car_parking_spaces"] = df["required_car_parking_spaces"]
        out["total_of_special_requests"] = df["total_of_special_requests"]
        out["has_agent"] = df["agent"].notna().astype(int)
        out["has_company"] = df["company"].notna().astype(int)

        numeric_cols = NUMERIC_FEATURES + ENGINEERED_FEATURES
        out[numeric_cols] = out[numeric_cols].apply(pd.to_numeric, errors="coerce").astype(float)
        return out[BUILDER_OUTPUT]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(BUILDER_OUTPUT, dtype=object)


def build_preprocessor(
    model_type: str,
    categorical: list[str] | None = None,
    numeric: list[str] | None = None,
) -> ColumnTransformer:
    """Препроцессинг под тип модели.

    * hist_gb - нативные категориальные признаки (OrdinalEncoder), пропуски не заполняем;
    * random_forest - те же коды категорий (OrdinalEncoder), без масштабирования;
    * logreg / dummy - one-hot + масштабирование числовых признаков.

    ``categorical`` / ``numeric`` позволяют переопределить набор признаков (для экспериментов).
    """
    cat_cols = CATEGORICAL_FEATURES if categorical is None else categorical
    num_cols = NUMERIC_FEATURES if numeric is None else numeric
    if model_type in ("hist_gb", "random_forest"):
        # деревьям масштабирование не нужно; пропуски оба алгоритма (sklearn ≥ 1.4) понимают сами
        ordinal = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
            encoded_missing_value=np.nan,
            min_frequency=20,
            max_categories=200,
        )
        return ColumnTransformer(
            [
                ("cat", ordinal, cat_cols),
                ("num", "passthrough", num_cols),
            ],
            verbose_feature_names_out=False,
        )
    if model_type in ("logreg", "dummy"):
        numeric_pipe = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
        categorical_ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)
        return ColumnTransformer(
            [
                ("cat", categorical_ohe, cat_cols),
                ("num", numeric_pipe, num_cols),
            ],
            verbose_feature_names_out=False,
        )
    raise ValueError(f"Неизвестный тип модели: {model_type}")
