"""Общие фикстуры: синтетические бронирования и конфиг, изолированный во временной папке."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_cancellation.config import DEFAULT_CONFIG_PATH, Config, load_config
from hotel_cancellation.data import add_arrival_date

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip


def make_bookings(
    n: int = 3000, seed: int = 0, start: str = "2015-07-01", days: int = 600
) -> pd.DataFrame:
    """Синтетические бронирования со схемой исходного датасета и заложенной зависимостью таргета."""
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, n), unit="D")
    lead_time = rng.integers(0, 400, n)
    parking = rng.binomial(1, 0.1, n)
    requests = rng.integers(0, 4, n)
    deposit = rng.choice(["No Deposit", "Non Refund", "Refundable"], n, p=[0.85, 0.13, 0.02])
    segment = rng.choice(["Online TA", "Offline TA/TO", "Direct", "Groups"], n)
    logit = (
        -1.0
        + lead_time / 150
        - 2.5 * parking
        - 0.6 * requests
        + 2.5 * (deposit == "Non Refund")
        + 0.5 * (segment == "Online TA")
    )
    is_canceled = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    agent = rng.choice([9.0, 240.0, 1.0, np.nan], n)
    df = pd.DataFrame(
        {
            "hotel": rng.choice(["City Hotel", "Resort Hotel"], n),
            "is_canceled": is_canceled,
            "lead_time": lead_time,
            "arrival_date_year": dates.year,
            "arrival_date_month": [MONTH_NAMES[m - 1] for m in dates.month],
            "arrival_date_week_number": dates.isocalendar().week.to_numpy(),
            "arrival_date_day_of_month": dates.day,
            "stays_in_weekend_nights": rng.integers(0, 3, n),
            "stays_in_week_nights": rng.integers(1, 6, n),
            "adults": rng.integers(1, 4, n),
            "children": rng.choice([0.0, 1.0, np.nan], n, p=[0.85, 0.14, 0.01]),
            "babies": rng.binomial(1, 0.01, n),
            "meal": rng.choice(["BB", "HB", "SC"], n),
            "country": rng.choice(["PRT", "GBR", "FRA", "ESP", "DEU"], n),
            "market_segment": segment,
            "distribution_channel": rng.choice(["TA/TO", "Direct", "Corporate"], n),
            "is_repeated_guest": rng.binomial(1, 0.05, n),
            "previous_cancellations": rng.binomial(2, 0.05, n),
            "previous_bookings_not_canceled": rng.binomial(3, 0.05, n),
            "reserved_room_type": rng.choice(["A", "D", "E"], n),
            "deposit_type": deposit,
            "agent": agent,
            "company": rng.choice([40.0, np.nan], n, p=[0.05, 0.95]),
            "days_in_waiting_list": rng.integers(0, 3, n),
            "customer_type": rng.choice(["Transient", "Transient-Party", "Contract"], n),
            "adr": rng.normal(100, 30, n).clip(10, None).round(2),
            "required_car_parking_spaces": parking,
            "total_of_special_requests": requests,
        }
    )
    return add_arrival_date(df)


@pytest.fixture(autouse=True)
def _no_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Тесты не должны писать в mlflow.db проекта; тест трекинга включает его сам."""
    monkeypatch.setenv("HOTEL_ML_TRACKING", "0")


@pytest.fixture
def bookings() -> pd.DataFrame:
    return make_bookings()


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Боевой конфиг, но все пути - внутри tmp_path, а пороги смягчены под синтетику."""
    base = load_config(DEFAULT_CONFIG_PATH, root=tmp_path)
    return replace(
        base,
        quality_gate=replace(base.quality_gate, min_roc_auc=0.6, max_brier=0.25, min_test_rows=50),
        retrain=replace(base.retrain, min_new_rows=500),
        tuning=replace(base.tuning, n_trials=2),
        model=replace(
            base.model,
            params={
                **base.model.params,
                "hist_gb": {**base.model.params["hist_gb"], "max_iter": 50},
            },
        ),
    )
