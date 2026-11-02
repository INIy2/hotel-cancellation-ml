from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hotel_cancellation.data import (
    clean_bookings,
    split_history_and_stream,
    time_based_split,
)
from hotel_cancellation.features import BookingFeatureBuilder
from hotel_cancellation.schema import ARRIVAL_DATE, BUILDER_OUTPUT, LEAKY_COLUMNS, TARGET
from hotel_cancellation.validation import validate_bookings


def test_arrival_date_is_built(bookings: pd.DataFrame) -> None:
    assert bookings[ARRIVAL_DATE].notna().all()
    first = bookings.iloc[0]
    assert first[ARRIVAL_DATE].day == first["arrival_date_day_of_month"]


def test_clean_removes_invalid_rows(bookings: pd.DataFrame) -> None:
    dirty = bookings.copy()
    dirty.loc[0, ["adults", "children", "babies"]] = 0
    dirty.loc[1, "adr"] = -5
    cleaned = clean_bookings(dirty)
    assert len(cleaned) == len(bookings) - 2
    assert cleaned["children"].notna().all()


def test_time_based_split_keeps_chronology(bookings: pd.DataFrame) -> None:
    train, test = time_based_split(bookings, 0.2)
    assert len(test) == pytest.approx(len(bookings) * 0.2, abs=1)
    assert train[ARRIVAL_DATE].max() <= test[ARRIVAL_DATE].min()


@pytest.mark.parametrize("share", [0, 1, 1.5])
def test_time_based_split_rejects_bad_share(bookings: pd.DataFrame, share: float) -> None:
    with pytest.raises(ValueError):
        time_based_split(bookings, share)


def test_history_and_monthly_stream(bookings: pd.DataFrame) -> None:
    history, batches = split_history_and_stream(bookings, "2016-06-30")
    assert history[ARRIVAL_DATE].max() <= pd.Timestamp("2016-06-30")
    assert all(len(name) == 7 for name in batches)  # формат YYYY-MM
    assert len(history) + sum(len(b) for b in batches.values()) == len(bookings)


def test_feature_builder_output(bookings: pd.DataFrame) -> None:
    features = BookingFeatureBuilder().fit_transform(bookings.drop(columns=[TARGET]))
    assert list(features.columns) == BUILDER_OUTPUT
    assert not set(LEAKY_COLUMNS) & set(features.columns)
    assert features["agent"].isin(["9", "240", "1", "none"]).all()
    assert (features["total_guests"] >= 1).all()


def test_feature_builder_ignores_leaky_columns(bookings: pd.DataFrame) -> None:
    """Наличие колонок-утечек во входе не должно влиять на признаки."""
    leaky = bookings.assign(reservation_status="Canceled", booking_changes=99)
    builder = BookingFeatureBuilder()
    pd.testing.assert_frame_equal(builder.transform(bookings), builder.transform(leaky))


def test_validation_passes_on_good_data(bookings: pd.DataFrame) -> None:
    report = validate_bookings(bookings)
    assert report.ok, report.errors


def test_validation_detects_missing_column(bookings: pd.DataFrame) -> None:
    report = validate_bookings(bookings.drop(columns=["adr"]))
    assert not report.ok
    assert "adr" in report.errors[0]


def test_validation_detects_bad_target(bookings: pd.DataFrame) -> None:
    broken = bookings.assign(is_canceled=np.where(bookings[TARGET] == 1, "yes", "no"))
    assert not validate_bookings(broken).ok


def test_validation_detects_too_many_nulls(bookings: pd.DataFrame) -> None:
    broken = bookings.copy()
    broken.loc[broken.sample(frac=0.2, random_state=0).index, "lead_time"] = np.nan
    assert not validate_bookings(broken).ok


def test_validation_without_target_for_scoring(bookings: pd.DataFrame) -> None:
    assert validate_bookings(bookings.drop(columns=[TARGET]), require_target=False).ok
