from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from hotel_cancellation.config import Config
from hotel_cancellation.data import clean_bookings, time_based_split
from hotel_cancellation.model import build_pipeline
from hotel_cancellation.schema import TARGET


@pytest.fixture
def fitted_pipeline(
    bookings: pd.DataFrame, cfg: Config
) -> Iterator[tuple[Pipeline, pd.DataFrame, pd.Series]]:
    train, holdout = time_based_split(clean_bookings(bookings), cfg.data.test_share)
    model_type = cfg.model.type
    pipeline = build_pipeline(model_type, cfg.model.params[model_type], cfg.seed)
    with threadpool_limits(limits=1):
        pipeline.fit(train.drop(columns=TARGET), train[TARGET])
        yield pipeline, holdout.drop(columns=TARGET), holdout[TARGET]


def assert_valid_probabilities(probabilities: np.ndarray, row_count: int) -> None:
    assert probabilities.shape == (row_count, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "overrides",
    [
        {"lead_time": 0, "adr": 0.0},
        {
            "adults": 1,
            "children": 0.0,
            "babies": 0,
            "stays_in_weekend_nights": 0,
            "stays_in_week_nights": 1,
        },
        {"lead_time": 730, "adr": 1000.0},
    ],
    ids=["same-day-free", "solo-one-night", "long-lead-high-rate"],
)
def test_boundary_bookings_produce_valid_probabilities(fitted_pipeline, overrides) -> None:
    pipeline, holdout, _ = fitted_pipeline
    rows = holdout.head(12).assign(**overrides)
    assert_valid_probabilities(pipeline.predict_proba(rows), len(rows))


@pytest.mark.parametrize(("column", "increment"), [("lead_time", 1), ("adr", 1.0)])
def test_small_input_changes_keep_scores_stable(fitted_pipeline, column, increment) -> None:
    pipeline, holdout, _ = fitted_pipeline
    original = pipeline.predict_proba(holdout)[:, 1]
    changed = pipeline.predict_proba(holdout.assign(**{column: holdout[column] + increment}))[:, 1]
    change = np.abs(changed - original)

    # среднее ловит массовые сдвиги, p95 — редкие скачки на границах деревьев
    assert change.mean() <= 0.02, f"{column}: mean absolute change {change.mean():.3f}"
    p95 = np.quantile(change, 0.95)
    assert p95 <= 0.10, f"{column}: 95th-percentile absolute change {p95:.3f}"


def test_cancellation_ranking_in_both_hotel_groups(fitted_pipeline) -> None:
    pipeline, holdout, labels = fitted_pipeline
    scores = pipeline.predict_proba(holdout)[:, 1]
    aucs = {}
    for hotel in ("City Hotel", "Resort Hotel"):
        mask = holdout["hotel"].eq(hotel).to_numpy()
        group_labels = labels.iloc[mask]
        assert group_labels.value_counts().reindex([0, 1], fill_value=0).min() >= 50, hotel
        aucs[hotel] = roc_auc_score(group_labels, scores[mask])

    # тип отеля не влияет на синтетический таргет, запас учитывает шум выборки
    assert min(aucs.values()) >= 0.65, aucs
    assert max(aucs.values()) - min(aucs.values()) <= 0.12, aucs


def test_unseen_categories_are_scoreable_in_a_mixed_batch(fitted_pipeline) -> None:
    pipeline, holdout, _ = fitted_pipeline
    known = holdout.head(8)
    unseen = holdout.iloc[8:16].assign(country="ZZZ", market_segment="Unseen segment")
    mixed = pd.concat([known, unseen])
    probabilities = pipeline.predict_proba(mixed)

    assert_valid_probabilities(probabilities, len(mixed))
    np.testing.assert_allclose(probabilities[: len(known)], pipeline.predict_proba(known))


def test_post_booking_fields_do_not_change_scores(fitted_pipeline) -> None:
    pipeline, holdout, _ = fitted_pipeline
    rows = holdout.head(32)
    with_future_fields = rows.assign(
        is_canceled=1, reservation_status="Canceled", booking_changes=99
    )
    np.testing.assert_array_equal(
        pipeline.predict_proba(with_future_fields), pipeline.predict_proba(rows)
    )
