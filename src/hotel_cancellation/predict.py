"""Скоринг новых бронирований и расчёт плана овербукинга."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from hotel_cancellation.config import Config
from hotel_cancellation.data import read_bookings, write_bookings
from hotel_cancellation.registry import ModelRegistry
from hotel_cancellation.schema import ARRIVAL_DATE, TARGET
from hotel_cancellation.validation import validate_bookings

logger = logging.getLogger(__name__)

ACTION_NONE = "standard"
ACTION_REMINDER = "reminder"
ACTION_PREPAYMENT = "prepayment"

ID_COLUMNS = ["hotel", ARRIVAL_DATE, "lead_time", "market_segment", "deposit_type", "adr"]


def score_bookings(
    df: pd.DataFrame, pipeline: Pipeline, threshold: float, high_risk_threshold: float
) -> pd.DataFrame:
    proba = pipeline.predict_proba(df.drop(columns=[TARGET], errors="ignore"))[:, 1]
    scored = df[[c for c in ID_COLUMNS if c in df.columns]].copy()
    scored["cancel_proba"] = np.round(proba, 4)
    scored["risk_segment"] = np.select(
        [proba >= high_risk_threshold, proba >= threshold], ["high", "medium"], default="low"
    )
    scored["recommended_action"] = scored["risk_segment"].map(
        {"high": ACTION_PREPAYMENT, "medium": ACTION_REMINDER, "low": ACTION_NONE}
    )
    return scored


def overbooking_plan(scored: pd.DataFrame) -> pd.DataFrame:
    """Ожидаемое число отмен на дату заезда и консервативный лимит овербукинга.

    Лимит = E[отмен] - σ (σ - стандартное отклонение суммы бернуллиевских величин),
    чтобы не продавать номера "впритык" к ожидаемому значению.
    """
    grouped = scored.assign(var=scored["cancel_proba"] * (1 - scored["cancel_proba"])).groupby(
        ["hotel", ARRIVAL_DATE]
    )
    plan = grouped.agg(
        bookings=("cancel_proba", "size"),
        expected_cancellations=("cancel_proba", "sum"),
        variance=("var", "sum"),
    )
    plan["safe_overbooking_limit"] = np.floor(
        (plan["expected_cancellations"] - np.sqrt(plan["variance"])).clip(lower=0)
    ).astype(int)
    plan["expected_cancellations"] = plan["expected_cancellations"].round(1)
    return plan.drop(columns="variance").reset_index()


def run_predict(
    cfg: Config, input_path: Path, output_path: Path, version: str | None = None
) -> Path:
    registry = ModelRegistry(cfg.paths.registry)
    if version:
        pipeline, meta = registry.load(version), registry.metadata(version)
    else:
        pipeline, meta = registry.load_production()

    df = read_bookings(input_path)
    report = validate_bookings(df, require_target=False)
    if not report.ok:
        raise ValueError(f"Входные данные не прошли валидацию: {report.errors}")

    scored = score_bookings(df, pipeline, meta["threshold"], meta["high_risk_threshold"])
    write_bookings(scored, output_path)
    plan_path = output_path.with_name(output_path.stem + "_overbooking.csv")
    write_bookings(overbooking_plan(scored), plan_path)

    counts = scored["recommended_action"].value_counts().to_dict()
    logger.info("Модель %s, обработано %d броней: %s", meta["version"], len(scored), counts)
    logger.info("Скоринг: %s; план овербукинга: %s", output_path, plan_path)
    return output_path
