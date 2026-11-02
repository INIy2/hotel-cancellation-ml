"""Загрузка, очистка и разбиение данных о бронированиях."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import pandas as pd

from hotel_cancellation.schema import ARRIVAL_DATE, MONTHS, TARGET

logger = logging.getLogger(__name__)


def download_raw(url: str, dest: Path, force: bool = False) -> Path:
    """Скачивает исходный CSV, если его ещё нет локально."""
    if dest.exists() and not force:
        logger.info("Данные уже скачаны: %s", dest)
        return dest
    if not url.startswith("https://"):
        raise ValueError(f"Разрешена загрузка только по HTTPS: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Скачиваю %s -> %s", url, dest)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310
    tmp.replace(dest)
    return dest


def add_arrival_date(df: pd.DataFrame) -> pd.DataFrame:
    """Собирает дату заезда из трёх колонок (год, месяц-строка, день)."""
    out = df.copy()
    month = out["arrival_date_month"].map(MONTHS)
    out[ARRIVAL_DATE] = pd.to_datetime(
        {
            "year": out["arrival_date_year"],
            "month": month,
            "day": out["arrival_date_day_of_month"],
        },
        errors="coerce",
    )
    return out


def read_bookings(path: Path) -> pd.DataFrame:
    """Читает CSV с бронированиями и гарантирует наличие колонки с датой заезда."""
    df = pd.read_csv(path)
    if ARRIVAL_DATE in df.columns:
        df[ARRIVAL_DATE] = pd.to_datetime(df[ARRIVAL_DATE], errors="coerce")
    else:
        df = add_arrival_date(df)
    return df


def write_bookings(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def clean_bookings(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет заведомо некорректные записи (используется только для обучающих данных)."""
    out = df.copy()
    out["children"] = out["children"].fillna(0)
    n_before = len(out)
    no_guests = (out["adults"] + out["children"] + out["babies"]) == 0
    negative_price = out["adr"] < 0
    out = out[~no_guests & ~negative_price & out[ARRIVAL_DATE].notna()]
    out = out.drop_duplicates()
    logger.info("Очистка: %d -> %d строк", n_before, len(out))
    return out.reset_index(drop=True)


def split_history_and_stream(
    df: pd.DataFrame, history_end: str
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Делит данные на историю и помесячные "будущие" партии (симуляция потока данных)."""
    cutoff = pd.Timestamp(history_end)
    history = df[df[ARRIVAL_DATE] <= cutoff].sort_values(ARRIVAL_DATE, kind="stable")
    future = df[df[ARRIVAL_DATE] > cutoff].sort_values(ARRIVAL_DATE, kind="stable")
    batches = {
        str(period): part.reset_index(drop=True)
        for period, part in future.groupby(future[ARRIVAL_DATE].dt.to_period("M"))
    }
    return history.reset_index(drop=True), batches


def time_based_split(df: pd.DataFrame, test_share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Самые свежие по дате заезда записи уходят в тест - как будет в эксплуатации."""
    if not 0 < test_share < 1:
        raise ValueError("test_share должен быть в интервале (0, 1)")
    ordered = df.sort_values(ARRIVAL_DATE, kind="stable").reset_index(drop=True)
    split_at = int(len(ordered) * (1 - test_share))
    return ordered.iloc[:split_at].copy(), ordered.iloc[split_at:].copy()


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=[TARGET]), df[TARGET].astype(int)
