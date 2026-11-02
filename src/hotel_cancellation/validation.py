"""Валидация входящих партий данных перед обучением или скорингом."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from hotel_cancellation.schema import ARRIVAL_DATE, REQUIRED_INPUT_COLUMNS, TARGET

NUMERIC_COLUMNS_TO_CHECK = [
    "lead_time",
    "adults",
    "children",
    "babies",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adr",
    "previous_cancellations",
]
MAX_NULL_SHARE = 0.05
ALLOWED_TARGET_RATE = (0.05, 0.8)


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings}


def validate_bookings(
    df: pd.DataFrame, require_target: bool = True, min_rows: int = 1
) -> ValidationReport:
    """Проверяет схему, пропуски, диапазоны значений и долю таргета."""
    report = ValidationReport()

    if len(df) < min_rows:
        report.errors.append(f"Слишком мало строк: {len(df)} < {min_rows}")

    expected = REQUIRED_INPUT_COLUMNS + ([TARGET] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        report.errors.append(f"Нет обязательных колонок: {missing}")
        return report

    for col in NUMERIC_COLUMNS_TO_CHECK:
        if not pd.api.types.is_numeric_dtype(df[col]):
            report.errors.append(f"Колонка {col} должна быть числовой")
        elif (df[col].dropna() < 0).any():
            report.warnings.append(f"В колонке {col} есть отрицательные значения")

    null_share = df[REQUIRED_INPUT_COLUMNS].drop(columns=["agent", "company"]).isna().mean()
    too_many_nulls = null_share[null_share > MAX_NULL_SHARE]
    for col, share in too_many_nulls.items():
        report.errors.append(f"Доля пропусков в {col} = {share:.1%} > {MAX_NULL_SHARE:.0%}")

    if ARRIVAL_DATE in df.columns and df[ARRIVAL_DATE].isna().any():
        report.errors.append("Есть записи с некорректной датой заезда")

    if require_target and len(df) > 0:
        values = set(df[TARGET].dropna().unique())
        if not values <= {0, 1}:
            report.errors.append(f"Таргет должен быть 0/1, найдено: {sorted(values)}")
        else:
            rate = float(df[TARGET].mean())
            low, high = ALLOWED_TARGET_RATE
            if not low <= rate <= high:
                report.errors.append(
                    f"Доля отмен {rate:.1%} вне допустимого диапазона [{low:.0%}; {high:.0%}]"
                )

    return report
