"""Схема данных: какие колонки приходят, какие используются моделью, какие запрещены."""

from __future__ import annotations

TARGET = "is_canceled"
ARRIVAL_DATE = "arrival_date"

REQUIRED_INPUT_COLUMNS: list[str] = [
    "hotel",
    "lead_time",
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "deposit_type",
    "agent",
    "company",
    "days_in_waiting_list",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

# Утечка таргета: значения становятся известны только после заезда/отмены.
LEAKY_COLUMNS: list[str] = [
    "reservation_status",  # прямо содержит исход (Canceled / Check-Out / No-Show)
    "reservation_status_date",  # дата отмены или выезда
    "assigned_room_type",  # назначается при заселении
    "booking_changes",  # считается вплоть до заезда/отмены
]

CATEGORICAL_FEATURES: list[str] = [
    "hotel",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "agent",
]

# Числовые признаки, которые использует модель (итог пошаговых экспериментов, см. experiments.md).
NUMERIC_FEATURES: list[str] = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

# Инженерные признаки: считаются всегда (нужны для мониторинга дрейфа), но в модель
# не входят - на временной кросс-валидации прирост ROC-AUC +0.0016 в пределах шума (шаг S4).
ENGINEERED_FEATURES: list[str] = [
    "arrival_weekday",
    "total_nights",
    "total_guests",
    "is_family",
    "adr_per_guest",
    "has_agent",
    "has_company",
]

# Месяц и неделя заезда намеренно НЕ используются: в истории всего ~1,5 года, и модель
# запоминает сезонность конкретного года (шаг S5: CV ROC-AUC 0.878 -> 0.838).
MODEL_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES
BUILDER_OUTPUT: list[str] = MODEL_FEATURES + ENGINEERED_FEATURES

MONTHS: dict[str, int] = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}
