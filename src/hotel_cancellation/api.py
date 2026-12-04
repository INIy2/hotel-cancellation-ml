"""HTTP-сервис прогноза отмены бронирований (FastAPI).

Запуск: ``hotel-ml serve`` или ``poe serve``, документация Swagger: http://127.0.0.1:8000/docs.
Сервис при старте загружает production-модель из реестра и держит её в памяти.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.pipeline import Pipeline

from hotel_cancellation import __version__
from hotel_cancellation.config import Config, load_config
from hotel_cancellation.data import add_arrival_date
from hotel_cancellation.monitoring import Monitoring
from hotel_cancellation.predict import score_bookings
from hotel_cancellation.registry import ModelRegistry
from hotel_cancellation.schema import MODEL_FEATURES, MONTHS

logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 1000
_MONTH_NAMES = {number: name for name, number in MONTHS.items()}

BOOKING_EXAMPLE: dict[str, Any] = {
    "hotel": "City Hotel",
    "arrival_date": "2017-03-15",
    "lead_time": 120,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "deposit_type": "No Deposit",
    "agent": 9,
    "company": None,
    "days_in_waiting_list": 0,
    "customer_type": "Transient",
    "adr": 95.0,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 1,
}


# ------------------------------------------------------------------ схемы --
class Booking(BaseModel):
    """Одна бронь в том виде, в каком она известна в момент бронирования."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": BOOKING_EXAMPLE})

    hotel: Literal["City Hotel", "Resort Hotel"]
    arrival_date: date = Field(description="Дата заезда")
    lead_time: int = Field(ge=0, le=1000, description="Дней от бронирования до заезда")
    stays_in_weekend_nights: int = Field(ge=0, le=30)
    stays_in_week_nights: int = Field(ge=0, le=60)
    adults: int = Field(ge=0, le=60)
    children: int = Field(default=0, ge=0, le=10)
    babies: int = Field(default=0, ge=0, le=10)
    meal: str = Field(min_length=1, max_length=20, description="BB, HB, FB, SC, Undefined")
    country: str | None = Field(default=None, max_length=3, description="Код страны ISO 3166")
    market_segment: str = Field(min_length=1, max_length=30)
    distribution_channel: str = Field(min_length=1, max_length=30)
    is_repeated_guest: Literal[0, 1] = 0
    previous_cancellations: int = Field(default=0, ge=0, le=100)
    previous_bookings_not_canceled: int = Field(default=0, ge=0, le=100)
    reserved_room_type: str = Field(min_length=1, max_length=2)
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"]
    agent: int | None = Field(default=None, ge=0, description="ID турагента, если есть")
    company: int | None = Field(default=None, ge=0, description="ID компании, если есть")
    days_in_waiting_list: int = Field(default=0, ge=0, le=1000)
    customer_type: str = Field(min_length=1, max_length=30)
    adr: float = Field(ge=0, le=10000, description="Средняя цена за ночь, €")
    required_car_parking_spaces: int = Field(default=0, ge=0, le=10)
    total_of_special_requests: int = Field(default=0, ge=0, le=10)

    @model_validator(mode="after")
    def _check_consistency(self) -> Booking:
        # те же правила, по которым из обучающих данных удалялись битые записи
        if self.adults + self.children + self.babies == 0:
            raise ValueError("В брони должен быть хотя бы один гость")
        if self.stays_in_weekend_nights + self.stays_in_week_nights == 0:
            raise ValueError("Бронь должна быть хотя бы на одну ночь")
        return self


class BatchRequest(BaseModel):
    bookings: list[Booking] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class Prediction(BaseModel):
    cancel_proba: float = Field(ge=0, le=1, description="Вероятность отмены")
    risk_segment: Literal["low", "medium", "high"]
    recommended_action: Literal["standard", "reminder", "prepayment"]
    model_version: str


class BatchResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_version: str


class ModelInfo(BaseModel):
    version: str
    model_type: str
    registered_at: str
    trained_on: list[str] = Field(description="Период дат заезда в обучающей выборке")
    threshold: float = Field(description="Порог напоминания гостю")
    high_risk_threshold: float = Field(description="Порог запроса предоплаты")
    metrics: dict[str, float]
    features: list[str]
    sklearn_version: str


class ErrorResponse(BaseModel):
    detail: str


# ---------------------------------------------------------------- сервис --
class ModelHolder:
    """Загруженная production-модель и её метаданные."""

    def __init__(self, pipeline: Pipeline, meta: dict[str, Any]) -> None:
        self.pipeline = pipeline
        self.meta = meta

    @property
    def version(self) -> str:
        return str(self.meta["version"])


def bookings_to_frame(bookings: list[Booking]) -> pd.DataFrame:
    """Переводит брони из формата API в колонки исходного датасета."""
    rows = []
    for booking in bookings:
        row = booking.model_dump()
        arrival: date = row.pop("arrival_date")
        row["arrival_date_year"] = arrival.year
        row["arrival_date_month"] = _MONTH_NAMES[arrival.month]
        row["arrival_date_week_number"] = arrival.isocalendar().week
        row["arrival_date_day_of_month"] = arrival.day
        rows.append(row)
    frame = pd.DataFrame(rows)
    # agent и company в датасете float с NaN, приводим так же, иначе None ломает признаки
    for col in ("agent", "company"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
    return add_arrival_date(frame)


def get_model(request: Request) -> ModelHolder:
    holder: ModelHolder | None = request.app.state.model
    if holder is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не загружена: в реестре нет production-версии",
        )
    return holder


def _predict(bookings: list[Booking], holder: ModelHolder) -> list[Prediction]:
    scored = score_bookings(
        bookings_to_frame(bookings),
        holder.pipeline,
        holder.meta["threshold"],
        holder.meta["high_risk_threshold"],
    )
    return [
        Prediction(
            cancel_proba=float(row.cancel_proba),
            risk_segment=row.risk_segment,
            recommended_action=row.recommended_action,
            model_version=holder.version,
        )
        for row in scored.itertuples()
    ]


def load_production_model(cfg: Config) -> ModelHolder | None:
    registry = ModelRegistry(cfg.paths.registry)
    if registry.production_version() is None:
        logger.warning("В реестре %s нет production-модели", cfg.paths.registry)
        return None
    pipeline, meta = registry.load_production()
    logger.info("Загружена модель %s", meta["version"])
    return ModelHolder(pipeline, meta)


ModelDep = Annotated[ModelHolder, Depends(get_model)]
NO_MODEL: dict[int | str, dict[str, Any]] = {
    503: {"model": ErrorResponse, "description": "Модель не загружена"}
}


def create_app(cfg: Config | None = None) -> FastAPI:
    """Создаёт приложение; конфиг передаётся явно в тестах, иначе берётся configs/config.yaml."""
    config = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model = load_production_model(config)
        yield

    app = FastAPI(
        title="Hotel cancellation API",
        version=__version__,
        description="Прогноз вероятности отмены гостиничной брони и рекомендуемое действие.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, responses=NO_MODEL, tags=["service"])
    def health(holder: ModelDep) -> HealthResponse:
        """Сервис жив и модель загружена. Без модели отвечает 503."""
        return HealthResponse(status="ok", model_loaded=True, model_version=holder.version)

    @app.get("/model/info", response_model=ModelInfo, responses=NO_MODEL, tags=["model"])
    def model_info(holder: ModelDep) -> ModelInfo:
        """Версия модели, на каких данных обучена и её качество на отложенном периоде."""
        meta = holder.meta
        return ModelInfo(
            version=holder.version,
            model_type=meta["model_type"],
            registered_at=meta["registered_at"],
            trained_on=meta["data"]["train_period"],
            threshold=meta["threshold"],
            high_risk_threshold=meta["high_risk_threshold"],
            metrics={key: float(value) for key, value in meta["metrics"].items()},
            features=MODEL_FEATURES,
            sklearn_version=meta["sklearn_version"],
        )

    monitoring = Monitoring(app, os.getenv("HOTEL_ML_DATABASE_URL"))

    @app.post("/predict", response_model=Prediction, responses=NO_MODEL, tags=["model"])
    def predict(request: Request, booking: Booking, holder: ModelDep) -> Prediction:
        """Прогноз для одной брони."""
        predictions = _predict([booking], holder)
        monitoring.record(request, predictions)
        return predictions[0]

    @app.post("/predict/batch", response_model=BatchResponse, responses=NO_MODEL, tags=["model"])
    def predict_batch(request: Request, batch: BatchRequest, holder: ModelDep) -> BatchResponse:
        """Прогноз для списка броней (до 1000 за запрос), порядок ответов совпадает с запросом."""
        predictions = _predict(batch.bookings, holder)
        monitoring.record(request, predictions)
        return BatchResponse(model_version=holder.version, predictions=predictions)

    return app
