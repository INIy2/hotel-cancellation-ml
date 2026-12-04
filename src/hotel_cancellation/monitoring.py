"""Метрики HTTP и журнал результатов прогнозирования."""

from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

import psycopg
from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from starlette.middleware.base import RequestResponseEndpoint

if TYPE_CHECKING:
    from hotel_cancellation.api import Prediction

logger = logging.getLogger(__name__)


class Monitoring:
    def __init__(self, app: FastAPI, database_url: str | None) -> None:
        self.database_url = database_url
        registry = CollectorRegistry()
        self.requests = Counter(
            "hotel_http_requests_total", "HTTP-запросы", ["route", "status"], registry=registry
        )
        self.latency = Histogram(
            "hotel_http_request_duration_seconds", "Задержка HTTP", ["route"], registry=registry
        )
        self.predictions = Counter(
            "hotel_predictions_total", "Успешные прогнозы", ["risk_segment"], registry=registry
        )
        self.write_errors = Counter(
            "hotel_prediction_log_errors_total", "Ошибки записи прогнозов", registry=registry
        )

        @app.get("/metrics", include_in_schema=False)
        def metrics() -> Response:
            return Response(
                generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
            )

        @app.middleware("http")
        async def observe(request: Request, call_next: RequestResponseEndpoint) -> Response:
            if request.url.path == "/metrics":
                return await call_next(request)
            started = perf_counter()
            request_id = uuid4()
            request.state.request_id = request_id
            status_code = 500
            try:
                response = await call_next(request)
                status_code = response.status_code
                response.headers["X-Request-ID"] = str(request_id)
                return response
            finally:
                route = getattr(request.scope.get("route"), "path", "unmatched")
                elapsed = perf_counter() - started
                self.requests.labels(route, str(status_code)).inc()
                self.latency.labels(route).observe(elapsed)
                logger.info(
                    json.dumps(
                        {
                            "event": "http_request",
                            "request_id": str(request_id),
                            "method": request.method,
                            "route": route,
                            "status": status_code,
                            "duration_ms": round(elapsed * 1000, 2),
                        }
                    )
                )

    def record(self, request: Request, predictions: list[Prediction]) -> None:
        for prediction in predictions:
            self.predictions.labels(prediction.risk_segment).inc()
        if not self.database_url:
            return

        request_id = request.state.request_id
        rows = [
            (
                request_id,
                position,
                prediction.model_version,
                prediction.cancel_proba,
                prediction.risk_segment,
                prediction.recommended_action,
            )
            for position, prediction in enumerate(predictions)
        ]
        try:
            with (
                psycopg.connect(
                    self.database_url,
                    connect_timeout=2,
                    options="-c statement_timeout=2000 -c lock_timeout=1000",
                ) as connection,
                connection.cursor() as cursor,
            ):
                cursor.executemany(
                    """
                    INSERT INTO prediction_log
                        (request_id, position, model_version, cancel_proba, risk_segment, action)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    rows,
                )
        except psycopg.Error as error:
            self.write_errors.inc()
            logger.warning(
                json.dumps(
                    {
                        "event": "prediction_log_error",
                        "request_id": str(request_id),
                        "error_type": type(error).__name__,
                    }
                )
            )
