"""Тесты HTTP-сервиса: контракт ответов, ошибки валидации, работа без модели."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hotel_cancellation.api import BOOKING_EXAMPLE, MAX_BATCH_SIZE, create_app
from hotel_cancellation.config import DEFAULT_CONFIG_PATH, Config, load_config
from hotel_cancellation.data import split_history_and_stream, write_bookings
from hotel_cancellation.train import run_initial_training
from tests.conftest import make_bookings


def _config(root: Path) -> Config:
    base = load_config(DEFAULT_CONFIG_PATH, root=root)
    return replace(
        base,
        quality_gate=replace(base.quality_gate, min_roc_auc=0.6, max_brier=0.25, min_test_rows=50),
    )


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    # обучение занимает секунды, поэтому одна модель на все тесты модуля
    cfg = _config(tmp_path_factory.mktemp("api"))
    history, _ = split_history_and_stream(make_bookings(n=3000, days=720), "2016-12-31")
    write_bookings(history, cfg.paths.history)
    run_initial_training(cfg)
    with TestClient(create_app(cfg)) as test_client:
        yield test_client


def booking(**changes: Any) -> dict[str, Any]:
    return {**BOOKING_EXAMPLE, **changes}


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "model_version": "v1"}


def test_model_info(client: TestClient) -> None:
    info = client.get("/model/info").json()
    assert info["version"] == "v1"
    assert info["model_type"] == "hist_gb"
    assert 0 < info["threshold"] < info["high_risk_threshold"] < 1
    assert 0.5 < info["metrics"]["roc_auc"] <= 1
    assert "lead_time" in info["features"]
    assert len(info["trained_on"]) == 2


def test_predict_single(client: TestClient) -> None:
    response = client.post("/predict", json=booking())
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["cancel_proba"] <= 1
    assert body["model_version"] == "v1"
    expected = {"low": "standard", "medium": "reminder", "high": "prepayment"}
    assert body["recommended_action"] == expected[body["risk_segment"]]


def test_metrics_observe_successful_prediction(client: TestClient) -> None:
    assert client.post("/predict", json=booking()).status_code == 200
    response = client.get("/metrics")
    assert response.status_code == 200
    assert 'hotel_http_requests_total{route="/predict",status="200"}' in response.text
    assert 'hotel_http_request_duration_seconds_count{route="/predict"}' in response.text


def test_risk_segment_matches_thresholds(client: TestClient) -> None:
    info = client.get("/model/info").json()
    variants = [
        booking(lead_time=lt, deposit_type=d)
        for lt in (0, 300)
        for d in ("No Deposit", "Non Refund")
    ]
    for item in client.post("/predict/batch", json={"bookings": variants}).json()["predictions"]:
        proba = item["cancel_proba"]
        if proba >= info["high_risk_threshold"]:
            assert item["risk_segment"] == "high"
        elif proba >= info["threshold"]:
            assert item["risk_segment"] == "medium"
        else:
            assert item["risk_segment"] == "low"


def test_batch_keeps_order_and_matches_single(client: TestClient) -> None:
    items = [booking(lead_time=lt) for lt in (0, 50, 200, 400)]
    batch = client.post("/predict/batch", json={"bookings": items}).json()
    assert len(batch["predictions"]) == len(items)
    for item, predicted in zip(items, batch["predictions"], strict=True):
        single = client.post("/predict", json=item).json()
        assert single["cancel_proba"] == pytest.approx(predicted["cancel_proba"])


def test_unknown_categories_are_accepted(client: TestClient) -> None:
    # новая страна или сегмент не должны ронять сервис: кодировщик переводит их в пропуск
    response = client.post(
        "/predict", json=booking(country="ZZZ", market_segment="Metaverse", agent=99999)
    )
    assert response.status_code == 200


def test_optional_fields_can_be_omitted(client: TestClient) -> None:
    minimal = {
        key: BOOKING_EXAMPLE[key]
        for key in (
            "hotel", "arrival_date", "lead_time", "stays_in_weekend_nights",
            "stays_in_week_nights", "adults", "meal", "market_segment",
            "distribution_channel", "reserved_room_type", "deposit_type", "customer_type", "adr",
        )
    }  # fmt: skip
    assert client.post("/predict", json=minimal).status_code == 200


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({k: v for k, v in BOOKING_EXAMPLE.items() if k != "lead_time"}, "нет поля"),
        (booking(lead_time=-5), "отрицательное значение"),
        (booking(lead_time="soon"), "не число"),
        (booking(arrival_date="2017-02-30"), "несуществующая дата"),
        (booking(hotel="Hostel"), "неизвестный отель"),
        (booking(adults=0, children=0, babies=0), "нет гостей"),
        (booking(stays_in_weekend_nights=0, stays_in_week_nights=0), "ноль ночей"),
        (booking(is_canceled=1), "лишнее поле, в том числе таргет"),
    ],
)
def test_invalid_booking_returns_422(
    client: TestClient, payload: dict[str, Any], reason: str
) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, reason
    assert "detail" in response.json()


@pytest.mark.parametrize("size", [0, MAX_BATCH_SIZE + 1])
def test_batch_size_limits(client: TestClient, size: int) -> None:
    response = client.post("/predict/batch", json={"bookings": [booking()] * size})
    assert response.status_code == 422


def test_without_model_returns_503(tmp_path: Path) -> None:
    with TestClient(create_app(_config(tmp_path))) as empty:
        for response in (
            empty.get("/health"),
            empty.get("/model/info"),
            empty.post("/predict", json=booking()),
        ):
            assert response.status_code == 503
            assert "Модель не загружена" in response.json()["detail"]


def test_openapi_lists_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/model/info", "/predict", "/predict/batch"} <= set(paths)
