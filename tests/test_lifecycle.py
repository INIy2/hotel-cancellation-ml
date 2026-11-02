"""Интеграционные тесты жизненного цикла: обучение -> скоринг -> переобучение."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from hotel_cancellation.cli import main
from hotel_cancellation.config import Config
from hotel_cancellation.data import split_history_and_stream, write_bookings
from hotel_cancellation.predict import overbooking_plan, run_predict
from hotel_cancellation.registry import ModelRegistry
from hotel_cancellation.retrain import (
    STATUS_DEPLOYED,
    STATUS_GATE_FAILED,
    STATUS_NO_DATA,
    STATUS_SKIPPED,
    TRIGGER_MANUAL,
    TRIGGER_VOLUME,
    make_broken_batch,
    run_retrain_cycle,
    simulate_stream,
)
from hotel_cancellation.train import run_initial_training
from tests.conftest import make_bookings


@pytest.fixture
def trained(cfg: Config) -> Config:
    data = make_bookings(n=4000, days=720)
    history, batches = split_history_and_stream(data, "2016-12-31")
    write_bookings(history, cfg.paths.history)
    for period, batch in batches.items():
        write_bookings(batch, cfg.paths.stream / f"{period}.csv")
    run_initial_training(cfg)
    return cfg


def _stream(cfg: Config) -> list[pd.DataFrame]:
    return [pd.read_csv(p) for p in sorted(cfg.paths.stream.glob("*.csv"))]


def test_initial_training_promotes_v1(trained: Config) -> None:
    registry = ModelRegistry(trained.paths.registry)
    assert registry.production_version() == "v1"
    meta = registry.metadata("v1")
    assert meta["status"] == "production"
    assert meta["metrics"]["roc_auc"] > 0.6
    assert (trained.paths.reports / "feature_importance.csv").exists()


def test_predict_produces_actions_and_overbooking(trained: Config) -> None:
    source = sorted(trained.paths.stream.glob("*.csv"))[0]
    output = trained.paths.reports / "scored.csv"
    run_predict(trained, source, output)
    scored = pd.read_csv(output)
    assert scored["cancel_proba"].between(0, 1).all()
    assert set(scored["recommended_action"]) <= {"standard", "reminder", "prepayment"}
    plan = pd.read_csv(output.with_name("scored_overbooking.csv"))
    assert (plan["safe_overbooking_limit"] <= plan["expected_cancellations"]).all()


def test_overbooking_limit_is_conservative() -> None:
    scored = pd.DataFrame(
        {"hotel": ["H"] * 10, "arrival_date": ["2017-01-01"] * 10, "cancel_proba": [0.5] * 10}
    )
    plan = overbooking_plan(scored)
    assert plan.loc[0, "expected_cancellations"] == 5
    assert plan.loc[0, "safe_overbooking_limit"] < 5


def test_retrain_without_new_data(trained: Config) -> None:
    assert run_retrain_cycle(trained).status == STATUS_NO_DATA


def test_retrain_skipped_when_no_trigger(trained: Config) -> None:
    cfg = replace(
        trained,
        retrain=replace(
            trained.retrain, min_new_rows=10**6, drift_share_threshold=1.1, max_model_age_days=10**4
        ),
    )
    write_bookings(_stream(cfg)[0], cfg.paths.incoming / "2017-01.csv")
    outcome = run_retrain_cycle(cfg)
    assert outcome.status == STATUS_SKIPPED
    assert (cfg.paths.incoming / "2017-01.csv").exists(), "данные должны ждать следующего цикла"


def test_retrain_deploys_better_model(trained: Config) -> None:
    new_data = pd.concat(_stream(trained))
    write_bookings(new_data, trained.paths.incoming / "2017-batch.csv")
    outcome = run_retrain_cycle(trained)
    assert TRIGGER_VOLUME in outcome.trigger["fired"]
    assert outcome.status == STATUS_DEPLOYED
    registry = ModelRegistry(trained.paths.registry)
    assert registry.production_version() == "v2"
    assert registry.metadata("v1")["status"] == "archived"
    assert not list(
        trained.paths.incoming.glob("*.csv")
    ), "партия должна быть помечена как обработанная"
    report_file = trained.paths.reports.parent / (outcome.report_path or "")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["status"] == STATUS_DEPLOYED


def test_retrain_rejected_keeps_champion(trained: Config) -> None:
    strict = replace(trained, quality_gate=replace(trained.quality_gate, min_roc_auc=0.999))
    write_bookings(_stream(strict)[0], strict.paths.incoming / "2017-01.csv")
    outcome = run_retrain_cycle(strict, force=True)
    assert TRIGGER_MANUAL in outcome.trigger["fired"]
    assert outcome.status == STATUS_GATE_FAILED
    registry = ModelRegistry(strict.paths.registry)
    assert registry.production_version() == "v1"
    assert registry.metadata(outcome.version or "")["status"] == "rejected"
    assert (strict.paths.incoming / "2017-01.csv").exists()


def test_broken_batch_goes_to_quarantine(trained: Config) -> None:
    source = sorted(trained.paths.stream.glob("*.csv"))[0]
    make_broken_batch(source, trained.paths.incoming / "broken.csv")
    outcome = run_retrain_cycle(trained)
    assert outcome.quarantined == ["broken.csv"]
    assert (trained.paths.quarantine / "broken.csv").exists()
    assert (trained.paths.quarantine / "broken_validation.json").exists()


def test_simulation_writes_timeline(trained: Config) -> None:
    timeline = simulate_stream(trained, months=3, broken_after=1)
    assert len(timeline) == 3
    assert (trained.paths.reports / "retrain_simulation.md").exists()


def test_cli_status_runs(
    trained: Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("hotel_cancellation.cli.load_config", lambda _path: trained)
    assert main(["status"]) == 0
    assert "production" in capsys.readouterr().out
