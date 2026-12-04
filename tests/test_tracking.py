"""Запись экспериментов в MLflow: шаги, попытки Optuna и сравнение моделей."""

from __future__ import annotations

from pathlib import Path

import pytest

from hotel_cancellation.config import Config
from hotel_cancellation.experiments import run_experiments
from hotel_cancellation.tracking import EXPERIMENT_MODELS, EXPERIMENT_STEPS, flatten_params
from hotel_cancellation.train import run_compare
from tests.test_experiments_report import _write_raw

mlflow = pytest.importorskip("mlflow")


@pytest.fixture
def tracking_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("HOTEL_ML_TRACKING", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    return uri


def test_flatten_params() -> None:
    flat = flatten_params({"model": "hist_gb", "hp": {"lr": 0.1}, "cols": ["a", "b"]})
    assert flat == {"model": "hist_gb", "hp.lr": "0.1", "cols": "a,b"}


def test_experiments_and_compare_are_logged(cfg: Config, tracking_uri: str) -> None:
    _write_raw(cfg)
    run_experiments(cfg)
    run_compare(cfg)

    mlflow.set_tracking_uri(tracking_uri)
    steps = mlflow.search_runs(experiment_names=[EXPERIMENT_STEPS])
    top = steps[steps["tags.mlflow.parentRunId"].isna()]
    trials = steps[steps["tags.mlflow.parentRunId"].notna()]
    assert sorted(top["tags.mlflow.runName"].str.split().str[0]) == [f"S{i}" for i in range(9)]
    assert len(trials) == cfg.tuning.n_trials
    assert set(top["tags.decision"]) >= {"бейзлайн", "отклонено (утечка)"}
    assert top["metrics.cv_roc_auc"].notna().all()

    models = mlflow.search_runs(experiment_names=[EXPERIMENT_MODELS])
    assert len(models) == 3
    assert (models["tags.role"] == "champion").sum() == 1
    assert models["metrics.roc_auc_ci_low"].notna().all()
