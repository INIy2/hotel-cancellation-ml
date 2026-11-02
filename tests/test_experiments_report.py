from __future__ import annotations

from openpyxl import load_workbook

from hotel_cancellation.config import Config
from hotel_cancellation.data import split_history_and_stream, write_bookings
from hotel_cancellation.experiments import DECISION_BASELINE, DECISION_LEAK, run_experiments
from hotel_cancellation.figures import build_figures
from hotel_cancellation.report import build_excel_report
from hotel_cancellation.retrain import simulate_stream
from hotel_cancellation.train import run_compare, run_initial_training
from tests.conftest import make_bookings


def _write_raw(cfg: Config) -> None:
    raw = make_bookings(n=3000, days=720)
    raw["booking_changes"] = raw["is_canceled"] * 0  # колонки-утечки из исходного датасета
    raw["assigned_room_type"] = raw["reserved_room_type"]
    write_bookings(raw, cfg.paths.raw_data)
    history, batches = split_history_and_stream(raw, "2016-12-31")
    write_bookings(history, cfg.paths.history)
    for period, batch in batches.items():
        write_bookings(batch, cfg.paths.stream / f"{period}.csv")


def test_experiments_table(cfg: Config) -> None:
    _write_raw(cfg)
    rows = run_experiments(cfg)
    assert [r["step"] for r in rows] == [f"S{i}" for i in range(9)]
    assert (cfg.paths.reports / "optuna_trials.csv").exists()
    assert rows[-1]["decision_basis"].startswith("holdout")
    assert rows[0]["decision"] == DECISION_BASELINE
    assert rows[0]["cv_roc_auc"] == 0.5
    assert next(r for r in rows if r["step"] == "S6")["decision"] == DECISION_LEAK
    assert rows[2]["cv_roc_auc"] > rows[0]["cv_roc_auc"]
    assert (cfg.paths.reports / "experiments.md").exists()


def test_excel_report_has_all_sheets(cfg: Config) -> None:
    _write_raw(cfg)
    run_experiments(cfg)
    run_compare(cfg)
    run_initial_training(cfg)
    simulate_stream(cfg, months=2, broken_after=0)
    path = build_excel_report(cfg)
    workbook = load_workbook(path)
    assert workbook.sheetnames == [
        "Обзор",
        "Шаги обучения",
        "Сравнение моделей",
        "Важность признаков",
        "Версии модели",
        "Переобучение",
    ]
    steps = workbook["Шаги обучения"]
    assert steps["A2"].value == "S0"
    assert len(steps._charts) == 2

    figures = {p.name for p in build_figures(cfg)}
    assert figures == {
        "steps_roc_auc.png",
        "optuna_history.png",
        "feature_importance.png",
        "retrain_timeline.png",
    }
