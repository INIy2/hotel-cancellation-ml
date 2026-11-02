"""Графики PNG для отчётов на GitHub (reports/figures/)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # без GUI: работает в CI и Docker

import matplotlib.pyplot as plt
import pandas as pd

from hotel_cancellation.config import Config

logger = logging.getLogger(__name__)

COLOR_ACCEPTED = "#2563eb"
COLOR_REJECTED = "#9ca3af"
COLOR_LEAK = "#dc2626"
COLOR_BASELINE = "#111827"
DPI = 110


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_experiment_steps(cfg: Config, out_dir: Path) -> Path | None:
    data = _read_json(cfg.paths.reports / "experiments.json")
    if not data:
        return None
    steps = data["steps"]
    colors = []
    for s in steps:
        if "утечка" in s["decision"]:
            colors.append(COLOR_LEAK)
        elif s["decision"] in ("принято", "бейзлайн"):
            colors.append(COLOR_ACCEPTED if s["decision"] == "принято" else COLOR_BASELINE)
        else:
            colors.append(COLOR_REJECTED)

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{s['step']}  {s['title']}" for s in steps]
    values = [s["cv_roc_auc"] for s in steps]
    errors = [s["cv_roc_auc_std"] for s in steps]
    positions = list(range(len(steps)))[::-1]
    ax.barh(positions, values, xerr=errors, color=colors, capsize=3, height=0.7)
    for pos, value, err, step in zip(positions, values, errors, steps, strict=True):
        ax.text(
            value + err + 0.008, pos, f"{value:.3f}  {step['decision']}", va="center", fontsize=8
        )
    ax.set_yticks(positions, labels, fontsize=9)
    best = max(s["cv_roc_auc"] for s in steps if s["decision"] in ("принято", "бейзлайн"))
    ax.axvline(best, color=COLOR_ACCEPTED, linestyle="--", linewidth=1)
    ax.set_xlim(0.45, 1.1)
    ax.set_xlabel("ROC-AUC (временная кросс-валидация, 3 фолда)")
    ax.set_title(f"Как менялась модель по шагам (итог: {best:.3f})")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, out_dir / "steps_roc_auc.png")


def plot_optuna(cfg: Config, out_dir: Path) -> Path | None:
    path = cfg.paths.reports / "optuna_trials.csv"
    data = _read_json(cfg.paths.reports / "experiments.json")
    if not path.exists() or not data:
        return None
    trials = pd.read_csv(path)
    by_step = {s["step"]: s for s in data["steps"]}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(trials["number"], trials["value"], s=14, color=COLOR_REJECTED, label="попытка")
    ax.plot(
        trials["number"], trials["best_so_far"], color=COLOR_ACCEPTED, label="лучшее на фолдах 1-2"
    )
    if "S3" in by_step and "S8" in by_step:
        default_auc = by_step["S3"]["holdout_roc_auc"]
        tuned_auc = by_step["S8"]["holdout_roc_auc"]
        ax.axhline(default_auc, color=COLOR_BASELINE, linestyle=":",
                   label=f"S3 на фолде 3: {default_auc:.4f}")  # fmt: skip
        ax.axhline(tuned_auc, color=COLOR_LEAK, linestyle="--",
                   label=f"S8 (Optuna) на фолде 3: {tuned_auc:.4f}")  # fmt: skip
    ax.set_xlabel("Номер попытки")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Optuna: прирост на фолдах подбора не переносится на новый период")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    return _save(fig, out_dir / "optuna_history.png")


def plot_feature_importance(cfg: Config, out_dir: Path) -> Path | None:
    path = cfg.paths.reports / "feature_importance.csv"
    if not path.exists():
        return None
    top = pd.read_csv(path).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(
        top["feature"], top["importance_mean"], xerr=top["importance_std"], color=COLOR_ACCEPTED
    )
    ax.set_xlabel("Падение ROC-AUC при перемешивании признака")
    ax.set_title("Важность признаков (permutation importance)")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, out_dir / "feature_importance.png")


def plot_retrain_timeline(cfg: Config, out_dir: Path) -> Path | None:
    timeline = _read_json(cfg.paths.reports / "retrain_simulation.json")
    if not timeline:
        return None
    fig, ax = plt.subplots(figsize=(9, 4))
    months = [item["month"] for item in timeline]
    labeled = False
    for i, item in enumerate(timeline):
        champ, chall = item.get("champion_metrics"), item.get("challenger_metrics")
        if champ and chall:
            ax.plot([i, i], [champ["roc_auc"], chall["roc_auc"]], color=COLOR_REJECTED, zorder=1)
            ax.scatter(i, champ["roc_auc"], color=COLOR_BASELINE, zorder=2,
                       label=None if labeled else "champion (текущая модель)")  # fmt: skip
            color = COLOR_ACCEPTED if item["status"] == "deployed" else COLOR_LEAK
            ax.scatter(i, chall["roc_auc"], color=color, s=60, zorder=3,
                       label=None if labeled else "challenger (новая версия)")  # fmt: skip
            labeled = True
            caption = f"{item['version']}: {item['status']}"
            ax.annotate(caption, (i, chall["roc_auc"]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)  # fmt: skip
        else:
            reason = "карантин" if item["quarantined"] else item["status"]
            ax.annotate(reason, (i, 0.0), xycoords=("data", "axes fraction"),
                        xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=7, color=COLOR_REJECTED)  # fmt: skip
    ax.set_xticks(range(len(months)), months)
    ax.set_ylabel("ROC-AUC на свежем тесте")
    ax.set_title("Переобучение в 2017 году: новая версия vs текущая на одних данных")
    low, high = ax.get_ylim()
    ax.set_ylim(low - (high - low) * 0.12, high + (high - low) * 0.15)
    if labeled:
        ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    return _save(fig, out_dir / "retrain_timeline.png")


def build_figures(cfg: Config) -> list[Path]:
    out_dir = cfg.paths.reports / "figures"
    produced = [
        plot(cfg, out_dir)
        for plot in (
            plot_experiment_steps,
            plot_optuna,
            plot_feature_importance,
            plot_retrain_timeline,
        )
    ]
    paths = [p for p in produced if p is not None]
    logger.info("Графики: %s", ", ".join(p.name for p in paths))
    return paths
