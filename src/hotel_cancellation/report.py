"""Excel-отчёт: как менялась модель - от бейзлайна до версий в эксплуатации."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from hotel_cancellation.config import Config
from hotel_cancellation.registry import ModelRegistry

logger = logging.getLogger(__name__)

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")
GOOD_FILL = PatternFill("solid", fgColor="C6EFCE")
BAD_FILL = PatternFill("solid", fgColor="FFC7CE")
NEUTRAL_FILL = PatternFill("solid", fgColor="FFEB9C")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")

GOOD_WORDS = ("принято", "бейзлайн", "deployed", "production")
BAD_WORDS = ("отклонено", "rejected", "карантин")
NEUTRAL_WORDS = ("skipped", "archived", "no_new_data")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _status_fill(value: object) -> PatternFill | None:
    text = str(value)
    if any(word in text for word in BAD_WORDS):
        return BAD_FILL
    if any(word in text for word in GOOD_WORDS):
        return GOOD_FILL
    if any(word in text for word in NEUTRAL_WORDS):
        return NEUTRAL_FILL
    return None


def write_table(
    ws: Worksheet,
    headers: list[str],
    rows: list[list[Any]],
    start_row: int = 1,
    widths: dict[int, int] | None = None,
    status_col: int | None = None,
    number_format: str = "0.0000",
) -> None:
    """Таблица с оформлением: шапка, рамки, перенос текста, подсветка статусов."""
    for col, title in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=col, value=title)
        cell.fill, cell.font, cell.border = HEADER_FILL, HEADER_FONT, BORDER
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    for r, row in enumerate(rows, start=start_row + 1):
        for c, value in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c, value=value)
            cell.border, cell.alignment = BORDER, WRAP
            if isinstance(value, float):
                cell.number_format = number_format
        if status_col is not None:
            fill = _status_fill(row[status_col - 1])
            if fill:
                ws.cell(row=r, column=status_col).fill = fill
    for col in range(1, len(headers) + 1):
        width = (widths or {}).get(col, 14)
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)


def _sheet_overview(wb: Workbook, cfg: Config) -> None:
    ws = wb.active
    ws.title = "Обзор"
    ws["A1"] = "Прогноз отмены гостиничных бронирований - история модели"
    ws["A1"].font = Font(bold=True, size=14)
    registry = ModelRegistry(cfg.paths.registry)
    production = registry.production_version()
    lines: list[tuple[str, Any]] = [
        ("Модель в эксплуатации", production or "нет"),
    ]
    if production:
        meta = registry.metadata(production)
        lines += [
            ("Тип модели", meta["model_type"]),
            ("Период обучения", " … ".join(meta["data"]["train_period"])),
            ("ROC-AUC (отложенный период)", round(meta["metrics"]["roc_auc"], 4)),
            ("Brier score", round(meta["metrics"]["brier"], 4)),
            ("Порог решения", round(meta["threshold"], 3)),
        ]
    lines += [
        ("", ""),
        ("Листы отчёта", ""),
        (
            "Шаги обучения",
            "Как модель строилась шаг за шагом: что меняли, гипотеза, метрики, решение",
        ),
        ("Сравнение моделей", "Финальные кандидаты на одном отложенном периоде"),
        ("Важность признаков", "Permutation importance финальной модели (падение ROC-AUC)"),
        ("Версии модели", "Реестр: все версии, их статус и качество"),
        ("Переобучение", "Симуляция ежемесячного поступления данных в 2017 году"),
    ]
    for i, (key, value) in enumerate(lines, start=3):
        ws.cell(row=i, column=1, value=key).font = Font(bold=True)
        ws.cell(row=i, column=2, value=value)
    ws.column_dimensions["A"].width = 32
    ws.column_dimensions["B"].width = 90


def _sheet_steps(wb: Workbook, cfg: Config) -> None:
    data = _read_json(cfg.paths.reports / "experiments.json")
    if not data:
        return
    ws = wb.create_sheet("Шаги обучения")
    headers = [
        "Шаг", "Название", "Что изменили", "Гипотеза", "Модель", "Признаков", "Сравнение с",
        "CV ROC-AUC", "± std", "Δ ROC-AUC", "CV Brier", "Δ Brier", "ROC-AUC по фолдам",
        "F1 (holdout)", "Precision", "Recall", "Эффект, €/1000 броней", "Время, с", "Решение",
    ]  # fmt: skip
    rows = [
        [
            s["step"], s["title"], s["change"], s["hypothesis"], s["model"], s["n_features"],
            s["compared_with"], s["cv_roc_auc"], s["cv_roc_auc_std"], s["delta_roc_auc"],
            s["cv_brier"], s["delta_brier"], ", ".join(map(str, s["fold_roc_auc"])),
            s["holdout_f1"], s["holdout_precision"], s["holdout_recall"],
            round(s["net_benefit_per_1000"]), s["fit_seconds"], s["decision"],
        ]
        for s in data["steps"]
    ]  # fmt: skip
    widths = {1: 6, 2: 30, 3: 40, 4: 42, 5: 9, 6: 10, 7: 11, 13: 24, 19: 20}
    write_table(ws, headers, rows, widths=widths, status_col=19)

    folds_row = len(rows) + 3
    ws.cell(row=folds_row, column=1, value="Временная кросс-валидация").font = Font(bold=True)
    for i, fold in enumerate(data["folds"], start=1):
        ws.cell(
            row=folds_row + i,
            column=1,
            value=f"Фолд {i}: обучение {fold['train_rows']} строк, тест {fold['test_rows']} "
            f"({' … '.join(fold['test_period'])})",
        )

    chart = LineChart()
    chart.title = "Как менялось качество модели по шагам"
    chart.y_axis.title = "CV ROC-AUC"
    chart.x_axis.title = "Шаг"
    chart.height, chart.width = 8, 18
    chart.add_data(
        Reference(ws, min_col=8, min_row=1, max_row=len(rows) + 1), titles_from_data=True
    )
    chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=len(rows) + 1))
    chart.y_axis.scaling.min = 0.45
    ws.add_chart(chart, f"B{folds_row + 6}")

    brier = LineChart()
    brier.title = "Brier score по шагам (меньше - лучше)"
    brier.height, brier.width = 8, 18
    brier.add_data(
        Reference(ws, min_col=11, min_row=1, max_row=len(rows) + 1), titles_from_data=True
    )
    brier.set_categories(Reference(ws, min_col=1, min_row=2, max_row=len(rows) + 1))
    ws.add_chart(brier, f"H{folds_row + 6}")


def _sheet_comparison(wb: Workbook, cfg: Config) -> None:
    data = _read_json(cfg.paths.reports / "model_comparison.json")
    if not data:
        return
    ws = wb.create_sheet("Сравнение моделей")
    headers = ["Модель", "ROC-AUC", "PR-AUC", "Brier", "Precision", "Recall", "F1", "€/1000 броней"]
    rows = [
        [name, m["roc_auc"], m["pr_auc"], m["brier"], m["precision"], m["recall"], m["f1"],
         round(m["net_benefit_per_1000_bookings_eur"])]
        for name, m in data["results"].items()
    ]  # fmt: skip
    write_table(ws, headers, rows)


def _sheet_importance(wb: Workbook, cfg: Config) -> None:
    path = cfg.paths.reports / "feature_importance.csv"
    if not path.exists():
        return
    ws = wb.create_sheet("Важность признаков")
    df = pd.read_csv(path)
    rows = df[["feature", "importance_mean", "importance_std"]].values.tolist()
    write_table(ws, ["Признак", "Падение ROC-AUC", "± std"], rows, widths={1: 32, 2: 16})
    chart = BarChart()
    chart.type = "bar"
    chart.title = "Permutation importance (топ-15)"
    chart.height, chart.width = 10, 16
    top = min(15, len(rows))
    chart.add_data(Reference(ws, min_col=2, min_row=1, max_row=top + 1), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=top + 1))
    chart.y_axis.scaling.orientation = "minMax"
    chart.x_axis.scaling.orientation = "maxMin"
    ws.add_chart(chart, "E2")


def _sheet_versions(wb: Workbook, cfg: Config) -> None:
    registry = ModelRegistry(cfg.paths.registry)
    versions = registry.versions()
    if not versions:
        return
    ws = wb.create_sheet("Версии модели")
    headers = ["Версия", "Статус", "Триггер", "Период обучения", "Строк train", "Тест-период",
               "ROC-AUC", "Brier", "F1", "Champion", "ROC-AUC champion на том же тесте",
               "Зарегистрирована"]  # fmt: skip
    rows = []
    for version in versions:
        meta = registry.metadata(version)
        champion = meta.get("champion_metrics_on_same_test") or {}
        rows.append(
            [
                version, meta["status"], ", ".join(meta.get("trigger", [])),
                " … ".join(meta["data"]["train_period"]), meta["data"]["train_rows"],
                " … ".join(meta["data"]["test_period"]), meta["metrics"]["roc_auc"],
                meta["metrics"]["brier"], meta["metrics"]["f1"],
                meta.get("champion_version") or "-",
                champion.get("roc_auc", "-"), meta["registered_at"],
            ]
        )  # fmt: skip
    write_table(ws, headers, rows, widths={3: 18, 4: 24, 6: 24, 11: 18, 12: 22}, status_col=2)


def _sheet_retrain(wb: Workbook, cfg: Config) -> None:
    timeline = _read_json(cfg.paths.reports / "retrain_simulation.json")
    if not timeline:
        return
    ws = wb.create_sheet("Переобучение")
    headers = ["Месяц", "Новых строк", "Сработавшие триггеры", "Доля дрейфующих признаков",
               "Карантин", "Champion", "Challenger", "ROC-AUC champion", "ROC-AUC challenger",
               "Brier champion", "Brier challenger", "Решение"]  # fmt: skip
    rows = []
    for item in timeline:
        trig = item["trigger"]
        champ, chall = item.get("champion_metrics") or {}, item.get("challenger_metrics") or {}
        rows.append(
            [
                item["month"], trig.get("new_rows", 0), ", ".join(trig.get("fired", [])) or "-",
                trig.get("drift_share", "-"), ", ".join(item["quarantined"]) or "-",
                item.get("champion_version") or "-", item.get("version") or "-",
                champ.get("roc_auc", "-"), chall.get("roc_auc", "-"),
                champ.get("brier", "-"), chall.get("brier", "-"), item["status"],
            ]
        )  # fmt: skip
    write_table(ws, headers, rows, widths={3: 22, 5: 30, 12: 14}, status_col=12)


def build_excel_report(cfg: Config, path: Path | None = None) -> Path:
    output = path or cfg.paths.reports / "model_report.xlsx"
    wb = Workbook()
    _sheet_overview(wb, cfg)
    _sheet_steps(wb, cfg)
    _sheet_comparison(wb, cfg)
    _sheet_importance(wb, cfg)
    _sheet_versions(wb, cfg)
    _sheet_retrain(wb, cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    logger.info("Excel-отчёт: %s", output)
    return output
