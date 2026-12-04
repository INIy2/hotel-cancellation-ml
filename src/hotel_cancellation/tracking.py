"""Запись экспериментов в MLflow.

MLflow стоит в отдельной группе зависимостей Poetry (``tracking``) и в Docker-образ
не попадает. Если пакета нет или логирование выключено через ``HOTEL_ML_TRACKING=0``,
все функции модуля ничего не делают, а пайплайн работает как раньше.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from hotel_cancellation.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

EXPERIMENT_STEPS = "hotel-cancellation/steps"
EXPERIMENT_MODELS = "hotel-cancellation/models"
DEFAULT_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"

try:
    import mlflow
except ImportError:  # pragma: no cover - в образе без группы tracking
    mlflow = None  # type: ignore[assignment]


def tracking_enabled() -> bool:
    return mlflow is not None and os.environ.get("HOTEL_ML_TRACKING", "1") != "0"


def _artifact_root(uri: str) -> str | None:
    """Артефакты кладутся рядом с базой sqlite, а не в ./mlruns текущей папки."""
    if not uri.startswith("sqlite:///"):
        return None
    return (Path(uri.removeprefix("sqlite:///")).parent / "mlartifacts").resolve().as_uri()


def _set_experiment(name: str) -> None:
    if mlflow is None:
        return
    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=_artifact_root(uri))
    mlflow.set_experiment(name)


def flatten_params(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Параметры MLflow - плоский словарь строк; вложенные ключи склеиваются через точку."""
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten_params(value, prefix=f"{name}."))
        elif isinstance(value, list | tuple):
            flat[name] = ",".join(map(str, value))
        else:
            flat[name] = str(value)
    return flat


def numeric_metrics(values: Mapping[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in values.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


@contextmanager
def start_run(
    experiment: str,
    run_name: str,
    *,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    nested: bool = False,
) -> Iterator[Any]:
    """Открывает run MLflow; при выключенном логировании отдаёт None."""
    if mlflow is None or not tracking_enabled():
        yield None
        return
    if not nested:
        _set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, nested=nested, tags=dict(tags or {})) as run:
        if params:
            mlflow.log_params(flatten_params(params))
        yield run


def log_metrics(metrics: Mapping[str, Any], step: int | None = None) -> None:
    if tracking_enabled() and mlflow is not None and mlflow.active_run() is not None:
        mlflow.log_metrics(numeric_metrics(metrics), step=step)


def set_tags(tags: Mapping[str, Any]) -> None:
    if tracking_enabled() and mlflow is not None and mlflow.active_run() is not None:
        mlflow.set_tags({key: str(value) for key, value in tags.items()})


def log_artifact(path: Path) -> None:
    if (
        tracking_enabled()
        and mlflow is not None
        and mlflow.active_run() is not None
        and path.exists()
    ):
        mlflow.log_artifact(str(path))


def log_disabled_reason() -> None:
    if mlflow is None:
        logger.info("MLflow не установлен: эксперименты пишутся только в reports/")
    elif not tracking_enabled():
        logger.info("Логирование в MLflow выключено (HOTEL_ML_TRACKING=0)")
