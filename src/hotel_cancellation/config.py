"""Загрузка и типизация конфигурации проекта."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    raw_data: Path
    history: Path
    stream: Path
    incoming: Path
    quarantine: Path
    registry: Path
    reports: Path


@dataclass(frozen=True)
class DataConfig:
    source_url: str
    history_end: str
    test_share: float


@dataclass(frozen=True)
class ModelConfig:
    type: str
    params: dict[str, dict[str, Any]]

    @property
    def active_params(self) -> dict[str, Any]:
        return dict(self.params.get(self.type, {}))


@dataclass(frozen=True)
class BusinessConfig:
    benefit_per_true_positive: float
    cost_per_false_positive: float
    high_risk_threshold: float


@dataclass(frozen=True)
class QualityGateConfig:
    min_roc_auc: float
    max_roc_auc: float
    max_brier: float
    max_roc_auc_drop: float
    max_brier_increase: float
    min_test_rows: int


@dataclass(frozen=True)
class RetrainConfig:
    min_new_rows: int
    psi_threshold: float
    drift_share_threshold: float
    max_model_age_days: int
    drift_features: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TuningConfig:
    n_trials: int
    timeout_seconds: int


@dataclass(frozen=True)
class Config:
    seed: int
    paths: PathsConfig
    data: DataConfig
    model: ModelConfig
    business: BusinessConfig
    quality_gate: QualityGateConfig
    retrain: RetrainConfig
    tuning: TuningConfig


def load_config(path: Path | str | None = None, root: Path | str | None = None) -> Config:
    """Читает YAML-конфиг; относительные пути разрешаются от ``root`` (по умолчанию - корень)."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    base = Path(root) if root else PROJECT_ROOT
    with config_path.open(encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    paths = PathsConfig(**{key: base / value for key, value in raw["paths"].items()})
    return Config(
        seed=int(raw.get("seed", 42)),
        paths=paths,
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**raw["model"]),
        business=BusinessConfig(**raw["business"]),
        quality_gate=QualityGateConfig(**raw["quality_gate"]),
        retrain=RetrainConfig(**raw["retrain"]),
        tuning=TuningConfig(**raw["tuning"]),
    )
