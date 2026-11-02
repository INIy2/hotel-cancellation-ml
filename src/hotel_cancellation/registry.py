"""Простой файловый реестр моделей (аналог MLflow Model Registry).

Структура::

    models/registry/
    ├── v1/model.joblib, v1/metadata.json
    ├── v2/...
    ├── production.json      # указатель на версию, которую использует скоринг
    └── events.jsonl         # журнал аудита: регистрация, промоут, отклонение
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

STATUS_PRODUCTION = "production"
STATUS_ARCHIVED = "archived"
STATUS_REJECTED = "rejected"
STATUS_CANDIDATE = "candidate"

_VERSION_RE = re.compile(r"^v(\d+)$")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def versions(self) -> list[str]:
        found = [p.name for p in self.root.iterdir() if p.is_dir() and _VERSION_RE.match(p.name)]
        return sorted(found, key=lambda v: int(v[1:]))

    def next_version(self) -> str:
        existing = self.versions()
        return f"v{int(existing[-1][1:]) + 1}" if existing else "v1"

    def register(self, pipeline: Pipeline, metadata: dict[str, Any]) -> str:
        version = self.next_version()
        target = self.root / version
        target.mkdir(parents=True)
        joblib.dump(pipeline, target / "model.joblib")
        meta = {"version": version, "registered_at": _now(), "status": STATUS_CANDIDATE, **metadata}
        self._write_metadata(version, meta)
        self._log("registered", version)
        return version

    def load(self, version: str) -> Pipeline:
        model: Pipeline = joblib.load(self.root / version / "model.joblib")
        return model

    def metadata(self, version: str) -> dict[str, Any]:
        with (self.root / version / "metadata.json").open(encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
        return data

    def set_status(self, version: str, status: str, reason: str | None = None) -> None:
        meta = self.metadata(version)
        meta["status"] = status
        meta[f"{status}_at"] = _now()
        if reason:
            meta["status_reason"] = reason
        self._write_metadata(version, meta)
        self._log(status, version, reason)

    def production_version(self) -> str | None:
        pointer = self.root / "production.json"
        if not pointer.exists():
            return None
        with pointer.open(encoding="utf-8") as fh:
            version: str = json.load(fh)["version"]
        return version

    def promote(self, version: str) -> None:
        """ "Деплой": переключает указатель production на новую версию (атомарная запись)."""
        previous = self.production_version()
        if previous and previous != version:
            self.set_status(previous, STATUS_ARCHIVED, f"replaced by {version}")
        tmp = self.root / "production.json.tmp"
        tmp.write_text(
            json.dumps({"version": version, "promoted_at": _now(), "previous": previous}, indent=2)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        tmp.replace(self.root / "production.json")
        self.set_status(version, STATUS_PRODUCTION)

    def load_production(self) -> tuple[Pipeline, dict[str, Any]]:
        version = self.production_version()
        if version is None:
            raise FileNotFoundError("В реестре нет production-модели. Запустите `hotel-ml train`.")
        return self.load(version), self.metadata(version)

    def _write_metadata(self, version: str, meta: dict[str, Any]) -> None:
        path = self.root / version / "metadata.json"
        path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )

    def _log(self, event: str, version: str, reason: str | None = None) -> None:
        record = {"time": _now(), "event": event, "version": version}
        if reason:
            record["reason"] = reason
        with (self.root / "events.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
