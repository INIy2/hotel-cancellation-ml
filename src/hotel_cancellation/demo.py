"""Локальная панель для записи демонстрации."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from http.client import HTTPConnection
from http.client import HTTPException as HTTPClientError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any
from urllib.parse import urlencode
from uuid import UUID

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from hotel_cancellation.api import BOOKING_EXAMPLE
from hotel_cancellation.config import PROJECT_ROOT, Config, load_config
from hotel_cancellation.retrain import run_retrain_cycle

PANEL_PORT = 8088
PANEL_ORIGINS = {f"http://{host}:{PANEL_PORT}" for host in ("127.0.0.1", "localhost")}
ASSETS = Path(__file__).with_name("demo_assets")
PORTS = {"api": 8000, "grafana": 3000, "prometheus": 9090, "mlflow": 5000}
COMPOSE = ("docker", "compose", "-f", "docker-compose.yml")
DEMO_MONTHS = ("2017-01", "2017-02", "2017-03")
WARMUP_REQUESTS = 36
BOOKING_CASES: dict[str, tuple[str, dict[str, Any]]] = {
    "city-online": ("Городской отель, онлайн, за 120 дней", {}),
    "city-last-minute": ("Городской отель, за 2 дня", {"lead_time": 2}),
    "city-early": ("Городской отель, за 300 дней", {"lead_time": 300}),
    "city-direct": (
        "Городской отель, прямая бронь",
        {
            "market_segment": "Direct",
            "distribution_channel": "Direct",
            "agent": None,
        },
    ),
    "city-non-refund": ("Городской отель, невозвратный тариф", {"deposit_type": "Non Refund"}),
    "city-previous-cancellations": (
        "Городской отель, две предыдущие отмены",
        {
            "previous_cancellations": 2,
            "total_of_special_requests": 0,
        },
    ),
    "resort-week": (
        "Курортный отель, неделя отдыха",
        {
            "hotel": "Resort Hotel",
            "stays_in_week_nights": 5,
            "stays_in_weekend_nights": 2,
        },
    ),
    "resort-family": (
        "Курортный отель, семья с детьми",
        {
            "hotel": "Resort Hotel",
            "children": 2,
            "lead_time": 65,
            "adr": 158.0,
        },
    ),
    "resort-returning": (
        "Курортный отель, постоянный гость",
        {
            "hotel": "Resort Hotel",
            "is_repeated_guest": 1,
            "previous_bookings_not_canceled": 4,
            "lead_time": 15,
        },
    ),
    "resort-refund": (
        "Курортный отель, возвратный депозит",
        {
            "hotel": "Resort Hotel",
            "deposit_type": "Refundable",
            "lead_time": 85,
        },
    ),
    "city-group": (
        "Городской отель, групповая бронь",
        {
            "market_segment": "Groups",
            "lead_time": 240,
            "total_of_special_requests": 0,
        },
    ),
    "city-online-no-requests": (
        "Городской отель, онлайн, без пожеланий",
        {
            "total_of_special_requests": 0,
        },
    ),
}
PROM_QUERIES = {
    "rps": 'sum(rate(hotel_http_requests_total{route=~"/predict.*"}[5m]))',
    "p95": (
        "histogram_quantile(0.95, sum by (le) "
        '(rate(hotel_http_request_duration_seconds_bucket{route=~"/predict.*"}[5m])))'
    ),
}


def local_request(
    port: int, path: str, payload: dict[str, Any] | None = None
) -> tuple[Any, dict[str, str]]:
    connection = HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        body = json.dumps(payload) if payload is not None else None
        connection.request(
            "POST" if body is not None else "GET",
            path,
            body,
            {"Content-Type": "application/json"} if body is not None else {},
        )
        response = connection.getresponse()
        if response.status >= 400:
            raise RuntimeError(f"Локальный сервис на порту {port} вернул HTTP {response.status}")
        data = response.read()
        headers = {key.lower(): value for key, value in response.getheaders()}
        return (json.loads(data) if "json" in headers.get("content-type", "") else data), headers
    finally:
        connection.close()


def compose(*args: str, timeout: int = 12, stdin: str | None = None) -> str:
    result = subprocess.run(  # noqa: S603
        [*COMPOSE, *args],
        cwd=PROJECT_ROOT,
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()[-1400:])
    return result.stdout.strip()


def probe(port: int, path: str) -> Any:
    try:
        return local_request(port, path)[0]
    except (OSError, HTTPClientError, RuntimeError, ValueError):
        return None


def checked_health() -> dict[str, Any]:
    api = probe(PORTS["api"], "/health")
    return api if isinstance(api, dict) else {}


def start_stack(progress: Callable[[str], None]) -> None:
    progress("Запускаю контейнеры Docker Compose")
    try:
        compose("up", "-d", "--wait", "--wait-timeout", "90", "grafana", timeout=180)
    except FileNotFoundError as exc:
        raise RuntimeError("Docker CLI не найден. Открой Docker Desktop.") from exc
    except RuntimeError as exc:
        raise RuntimeError(f"Docker Compose не запустился. Проверь Docker Desktop.\n{exc}") from exc

    progress("Проверяю загрузку модели")
    for _ in range(20):
        if checked_health().get("model_loaded"):
            break
        time.sleep(1)
    else:
        raise RuntimeError("FastAPI не загрузил модель. Проверь реестр и логи контейнера api.")

    progress("Запускаю MLflow с сохранёнными экспериментами")
    if probe(PORTS["mlflow"], "/health") is not None:
        return
    if not (PROJECT_ROOT / "mlflow.db").is_file():
        raise RuntimeError("База mlflow.db отсутствует. Сначала выполни эксперименты проекта.")
    log_path = PROJECT_ROOT / "data" / "demo-mlflow.log"
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open("ab") as log:
        process = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-m",
                "mlflow",
                "server",
                "--backend-store-uri",
                "sqlite:///mlflow.db",
                "--host",
                "127.0.0.1",
                "--port",
                str(PORTS["mlflow"]),
                "--workers",
                "1",
            ],
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
    for _ in range(30):
        if probe(PORTS["mlflow"], "/health") is not None:
            return
        if process.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError("MLflow не ответил. Подробности в data/demo-mlflow.log.")


def warmup(progress: Callable[[str], None]) -> None:
    for index in range(WARMUP_REQUESTS):
        progress(f"Отправлено {index} из {WARMUP_REQUESTS} прогнозов")
        local_request(PORTS["api"], "/predict", BOOKING_EXAMPLE)
        time.sleep(1)
    progress("Жду следующий цикл сбора Prometheus")
    time.sleep(16)


def prediction_trace(case_id: str = "city-online") -> dict[str, Any]:
    label, overrides = BOOKING_CASES[case_id]
    booking = {**BOOKING_EXAMPLE, **overrides}
    result, headers = local_request(PORTS["api"], "/predict", booking)
    request_id = str(UUID(headers["x-request-id"]))
    sql = """
        SELECT row_to_json(entry) FROM (
            SELECT request_id, model_version, cancel_proba, risk_segment, action
            FROM prediction_log WHERE request_id = :'id'::uuid
        ) AS entry;
    """
    trace: dict[str, Any] = {
        "request_id": request_id,
        "example": label,
        "response": result,
        "log": None,
        "postgres": None,
    }
    try:
        rows = compose(
            "exec",
            "-T",
            "postgres",
            "psql",
            "-XAt",
            "-U",
            "hotel",
            "-d",
            "hotel",
            "-v",
            "ON_ERROR_STOP=1",
            "-v",
            f"id={request_id}",
            stdin=sql,
        )
        trace["postgres"] = json.loads(rows) if rows else None
        logs = compose("logs", "--no-color", "--tail", "250", "api")
        for line in reversed(logs.splitlines()):
            if request_id in line and '"event": "http_request"' in line:
                trace["log"] = json.loads(line[line.index("{") :])
                break
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        trace["trace_error"] = str(exc)
    return trace


def prometheus_values() -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for name, expr in PROM_QUERIES.items():
        payload = probe(PORTS["prometheus"], "/api/v1/query?" + urlencode({"query": expr}))
        rows = payload.get("data", {}).get("result", []) if isinstance(payload, dict) else []
        number = float(rows[0]["value"][1]) if rows else None
        result[name] = number if number is not None and math.isfinite(number) else None
    return result


def mlflow_summary() -> dict[str, Any]:
    endpoint = "/ajax-api/2.0/mlflow"
    exp, _ = local_request(
        PORTS["mlflow"],
        endpoint
        + "/experiments/get-by-name?"
        + urlencode({"experiment_name": "hotel-cancellation/steps"}),
    )
    exp_id = exp["experiment"]["experiment_id"]
    runs, _ = local_request(
        PORTS["mlflow"],
        endpoint + "/runs/search",
        {
            "experiment_ids": [exp_id],
            "max_results": 100,
            "filter": "attributes.status = 'FINISHED'",
            "order_by": ["attributes.start_time DESC"],
        },
    )
    steps = {}
    for run in runs.get("runs", []):
        info, data = run["info"], run["data"]
        if any(tag["key"] == "mlflow.parentRunId" for tag in data.get("tags", [])):
            continue
        name = info.get("run_name", "")
        step = name.split(" ", 1)[0]
        if step in ("S3", "S8") and step not in steps:
            metrics = {entry["key"]: entry["value"] for entry in data.get("metrics", [])}
            steps[step] = {
                "name": name,
                "run_id": info["run_id"],
                "cv_roc_auc": metrics.get("cv_roc_auc"),
                "holdout_roc_auc": metrics.get("holdout_roc_auc"),
            }
    return {"experiment_id": exp_id, "steps": steps}


def historical_result() -> dict[str, Any]:
    path = PROJECT_ROOT / "reports" / "retrain_simulation.md"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("| 2017-03 |"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            month, rows, _, champion, candidate = cells[:5]
            auc_before, auc_after, brier_before, brier_after, status = cells[5:]
            return {
                "month": month,
                "rows": int(rows),
                "champion": champion,
                "candidate": candidate,
                "auc_before": float(auc_before),
                "auc_after": float(auc_after),
                "brier_before": float(brier_before),
                "brier_after": float(brier_after),
                "status": status.strip("*"),
            }
    raise RuntimeError("Запись за март 2017 года отсутствует в журнале симуляции.")


def demo_retrain(cfg: Config, progress: Callable[[str], None]) -> dict[str, Any]:
    progress("Копирую историю, модель v1 и партии за январь–март 2017")
    with TemporaryDirectory(prefix="hotel-demo-") as directory:
        root = Path(directory)
        registry, incoming = root / "registry", root / "incoming"
        registry.mkdir()
        incoming.mkdir()
        if not (cfg.paths.registry / "v1" / "model.joblib").is_file():
            raise RuntimeError("Для повторения сценария нужна модель v1 в локальном реестре.")
        shutil.copytree(cfg.paths.registry / "v1", registry / "v1")
        (registry / "production.json").write_text('{"version":"v1"}', encoding="utf-8")
        history = root / "history.csv"
        shutil.copy2(cfg.paths.history, history)
        for month in DEMO_MONTHS:
            name = f"{month}.csv"
            shutil.copy2(cfg.paths.stream / name, incoming / name)
        demo_cfg = replace(
            cfg,
            paths=replace(
                cfg.paths,
                history=history,
                registry=registry,
                incoming=incoming,
                quarantine=root / "quarantine",
                reports=root / "reports",
            ),
        )
        progress("Обучаю кандидата и проверяю обе модели на одной выборке")
        outcome = run_retrain_cycle(demo_cfg)
        result = asdict(outcome)
        result.pop("report_path")
        result["params"] = demo_cfg.model.active_params
        return result


class DemoJobs:
    def __init__(self) -> None:
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=3)
        self.jobs: dict[str, Future[Any]] = {}
        self.progress: dict[str, str] = {}

    def start(self, name: str, work: Callable[[Callable[[str], None]], Any]) -> None:
        with self.lock:
            if name in self.jobs and not self.jobs[name].done():
                return
            self.progress[name] = "Запускаю"
            self.jobs[name] = self.executor.submit(work, partial(self.set_progress, name))

    def set_progress(self, name: str, message: str) -> None:
        with self.lock:
            self.progress[name] = message

    def status(self, name: str) -> dict[str, Any]:
        with self.lock:
            job = self.jobs.get(name)
            if job is None:
                return {"state": "idle"}
            if not job.done():
                return {"state": "running", "message": self.progress[name]}
            if error := job.exception():
                return {"state": "failed", "message": str(error)}
            return {"state": "done", "result": job.result()}


def create_demo_app() -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")
    jobs = DemoJobs()
    actions: dict[str, Callable[[Callable[[str], None]], Any]] = {
        "start": start_stack,
        "warmup": warmup,
        "retrain": partial(demo_retrain, load_config()),
    }

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(ASSETS / "index.html")

    def check_panel(request: Request) -> None:
        if (
            request.headers.get("x-demo-panel") != "1"
            or request.headers.get("origin") not in PANEL_ORIGINS
        ):
            raise HTTPException(403, "Запусти действие со страницы локальной панели.")

    @app.get("/status")
    def status() -> dict[str, Any]:
        api = checked_health()
        return {
            "api": api,
            "grafana": probe(PORTS["grafana"], "/api/health") is not None,
            "prometheus": probe(PORTS["prometheus"], "/-/ready") is not None,
            "mlflow": probe(PORTS["mlflow"], "/health") is not None,
            "jobs": {name: jobs.status(name) for name in actions},
        }

    @app.get("/metrics-summary")
    def metrics() -> dict[str, Any]:
        return prometheus_values()

    @app.get("/experiments")
    def experiments() -> dict[str, Any]:
        try:
            return mlflow_summary()
        except (RuntimeError, OSError, HTTPClientError, ValueError, KeyError) as exc:
            raise HTTPException(503, f"MLflow пока недоступен. {exc}") from exc

    @app.get("/simulation")
    def simulation() -> dict[str, Any]:
        return historical_result()

    @app.get("/booking-examples")
    def booking_examples() -> list[dict[str, str]]:
        return [{"id": case_id, "label": label} for case_id, (label, _) in BOOKING_CASES.items()]

    @app.post("/actions/predict")
    def predict(request: Request, example: str = "city-online") -> dict[str, Any]:
        check_panel(request)
        if example not in BOOKING_CASES:
            raise HTTPException(404, "Пример бронирования не найден.")
        try:
            return prediction_trace(example)
        except (OSError, HTTPClientError, RuntimeError, ValueError, KeyError) as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/actions/{action}", status_code=202)
    def perform(action: str, request: Request) -> dict[str, Any]:
        check_panel(request)
        if action not in actions:
            raise HTTPException(404, "Действие неизвестно.")
        if action == "warmup" and not checked_health().get("model_loaded"):
            raise HTTPException(409, "Сначала дождись загрузки модели FastAPI.")
        jobs.start(action, actions[action])
        return jobs.status(action)

    return app


if __name__ == "__main__":
    uvicorn.run(create_demo_app(), host="127.0.0.1", port=PANEL_PORT)
