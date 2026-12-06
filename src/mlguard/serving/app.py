"""FastAPI lifespan, bounded JSON parsing and snapshot-consistent routes."""

import asyncio
import json
import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from uuid import uuid4

import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Receive, Scope, Send

from mlguard.data.ingestion import FEATURE_NAMES, TARGET_LABELS
from mlguard.drift.detector import load_policy as load_drift_policy
from mlguard.drift.windows import Windows
from mlguard.governance.audit import EvidenceReader
from mlguard.governance.policy import load_policy
from mlguard.logging_utils import configure_logging
from mlguard.observability.metrics import OPERATIONS, REASONS, Metrics
from mlguard.serving.config import Settings, load_settings
from mlguard.serving.errors import ServingError
from mlguard.serving.inference import predict
from mlguard.serving.loader import ChampionLoader
from mlguard.serving.manager import ModelManager
from mlguard.serving.schemas import (
    BatchPrediction,
    BatchRequest,
    Observation,
    Prediction,
)
from mlguard.tracking.client import local_client

LOGGER = logging.getLogger(__name__)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number")


def fault(status: int, code: str, request_id: str) -> JSONResponse:
    return JSONResponse({"error": code, "request_id": request_id}, status_code=status)


class RequestBoundary:
    """Bound and validate raw inference JSON before FastAPI's schema processing."""

    def __init__(self, app: ASGIApp, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = monotonic()
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500
        responded = False
        path = scope["path"]
        if scope["method"] == "POST":
            normalized = path.rstrip("/")
            if normalized in OPERATIONS:
                path = normalized
        self.metrics.in_flight.inc()

        async def report(message: dict) -> None:
            nonlocal status, responded
            if message["type"] == "http.response.start":
                responded = True
                status = message["status"]
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-request-id", request_id.encode("ascii")),
                ]
            await send(message)

        async def monitored_receive() -> dict:
            nonlocal status
            message = await receive()
            if message["type"] == "http.disconnect" and not responded:
                status = "disconnect"
            return message

        try:
            if scope["method"] == "POST" and path in OPERATIONS:
                settings = scope["app"].state.settings
                maximum = settings.max_body_bytes
                body = bytearray()
                while True:
                    chunk = await monitored_receive()
                    if chunk["type"] == "http.disconnect":
                        return
                    chunk_body = chunk.get("body", b"")
                    if len(body) + len(chunk_body) > maximum:
                        scope["state"]["rejection"] = "request_too_large"
                        await fault(413, "request_too_large", request_id)(
                            scope, receive, report
                        )
                        return
                    body.extend(chunk_body)
                    if not chunk.get("more_body", False):
                        break
                try:
                    json.loads(
                        body.decode("utf-8"),
                        object_pairs_hook=_unique_keys,
                        parse_constant=_invalid_constant,
                    )
                except (ValueError, UnicodeError, RecursionError):
                    scope["state"]["rejection"] = "invalid_json"
                    await fault(422, "invalid_json", request_id)(scope, receive, report)
                    return
                sent = False

                async def replay() -> dict:
                    nonlocal sent
                    if sent:
                        return await monitored_receive()
                    sent = True
                    return {
                        "type": "http.request",
                        "body": bytes(body),
                        "more_body": False,
                    }

                await self.app(scope, replay, report)
            else:
                await self.app(scope, monitored_receive, report)
        finally:
            route = getattr(
                scope.get("route"), "path", path if path in OPERATIONS else "unmatched"
            )
            self.metrics.in_flight.dec()
            self.metrics.request(
                scope["method"], route, status, monotonic() - start, scope["state"]
            )
            LOGGER.info(
                "HTTP request",
                extra={
                    "stage": "serving_http",
                    "request_id": request_id,
                    "endpoint": route,
                    "http_status": status,
                    "duration_ms": round((monotonic() - start) * 1000, 2),
                    "model_version": scope["state"].get("model_version"),
                },
            )


def configured_manager(settings: Settings) -> ModelManager:
    # MLflow reads these at request time. The default server runs one configured app per process.
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = str(settings.connection_timeout)
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
    client = local_client(
        settings.tracking_uri,
        allow_compose=settings.allow_compose,
        allow_kubernetes=settings.allow_kubernetes,
    )
    from pathlib import Path

    return ModelManager(
        ChampionLoader(
            client,
            EvidenceReader(Path(settings.audit_path)),
            load_policy(Path(settings.policy_path)),
        ),
        settings.verification_max_age,
    )


def create_app(
    settings: Settings | None = None,
    manager_factory: Callable[[Settings], ModelManager] = configured_manager,
) -> FastAPI:
    """Construct the ASGI application without importing or loading an artifact at startup of the module."""

    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = settings or load_settings()
        app.state.settings = config
        manager = app.state.manager = manager_factory(config)
        manager.attach_metrics(metrics)
        policy_path = Path(os.environ.get("MLGUARD_DRIFT_POLICY", "configs/drift.yaml"))
        try:
            drift_policy = load_drift_policy(policy_path)
        except (ValueError, OSError, yaml.YAMLError):
            LOGGER.warning("Drift policy unavailable", extra={"stage": "drift"})
            drift_policy = None
        app.state.drift = drift = Windows(
            drift_policy,
            Path(os.environ.get("MLGUARD_DRIFT_REPORTS", ".mlguard/drift/reports")),
            metrics.registry,
        )
        manager.on_snapshot = drift.activate
        stop = asyncio.Event()

        async def refresh_loop(immediate: bool) -> None:
            ready = immediate and await run_in_threadpool(manager.refresh)
            while not stop.is_set():
                delay = (
                    config.refresh_interval
                    if ready
                    else min(config.retry_interval, config.refresh_interval)
                )
                try:
                    await asyncio.wait_for(stop.wait(), timeout=delay)
                except TimeoutError:
                    ready = await run_in_threadpool(manager.refresh)

        with configure_logging(config.logging_level):
            LOGGER.info("API starting", extra={"stage": "serving"})
            task = None
            try:
                if config.wait_for_initial or config.refresh_interval == 0:
                    await run_in_threadpool(manager.refresh)
                if config.refresh_interval:
                    task = asyncio.create_task(
                        refresh_loop(not config.wait_for_initial)
                    )
                yield
            finally:
                manager.stop()
                stop.set()
                if task is not None:
                    await task
                await run_in_threadpool(drift.close)
                LOGGER.info("API stopped", extra={"stage": "serving"})

    app = FastAPI(
        title="MLGuard inference",
        description="Engineering demonstration using the approved MLGuard champion. Not for clinical diagnosis.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestBoundary, metrics=metrics)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        request.state.rejection = "invalid_input"
        return fault(422, "invalid_input", request.state.request_id)

    @app.exception_handler(ServingError)
    async def serving_failure(request: Request, exc: ServingError):
        request.state.rejection = (
            exc.code
            if exc.code in REASONS or exc.code == "batch_limit_exceeded"
            else "other"
        )
        if exc.status == 500:
            LOGGER.error(
                "Inference failed", extra={"stage": "serving", "reason": exc.code}
            )
        return fault(exc.status, exc.code, request.state.request_id)

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception):
        LOGGER.error("Internal serving failure", extra={"stage": "serving"})
        return fault(500, "internal_error", request.state.request_id)

    @app.get("/health")
    def health() -> dict:
        return {"live": True}

    @app.get("/metrics", include_in_schema=False)
    def expose_metrics() -> Response:
        return Response(
            generate_latest(metrics.registry),
            headers={"content-type": CONTENT_TYPE_LATEST},
        )

    @app.get("/ready", responses={503: {"description": "Serving unavailable"}})
    def ready(request: Request):
        report = request.app.state.manager.readiness()
        metrics.readiness.labels("http").set(int(report["ready"]))
        return JSONResponse(report, status_code=200 if report["ready"] else 503)

    @app.get("/model/info", responses={503: {"description": "Serving unavailable"}})
    def model_info(request: Request) -> dict:
        snapshot = request.app.state.manager.acquire()
        request.state.model_version = snapshot.version
        return {
            "name": snapshot.name,
            "version": snapshot.version,
            "model_type": snapshot.model_type,
            "mlflow_run_id": snapshot.run_id,
            "artifact_digest": snapshot.artifact_digest,
            "policy_fingerprint": snapshot.policy_fingerprint,
            "loaded_at": snapshot.loaded_at,
            "verified_at": snapshot.verified_at,
            "state": "READY",
        }

    @app.get("/model/schema")
    def model_schema() -> dict:
        return {
            "features": [{"name": name, "type": "float64"} for name in FEATURE_NAMES],
            "labels": TARGET_LABELS,
        }

    def infer(request: Request, rows: list[Observation]) -> list[Prediction]:
        snapshot = request.app.state.manager.acquire()
        request.state.model_version = snapshot.version
        operation = OPERATIONS[request.scope["route"].path]
        with metrics.execution.labels(operation).time():
            try:
                predictions = predict(snapshot, rows, request.state.request_id)
            except ServingError:
                metrics.execution_failures.labels(operation).inc()
                raise
            except Exception as exc:
                metrics.execution_failures.labels(operation).inc()
                raise ServingError("inference_failed", 500) from exc
        drift = request.app.state.drift
        try:
            drift.collect(
                snapshot,
                rows,
                [prediction.predicted_class for prediction in predictions],
            )
        except Exception:
            drift.failures.inc()
        request.state.observations = len(predictions)
        return predictions

    inference_errors = {
        413: {"description": "Oversized request"},
        422: {"description": "Invalid input"},
        503: {"description": "Serving unavailable"},
        500: {"description": "Inference failed"},
    }

    @app.post("/predict", response_model=Prediction, responses=inference_errors)
    def predict_one(request: Request, observation: Observation) -> Prediction:
        return infer(request, [observation])[0]

    @app.post(
        "/predict/batch", response_model=BatchPrediction, responses=inference_errors
    )
    def predict_batch(request: Request, batch: BatchRequest) -> BatchPrediction:
        if len(batch.observations) > request.app.state.settings.max_batch_size:
            raise ServingError("batch_limit_exceeded", 422)
        predictions = infer(request, batch.observations)
        return BatchPrediction(
            model_version=predictions[0].model_version,
            request_id=request.state.request_id,
            predictions=predictions,
        )

    return app
