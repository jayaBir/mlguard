"""Per-application Prometheus registry and a read-only manager collector."""

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    GCCollector,
    Histogram,
    ProcessCollector,
)
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"})
OPERATIONS = {"/predict": "single", "/predict/batch": "batch"}
ROUTES = frozenset(
    (
        *OPERATIONS,
        "/health",
        "/ready",
        "/metrics",
        "/model/info",
        "/model/schema",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
        "/openapi.json",
    )
)
REASONS = frozenset(
    {
        "no_champion",
        "pending_intent",
        "unauthorized_alias",
        "approval_missing",
        "governance_invalid",
        "policy_mismatch",
        "artifact_verification_failed",
        "registry_unavailable",
        "dependency_unavailable",
        "model_verification_failed",
        "model_schema_invalid",
        "governance_changed",
        "evidence_unavailable",
        "verification_expired",
        "verification_failed",
        "snapshot_changed",
        "starting",
        "verifying",
        "stopping",
    }
)


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.registry.register(self)
        ProcessCollector(registry=self.registry)
        GCCollector(registry=self.registry)
        self.manager = None

        def metric(factory, name, description, labels=(), **kwargs):
            return factory(
                "mlguard_" + name, description, labels, registry=self.registry, **kwargs
            )

        self.http = metric(
            Counter,
            "http_requests",
            "HTTP requests by observed outcome",
            ("method", "route", "status"),
        )
        self.http_time = metric(
            Histogram,
            "http_request_duration_seconds",
            "End-to-end HTTP duration",
            ("method", "route"),
        )
        self.in_flight = metric(
            Gauge, "http_requests_in_flight", "Request boundaries currently active"
        )
        self.inference = metric(
            Counter,
            "inference_requests",
            "Inference HTTP requests by status",
            ("operation", "status"),
        )
        self.observations = metric(
            Counter,
            "inference_observations",
            "Successful model observations associated with an HTTP 200 response start",
            ("operation",),
        )
        self.execution = metric(
            Histogram,
            "inference_duration_seconds",
            "Duration of admitted model execution",
            ("operation",),
        )
        self.batch = metric(
            Histogram,
            "inference_batch_size",
            "Size of successful batch responses",
            buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256),
        )
        self.rejections = metric(
            Counter,
            "inference_rejections",
            "Rejected inference requests",
            ("operation", "reason"),
        )
        self.execution_failures = metric(
            Counter,
            "inference_execution_failures",
            "Exceptions during model execution",
            ("operation",),
        )
        self.readiness = metric(
            Gauge,
            "readiness_observed",
            "Latest result of an actual readiness check",
            ("probe",),
        )
        self.refresh = metric(
            Counter,
            "model_refresh",
            "Refresh attempts and terminal outcomes",
            ("outcome",),
        )
        self.refresh_time = metric(
            Histogram,
            "model_refresh_duration_seconds",
            "Duration of refresh attempts",
            buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 30, 60),
        )
        self.failures = metric(
            Counter,
            "model_verification_failures",
            "Verification failures or detected invalidations",
            ("reason",),
        )
        self.interruptions = metric(
            Histogram,
            "refresh_interruption_duration_seconds",
            "Time blocked by a refresh entered from fresh READY",
            buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 30, 60),
        )
        self.interruption_count = metric(
            Counter,
            "refresh_interruptions",
            "Refreshes that interrupted fresh READY state",
        )
        self.transitions = metric(
            Counter,
            "serving_state_transitions",
            "Recorded serving state entries",
            ("state",),
        )
        self.registry_interactions = metric(
            Counter,
            "registry_interactions",
            "Observed registry alias lookup outcomes",
            ("outcome",),
        )
        self.registry_available = metric(
            Gauge,
            "registry_last_observation",
            "Last alias lookup reached the registry",
            ("dependency",),
        )
        for name in ("attempt", "success", "failure", "cancelled"):
            self.refresh.labels(name)
        for name in ("success", "failure"):
            self.registry_interactions.labels(name)
        for operation in OPERATIONS.values():
            self.observations.labels(operation)
            self.execution_failures.labels(operation)
            for status in ("200", "413", "422", "500", "503", "disconnect"):
                self.inference.labels(operation, status)

    def registry_result(self, available):
        self.registry_interactions.labels("success" if available else "failure").inc()
        self.registry_available.labels("mlflow").set(int(available))

    def request(self, method, path, status, seconds, state):
        route = path if path in ROUTES else "unmatched"
        method = method if method in METHODS else "OTHER"
        status = str(status)
        self.http.labels(method, route, status).inc()
        self.http_time.labels(method, route).observe(seconds)
        if method == "POST" and route in OPERATIONS:
            operation = OPERATIONS[route]
            self.inference.labels(operation, status).inc()
            if status == "200" and (count := state.get("observations")):
                self.observations.labels(operation).inc(count)
                if operation == "batch":
                    self.batch.observe(count)
            if status in {"413", "422", "503"}:
                reason = state.get("rejection", "other")
                self.rejections.labels(operation, reason).inc()

    def collect(self):
        if self.manager is None:
            return
        snapshot = self.manager.telemetry()
        states = GaugeMetricFamily(
            "mlguard_serving_state", "Recorded manager state", labels=["state"]
        )
        duration = CounterMetricFamily(
            "mlguard_serving_state_duration_seconds",
            "Monotonic time spent in recorded states",
            labels=["state"],
        )
        for state, seconds in snapshot["duration"].items():
            states.add_metric([state], int(state == snapshot["state"]))
            duration.add_metric([state], seconds)
        yield states
        yield duration
        admission = CounterMetricFamily(
            "mlguard_admission_duration_seconds",
            "Monotonic time in eligible or blocked manager state, clipped at the freshness deadline",
            labels=["status"],
        )
        for status, seconds in snapshot["admission_duration"].items():
            admission.add_metric([status], seconds)
        yield admission
        for name, description, key in (
            (
                "verification_fresh",
                "Cached model is within its monotonic verification deadline",
                "fresh",
            ),
            (
                "admission_state",
                "Manager is READY and fresh, excluding undetected evidence changes",
                "eligible",
            ),
            ("cached_model", "A previously published snapshot is cached", "cached"),
            (
                "last_successful_verification_timestamp_seconds",
                "Last published verification as Unix time",
                "verified",
            ),
            (
                "verification_max_age_seconds",
                "Configured verification freshness deadline in seconds",
                "max_age",
            ),
        ):
            if snapshot[key] is not None:
                yield GaugeMetricFamily(
                    "mlguard_" + name, description, value=snapshot[key]
                )
        if snapshot["version"]:
            model = GaugeMetricFamily(
                "mlguard_loaded_model_info", "Cached model identity", labels=["version"]
            )
            model.add_metric([snapshot["version"]], 1)
            yield model
