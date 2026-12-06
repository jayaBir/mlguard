"""Bounded, process-local collection with one background report worker."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Lock
from time import perf_counter
from uuid import uuid4

from prometheus_client import Counter, Gauge, Histogram

from mlguard.data.ingestion import FEATURE_NAMES
from mlguard.drift.detector import evaluate, save_report


class Windows:
    def __init__(self, policy, directory, registry):
        self.registry = registry
        self.policy = policy
        self.directory = directory
        self.lock = Lock()
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mlguard-drift"
        )
        self.identity = None
        self.snapshot = None
        self.generation = 0
        self.rows = []
        self.labels = []
        self.started = None
        self.busy = False
        self.closed = False
        self.streak = [0, 0]

        def gauge(name, description, labels=()):
            return Gauge(
                "mlguard_drift_" + name, description, labels, registry=registry
            )

        self.threshold = gauge(
            "sustained_threshold", "Configured number of consecutive critical windows"
        )
        self.threshold.set(policy.sustained_windows if policy else float("inf"))
        self.performance = gauge(
            "performance_available",
            "Online ground truth performance evidence available",
        )
        self.available = gauge("reference_available", "Compatible reference present")
        self.observations = gauge(
            "window_observations", "Observations in the open window"
        )
        self.status = gauge(
            "status", "0 unavailable, 1 insufficient, 2 normal, 3 warning, 4 critical"
        )
        self.psi = gauge("feature_psi", "Most recent feature PSI", ("feature",))
        self.ks = gauge(
            "feature_ks_statistic", "Most recent KS statistic", ("feature",)
        )
        self.prediction = gauge(
            "prediction_psi", "Most recent predicted-class PSI", ("evidence",)
        )
        self.affected = gauge(
            "features_detected", "Number of affected features", ("evidence",)
        )
        self.last = gauge(
            "last_evaluation_timestamp_seconds", "Unix timestamp of last report"
        )
        self.critical = gauge(
            "consecutive_critical_windows", "Consecutive critical windows", ("kind",)
        )
        self.evaluations = Counter(
            "mlguard_drift_evaluations_total",
            "Completed detector work by outcome",
            ("outcome",),
            registry=registry,
        )
        self.duration = Histogram(
            "mlguard_drift_evaluation_duration_seconds",
            "Detector and publication duration",
            registry=registry,
        )
        self.failures = Counter(
            "mlguard_drift_collection_failures_total",
            "Observation collection failures",
            registry=registry,
        )

    @staticmethod
    def key(snapshot):
        return (
            snapshot.version,
            snapshot.run_id,
            snapshot.artifact_digest,
            snapshot.loaded_at,
        )

    def activate(self, snapshot):
        with self.lock:
            key = self.key(snapshot)
            if key == self.identity:
                return
            self.identity = key
            self.session = uuid4().hex
            self.sequence = 0
            self.generation += 1
            self.snapshot = snapshot
            self.rows, self.labels = [], []
            self.started = None
            self.observations.set(0)
            self.available.set(int(self.compatible(snapshot)))
            self.status.set(int(self.compatible(snapshot)))
            self.psi.clear()
            self.ks.clear()
            self.prediction.clear()
            self.affected.clear()
            self.last.set(0)
            self._set_streak(False, False, reset=True)

    def compatible(self, snapshot):
        return bool(
            snapshot.drift_reference
            and self.policy
            and (
                snapshot.drift_reference["histogram_bins"] == self.policy.histogram_bins
            )
        )

    def _set_streak(self, feature, prediction, *, reset=False):
        for index, (kind, critical) in enumerate(
            zip(("feature", "prediction"), (feature, prediction), strict=True)
        ):
            self.streak[index] = self.streak[index] + 1 if critical and not reset else 0
            self.critical.labels(kind).set(self.streak[index])

    def collect(self, snapshot, rows, labels):
        if not self.compatible(snapshot):
            return
        vectors = [
            tuple(row.model_dump(by_alias=True)[name] for name in FEATURE_NAMES)
            for row in rows
        ]
        with self.lock:
            if self.closed or self.key(snapshot) != self.identity:
                return
            for vector, label in zip(vectors, labels, strict=True):
                self.started = self.started or datetime.now(UTC).isoformat()
                self.rows.append(vector)
                self.labels.append(label)
                if len(self.rows) == self.policy.window_size:
                    self.sequence += 1
                    if self.busy:
                        self.evaluations.labels("skipped").inc()
                        self.generation += 1
                        self._set_streak(False, False, reset=True)
                    else:
                        self.busy = True
                        window = {
                            "id": uuid4().hex,
                            "session": self.session,
                            "source": "online",
                            "sequence": self.sequence,
                            "start": self.started,
                            "end": datetime.now(UTC).isoformat(),
                        }
                        self.worker.submit(
                            self._evaluate,
                            snapshot,
                            self.rows,
                            self.labels,
                            window,
                            self.generation,
                        )
                    self.rows, self.labels = [], []
                    self.started = None
            self.observations.set(len(self.rows))

    def _evaluate(self, snapshot, rows, labels, window, generation):
        start = perf_counter()
        try:
            identity = {
                "version": snapshot.version,
                "run_id": snapshot.run_id,
                "artifact_digest": snapshot.artifact_digest,
            }
            report = evaluate(
                snapshot.drift_reference, rows, labels, self.policy, identity, window
            )
            with self.lock:
                consecutive = (
                    list(self.streak) if generation == self.generation else [0, 0]
                )
                for index, critical in enumerate(
                    (
                        report.get("feature_status") == "CRITICAL",
                        report.get("prediction", {}).get("severity") == "CRITICAL",
                    )
                ):
                    consecutive[index] = consecutive[index] + 1 if critical else 0
            report["consecutive_critical_windows"] = dict(
                zip(("feature", "prediction"), consecutive, strict=True)
            )
            save_report(self.directory, report)
            with self.lock:
                if generation != self.generation:
                    return
                status = report["status"]
                self.status.set(
                    (
                        "UNAVAILABLE",
                        "INSUFFICIENT_DATA",
                        "NORMAL",
                        "WARNING",
                        "CRITICAL",
                    ).index(status)
                )
                self.last.set(datetime.now(UTC).timestamp())
                self._set_streak(
                    report.get("feature_status") == "CRITICAL",
                    report.get("prediction", {}).get("severity") == "CRITICAL",
                )
                for name, feature in report.get("features", {}).items():
                    self.psi.labels(name).set(feature["psi"])
                    self.ks.labels(name).set(feature["ks_statistic"])
                if "prediction" in report:
                    self.prediction.labels("evaluated").set(report["prediction"]["psi"])
                    self.affected.labels("evaluated").set(report["affected"])
        except Exception:
            self.evaluations.labels("failure").inc()
            with self.lock:
                if generation == self.generation:
                    self.status.set(0)
                    self.psi.clear()
                    self.ks.clear()
                    self.prediction.clear()
                    self.affected.clear()
                    self._set_streak(False, False, reset=True)
        else:
            self.evaluations.labels("completed").inc()
        finally:
            self.duration.observe(perf_counter() - start)
            with self.lock:
                self.busy = False

    def close(self):
        with self.lock:
            self.closed = True
        self.worker.shutdown(wait=True)
        for metric in (
            self.threshold,
            self.performance,
            self.available,
            self.observations,
            self.status,
            self.psi,
            self.ks,
            self.prediction,
            self.affected,
            self.last,
            self.critical,
            self.evaluations,
            self.duration,
            self.failures,
        ):
            self.registry.unregister(metric)
