"""Thread-safe model snapshots with strict readiness and freshness."""

import logging
from enum import StrEnum
from threading import Lock
from time import monotonic
from typing import Protocol

from mlguard.serving.errors import ServingError
from mlguard.serving.loader import ModelSnapshot

LOGGER = logging.getLogger(__name__)


class State(StrEnum):
    STARTING = "STARTING"
    READY = "READY"
    REFRESHING = "REFRESHING"
    NOT_READY = "NOT_READY"
    STOPPING = "STOPPING"


class Loader(Protocol):
    def load(self, previous: ModelSnapshot | None) -> ModelSnapshot: ...
    def revision(self) -> str | None: ...


class ModelManager:
    """Publish a fully verified snapshot or block new inference."""

    def __init__(self, loader: Loader, max_age: float) -> None:
        self.loader = loader
        self.max_age = max_age
        self._lock = Lock()
        self._state = State.STARTING
        self._reason = "starting"
        self._cached: ModelSnapshot | None = None
        self._deadline = 0.0

    def _transition(self, state: State, reason: str) -> None:
        if (state, reason) != (self._state, self._reason):
            LOGGER.info(
                "Serving state changed",
                extra={
                    "stage": "serving",
                    "state": state,
                    "reason": reason,
                    "model_version": self._cached.version if self._cached else None,
                },
            )
        self._state, self._reason = state, reason

    def refresh(self) -> bool:
        with self._lock:
            if self._state in (State.STOPPING, State.REFRESHING):
                return False
            cached = self._cached
            self._transition(State.REFRESHING, "verifying")
        try:
            snapshot = self.loader.load(cached)
            deadline = monotonic() + self.max_age
            if self.loader.revision() != snapshot.revision:
                raise ServingError("governance_changed")
        except Exception as exc:
            reason = (
                exc.code if isinstance(exc, ServingError) else "verification_failed"
            )
            LOGGER.warning(
                "Model verification failed",
                extra={"stage": "serving", "reason": reason},
            )
            with self._lock:
                if self._state != State.STOPPING:
                    self._transition(State.NOT_READY, reason)
            return False
        with self._lock:
            if self._state == State.STOPPING:
                return False
            if monotonic() >= deadline:
                self._transition(State.NOT_READY, "verification_expired")
                return False
            self._cached = snapshot
            self._deadline = deadline
            self._transition(State.READY, "verified")
            return True

    def acquire(self) -> ModelSnapshot:
        with self._lock:
            snapshot = self._check_ready()
        # One indexed read detects committed intents/approvals without an MLflow round trip.
        try:
            revision = self.loader.revision()
        except Exception as exc:
            self._invalidate(snapshot, "evidence_unavailable")
            raise ServingError("evidence_unavailable") from exc
        if revision != snapshot.revision:
            self._invalidate(snapshot, "governance_changed")
            raise ServingError("governance_changed")
        with self._lock:
            if self._check_ready() is not snapshot:
                raise ServingError("snapshot_changed")
        return snapshot

    def _check_ready(self) -> ModelSnapshot:
        if self._state == State.READY and monotonic() >= self._deadline:
            self._transition(State.NOT_READY, "verification_expired")
        if self._state != State.READY or self._cached is None:
            raise ServingError(self._reason)
        return self._cached

    def _invalidate(self, snapshot: ModelSnapshot, reason: str) -> None:
        with self._lock:
            if self._state == State.READY and self._cached is snapshot:
                self._transition(State.NOT_READY, reason)

    def readiness(self) -> dict:
        try:
            self.acquire()
        except ServingError as exc:
            with self._lock:
                state = self._state
            return {"ready": False, "state": state, "reason": exc.code}
        return {"ready": True, "state": State.READY, "reason": "verified"}

    def stop(self) -> None:
        with self._lock:
            self._transition(State.STOPPING, "stopping")
            self._cached = None
