"""SQLite decisions, append-only application events, and a process-shared lock."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class Evidence:
    """Shared read-side interpretation of the audit event stream."""

    def history(self, version: str | None = None) -> list[dict]:
        raise NotImplementedError

    def decision(self, version: str, decision_id: str | None = None) -> dict | None:
        return next(
            (
                event["decision"]
                for event in reversed(self.history(version))
                if event["type"] == "evaluation"
                and (decision_id is None or event["decision_id"] == decision_id)
            ),
            None,
        )

    def approval(self, version: str) -> dict | None:
        events = self.history(version)
        return next(
            (
                event
                for event in reversed(events)
                if event["type"] == "approval"
                and event["outcome"] == "SUCCESS"
                and event.get("action_id")
                and any(
                    other["type"] == "promotion"
                    and other
                    == {
                        **event,
                        "type": "promotion",
                        "event_id": other["event_id"],
                        "timestamp": other["timestamp"],
                    }
                    for other in events
                )
            ),
            None,
        )

    def registration(self, version: str) -> dict | None:
        return next(
            (
                event
                for event in reversed(self.history(version))
                if event["type"] == "registration" and event["outcome"] == "SUCCESS"
            ),
            None,
        )

    def training(self, run_id: str) -> dict | None:
        return next(
            (
                event
                for event in reversed(self.history())
                if event["type"] == "training"
                and event.get("mlflow_run_id") == run_id
                and event["outcome"] == "SUCCESS"
            ),
            None,
        )

    def pending(self) -> list[dict]:
        events = self.history()
        closed = {
            event.get("action_id")
            for event in events
            if event.get("action_id")
            and event["outcome"] in ("SUCCESS", "FAILED")
            and event["type"]
            in ("promotion", "promotion_failed", "rollback", "rollback_failed")
        }
        return [
            event
            for event in events
            if event["outcome"] == "PENDING" and event["action_id"] not in closed
        ]


class Audit(Evidence):
    """Store durable evidence and serialize registry writers using a separate SQLite lock."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, event_id TEXT UNIQUE, "
                "type TEXT NOT NULL, version TEXT, action_id TEXT, payload TEXT NOT NULL)"
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        lock = sqlite3.connect(
            self.path.with_suffix(self.path.suffix + ".lock"), timeout=30
        )
        try:
            lock.execute("BEGIN IMMEDIATE")
            yield
        finally:
            lock.close()

    def append(self, *events: dict) -> None:
        """Commit related events together without updating any historical record."""
        with self._connection() as db, db:
            for fields in events:
                payload = {
                    "event_id": uuid4().hex,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "actor": "mlguard",
                    "model": "mlguard-classifier",
                    "version": None,
                    "previous_champion": None,
                    "resulting_champion": None,
                    "decision_id": None,
                    "policy_fingerprint": None,
                    "reason": None,
                    "error": None,
                    **fields,
                }
                db.execute(
                    "INSERT INTO events(event_id,type,version,action_id,payload) VALUES(?,?,?,?,?)",
                    (
                        payload["event_id"],
                        payload["type"],
                        payload["version"],
                        payload.get("action_id"),
                        json.dumps(payload, allow_nan=False),
                    ),
                )

    def history(self, version: str | None = None) -> list[dict]:
        with self._connection() as db:
            rows = (
                db.execute("SELECT payload FROM events ORDER BY seq")
                if version is None
                else db.execute(
                    "SELECT payload FROM events WHERE version=? ORDER BY seq",
                    (version,),
                )
            )
            return [json.loads(payload) for (payload,) in rows]


class EvidenceSnapshot(Evidence):
    """A consistent SQLite read snapshot, without schema initialization or writer locks."""

    def __init__(self, events: list[dict]) -> None:
        self._events = events

    def history(self, version: str | None = None) -> list[dict]:
        return [
            event
            for event in self._events
            if version is None or event["version"] == version
        ]

    @property
    def revision(self) -> str | None:
        return self._events[-1]["event_id"] if self._events else None


class EvidenceReader:
    def __init__(self, path: Path, timeout: float = 1.0) -> None:
        self.uri = path.resolve().as_uri() + "?mode=ro"
        self.timeout = timeout

    def snapshot(self) -> EvidenceSnapshot:
        with closing(sqlite3.connect(self.uri, uri=True, timeout=self.timeout)) as db:
            db.execute("PRAGMA query_only=ON")
            return EvidenceSnapshot(
                [
                    json.loads(payload)
                    for (payload,) in db.execute(
                        "SELECT payload FROM events ORDER BY seq"
                    )
                ]
            )

    def revision(self) -> str | None:
        with closing(sqlite3.connect(self.uri, uri=True, timeout=self.timeout)) as db:
            row = db.execute(
                "SELECT event_id FROM events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            return row[0] if row else None
