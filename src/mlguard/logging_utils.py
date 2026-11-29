"""Centralized UTC JSON logging with pipeline context."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime


class JsonFormatter(logging.Formatter):
    """Format one structured JSON event per log line."""

    def format(self, record: logging.LogRecord) -> str:
        event = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "module": record.name,
            "stage": getattr(record, "stage", "cli"),
            "run_id": getattr(record, "run_id", None),
            "message": record.getMessage(),
        }
        for key in (
            "request_id",
            "endpoint",
            "http_status",
            "duration_ms",
            "model_version",
            "state",
            "reason",
        ):
            if hasattr(record, key):
                event[key] = getattr(record, key)
        return json.dumps(event)


@contextmanager
def configure_logging(level: str = "INFO") -> Iterator[None]:
    """Temporarily route MLGuard CLI logs to stderr without touching root logging."""
    logger = logging.getLogger("mlguard")
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    previous_level, previous_propagation = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagation
