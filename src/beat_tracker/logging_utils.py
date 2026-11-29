"""Structured JSON logging utilities for Stage B (beat_tracker)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON matching contracts/README.md."""

    def __init__(self, service: str = "beat_tracker") -> None:
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "service": getattr(record, "service", self.service),
            "job_id": getattr(record, "job_id", ""),
            "stage": getattr(record, "stage", "beat_tracking"),
            "message": record.getMessage(),
            "extra": getattr(record, "extra_data", {}) or {},
        }
        if record.exc_info:
            payload["extra"]["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class _DynamicStderrHandler(logging.StreamHandler):
    """StreamHandler that always writes to the current sys.stderr (friendly to pytest capsys)."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr

    @stream.setter
    def stream(self, _value: Any) -> None:
        pass


def get_json_logger(
    name: str = "beat_tracker",
    level: str = "INFO",
    service: str = "beat_tracker",
) -> logging.Logger:
    """Return a logger configured with structured JSON output on stderr."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    if not any(isinstance(getattr(h, "formatter", None), JsonLogFormatter) for h in logger.handlers):
        handler = _DynamicStderrHandler()
        handler.setFormatter(JsonLogFormatter(service=service))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    *,
    stage: str = "beat_tracking",
    job_id: str = "",
    **extra: Any,
) -> None:
    """Emit a structured JSON log record with optional extra fields."""
    logger.log(
        level,
        message,
        extra={"stage": stage, "job_id": job_id, "extra_data": extra},
    )
