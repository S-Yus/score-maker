"""Structured JSON logging utilities matching contracts/README.md."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def __init__(self, service: str = "backend") -> None:
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        extra_payload: dict[str, Any] = {}
        record_extra = getattr(record, "extra", None)
        if isinstance(record_extra, dict):
            extra_payload.update(record_extra)

        if record.exc_info:
            extra_payload["exception"] = self.formatException(record.exc_info)

        payload: dict[str, Any] = {
            "timestamp": ts,
            "level": record.levelname,
            "service": getattr(record, "service", self.service),
            "job_id": getattr(record, "job_id", None),
            "stage": getattr(record, "stage", None),
            "message": record.getMessage(),
            "extra": extra_payload,
        }
        return json.dumps(payload, default=str)


class JobLoggerAdapter(logging.LoggerAdapter):
    """LoggerAdapter that attaches job_id, stage, and service to every log record."""

    def process(self, msg: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        extra = dict(self.extra or {})
        call_extra = kwargs.get("extra") or {}
        if isinstance(call_extra, dict):
            # Preserve nested "extra" dict if caller passed extra={"extra": {...}}
            if "extra" in call_extra and isinstance(call_extra["extra"], dict):
                merged_nested = dict(extra.get("extra", {}))
                merged_nested.update(call_extra["extra"])
                extra.update(call_extra)
                extra["extra"] = merged_nested
            else:
                extra.update(call_extra)
        kwargs["extra"] = extra
        return msg, kwargs


def get_logger(
    name: str,
    service: str = "backend",
    level: str | int = "INFO",
    log_format: str = "json",
) -> logging.Logger:
    """Create or retrieve a configured logger."""
    logger = logging.getLogger(name)
    resolved_level = getattr(logging, level.upper(), logging.INFO) if isinstance(level, str) else level
    logger.setLevel(resolved_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(resolved_level)
        if log_format.lower() == "json":
            handler.setFormatter(JsonFormatter(service=service))
        else:
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
        logger.addHandler(handler)
        logger.propagate = False

    return logger


def get_job_logger(
    logger: logging.Logger,
    job_id: str,
    stage: str | None = None,
    service: str = "backend",
) -> JobLoggerAdapter:
    """Wrap a standard logger with job_id and stage context."""
    return JobLoggerAdapter(
        logger,
        extra={"job_id": job_id, "stage": stage, "service": service},
    )
