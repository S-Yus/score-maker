"""Structured JSON logging utilities for the transcriber stage."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects matching contracts/README.md."""

    def __init__(self, service: str = "transcriber", stage: str = "transcribing") -> None:
        super().__init__()
        self.service = service
        self.stage = stage

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "service": self.service,
            "job_id": getattr(record, "job_id", ""),
            "stage": getattr(record, "stage", self.stage),
            "message": record.getMessage(),
            "extra": getattr(record, "extra_data", {}),
        }
        if record.exc_info:
            payload["extra"] = {
                **payload["extra"],
                "exception": self.formatException(record.exc_info),
            }
        return json.dumps(payload, ensure_ascii=False)


def get_logger(
    name: str = "transcriber",
    level: str = "INFO",
    log_format: str = "json",
) -> logging.Logger:
    """Return a configured logger for the transcriber stage."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(numeric_level)
        if log_format.lower() == "json":
            handler.setFormatter(JsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
        logger.addHandler(handler)
        logger.propagate = False

    return logger
