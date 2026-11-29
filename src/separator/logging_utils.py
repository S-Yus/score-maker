"""Structured JSON logging utilities for the separator stage."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects per contracts/README.md."""

    def __init__(self, service: str = "separator", stage: str = "separating") -> None:
        super().__init__()
        self.service = service
        self.stage = stage

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "service": getattr(record, "service", self.service),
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


def get_separator_logger(name: str = "separator") -> logging.Logger:
    """Return a logger configured with JsonLogFormatter if it has no handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
