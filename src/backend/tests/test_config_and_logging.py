"""Tests for config loader and structured JSON logging."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

from src.backend.config import load_config
from src.backend.logging_utils import JsonFormatter, get_job_logger


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg["app"]["max_audio_duration_sec"] == 360
    assert cfg["app"]["max_upload_size_mb"] == 150
    assert ".wav" in cfg["app"]["allowed_extensions"]
    assert "queue" in cfg
    assert "storage" in cfg


def test_load_config_dsm_config_env(tmp_path: Path, monkeypatch) -> None:
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        "app:\n  max_audio_duration_sec: 120\nqueue:\n  backend: local_thread\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DSM_CONFIG", str(custom_yaml))
    cfg = load_config()
    assert cfg["app"]["max_audio_duration_sec"] == 120
    assert cfg["queue"]["backend"] == "local_thread"


def test_json_logger_format() -> None:
    stream = io.StringIO()
    logger = logging.getLogger("test.dsm.json")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter(service="backend"))
    logger.addHandler(handler)

    job_logger = get_job_logger(logger, job_id="job-42", stage="separating", service="worker")
    job_logger.info("Processed chunk 1/6", extra={"extra": {"chunk": 1}})

    line = stream.getvalue().strip()
    parsed = json.loads(line)
    assert parsed["level"] == "INFO"
    assert parsed["service"] == "worker"
    assert parsed["job_id"] == "job-42"
    assert parsed["stage"] == "separating"
    assert parsed["message"] == "Processed chunk 1/6"
    assert parsed["extra"] == {"chunk": 1}
    assert parsed["timestamp"].endswith("Z")
