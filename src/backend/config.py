"""Configuration loader for Drum Score Maker backend."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from config_path, DSM_CONFIG env var, or default.yaml."""
    env_path = os.environ.get("DSM_CONFIG")
    resolved_path = Path(config_path) if config_path else (Path(env_path) if env_path else DEFAULT_CONFIG_PATH)

    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a YAML mapping, got {type(data).__name__}")

    config: dict[str, Any] = deepcopy(data)
    _apply_env_overrides(config)
    return config


def _apply_env_overrides(config: dict[str, Any]) -> None:
    """Apply optional environment variable overrides onto the loaded config."""
    queue_cfg = config.setdefault("queue", {})
    if os.environ.get("DSM_QUEUE_BACKEND"):
        queue_cfg["backend"] = os.environ["DSM_QUEUE_BACKEND"]
    if os.environ.get("DSM_REDIS_URL"):
        queue_cfg["redis_url"] = os.environ["DSM_REDIS_URL"]

    storage_cfg = config.setdefault("storage", {})
    if os.environ.get("DSM_JOBS_DIR"):
        storage_cfg["jobs_dir"] = os.environ["DSM_JOBS_DIR"]

    app_cfg = config.setdefault("app", {})
    if os.environ.get("DSM_CORS_ORIGINS"):
        origins = [o.strip() for o in os.environ["DSM_CORS_ORIGINS"].split(",") if o.strip()]
        app_cfg["cors_origins"] = origins
    if os.environ.get("DSM_LOG_LEVEL"):
        app_cfg["log_level"] = os.environ["DSM_LOG_LEVEL"]
