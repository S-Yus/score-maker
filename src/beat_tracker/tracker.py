"""Stage B: Tempo, beat, downbeat, and time signature estimation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from contracts.models import AppError, BeatGrid, ErrorCode, TimeSignature
from contracts.pipeline import PipelineError, ProgressCallback
from src.beat_tracker.backends import (
    BackendResult,
    load_audio_mono,
    run_beat_this,
    run_librosa,
    select_backend,
)
from src.beat_tracker.grid import (
    infer_time_signature,
    normalize_bpm_for_time_signature,
    regularize_constant_tempo,
    regularize_downbeats,
    synthesize_overridden_grid,
)
from src.beat_tracker.logging_utils import get_json_logger, log_event


def _parse_time_signature(value: str | TimeSignature) -> TimeSignature:
    if isinstance(value, TimeSignature):
        return value
    try:
        return TimeSignature(value)
    except ValueError as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message=f"Unsupported time signature in config: {value!r}",
                hint="Supported time signatures are '4/4', '3/4', and '6/8'.",
            )
        ) from exc


def _report_progress(
    progress_cb: ProgressCallback | None,
    pct: int,
    message: str,
) -> None:
    if progress_cb is not None:
        progress_cb(max(0, min(100, int(pct))), message)


def estimate_beat_grid(
    input_audio_path: Path,
    output_json_path: Path,
    config: dict[str, Any],
    override_bpm: float | None = None,
    override_time_signature: TimeSignature | None = None,
    progress_cb: ProgressCallback | None = None,
) -> BeatGrid:
    """Estimate BeatGrid from audio (respecting user overrides) and write BeatGrid JSON."""
    input_audio_path = Path(input_audio_path)
    output_json_path = Path(output_json_path)

    app_cfg = config.get("app", {})
    bt_cfg = config.get("beat_tracking", {})
    log_level = str(app_cfg.get("log_level", "INFO"))
    logger = get_json_logger(level=log_level)

    requested_backend = str(bt_cfg.get("backend", "auto"))
    min_bpm = float(bt_cfg.get("min_bpm", 50.0))
    max_bpm = float(bt_cfg.get("max_bpm", 220.0))
    default_ts = _parse_time_signature(bt_cfg.get("default_time_signature", "4/4"))
    allow_tempo_curve = bool(bt_cfg.get("allow_tempo_curve", True))

    if override_bpm is not None and not (20.0 < float(override_bpm) <= 300.0):
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message=f"Invalid override_bpm={override_bpm}; must be in (20, 300].",
                retryable=False,
            )
        )

    log_event(
        logger,
        logging.INFO,
        "Starting beat tracking",
        input_path=str(input_audio_path),
        requested_backend=requested_backend,
        override_bpm=override_bpm,
        override_time_signature=override_time_signature.value if override_time_signature else None,
    )
    _report_progress(progress_cb, 5, "Loading audio for beat tracking")

    y, sr, duration_sec = load_audio_mono(input_audio_path)
    backend_name = select_backend(requested_backend)

    _report_progress(progress_cb, 25, f"Running {backend_name} beat tracker")
    if backend_name == "beat_this":
        raw: BackendResult = run_beat_this(
            audio_path=input_audio_path,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            duration_sec=duration_sec,
        )
    elif backend_name == "librosa":
        raw = run_librosa(
            y=y,
            sr=sr,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            duration_sec=duration_sec,
        )
    else:
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message=f"Backend {backend_name!r} is not implemented.",
            )
        )

    _report_progress(progress_cb, 75, "Post-processing beat grid and time signature")

    is_bpm_overridden = override_bpm is not None
    is_ts_overridden = override_time_signature is not None

    if is_ts_overridden:
        time_signature = override_time_signature  # type: ignore[assignment]
    else:
        time_signature = infer_time_signature(
            beats_sec=raw.beats_sec,
            raw_downbeats_sec=raw.downbeats_sec,
            default_ts=default_ts,
        )

    if is_bpm_overridden:
        bpm = float(override_bpm)  # type: ignore[arg-type]
        beats_arr, downbeats_arr = synthesize_overridden_grid(
            duration_sec=duration_sec,
            target_bpm=bpm,
            detected_beats_sec=raw.beats_sec,
            raw_downbeats_sec=raw.downbeats_sec,
            time_signature=time_signature,
        )
    else:
        if len(raw.beats_sec) >= 2:
            bpm = normalize_bpm_for_time_signature(
                beats_sec=raw.beats_sec,
                raw_downbeats_sec=raw.downbeats_sec,
                time_signature=time_signature,
                min_bpm=min_bpm,
                max_bpm=max_bpm,
            )
        else:
            bpm = float(raw.bpm)
        if allow_tempo_curve and len(raw.beats_sec) >= 2:
            beats_arr = raw.beats_sec
            downbeats_arr = regularize_downbeats(
                beats_sec=beats_arr,
                raw_downbeats_sec=raw.downbeats_sec,
                time_signature=time_signature,
                bpm=bpm,
            )
        else:
            beats_arr, downbeats_arr = regularize_constant_tempo(
                beats_sec=raw.beats_sec,
                raw_downbeats_sec=raw.downbeats_sec,
                bpm=bpm,
                duration_sec=duration_sec,
                time_signature=time_signature,
            )

    # Ensure strictly non-negative, sorted, finite timestamps
    beats_list = [round(float(t), 4) for t in np.sort(beats_arr) if np.isfinite(t) and t >= 0.0]
    downbeats_list = [round(float(t), 4) for t in np.sort(downbeats_arr) if np.isfinite(t) and t >= 0.0]

    grid = BeatGrid(
        version="1.0",
        bpm=round(bpm, 2),
        time_signature=time_signature,
        downbeats_sec=downbeats_list,
        beats_sec=beats_list,
        is_bpm_overridden=is_bpm_overridden,
        is_time_signature_overridden=is_ts_overridden,
        tracker_name=raw.tracker_name,
    )

    try:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(grid.model_dump_json(indent=2), encoding="utf-8")
    except Exception as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message=f"Failed to write BeatGrid JSON to {output_json_path}",
                detail=str(exc),
                retryable=False,
            )
        ) from exc

    _report_progress(progress_cb, 100, "Beat tracking complete")
    log_event(
        logger,
        logging.INFO,
        "Completed beat tracking",
        tracker_name=grid.tracker_name,
        bpm=grid.bpm,
        time_signature=grid.time_signature.value,
        num_beats=len(grid.beats_sec),
        num_downbeats=len(grid.downbeats_sec),
        is_bpm_overridden=grid.is_bpm_overridden,
        is_time_signature_overridden=grid.is_time_signature_overridden,
    )
    return grid
