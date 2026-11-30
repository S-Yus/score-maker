"""Stage C: Drum transcription pipeline implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from contracts.models import AppError, DrumEventList, ErrorCode
from contracts.pipeline import PipelineError, ProgressCallback
from src.transcriber.adtof_backend import is_adtof_available, transcribe_with_adtof
from src.transcriber.conformer_backend import (
    get_conformer_checkpoint_path,
    transcribe_with_conformer,
)
from src.transcriber.hybrid_dsp_backend import transcribe_with_hybrid_dsp
from src.transcriber.logging_utils import get_logger
from src.transcriber.postprocess import postprocess_events
from src.transcriber.spectral_features import DEFAULT_SAMPLE_RATE, load_mono_audio


def _emit_progress(cb: ProgressCallback | None, pct: int, message: str) -> None:
    if cb is not None:
        cb(max(0, min(100, int(pct))), message)


def transcribe_drums(
    drums_wav_path: Path,
    output_json_path: Path,
    config: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> DrumEventList:
    """Transcribe isolated drum audio into DrumEventList and write JSON.

    Implements ``contracts.pipeline.TranscriberStage.transcribe_drums``.
    """
    app_cfg = config.get("app", {}) if isinstance(config, dict) else {}
    t_cfg = config.get("transcription", {}) if isinstance(config, dict) else {}

    logger = get_logger(
        level=str(app_cfg.get("log_level", "INFO")),
        log_format=str(app_cfg.get("log_format", "json")),
    )

    wav_path = Path(drums_wav_path)
    out_path = Path(output_json_path)
    requested_model = str(t_cfg.get("model", "auto")).lower()

    _emit_progress(progress_cb, 5, "Loading isolated drum audio")
    logger.info(
        "Starting drum transcription",
        extra={"extra_data": {"wav_path": str(wav_path), "requested_model": requested_model}},
    )

    try:
        _emit_progress(progress_cb, 25, f"Running transcription model ({requested_model})")

        ckpt_path = get_conformer_checkpoint_path(config)
        if requested_model == "auto":
            if ckpt_path.exists() and ckpt_path.is_file():
                raw_events, model_name, duration_sec = transcribe_with_conformer(wav_path, config)
            elif is_adtof_available():
                y, sr = load_mono_audio(wav_path, target_sr=DEFAULT_SAMPLE_RATE)
                duration_sec = round(float(y.size) / float(sr), 6)
                raw_events, model_name = transcribe_with_adtof(wav_path, y, sr, config)
            else:
                y, sr = load_mono_audio(wav_path, target_sr=DEFAULT_SAMPLE_RATE)
                duration_sec = round(float(y.size) / float(sr), 6)
                raw_events, model_name = transcribe_with_hybrid_dsp(y, sr, config)
        elif requested_model == "conformer_10class":
            raw_events, model_name, duration_sec = transcribe_with_conformer(wav_path, config)
        elif requested_model == "adtof":
            y, sr = load_mono_audio(wav_path, target_sr=DEFAULT_SAMPLE_RATE)
            duration_sec = round(float(y.size) / float(sr), 6)
            raw_events, model_name = transcribe_with_adtof(wav_path, y, sr, config)
        elif requested_model == "hybrid_dsp":
            y, sr = load_mono_audio(wav_path, target_sr=DEFAULT_SAMPLE_RATE)
            duration_sec = round(float(y.size) / float(sr), 6)
            raw_events, model_name = transcribe_with_hybrid_dsp(y, sr, config)
        elif requested_model == "omnizart":
            raise PipelineError(
                AppError(
                    code=ErrorCode.TRANSCRIPTION_FAILED,
                    message="Omnizart backend is not supported on Python 3.11 (legacy madmom/TF dependency).",
                    hint="Use transcription.model: 'auto', 'conformer_10class', 'adtof', or 'hybrid_dsp'.",
                )
            )
        else:
            raise PipelineError(
                AppError(
                    code=ErrorCode.TRANSCRIPTION_FAILED,
                    message=f"Unknown transcription model: '{requested_model}'",
                    hint="Valid options are 'auto', 'conformer_10class', 'adtof', or 'hybrid_dsp'.",
                )
            )

        _emit_progress(progress_cb, 80, "Post-processing detected drum onsets")
        final_events = postprocess_events(raw_events, config)

        event_list = DrumEventList(
            version="1.0",
            model_name=model_name,
            duration_sec=duration_sec,
            events=final_events,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(event_list.model_dump_json(indent=2), encoding="utf-8")

        _emit_progress(progress_cb, 100, "Drum transcription complete")
        logger.info(
            "Completed drum transcription",
            extra={
                "extra_data": {
                    "model_name": model_name,
                    "duration_sec": duration_sec,
                    "raw_events": len(raw_events),
                    "final_events": len(final_events),
                    "output_json_path": str(out_path),
                }
            },
        )
        return event_list

    except PipelineError:
        raise
    except Exception as exc:
        logger.error(
            "Drum transcription failed",
            exc_info=True,
            extra={"extra_data": {"wav_path": str(wav_path)}},
        )
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message=f"Drum transcription failed: {exc}",
                detail=str(exc),
            )
        ) from exc
