"""Audio file validation and duration inspection utilities."""

from __future__ import annotations

from pathlib import Path

import mutagen
import soundfile as sf

from contracts.models import AppError, ErrorCode
from contracts.pipeline import PipelineError


def validate_audio_extension(filename: str | None, allowed_extensions: list[str]) -> str:
    """Validate uploaded filename extension against allowed_extensions."""
    if not filename:
        raise PipelineError(
            AppError(
                code=ErrorCode.INVALID_AUDIO_FORMAT,
                message="Uploaded file has no filename.",
                hint=f"Allowed extensions: {', '.join(allowed_extensions)}",
            )
        )

    ext = Path(filename).suffix.lower()
    normalized = [e.lower() if e.startswith(".") else f".{e.lower()}" for e in allowed_extensions]
    if ext not in normalized:
        raise PipelineError(
            AppError(
                code=ErrorCode.INVALID_AUDIO_FORMAT,
                message=f"Unsupported audio format: {ext or '(none)'}",
                detail=f"Filename: {filename}",
                hint=f"Supported formats: {', '.join(normalized)}",
            )
        )
    return ext


def get_audio_duration_sec(file_path: Path) -> float:
    """Return audio duration in seconds using soundfile or mutagen."""
    ext = file_path.suffix.lower()

    if ext in {".wav", ".flac"}:
        try:
            info = sf.info(str(file_path))
            if info.frames > 0 and info.samplerate > 0:
                return float(info.frames) / float(info.samplerate)
        except Exception:
            pass

    try:
        audio = mutagen.File(str(file_path))
        if audio is not None and getattr(audio, "info", None) is not None:
            length = getattr(audio.info, "length", None)
            if length is not None and float(length) > 0:
                return float(length)
    except Exception:
        pass

    raise PipelineError(
        AppError(
            code=ErrorCode.INVALID_AUDIO_FORMAT,
            message="Could not decode audio file or determine its duration.",
            detail=f"File: {file_path.name}",
            hint="Ensure the file is a valid MP3, WAV, or FLAC audio file.",
        )
    )


def validate_audio_duration(file_path: Path, max_duration_sec: float) -> float:
    """Validate audio duration does not exceed max_duration_sec; return duration."""
    duration_sec = get_audio_duration_sec(file_path)
    if duration_sec > max_duration_sec:
        raise PipelineError(
            AppError(
                code=ErrorCode.AUDIO_TOO_LONG,
                message=(
                    f"Audio duration ({duration_sec:.1f}s) exceeds the maximum allowed "
                    f"({max_duration_sec:.0f}s)."
                ),
                detail=f"duration_sec={duration_sec:.2f}, max_audio_duration_sec={max_duration_sec}",
                hint="Trim the audio to 6 minutes or less and try again.",
            )
        )
    return duration_sec
