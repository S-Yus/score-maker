"""Pipeline stage function signatures and exception/logging contracts.

OWNERSHIP: Orchestrator only. Workers must implement these exact signatures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

from contracts.models import (
    AppError,
    BeatGrid,
    DrumEventList,
    EngravedOutputs,
    QuantizedScore,
    RerenderRequest,
    TimeSignature,
)

ProgressCallback = Callable[[int, str], None]
"""Callback(progress_pct: 0..100, message: str) -> None."""


class PipelineError(Exception):
    """Base exception raised by pipeline stages carrying a structured AppError."""

    def __init__(self, error: AppError) -> None:
        super().__init__(error.message)
        self.error = error


class SeparatorStage(Protocol):
    """Stage A: Source separation (src/separator)."""

    def separate_drums(
        self,
        input_audio_path: Path,
        output_wav_path: Path,
        config: dict[str, Any],
        progress_cb: ProgressCallback | None = None,
    ) -> Path:
        """Extract the drum stem from input_audio_path and write a mono/stereo WAV to output_wav_path."""
        ...


class BeatTrackerStage(Protocol):
    """Stage B: Tempo & beat estimation (src/beat_tracker)."""

    def estimate_beat_grid(
        self,
        input_audio_path: Path,
        output_json_path: Path,
        config: dict[str, Any],
        override_bpm: float | None = None,
        override_time_signature: TimeSignature | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> BeatGrid:
        """Estimate BeatGrid from audio (respecting user overrides) and write BeatGrid JSON."""
        ...


class TranscriberStage(Protocol):
    """Stage C: Drum transcription (src/transcriber)."""

    def transcribe_drums(
        self,
        drums_wav_path: Path,
        output_json_path: Path,
        config: dict[str, Any],
        progress_cb: ProgressCallback | None = None,
    ) -> DrumEventList:
        """Transcribe isolated drum audio into DrumEventList and write JSON."""
        ...


class EngraverStage(Protocol):
    """Stage D: Quantization and engraving (src/engraver)."""

    def quantize_events(
        self,
        events_json_path: Path,
        beat_grid_json_path: Path,
        output_score_json_path: Path,
        config: dict[str, Any],
        overrides: RerenderRequest | None = None,
    ) -> QuantizedScore:
        """Quantize DrumEventList using BeatGrid and write QuantizedScore JSON."""
        ...

    def engrave_score(
        self,
        score_json_path: Path,
        output_dir: Path,
        config: dict[str, Any],
        progress_cb: ProgressCallback | None = None,
    ) -> EngravedOutputs:
        """Render QuantizedScore JSON to score.pdf, score.mid, and score.musicxml in output_dir."""
        ...
