"""Canonical Pydantic v2 data models shared across all drum-score-maker modules.

OWNERSHIP: Orchestrator only. Workers must NOT modify this file.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class DrumInstrument(str, Enum):
    """Canonical 10-class drum kit enumeration."""

    KICK = "kick"
    SNARE = "snare"
    HIHAT_CLOSED = "hihat_closed"
    HIHAT_OPEN = "hihat_open"
    HIHAT_PEDAL = "hihat_pedal"
    TOM_HIGH = "tom_high"
    TOM_LOW = "tom_low"
    TOM_FLOOR = "tom_floor"
    CRASH = "crash"
    RIDE = "ride"


class Articulation(str, Enum):
    """Note articulation / modifier."""

    NORMAL = "normal"
    GHOST = "ghost"
    ACCENT = "accent"
    OPEN = "open"
    CLOSED = "closed"


class TimeSignature(str, Enum):
    """Supported time signatures."""

    FOUR_FOUR = "4/4"
    THREE_FOUR = "3/4"
    SIX_EIGHT = "6/8"


class QuantizeResolution(str, Enum):
    """Quantization grid modes."""

    SIXTEENTH = "16th"
    MIXED_16TH_TRIPLET = "mixed_16th_triplet"
    EIGHTH = "8th"
    TRIPLET_8 = "triplet_8"


class DrumEvent(BaseModel):
    """Single detected drum onset event (Stage C output)."""

    time_sec: float = Field(..., ge=0.0, description="Onset timestamp in seconds.")
    instrument: DrumInstrument
    velocity: int = Field(..., ge=0, le=127, description="MIDI-style velocity (0-127).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence (0.0-1.0).")


class DrumEventList(BaseModel):
    """Container for Stage C transcription output."""

    version: str = Field(default="1.0")
    model_name: str = Field(..., description="Identifier of the transcription model used.")
    duration_sec: float = Field(..., ge=0.0)
    events: list[DrumEvent] = Field(default_factory=list)


class BeatGrid(BaseModel):
    """Estimated or overridden tempo and beat grid (Stage B output)."""

    version: str = Field(default="1.0")
    bpm: float = Field(..., gt=20.0, le=300.0, description="Primary tempo in BPM.")
    time_signature: TimeSignature = Field(default=TimeSignature.FOUR_FOUR)
    downbeats_sec: list[float] = Field(
        default_factory=list, description="Timestamps of measure downbeats in seconds."
    )
    beats_sec: list[float] = Field(
        default_factory=list, description="Timestamps of all beats in seconds."
    )
    is_bpm_overridden: bool = Field(default=False)
    is_time_signature_overridden: bool = Field(default=False)
    tracker_name: str = Field(default="unknown", description="Beat tracker backend used.")


class QuantizedNote(BaseModel):
    """Single quantized drum note inside a measure."""

    position_16th: float = Field(
        ...,
        ge=0.0,
        description=(
            "Beat-relative position in 16th-note units from the start of the measure. "
            "In 4/4: 0.0..16.0 (integers for 16ths, e.g. 1.3333 / 2.6667 for 8th triplets)."
        ),
    )
    instrument: DrumInstrument
    articulation: Articulation = Field(default=Articulation.NORMAL)
    is_ghost: bool = Field(default=False)
    velocity: int = Field(default=96, ge=0, le=127)
    tuplet: Literal["none", "triplet_8", "triplet_16"] = Field(default="none")


class QuantizedMeasure(BaseModel):
    """One bar/measure of quantized drum notes."""

    measure_number: int = Field(..., ge=1)
    bpm: float | None = Field(
        default=None, description="Optional local tempo if tempo changes mid-song."
    )
    time_signature: TimeSignature | None = Field(
        default=None, description="Optional local time signature override."
    )
    notes: list[QuantizedNote] = Field(default_factory=list)


class QuantizedScore(BaseModel):
    """Complete quantized score ready for engraving (Stage D1 output)."""

    version: str = Field(default="1.0")
    title: str = Field(default="Drum Score")
    bpm: float = Field(..., gt=20.0, le=300.0)
    time_signature: TimeSignature = Field(default=TimeSignature.FOUR_FOUR)
    quantize_resolution: QuantizeResolution = Field(
        default=QuantizeResolution.MIXED_16TH_TRIPLET
    )
    use_repeat_bars: bool = Field(default=True)
    measures: list[QuantizedMeasure] = Field(default_factory=list)


class JobStatus(str, Enum):
    """Asynchronous job lifecycle states."""

    QUEUED = "queued"
    SEPARATING = "separating"
    TRANSCRIBING = "transcribing"
    ENGRAVING = "engraving"
    DONE = "done"
    FAILED = "failed"


class ErrorCode(str, Enum):
    """Standardized application error codes."""

    INVALID_AUDIO_FORMAT = "INVALID_AUDIO_FORMAT"
    AUDIO_TOO_LONG = "AUDIO_TOO_LONG"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    ARTIFACT_NOT_READY = "ARTIFACT_NOT_READY"
    SEPARATION_FAILED = "SEPARATION_FAILED"
    BEAT_TRACKING_FAILED = "BEAT_TRACKING_FAILED"
    TRANSCRIPTION_FAILED = "TRANSCRIPTION_FAILED"
    ENGRAVING_FAILED = "ENGRAVING_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class AppError(BaseModel):
    """Structured error payload shared across pipeline and HTTP API."""

    code: ErrorCode
    message: str
    detail: str | None = None
    hint: str | None = None
    retryable: bool = False


class JobCreateOptions(BaseModel):
    """Optional parameters when creating a transcription job."""

    bpm: float | None = Field(default=None, gt=20.0, le=300.0)
    time_signature: TimeSignature | None = None
    quantize_resolution: QuantizeResolution = Field(
        default=QuantizeResolution.MIXED_16TH_TRIPLET
    )
    use_repeat_bars: bool = Field(default=True)


class RerenderRequest(BaseModel):
    """Parameters for re-quantizing and re-engraving an existing job."""

    bpm: float | None = Field(default=None, gt=20.0, le=300.0)
    time_signature: TimeSignature | None = None
    quantize_resolution: QuantizeResolution | None = None
    use_repeat_bars: bool | None = None


class JobState(BaseModel):
    """HTTP API representation of a job's status and metadata."""

    job_id: str
    status: JobStatus
    progress_pct: int = Field(..., ge=0, le=100)
    stage_message: str = Field(default="")
    filename: str = Field(default="")
    duration_sec: float | None = None
    detected_bpm: float | None = None
    detected_time_signature: TimeSignature | None = None
    applied_bpm: float | None = None
    applied_time_signature: TimeSignature | None = None
    quantize_resolution: QuantizeResolution = Field(
        default=QuantizeResolution.MIXED_16TH_TRIPLET
    )
    use_repeat_bars: bool = Field(default=True)
    error: AppError | None = None
    created_at: datetime
    updated_at: datetime


class EngravedOutputs(BaseModel):
    """Paths returned by Stage D2 engraving."""

    pdf_path: str
    midi_path: str
    musicxml_path: str
    engine_name: str = Field(default="lilypond")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("pdf_path", "midi_path", "musicxml_path")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("Output path must be non-empty")
        return v
