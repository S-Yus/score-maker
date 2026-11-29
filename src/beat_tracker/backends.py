"""Beat tracking backends (Beat This! and librosa) and audio loading helpers."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from contracts.models import AppError, ErrorCode
from contracts.pipeline import PipelineError
from src.beat_tracker.grid import estimate_bpm_from_beats

_BEAT_THIS_CACHE: dict[tuple[str, str], Any] = {}


@dataclass(frozen=True)
class BackendResult:
    """Raw beat/downbeat tracking output from a backend."""

    beats_sec: np.ndarray
    downbeats_sec: np.ndarray
    bpm: float
    duration_sec: float
    tracker_name: str


def _is_module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def select_backend(requested: str) -> str:
    """Resolve the beat tracking backend name from config."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if _is_module_available("beat_this"):
            return "beat_this"
        if _is_module_available("librosa"):
            return "librosa"
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message="No beat tracking backend is installed.",
                detail="Neither beat_this nor librosa could be imported.",
                hint="Install beat-this or librosa into the Python environment.",
            )
        )
    if req == "beat_this":
        if not _is_module_available("beat_this"):
            raise PipelineError(
                AppError(
                    code=ErrorCode.BEAT_TRACKING_FAILED,
                    message="Requested beat_this backend is not installed.",
                    hint="Install beat-this or set beat_tracking.backend to 'auto' or 'librosa'.",
                )
            )
        return "beat_this"
    if req == "librosa":
        if not _is_module_available("librosa"):
            raise PipelineError(
                AppError(
                    code=ErrorCode.BEAT_TRACKING_FAILED,
                    message="Requested librosa backend is not installed.",
                    hint="Install librosa or set beat_tracking.backend to 'auto'.",
                )
            )
        return "librosa"
    if req == "madmom":
        if not _is_module_available("madmom"):
            raise PipelineError(
                AppError(
                    code=ErrorCode.BEAT_TRACKING_FAILED,
                    message="Requested madmom backend is not available on this environment.",
                    detail="madmom 0.16.1 is incompatible with Python 3.11 / NumPy 2.x without Cython/source patches.",
                    hint="Use 'auto' or 'beat_this' in config['beat_tracking']['backend'].",
                )
            )
        return "madmom"

    raise PipelineError(
        AppError(
            code=ErrorCode.BEAT_TRACKING_FAILED,
            message=f"Unknown beat tracking backend: {requested!r}",
            hint="Valid backends are: auto, beat_this, librosa, madmom.",
        )
    )


def load_audio_mono(audio_path: Path, target_sr: int = 22050) -> tuple[np.ndarray, int, float]:
    """Load audio as mono float32 array and return (samples, sample_rate, duration_sec)."""
    if not audio_path.exists():
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message=f"Input audio file not found: {audio_path}",
                retryable=False,
            )
        )
    if not audio_path.is_file():
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message=f"Input audio path is not a file: {audio_path}",
                retryable=False,
            )
        )

    try:
        info = sf.info(str(audio_path))
        y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = np.mean(y, axis=1)
        duration_sec = float(info.duration) if info.duration > 0 else float(len(y) / max(sr, 1))
        if len(y) == 0:
            raise ValueError("Audio file contains 0 samples.")
        return y.astype(np.float32, copy=False), int(sr), duration_sec
    except Exception as sf_exc:
        # Fallback to librosa/audioread/torchaudio for MP3 or other compressed formats
        try:
            import librosa

            y, sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
            if len(y) == 0:
                raise ValueError("Audio file contains 0 samples.")
            duration_sec = float(len(y) / sr)
            return y.astype(np.float32, copy=False), int(sr), duration_sec
        except Exception as lb_exc:
            raise PipelineError(
                AppError(
                    code=ErrorCode.BEAT_TRACKING_FAILED,
                    message=f"Failed to decode audio file: {audio_path.name}",
                    detail=f"soundfile={sf_exc}; librosa={lb_exc}",
                    hint="Ensure the file is a valid WAV, FLAC, or MP3 audio file.",
                    retryable=False,
                )
            ) from lb_exc


def _get_beat_this_predictor(checkpoint: str = "final0", device: str = "cpu") -> Any:
    key = (checkpoint, device)
    if key not in _BEAT_THIS_CACHE:
        from beat_this.inference import File2Beats

        _BEAT_THIS_CACHE[key] = File2Beats(
            checkpoint_path=checkpoint,
            device=device,
            float16=False,
            dbn=False,
        )
    return _BEAT_THIS_CACHE[key]


def run_beat_this(
    audio_path: Path,
    min_bpm: float,
    max_bpm: float,
    duration_sec: float,
) -> BackendResult:
    """Run CPJKU Beat This! on CPU and return raw beats, downbeats, and BPM."""
    try:
        predictor = _get_beat_this_predictor(checkpoint="final0", device="cpu")
        beats, downbeats = predictor(str(audio_path))
        beats_arr = np.asarray(beats, dtype=np.float64)
        downbeats_arr = np.asarray(downbeats, dtype=np.float64)
        beats_arr = beats_arr[(beats_arr >= 0.0) & (beats_arr <= duration_sec + 0.05)]
        downbeats_arr = downbeats_arr[(downbeats_arr >= 0.0) & (downbeats_arr <= duration_sec + 0.05)]
        bpm = estimate_bpm_from_beats(beats_arr, min_bpm=min_bpm, max_bpm=max_bpm)
        return BackendResult(
            beats_sec=beats_arr,
            downbeats_sec=downbeats_arr,
            bpm=bpm,
            duration_sec=duration_sec,
            tracker_name="beat_this",
        )
    except PipelineError:
        raise
    except Exception as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message="Beat This! inference failed.",
                detail=str(exc),
                retryable=False,
            )
        ) from exc


def run_librosa(
    y: np.ndarray,
    sr: int,
    min_bpm: float,
    max_bpm: float,
    duration_sec: float,
) -> BackendResult:
    """Run librosa dynamic-programming beat tracker and onset-based downbeat heuristic."""
    try:
        import librosa

        if sr != 22050:
            y_proc = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr_proc = 22050
        else:
            y_proc = y
            sr_proc = sr

        onset_env = librosa.onset.onset_strength(y=y_proc, sr=sr_proc)
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr_proc,
            units="frames",
        )
        beats_arr = librosa.frames_to_time(beat_frames, sr=sr_proc).astype(np.float64)
        tempo_val = float(np.atleast_1d(tempo)[0]) if tempo is not None else 120.0
        if len(beats_arr) >= 2:
            bpm = estimate_bpm_from_beats(beats_arr, min_bpm=min_bpm, max_bpm=max_bpm)
        else:
            bpm = float(np.clip(tempo_val, min_bpm, max_bpm))

        # Estimate candidate downbeats from onset strength at beat frames
        downbeats_arr = np.array([], dtype=np.float64)
        if len(beat_frames) >= 4:
            strengths = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
            # Pick phase in 0..3 with highest mean onset strength
            scores = [float(np.mean(strengths[p::4])) for p in range(4)]
            best_p = int(np.argmax(scores))
            downbeats_arr = beats_arr[best_p::4]
        elif len(beats_arr) > 0:
            downbeats_arr = beats_arr[:1]

        return BackendResult(
            beats_sec=beats_arr,
            downbeats_sec=downbeats_arr,
            bpm=bpm,
            duration_sec=duration_sec,
            tracker_name="librosa",
        )
    except Exception as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.BEAT_TRACKING_FAILED,
                message="librosa beat tracking failed.",
                detail=str(exc),
                retryable=False,
            )
        ) from exc
