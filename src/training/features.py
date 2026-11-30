"""Log-mel spectrogram extraction and audio loading utilities for training & inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf


def _extract_training_cfg(train_cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(train_cfg, dict):
        return {}
    nested = train_cfg.get("training")
    if isinstance(nested, dict):
        return nested
    return train_cfg


def load_audio_mono(audio_path: Path | str, target_sr: int = 44100) -> tuple[np.ndarray, int]:
    """Load WAV/FLAC/MP3 audio as a float32 mono numpy array at `target_sr`."""
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    data: np.ndarray | None = None
    sr: int = target_sr
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        # Fallback to librosa / torchaudio for codecs not handled by libsndfile
        data, sr = librosa.load(str(path), sr=None, mono=False)

    if data is None or data.size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        # soundfile returns (samples, channels); librosa may return (channels, samples)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = np.mean(arr, axis=0, dtype=np.float32)
        else:
            arr = np.mean(arr, axis=1, dtype=np.float32)

    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if int(sr) != int(target_sr):
        arr = librosa.resample(arr, orig_sr=int(sr), target_sr=int(target_sr)).astype(np.float32)
        sr = int(target_sr)

    return arr, int(sr)


def compute_log_mel(audio_mono: np.ndarray, train_cfg: dict[str, Any]) -> np.ndarray:
    """Compute normalized `(T, n_mels)` float32 log-mel spectrogram.

    Reads `sample_rate`, `n_mels`, `n_fft`, `hop_length`, `fmin`, `fmax` from
    `train_cfg` (or `train_cfg["training"]` if a full config dict is passed).
    """
    cfg = _extract_training_cfg(train_cfg)
    sample_rate = int(cfg.get("sample_rate", 44100))
    n_mels = int(cfg.get("n_mels", 128))
    n_fft = int(cfg.get("n_fft", 2048))
    hop_length = int(cfg.get("hop_length", 441))
    fmin = float(cfg.get("fmin", 20.0))
    fmax = float(cfg.get("fmax", 16000.0))
    fmax = min(fmax, float(sample_rate) / 2.0)

    y = np.asarray(audio_mono, dtype=np.float32)
    if y.ndim > 1:
        if y.shape[0] <= 8 and y.shape[1] > y.shape[0]:
            y = np.mean(y, axis=0, dtype=np.float32)
        else:
            y = np.mean(y, axis=1, dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    if y.size == 0:
        raise ValueError("audio_mono is empty")

    # Pad very short segments so STFT produces at least one frame cleanly.
    if y.size < n_fft:
        y = np.pad(y, (0, n_fft - y.size), mode="constant")

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    log_mel = np.log(np.maximum(mel, 1e-6)).astype(np.float32)  # (n_mels, T)

    # Per-sample global standardization makes training & inference gain-invariant
    # while keeping silent clips near zero.
    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel))
    norm_mel = (log_mel - mean) / max(std, 1e-4)

    return norm_mel.T.astype(np.float32, copy=False)  # (T, n_mels)
