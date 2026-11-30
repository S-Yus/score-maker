"""Log-mel spectrogram extraction and audio loading utilities for training & inference."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch


def _extract_training_cfg(train_cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(train_cfg, dict):
        return {}
    nested = train_cfg.get("training")
    if isinstance(nested, dict):
        return nested
    return train_cfg


@functools.lru_cache(maxsize=16)
def _get_mel_basis(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> torch.Tensor:
    basis = librosa.filters.mel(
        sr=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
    ).astype(np.float32, copy=False)
    return torch.from_numpy(np.ascontiguousarray(basis))


@functools.lru_cache(maxsize=16)
def _get_hann_window(n_fft: int) -> torch.Tensor:
    return torch.hann_window(n_fft, periodic=True, dtype=torch.float32)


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

    Uses cached mel filterbanks + Hann window with `torch.stft` matching
    `librosa.feature.melspectrogram(..., power=2.0)` within `< 1e-4`.
    Reads `sample_rate`, `n_mels`, `n_fft`, `hop_length`, `fmin`, `fmax` from
    `train_cfg` (or `train_cfg["training"]` if a full config dict is passed).
    """
    cfg = _extract_training_cfg(train_cfg)
    sample_rate = int(cfg.get("sample_rate", 44100))
    n_mels = int(cfg.get("n_mels", 128))
    n_fft = int(cfg.get("n_fft", 2048))
    hop_length = int(cfg.get("hop_length", 441))
    fmin = float(cfg.get("fmin", 20.0))
    fmax = min(float(cfg.get("fmax", 16000.0)), float(sample_rate) / 2.0)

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

    mel_basis = _get_mel_basis(sample_rate, n_fft, n_mels, fmin, fmax)
    window = _get_hann_window(n_fft)

    y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    stft = torch.stft(
        y_t,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    mag_sq = stft.real.square() + stft.imag.square()
    mel = mel_basis @ mag_sq  # (n_mels, T)
    log_mel = torch.log(torch.clamp(mel, min=1e-6))

    # Per-sample global standardization makes training & inference gain-invariant
    # while keeping silent clips near zero (use float64 reduction to avoid drift).
    mean = float(log_mel.mean(dtype=torch.float64).item())
    std = max(float(log_mel.to(torch.float64).std(unbiased=False).item()), 1e-4)
    norm_mel = ((log_mel - mean) / std).transpose(0, 1).contiguous()

    return norm_mel.numpy().astype(np.float32, copy=False)  # (T, n_mels)
