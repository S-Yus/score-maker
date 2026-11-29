"""Audio I/O utilities for loading MP3/WAV/FLAC and writing WAV without requiring system ffmpeg."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from contracts.models import AppError, ErrorCode
from contracts.pipeline import PipelineError

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3"}


def _raise_sep_error(message: str, detail: str | None = None, hint: str | None = None) -> None:
    raise PipelineError(
        AppError(
            code=ErrorCode.SEPARATION_FAILED,
            message=message,
            detail=detail,
            hint=hint,
            retryable=False,
        )
    )


def load_audio(input_path: Path, target_sample_rate: int, target_channels: int = 2) -> tuple[torch.Tensor, int]:
    """Load an audio file (.wav, .flac, .mp3) as a float32 tensor of shape (channels, samples).

    Uses soundfile (bundled libsndfile with FLAC/MP3/WAV support) first, falling back to
    torchaudio if needed. Resamples to target_sample_rate and adapts channel count.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        _raise_sep_error(
            f"Input audio file not found: {input_path}",
            hint="Verify the uploaded audio path exists.",
        )

    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        _raise_sep_error(
            f"Unsupported audio format: {ext or '<none>'}",
            detail=f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}",
            hint="Convert the audio to .wav, .flac, or .mp3.",
        )

    waveform: torch.Tensor | None = None
    src_sr: int = 0

    try:
        data, src_sr = sf.read(str(input_path), dtype="float32", always_2d=True)
        # data shape: (samples, channels) -> (channels, samples)
        waveform = torch.from_numpy(np.ascontiguousarray(data.T))
    except Exception as sf_exc:
        try:
            waveform, src_sr = torchaudio.load(str(input_path))
            waveform = waveform.to(dtype=torch.float32)
        except Exception as ta_exc:
            _raise_sep_error(
                f"Failed to decode audio file: {input_path.name}",
                detail=f"soundfile error: {sf_exc}; torchaudio error: {ta_exc}",
                hint="Ensure the file is a valid, uncorrupted WAV, FLAC, or MP3.",
            )

    if waveform is None or waveform.numel() == 0 or waveform.shape[-1] == 0:
        _raise_sep_error(
            f"Input audio file is empty: {input_path.name}",
            hint="Provide a non-empty audio file.",
        )

    if src_sr <= 0:
        _raise_sep_error(f"Invalid sample rate ({src_sr}) in audio file: {input_path.name}")

    waveform = adapt_channels(waveform, target_channels)

    if src_sr != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, orig_freq=src_sr, new_freq=target_sample_rate)

    return waveform, target_sample_rate


def adapt_channels(waveform: torch.Tensor, target_channels: int) -> torch.Tensor:
    """Convert (C, T) tensor to target_channels."""
    c, _ = waveform.shape
    if c == target_channels:
        return waveform
    if c == 1 and target_channels == 2:
        return waveform.repeat(2, 1)
    if target_channels == 1:
        return waveform.mean(dim=0, keepdim=True)
    if c > target_channels:
        return waveform[:target_channels, :]
    # Pad extra channels by repeating mean
    mean_ch = waveform.mean(dim=0, keepdim=True)
    extra = mean_ch.repeat(target_channels - c, 1)
    return torch.cat([waveform, extra], dim=0)


def save_wav(waveform: torch.Tensor, output_path: Path, sample_rate: int) -> Path:
    """Write a float32 tensor of shape (channels, samples) to a 16-bit PCM WAV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    audio_np = waveform.detach().cpu().to(torch.float32).numpy()
    if audio_np.ndim == 1:
        audio_np = audio_np[np.newaxis, :]
    # Peak-clip to [-1.0, 1.0] to prevent int16 wraparound
    audio_np = np.clip(audio_np, -1.0, 1.0)
    # soundfile expects (samples, channels)
    sf.write(str(output_path), audio_np.T, samplerate=sample_rate, subtype="PCM_16", format="WAV")
    return output_path
