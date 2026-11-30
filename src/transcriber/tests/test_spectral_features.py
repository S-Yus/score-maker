"""Unit tests for audio loading, velocity estimation, and spectral classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from contracts.models import DrumInstrument, ErrorCode
from contracts.pipeline import PipelineError
from src.transcriber.spectral_features import (
    classify_cymbal,
    classify_hihat,
    classify_hihat_or_ride,
    classify_tom,
    compute_track_peak_rms,
    estimate_velocity,
    extract_onset_features,
    load_mono_audio,
)


def _sine_burst(freq_hz: float, dur_sec: float = 0.25, sr: int = 44100, amp: float = 0.8) -> np.ndarray:
    t = np.arange(int(dur_sec * sr), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-t * 10.0)).astype(np.float32)


def test_load_mono_audio_stereo_downmix_and_resample(tmp_path: Path) -> None:
    sr_in = 22050
    t = np.linspace(0, 0.5, int(sr_in * 0.5), endpoint=False, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    wav_path = tmp_path / "stereo.wav"
    sf.write(str(wav_path), stereo, sr_in)

    y, sr_out = load_mono_audio(wav_path, target_sr=44100)
    assert sr_out == 44100
    assert y.ndim == 1
    assert abs(y.size - 22050) <= 10


def test_load_mono_audio_errors(tmp_path: Path) -> None:
    with pytest.raises(PipelineError) as exc_info:
        load_mono_audio(tmp_path / "missing.wav")
    assert exc_info.value.error.code == ErrorCode.TRANSCRIPTION_FAILED

    bad_file = tmp_path / "corrupt.wav"
    bad_file.write_bytes(b"not a wav")
    with pytest.raises(PipelineError) as exc_info2:
        load_mono_audio(bad_file)
    assert exc_info2.value.error.code == ErrorCode.TRANSCRIPTION_FAILED


def test_estimate_velocity_ordering() -> None:
    sr = 44100
    y = np.zeros(sr * 2, dtype=np.float32)
    y[int(0.2 * sr) : int(0.45 * sr)] = _sine_burst(100.0, 0.25, sr, amp=0.9)
    y[int(1.2 * sr) : int(1.45 * sr)] = _sine_burst(100.0, 0.25, sr, amp=0.15)
    peak_rms = compute_track_peak_rms(y, sr)

    v_loud = estimate_velocity(y, sr, 0.2, peak_rms)
    v_soft = estimate_velocity(y, sr, 1.2, peak_rms)
    assert 1 <= v_soft < v_loud <= 127


def test_classify_tom_pitches() -> None:
    sr = 44100
    for freq, expected in [
        (80.0, DrumInstrument.TOM_FLOOR),
        (140.0, DrumInstrument.TOM_LOW),
        (230.0, DrumInstrument.TOM_HIGH),
    ]:
        y = np.zeros(sr, dtype=np.float32)
        burst = _sine_burst(freq, 0.25, sr)
        y[int(0.1 * sr) : int(0.1 * sr) + burst.size] = burst
        feats = extract_onset_features(y, sr, 0.1)
        assert classify_tom(feats) == expected


def test_classify_hihat_open_vs_closed() -> None:
    sr = 44100
    rng = np.random.default_rng(7)
    # Closed: fast HF decay
    y_closed = np.zeros(sr, dtype=np.float32)
    t = np.arange(int(0.35 * sr), dtype=np.float32) / sr
    noise = rng.normal(0, 1, t.size).astype(np.float32)
    # Simple high-pass via diff
    hf_noise = np.diff(noise, prepend=0.0)
    y_closed[int(0.1 * sr) : int(0.1 * sr) + t.size] = hf_noise * np.exp(-t * 45.0)
    assert classify_hihat(extract_onset_features(y_closed, sr, 0.1)) == DrumInstrument.HIHAT_CLOSED

    # Open: slow HF decay
    y_open = np.zeros(sr, dtype=np.float32)
    y_open[int(0.1 * sr) : int(0.1 * sr) + t.size] = hf_noise * np.exp(-t * 4.0)
    assert classify_hihat(extract_onset_features(y_open, sr, 0.1)) == DrumInstrument.HIHAT_OPEN


def test_classify_cymbal_crash_vs_ride() -> None:
    # Broadband burst with long decay -> crash; tonal ping -> ride
    crash_feats = {
        "spectral_flatness_mid": 0.45,
        "hf_decay_ratio": 0.35,
        "vhigh_energy": 0.50,
        "high_energy": 0.60,
        "mid_energy": 0.30,
    }
    ride_feats = {
        "spectral_flatness_mid": 0.12,
        "hf_decay_ratio": 0.18,
        "vhigh_energy": 0.15,
        "high_energy": 0.25,
        "mid_energy": 0.55,
    }
    assert classify_cymbal(crash_feats) == DrumInstrument.CRASH
    assert classify_cymbal(ride_feats) == DrumInstrument.RIDE


def test_classify_hihat_or_ride_distinguishes_ride_and_snare_bleed() -> None:
    ride_feats = {
        "hf_decay_ratio": 0.90,
        "vhigh_energy": 0.90,
        "high_energy": 1.05,
        "mid_energy": 0.85,
        "total_rms": 0.25,
    }
    assert classify_hihat_or_ride(ride_feats, is_snare_coincident=False) == DrumInstrument.RIDE

    # Closed hi-hat with snare bleed (hf_decay=0.52 < 0.68) must stay hihat_closed, not hihat_open
    snare_hh_feats = {
        "hf_decay_ratio": 0.52,
        "vhigh_energy": 2.20,
        "high_energy": 4.20,
        "mid_energy": 3.50,
        "total_rms": 0.45,
    }
    assert classify_hihat_or_ride(snare_hh_feats, is_snare_coincident=True) == DrumInstrument.HIHAT_CLOSED
