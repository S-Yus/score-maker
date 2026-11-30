"""Audio loading, velocity estimation, and spectral sub-classification helpers."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from contracts.models import AppError, DrumInstrument, ErrorCode
from contracts.pipeline import PipelineError

DEFAULT_SAMPLE_RATE = 44100


def load_mono_audio(wav_path: Path, target_sr: int = DEFAULT_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load an audio file as a float32 mono array at target_sr.

    Raises:
        PipelineError: If the file does not exist, cannot be decoded, or is empty.
    """
    if not wav_path.exists() or not wav_path.is_file():
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message=f"Drum audio file not found: {wav_path}",
                hint="Ensure Stage A (separation) produced a valid WAV file.",
            )
        )

    try:
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    except Exception as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message=f"Failed to read audio file '{wav_path.name}': {exc}",
                detail=str(exc),
                hint="Provide a valid PCM WAV or FLAC audio file.",
            )
        ) from exc

    if data is None or data.size == 0:
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message=f"Audio file is empty: {wav_path.name}",
            )
        )

    if data.ndim > 1:
        data = np.mean(data, axis=1, dtype=np.float32)
    else:
        data = np.asarray(data, dtype=np.float32)

    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    if sr != target_sr:
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr

    return data, sr


def compute_track_peak_rms(y: np.ndarray, sr: int) -> float:
    """Compute a robust 99th-percentile short-window RMS for velocity normalization."""
    if y.size == 0:
        return 1e-6
    hop = max(1, int(0.02 * sr))
    win = max(1, int(0.05 * sr))
    if y.size < win:
        rms = float(np.sqrt(np.mean(y ** 2)))
        return max(rms, 1e-6)
    frames = librosa.util.frame(y, frame_length=win, hop_length=hop)
    rms_vals = np.sqrt(np.mean(frames ** 2, axis=0))
    peak = float(np.percentile(rms_vals, 99.0))
    return max(peak, 1e-6)


def estimate_velocity(
    y: np.ndarray,
    sr: int,
    onset_sec: float,
    track_peak_rms: float,
) -> int:
    """Estimate MIDI-style velocity (0-127) from local onset RMS energy."""
    start = max(0, int((onset_sec - 0.005) * sr))
    end = min(y.size, int((onset_sec + 0.045) * sr))
    if end <= start:
        return 64
    segment = y[start:end]
    rms = float(np.sqrt(np.mean(segment ** 2)))
    if rms < 1e-6:
        return 1
    ratio = min(1.5, rms / max(track_peak_rms, 1e-6))
    # Gentle compression curve so ghost notes stay ~25-45 and accents hit ~110-127
    norm = min(1.0, (ratio / 1.15) ** 0.48)
    velocity = int(round(18 + norm * (127 - 18)))
    return max(1, min(127, velocity))


def extract_onset_features(y: np.ndarray, sr: int, onset_sec: float) -> dict[str, float]:
    """Extract spectral and temporal decay features around an onset timestamp."""
    n_fft = 2048
    start = max(0, int((onset_sec - 0.005) * sr))
    attack_end = min(y.size, int((onset_sec + 0.060) * sr))
    decay_start = min(y.size, int((onset_sec + 0.090) * sr))
    decay_end = min(y.size, int((onset_sec + 0.280) * sr))

    attack = y[start:attack_end]
    if attack.size < 64:
        return {
            "sub_energy": 0.0,
            "tom_floor_energy": 0.0,
            "tom_low_energy": 0.0,
            "tom_high_energy": 0.0,
            "low_mid_centroid": 140.0,
            "mid_energy": 0.0,
            "high_energy": 0.0,
            "vhigh_energy": 0.0,
            "hf_decay_ratio": 0.0,
            "spectral_flatness_mid": 0.5,
            "total_rms": 0.0,
        }

    if attack.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[: attack.size] = attack * np.hanning(attack.size).astype(np.float32)
    else:
        padded = attack[:n_fft] * np.hanning(n_fft).astype(np.float32)

    spec = np.abs(np.fft.rfft(padded))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    power = spec ** 2

    def band_energy(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            return 0.0
        return float(np.sqrt(np.mean(power[mask])))

    sub_energy = band_energy(35.0, 120.0)
    tom_floor_energy = band_energy(55.0, 112.0)
    tom_low_energy = band_energy(112.0, 175.0)
    tom_high_energy = band_energy(175.0, 340.0)
    mid_energy = band_energy(350.0, 2500.0)
    high_energy = band_energy(2500.0, 7500.0)
    vhigh_energy = band_energy(7500.0, 16000.0)

    # Weighted spectral centroid in the tom fundamental region (55-360 Hz)
    tom_mask = (freqs >= 55.0) & (freqs <= 360.0)
    tom_pow = power[tom_mask]
    tom_sum = float(np.sum(tom_pow))
    if tom_sum > 1e-12:
        low_mid_centroid = float(np.sum(freqs[tom_mask] * tom_pow) / tom_sum)
    else:
        low_mid_centroid = 140.0

    # Spectral flatness in 500-5000 Hz (distinguishes tonal ride bell from noisy crash)
    flat_mask = (freqs >= 500.0) & (freqs <= 5000.0)
    flat_spec = spec[flat_mask] + 1e-10
    geo_mean = float(np.exp(np.mean(np.log(flat_spec))))
    arith_mean = float(np.mean(flat_spec))
    spectral_flatness_mid = geo_mean / max(arith_mean, 1e-10)

    # High-frequency decay ratio using matched-length windowed segments
    # (+0.055s..+0.100s vs 0.0s..+0.045s) so fast 16th-note grooves don't overlap.
    hf_decay_ratio = 0.0
    att_win_end = min(y.size, int((onset_sec + 0.045) * sr))
    dec_win_start = min(y.size, int((onset_sec + 0.055) * sr))
    dec_win_end = min(y.size, int((onset_sec + 0.100) * sr))
    if dec_win_end - dec_win_start >= 256 and att_win_end - start >= 256:
        att_seg = y[start:att_win_end]
        dec_seg = y[dec_win_start:dec_win_end]
        att_w = att_seg * np.hanning(att_seg.size).astype(np.float32)
        dec_w = dec_seg * np.hanning(dec_seg.size).astype(np.float32)
        att_fft = np.abs(np.fft.rfft(att_w, n=n_fft))
        dec_fft = np.abs(np.fft.rfft(dec_w, n=n_fft))
        hf_mask = (freqs >= 6500.0) & (freqs <= 16000.0)
        att_hf = float(np.sqrt(np.mean(att_fft[hf_mask] ** 2))) if np.any(hf_mask) else 0.0
        dec_hf = float(np.sqrt(np.mean(dec_fft[hf_mask] ** 2))) if np.any(hf_mask) else 0.0
        if att_hf > 1e-8:
            hf_decay_ratio = dec_hf / att_hf

    total_rms = float(np.sqrt(np.mean(attack ** 2)))

    return {
        "sub_energy": sub_energy,
        "tom_floor_energy": tom_floor_energy,
        "tom_low_energy": tom_low_energy,
        "tom_high_energy": tom_high_energy,
        "low_mid_centroid": low_mid_centroid,
        "mid_energy": mid_energy,
        "high_energy": high_energy,
        "vhigh_energy": vhigh_energy,
        "hf_decay_ratio": hf_decay_ratio,
        "spectral_flatness_mid": spectral_flatness_mid,
        "total_rms": total_rms,
    }


def classify_hihat(features: dict[str, float], is_snare_coincident: bool = False) -> DrumInstrument:
    """Sub-classify a hi-hat onset into closed, open, or pedal."""
    hf_decay = features["hf_decay_ratio"]
    vhigh = features["vhigh_energy"]
    high = features["high_energy"]
    mid = features["mid_energy"]

    # Require strong >6.5 kHz sustain; raise bar when snare rings at the same onset.
    open_thresh = 0.68 if is_snare_coincident else 0.42
    if hf_decay >= open_thresh:
        return DrumInstrument.HIHAT_OPEN

    hf_ratio = vhigh / max(mid + high + vhigh, 1e-8)
    if hf_decay < 0.14 and hf_ratio < 0.22 and features["total_rms"] < 0.18:
        return DrumInstrument.HIHAT_PEDAL

    return DrumInstrument.HIHAT_CLOSED


def classify_hihat_or_ride(
    features: dict[str, float],
    is_snare_coincident: bool = False,
) -> DrumInstrument:
    """Distinguish ride cymbal from hi-hat when neural hi-hat channel fires on rides."""
    vhigh = features["vhigh_energy"]
    high = features["high_energy"]
    mid = features["mid_energy"]
    hf_decay = features["hf_decay_ratio"]

    vhigh_to_high = vhigh / max(high, 1e-8)
    mid_to_vhigh = mid / max(vhigh, 1e-8)

    if not is_snare_coincident and vhigh_to_high < 1.12 and hf_decay >= 0.45 and mid_to_vhigh >= 0.45:
        return DrumInstrument.RIDE

    return classify_hihat(features, is_snare_coincident=is_snare_coincident)


def classify_tom(features: dict[str, float]) -> DrumInstrument:
    """Sub-classify a tom onset into tom_high, tom_low, or tom_floor."""
    e_floor = features["tom_floor_energy"]
    e_low = features["tom_low_energy"]
    e_high = features["tom_high_energy"]
    centroid = features["low_mid_centroid"]

    # Combine band dominance with low-mid centroid
    if centroid < 112.0 or (e_floor > e_low * 1.15 and e_floor > e_high * 1.25):
        return DrumInstrument.TOM_FLOOR
    if centroid >= 172.0 or (e_high > e_low * 1.15 and e_high > e_floor * 1.25):
        return DrumInstrument.TOM_HIGH
    return DrumInstrument.TOM_LOW


def classify_cymbal(features: dict[str, float]) -> DrumInstrument:
    """Sub-classify a cymbal onset into crash or ride."""
    flatness = features["spectral_flatness_mid"]
    hf_decay = features["hf_decay_ratio"]
    vhigh = features["vhigh_energy"]
    high = features["high_energy"]
    mid = features["mid_energy"]

    # Crash has stronger broadband wash + higher spectral flatness in mid/high
    crash_score = 0.0
    if flatness > 0.30:
        crash_score += 1.0
    if hf_decay > 0.26:
        crash_score += 0.8
    if (high + vhigh) > 1.35 * max(mid, 1e-8):
        crash_score += 0.7

    if crash_score >= 1.5:
        return DrumInstrument.CRASH
    return DrumInstrument.RIDE
