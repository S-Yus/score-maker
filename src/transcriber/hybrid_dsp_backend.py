"""Calibrated multi-band DSP onset + spectral drum transcription backend."""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np
import scipy.signal

from contracts.models import DrumEvent, DrumInstrument
from src.transcriber.spectral_features import (
    classify_cymbal,
    classify_hihat,
    classify_tom,
    compute_track_peak_rms,
    estimate_velocity,
    extract_onset_features,
)

# Multi-band frequency ranges (Hz)
BANDS: dict[str, tuple[float, float]] = {
    "kick": (35.0, 115.0),
    "tom": (115.0, 320.0),
    "snare": (180.0, 4500.0),
    "hihat": (6500.0, 16000.0),
    "cymbal": (2500.0, 12000.0),
}


def _band_onset_envelope(
    S: np.ndarray,
    freqs: np.ndarray,
    f_lo: float,
    f_hi: float,
) -> np.ndarray:
    """Compute half-wave rectified spectral flux in [f_lo, f_hi]."""
    mask = (freqs >= f_lo) & (freqs < f_hi)
    if not np.any(mask):
        return np.zeros(S.shape[1], dtype=np.float32)
    band_mag = np.log1p(10.0 * S[mask, :])
    diff = np.diff(band_mag, axis=1, prepend=band_mag[:, :1])
    flux = np.maximum(0.0, diff).mean(axis=0)
    max_val = float(np.max(flux))
    if max_val > 1e-8:
        flux = flux / max_val
    return flux.astype(np.float32)


def transcribe_with_hybrid_dsp(
    y: np.ndarray,
    sr: int,
    config: dict[str, Any],  # noqa: ARG001
) -> tuple[list[DrumEvent], str]:
    """Transcribe drum audio using multi-band spectral flux and spectral classification."""
    hop_length = 256
    n_fft = 2048
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    track_peak_rms = compute_track_peak_rms(y, sr)

    min_dist_frames = max(1, int(round(0.040 * sr / hop_length)))
    raw_events: list[DrumEvent] = []

    for band_name, (f_lo, f_hi) in BANDS.items():
        env = _band_onset_envelope(S, freqs, f_lo, f_hi)
        if env.size < 3:
            continue
        peaks, props = scipy.signal.find_peaks(
            env,
            height=0.14,
            prominence=0.08,
            distance=min_dist_frames,
        )
        heights = props.get("peak_heights", np.zeros(len(peaks), dtype=np.float32))

        for idx, peak_frame in enumerate(peaks):
            t_sec = float(librosa.frames_to_time(peak_frame, sr=sr, hop_length=hop_length))
            strength = float(heights[idx])
            feats = extract_onset_features(y, sr, t_sec)
            vel = estimate_velocity(y, sr, t_sec, track_peak_rms)

            if band_name == "kick":
                # Verify sub-bass dominance over mid/high to reject tom/snare bleed
                sub_ratio = feats["sub_energy"] / max(
                    feats["sub_energy"] + feats["mid_energy"], 1e-8
                )
                if sub_ratio < 0.38:
                    continue
                inst = DrumInstrument.KICK
                conf = min(1.0, 0.55 * strength + 0.45 * sub_ratio)

            elif band_name == "snare":
                # Snare has strong mid+high wire snap and is not pure sub-kick
                if feats["sub_energy"] > 2.2 * max(feats["mid_energy"], 1e-8):
                    continue
                if feats["vhigh_energy"] > 2.0 * max(feats["mid_energy"], 1e-8):
                    continue
                inst = DrumInstrument.SNARE
                snap_ratio = (feats["mid_energy"] + feats["high_energy"]) / max(
                    feats["total_rms"] * 10.0, 1e-8
                )
                conf = min(1.0, 0.65 * strength + 0.35 * min(1.0, snap_ratio))

            elif band_name == "tom":
                tom_e = feats["tom_floor_energy"] + feats["tom_low_energy"] + feats["tom_high_energy"]
                if feats["sub_energy"] > 1.5 * max(tom_e, 1e-8):
                    continue
                if feats["high_energy"] > 1.2 * max(tom_e, 1e-8):
                    continue
                inst = classify_tom(feats)
                conf = min(1.0, 0.70 * strength)

            elif band_name == "hihat":
                inst = classify_hihat(feats)
                conf = min(1.0, 0.80 * strength + 0.10)

            else:  # cymbal
                if feats["hf_decay_ratio"] < 0.22:
                    continue
                if feats["vhigh_energy"] < 0.5 * max(feats["mid_energy"], 1e-8):
                    continue
                inst = classify_cymbal(feats)
                conf = min(1.0, 0.70 * strength)

            raw_events.append(
                DrumEvent(
                    time_sec=round(t_sec, 4),
                    instrument=inst,
                    velocity=vel,
                    confidence=round(float(conf), 4),
                )
            )

    return raw_events, "hybrid-dsp-multiband"
