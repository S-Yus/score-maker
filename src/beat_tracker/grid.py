"""Beat grid post-processing, time signature inference, and override alignment."""

from __future__ import annotations

import numpy as np

from contracts.models import TimeSignature


def _beats_per_bar_for_grid(
    time_signature: TimeSignature,
    bpm: float,
    beats_sec: np.ndarray | None = None,
    raw_downbeats_sec: np.ndarray | None = None,
) -> int:
    """Return the number of tracked beats per measure for a given time signature."""
    if time_signature == TimeSignature.FOUR_FOUR:
        return 4
    if time_signature == TimeSignature.THREE_FOUR:
        return 3
    if time_signature == TimeSignature.SIX_EIGHT:
        if (
            beats_sec is not None
            and raw_downbeats_sec is not None
            and len(beats_sec) >= 4
            and len(raw_downbeats_sec) >= 2
        ):
            counts = _count_beats_per_downbeat(beats_sec, raw_downbeats_sec)
            if counts:
                med = float(np.median(counts))
                if med <= 2.5:
                    return 2
                if med >= 4.5:
                    return 6
        return 2 if bpm < 105.0 else 6
    return 4


def _count_beats_per_downbeat(
    beats_sec: np.ndarray,
    downbeats_sec: np.ndarray,
) -> list[int]:
    """Count how many beats fall within each consecutive downbeat interval."""
    if len(beats_sec) < 2 or len(downbeats_sec) < 2:
        return []
    ibis = np.diff(beats_sec)
    tol = 0.35 * float(np.median(ibis)) if len(ibis) > 0 else 0.08
    counts: list[int] = []
    for start, end in zip(downbeats_sec[:-1], downbeats_sec[1:]):
        if end <= start:
            continue
        c = int(np.sum((beats_sec >= start - tol) & (beats_sec < end - tol)))
        if 1 <= c <= 12:
            counts.append(c)
    return counts


def normalize_bpm_for_time_signature(
    beats_sec: np.ndarray,
    raw_downbeats_sec: np.ndarray,
    time_signature: TimeSignature,
    min_bpm: float = 50.0,
    max_bpm: float = 220.0,
) -> float:
    """Compute primary quarter-note BPM from beat timestamps and time signature.

    For 6/8, if the tracker outputs ~6 eighth-note beats per measure, convert
    eighth-note rate to quarter-note BPM (eighth_note_bpm / 2.0). If it outputs
    ~2 dotted-quarter beats per measure, convert via dotted_quarter_bpm * 1.5.
    """
    if len(beats_sec) < 2:
        return float(np.clip(120.0, min_bpm, max_bpm))
    ibis = np.diff(beats_sec)
    ibis = ibis[ibis > 0.05]
    if len(ibis) == 0:
        return float(np.clip(120.0, min_bpm, max_bpm))

    raw_beat_bpm = 60.0 / float(np.median(ibis))
    if time_signature == TimeSignature.SIX_EIGHT:
        bpb = _beats_per_bar_for_grid(
            TimeSignature.SIX_EIGHT,
            raw_beat_bpm,
            beats_sec,
            raw_downbeats_sec,
        )
        if bpb == 6:
            bpm = raw_beat_bpm / 2.0
        elif bpb == 2:
            bpm = raw_beat_bpm * 1.5
        else:
            bpm = raw_beat_bpm
    else:
        bpm = raw_beat_bpm

    while bpm < min_bpm and bpm * 2.0 <= max_bpm:
        bpm *= 2.0
    while bpm > max_bpm and bpm * 0.5 >= min_bpm:
        bpm *= 0.5
    return float(np.clip(bpm, 20.1, 300.0))


def estimate_bpm_from_beats(
    beats_sec: np.ndarray,
    min_bpm: float = 50.0,
    max_bpm: float = 220.0,
) -> float:
    """Estimate primary BPM from beat timestamps, folding octave errors into [min_bpm, max_bpm]."""
    if len(beats_sec) < 2:
        return float(np.clip(120.0, min_bpm, max_bpm))
    ibis = np.diff(beats_sec)
    ibis = ibis[ibis > 0.05]
    if len(ibis) == 0:
        return float(np.clip(120.0, min_bpm, max_bpm))
    median_ibi = float(np.median(ibis))
    bpm = 60.0 / median_ibi
    while bpm < min_bpm and bpm * 2.0 <= max_bpm:
        bpm *= 2.0
    while bpm > max_bpm and bpm * 0.5 >= min_bpm:
        bpm *= 0.5
    return float(np.clip(bpm, 20.1, 300.0))


def infer_time_signature(
    beats_sec: np.ndarray,
    raw_downbeats_sec: np.ndarray,
    default_ts: TimeSignature = TimeSignature.FOUR_FOUR,
) -> TimeSignature:
    """Infer 4/4, 3/4, or 6/8 from beat and downbeat timestamps."""
    counts = _count_beats_per_downbeat(beats_sec, raw_downbeats_sec)
    if not counts:
        return default_ts

    values, freqs = np.unique(counts, return_counts=True)
    mode_count = int(values[int(np.argmax(freqs))])

    if mode_count == 4:
        return TimeSignature.FOUR_FOUR
    if mode_count == 3:
        return TimeSignature.THREE_FOUR
    if mode_count == 6:
        return TimeSignature.SIX_EIGHT
    if mode_count == 2:
        # Could be 6/8 (dotted-quarter pulse) or 4/4 with half-bar downbeat confusion.
        return TimeSignature.SIX_EIGHT if default_ts == TimeSignature.SIX_EIGHT else TimeSignature.FOUR_FOUR
    return default_ts


def regularize_downbeats(
    beats_sec: np.ndarray,
    raw_downbeats_sec: np.ndarray,
    time_signature: TimeSignature,
    bpm: float,
) -> np.ndarray:
    """Select consistent downbeats from beats_sec aligned to raw_downbeats_sec."""
    if len(beats_sec) == 0:
        return np.array([], dtype=np.float64)

    bpb = _beats_per_bar_for_grid(time_signature, bpm, beats_sec, raw_downbeats_sec)
    if len(beats_sec) <= bpb:
        return np.array([float(beats_sec[0])], dtype=np.float64)

    if len(raw_downbeats_sec) == 0:
        return beats_sec[0::bpb]

    ibis = np.diff(beats_sec)
    tol = 0.35 * float(np.median(ibis)) if len(ibis) > 0 else 0.08

    best_phase = 0
    best_score = -1.0
    for phase in range(bpb):
        candidates = beats_sec[phase::bpb]
        if len(candidates) == 0:
            continue
        diffs = np.abs(candidates[:, None] - raw_downbeats_sec[None, :])
        matches = np.sum(np.min(diffs, axis=1) <= tol)
        # Small tie-breaker favoring phase 0 when scores are equal
        score = float(matches) - 1e-3 * phase
        if score > best_score:
            best_score = score
            best_phase = phase

    return beats_sec[best_phase::bpb]


def _align_phase_offset(
    ibi: float,
    detected_beats_sec: np.ndarray | None,
) -> float:
    """Find optimal start offset t0 in [0, ibi) aligning a regular grid to detected beats."""
    if detected_beats_sec is None or len(detected_beats_sec) == 0:
        return 0.0
    phases = np.mod(detected_beats_sec, ibi)
    # Circular mean on [0, ibi)
    angles = 2.0 * np.pi * phases / ibi
    mean_angle = float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
    if mean_angle < 0.0:
        mean_angle += 2.0 * np.pi
    t0 = (mean_angle / (2.0 * np.pi)) * ibi
    return float(t0 % ibi)


def synthesize_overridden_grid(
    duration_sec: float,
    target_bpm: float,
    detected_beats_sec: np.ndarray | None,
    raw_downbeats_sec: np.ndarray | None,
    time_signature: TimeSignature,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a beat grid at target_bpm (quarter-note BPM) aligned to detected audio beats."""
    if time_signature == TimeSignature.SIX_EIGHT:
        # Quarter-note BPM -> 6 eighth-note beats per bar (spacing = quarter_ibi / 2)
        # unless detected beats are clearly dotted-quarter pulse (spacing = quarter_ibi * 1.5).
        raw_db = raw_downbeats_sec if raw_downbeats_sec is not None else np.array([], dtype=np.float64)
        bpb = _beats_per_bar_for_grid(time_signature, target_bpm, detected_beats_sec, raw_db)
        if bpb == 2:
            ibi = (60.0 / float(target_bpm)) * 1.5
        else:
            ibi = (60.0 / float(target_bpm)) / 2.0
    else:
        ibi = 60.0 / float(target_bpm)
    t0 = _align_phase_offset(ibi, detected_beats_sec)
    if duration_sec <= 0.0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    beats = np.arange(t0, max(duration_sec, t0 + 1e-6), ibi, dtype=np.float64)
    beats = beats[beats < duration_sec]
    if len(beats) == 0:
        beats = np.array([0.0], dtype=np.float64)

    raw_db = raw_downbeats_sec if raw_downbeats_sec is not None else np.array([], dtype=np.float64)
    downbeats = regularize_downbeats(beats, raw_db, time_signature, target_bpm)
    return beats, downbeats


def regularize_constant_tempo(
    beats_sec: np.ndarray,
    raw_downbeats_sec: np.ndarray,
    bpm: float,
    duration_sec: float,
    time_signature: TimeSignature,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth a variable beat sequence to a constant-tempo grid when allow_tempo_curve=False."""
    return synthesize_overridden_grid(
        duration_sec=duration_sec,
        target_bpm=bpm,
        detected_beats_sec=beats_sec,
        raw_downbeats_sec=raw_downbeats_sec,
        time_signature=time_signature,
    )
