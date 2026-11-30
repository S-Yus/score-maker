"""Unit tests for Stage C post-processing."""

from __future__ import annotations

from contracts.models import DrumEvent, DrumInstrument
from src.transcriber.postprocess import postprocess_events


def _ev(t: float, inst: DrumInstrument, conf: float, vel: int = 90) -> DrumEvent:
    return DrumEvent(time_sec=t, instrument=inst, velocity=vel, confidence=conf)


def test_per_instrument_thresholds() -> None:
    cfg = {
        "transcription": {
            "onset_dedup_window_ms": 35.0,
            "crash_kick_coincidence_window_ms": 45.0,
            "thresholds": {
                "kick": 0.50,
                "snare": 0.35,
                "hihat_closed": 0.25,
            },
        }
    }
    raw = [
        _ev(0.10, DrumInstrument.KICK, 0.45),  # below 0.50 -> dropped
        _ev(0.50, DrumInstrument.KICK, 0.55),  # kept
        _ev(0.60, DrumInstrument.SNARE, 0.36),  # kept
        _ev(0.70, DrumInstrument.HIHAT_CLOSED, 0.28),  # kept
    ]
    out = postprocess_events(raw, cfg)
    assert [(e.time_sec, e.instrument) for e in out] == [
        (0.50, DrumInstrument.KICK),
        (0.60, DrumInstrument.SNARE),
        (0.70, DrumInstrument.HIHAT_CLOSED),
    ]


def test_onset_deduplication_same_instrument_only() -> None:
    cfg = {
        "transcription": {
            "onset_dedup_window_ms": 35.0,
            "crash_kick_coincidence_window_ms": 45.0,
            "thresholds": {"kick": 0.30, "snare": 0.30},
        }
    }
    raw = [
        _ev(1.000, DrumInstrument.KICK, 0.60),
        _ev(1.020, DrumInstrument.KICK, 0.85),  # within 35ms -> wins
        _ev(1.025, DrumInstrument.SNARE, 0.70),  # different instrument -> preserved
        _ev(1.100, DrumInstrument.KICK, 0.50),  # outside 35ms -> preserved
    ]
    out = postprocess_events(raw, cfg)
    assert [(e.time_sec, e.instrument, e.confidence) for e in out] == [
        (1.020, DrumInstrument.KICK, 0.85),
        (1.025, DrumInstrument.SNARE, 0.70),
        (1.100, DrumInstrument.KICK, 0.50),
    ]


def test_crash_kick_coincidence_recovery() -> None:
    cfg = {
        "transcription": {
            "onset_dedup_window_ms": 35.0,
            "crash_kick_coincidence_window_ms": 45.0,
            "thresholds": {"kick": 0.40, "crash": 0.40},
        }
    }
    # Crash at 2.00s is strong; kick at 2.01s was slightly attenuated (0.31 >= 0.70 * 0.40 = 0.28)
    raw = [
        _ev(2.000, DrumInstrument.CRASH, 0.75),
        _ev(2.010, DrumInstrument.KICK, 0.31),
    ]
    out = postprocess_events(raw, cfg)
    instruments = {e.instrument for e in out}
    assert instruments == {DrumInstrument.CRASH, DrumInstrument.KICK}


def test_cymbal_ostinato_temporal_smoothing() -> None:
    cfg = {
        "transcription": {
            "onset_dedup_window_ms": 35.0,
            "crash_kick_coincidence_window_ms": 45.0,
            "cymbal_window_sec": 1.5,
            "thresholds": {"ride": 0.35, "hihat_closed": 0.30, "hihat_open": 0.30, "crash": 0.40, "hihat_pedal": 0.35},
        }
    }
    raw = [
        _ev(0.50, DrumInstrument.CRASH, 0.80),
        _ev(1.00, DrumInstrument.RIDE, 0.70),
        _ev(1.40, DrumInstrument.HIHAT_OPEN, 0.65),  # isolated minority -> becomes RIDE
        _ev(1.80, DrumInstrument.RIDE, 0.72),
        _ev(2.20, DrumInstrument.RIDE, 0.68),
        _ev(2.20, DrumInstrument.HIHAT_PEDAL, 0.60),  # pedal untouched
    ]
    out = postprocess_events(raw, cfg)
    by_time = [(e.time_sec, e.instrument) for e in out]
    assert (0.50, DrumInstrument.CRASH) in by_time
    assert (1.40, DrumInstrument.RIDE) in by_time
    assert (2.20, DrumInstrument.HIHAT_PEDAL) in by_time


def test_ghost_snare_recovery() -> None:
    cfg = {
        "transcription": {
            "onset_dedup_window_ms": 35.0,
            "crash_kick_coincidence_window_ms": 45.0,
            "snare_ghost_threshold": 0.22,
            "ghost_note_velocity_max": 45,
            "thresholds": {"snare": 0.35, "tom_high": 0.40},
        }
    }
    raw = [
        _ev(0.50, DrumInstrument.SNARE, 0.85, vel=105),
        _ev(0.75, DrumInstrument.SNARE, 0.26, vel=60),  # ghost recovered, vel clamped to 45
        _ev(1.20, DrumInstrument.TOM_HIGH, 0.75, vel=95),
        _ev(1.21, DrumInstrument.SNARE, 0.25, vel=55),  # near loud tom -> rejected
        _ev(1.80, DrumInstrument.SNARE, 0.18, vel=40),  # below 0.22 -> rejected
    ]
    out = postprocess_events(raw, cfg)
    snares = [e for e in out if e.instrument == DrumInstrument.SNARE]
    assert [(e.time_sec, e.velocity) for e in snares] == [(0.50, 105), (0.75, 45)]
