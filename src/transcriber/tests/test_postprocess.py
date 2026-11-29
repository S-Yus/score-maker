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
