"""Unit tests for GM MIDI drum mapping and frame-level onset/velocity targets."""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np
import pytest

from contracts.models import DrumInstrument
from src.training.midi_labels import (
    DRUM_CLASSES,
    INSTRUMENT_TO_INDEX,
    events_to_targets,
    map_midi_note_to_instrument,
    midi_to_targets,
    parse_drum_midi,
)


def _write_test_midi(
    path: Path,
    notes: list[tuple[int, int, int, int]],
    *,
    bpm: float = 120.0,
) -> Path:
    """Create a MIDI file from `(tick_delta, channel, note, velocity)` tuples."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    for dt, ch, note, vel in notes:
        track.append(mido.Message("note_on", channel=ch, note=note, velocity=vel, time=dt))
        track.append(mido.Message("note_off", channel=ch, note=note, velocity=0, time=10))
    mid.save(str(path))
    return path


def test_gm_midi_note_mapping_covers_all_10_classes() -> None:
    expected = {
        35: DrumInstrument.KICK,
        36: DrumInstrument.KICK,
        37: DrumInstrument.SNARE,
        38: DrumInstrument.SNARE,
        40: DrumInstrument.SNARE,
        42: DrumInstrument.HIHAT_CLOSED,
        46: DrumInstrument.HIHAT_OPEN,
        44: DrumInstrument.HIHAT_PEDAL,
        48: DrumInstrument.TOM_HIGH,
        50: DrumInstrument.TOM_HIGH,
        45: DrumInstrument.TOM_LOW,
        47: DrumInstrument.TOM_LOW,
        41: DrumInstrument.TOM_FLOOR,
        43: DrumInstrument.TOM_FLOOR,
        49: DrumInstrument.CRASH,
        52: DrumInstrument.CRASH,
        55: DrumInstrument.CRASH,
        57: DrumInstrument.CRASH,
        51: DrumInstrument.RIDE,
        53: DrumInstrument.RIDE,
        59: DrumInstrument.RIDE,
    }
    for note, inst in expected.items():
        assert map_midi_note_to_instrument(note) == inst
    assert set(expected.values()) == set(DRUM_CLASSES)
    assert map_midi_note_to_instrument(60) is None


def test_parse_midi_prefers_channel_10_and_falls_back_for_drum_only(tmp_path: Path) -> None:
    # Multi-channel MIDI: channel 0 (melodic note 36 shouldn't bleed when channel 9 exists)
    multi_mid = _write_test_midi(
        tmp_path / "multi.mid",
        [
            (0, 0, 36, 100),   # non-drum channel
            (0, 9, 38, 110),   # GM ch 10 snare
        ],
    )
    hits_multi = parse_drum_midi(multi_mid)
    assert len(hits_multi) == 1
    assert hits_multi[0].instrument == DrumInstrument.SNARE

    # Drum-only export on channel 0 (no channel 9 notes)
    ch0_mid = _write_test_midi(
        tmp_path / "ch0.mid",
        [
            (0, 0, 36, 100),
            (470, 0, 42, 80),
        ],
    )
    hits_ch0 = parse_drum_midi(ch0_mid)
    assert [h.instrument for h in hits_ch0] == [DrumInstrument.KICK, DrumInstrument.HIHAT_CLOSED]


@pytest.mark.parametrize("smoothing", ["gaussian", "triangular"])
def test_midi_to_targets_smoothing_and_velocity(tmp_path: Path, smoothing: str) -> None:
    # 120 BPM => 1 beat = 0.5s = 50 frames at 100 fps (44100 / 441)
    mid_path = _write_test_midi(
        tmp_path / "beats.mid",
        [
            (0, 9, 36, 127),     # kick at t=0.0s (frame 0)
            (470, 9, 38, 64),     # snare at beat 1 (tick 480 => 0.5s => frame 50)
        ],
        bpm=120.0,
    )
    cfg = {"sample_rate": 44100, "hop_length": 441, "onset_label_radius_frames": 2}
    onset, vel = midi_to_targets(mid_path, num_frames=100, train_cfg=cfg, smoothing=smoothing)

    assert onset.shape == (100, 10)
    assert vel.shape == (100, 10)
    assert onset.dtype == np.float32
    assert vel.dtype == np.float32

    kick_idx = INSTRUMENT_TO_INDEX[DrumInstrument.KICK]
    snare_idx = INSTRUMENT_TO_INDEX[DrumInstrument.SNARE]

    assert onset[0, kick_idx] == pytest.approx(1.0)
    assert 0.0 < onset[1, kick_idx] < 1.0
    assert 0.0 < onset[2, kick_idx] < onset[1, kick_idx]
    assert onset[3, kick_idx] == 0.0

    assert onset[50, snare_idx] == pytest.approx(1.0)
    assert onset[48, snare_idx] > 0.0
    assert onset[52, snare_idx] > 0.0
    assert onset[47, snare_idx] == 0.0
    assert onset[53, snare_idx] == 0.0

    assert vel[0, kick_idx] == pytest.approx(1.0, abs=1e-4)
    assert vel[50, snare_idx] == pytest.approx(64.0 / 127.0, abs=1e-4)
    assert float(vel.min()) >= 0.0 and float(vel.max()) <= 1.0


def test_events_to_targets_reads_eval_events_json() -> None:
    eval_events = Path("eval/data/track_01_8beat_70bpm_events.json")
    onset, vel = events_to_targets(eval_events, num_frames=1500, train_cfg={"onset_label_radius_frames": 2})
    assert onset.shape == (1500, 10)
    assert vel.shape == (1500, 10)
    assert onset.max() == pytest.approx(1.0)
    assert float(vel.max()) > 0.5
