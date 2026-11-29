"""Standard GM Percussion MIDI writer (Channel 10) from QuantizedScore."""

from __future__ import annotations

from pathlib import Path

import mido

from contracts.models import QuantizedScore, TimeSignature
from src.engraver.notation_map import load_notation_map
from src.engraver.quantizer import measure_geometry


def write_midi(score: QuantizedScore, output_path: Path) -> Path:
    """Write a valid Standard MIDI File (SMF type 0, GM drum channel 10) for QuantizedScore."""
    notation_map = load_notation_map()
    ticks_per_quarter = 480
    ticks_per_16th = ticks_per_quarter // 4  # 120 ticks (exact for 16ths & triplets)
    note_gate_ticks = 60

    measure_16ths, _, _ = measure_geometry(score.time_signature)
    measure_ticks = int(round(measure_16ths * ticks_per_16th))

    num_str, den_str = score.time_signature.value.split("/")
    numerator, denominator = int(num_str), int(den_str)

    mid = mido.MidiFile(type=0, ticks_per_beat=ticks_per_quarter)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    track.append(mido.MetaMessage("track_name", name=score.title, time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(score.bpm), time=0))
    track.append(
        mido.MetaMessage(
            "time_signature",
            numerator=numerator,
            denominator=denominator,
            clocks_per_click=24,
            notated_32nd_notes_per_beat=8,
            time=0,
        )
    )

    # Collect (abs_tick, is_note_on, midi_note, velocity)
    raw_events: list[tuple[int, int, int, int]] = []
    for m_idx, measure in enumerate(score.measures):
        bar_start_tick = m_idx * measure_ticks
        for note in measure.notes:
            onset_tick = bar_start_tick + int(round(note.position_16th * ticks_per_16th))
            midi_note = notation_map[note.instrument].gm_midi_note
            vel = max(1, min(127, note.velocity))
            raw_events.append((onset_tick, 1, midi_note, vel))
            raw_events.append((onset_tick + note_gate_ticks, 0, midi_note, 0))

    # Sort by tick, with note_off (0) before note_on (1) at identical ticks
    raw_events.sort(key=lambda item: (item[0], item[1], item[2]))

    last_tick = 0
    for abs_tick, is_on, midi_note, vel in raw_events:
        delta = max(0, abs_tick - last_tick)
        last_tick = abs_tick
        msg_type = "note_on" if is_on else "note_off"
        track.append(
            mido.Message(msg_type, channel=9, note=midi_note, velocity=vel, time=delta)
        )

    total_ticks = len(score.measures) * measure_ticks
    end_delta = max(0, total_ticks - last_tick)
    track.append(mido.MetaMessage("end_of_track", time=end_delta))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out))
    return out
