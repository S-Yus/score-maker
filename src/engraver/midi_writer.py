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

    # Collect (abs_tick, priority, msg) where priority: 0=meta tempo, 1=note_off, 2=note_on
    raw_msgs: list[tuple[int, int, mido.Message | mido.MetaMessage]] = []
    for m_idx, measure in enumerate(score.measures):
        bar_start_tick = m_idx * measure_ticks
        if measure.bpm is not None and measure.measure_number > 1:
            raw_msgs.append(
                (
                    bar_start_tick,
                    0,
                    mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(measure.bpm), time=0),
                )
            )
        for note in measure.notes:
            onset_tick = bar_start_tick + int(round(note.position_16th * ticks_per_16th))
            midi_note = notation_map[note.instrument].gm_midi_note
            vel = max(1, min(127, note.velocity))
            raw_msgs.append(
                (onset_tick, 2, mido.Message("note_on", channel=9, note=midi_note, velocity=vel, time=0))
            )
            raw_msgs.append(
                (
                    onset_tick + note_gate_ticks,
                    1,
                    mido.Message("note_off", channel=9, note=midi_note, velocity=0, time=0),
                )
            )

    raw_msgs.sort(key=lambda item: (item[0], item[1]))

    last_tick = 0
    for abs_tick, _, msg in raw_msgs:
        delta = max(0, abs_tick - last_tick)
        last_tick = abs_tick
        track.append(msg.copy(time=delta))

    total_ticks = len(score.measures) * measure_ticks
    end_delta = max(0, total_ticks - last_tick)
    track.append(mido.MetaMessage("end_of_track", time=end_delta))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out))
    return out
