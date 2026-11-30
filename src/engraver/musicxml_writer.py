"""MusicXML 3.1 writer from QuantizedScore."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from contracts.models import Articulation, QuantizedMeasure, QuantizedNote, QuantizedScore
from src.engraver.notation_map import InstrumentNotation, load_notation_map
from src.engraver.rhythm import RhythmToken, measure_to_rhythm_tokens


def _measure_signature(measure: QuantizedMeasure) -> tuple[Any, ...]:
    """Canonical hashable representation of a measure's musical content."""
    return (
        measure.bpm,
        measure.time_signature,
        tuple(
            (n.position_16th, n.instrument.value, n.articulation.value, n.is_ghost, n.tuplet)
            for n in measure.notes
        ),
    )


def _compute_repeat_flags(
    measures: list[QuantizedMeasure],
    use_repeat_bars: bool,
    measures_per_system: int,
) -> list[str]:
    """Return per-measure repeat state: 'none' | 'start' | 'continue' | 'stop_then_none'."""
    n = len(measures)
    states = ["none"] * n
    if not use_repeat_bars or n < 2:
        return states

    i = 0
    while i < n:
        if not measures[i].notes:
            i += 1
            continue
        sig = _measure_signature(measures[i])
        # Keep repeat runs within the same system so system starts show full notation
        sys_end = ((i // measures_per_system) + 1) * measures_per_system
        j = i + 1
        while j < min(n, sys_end) and measures[j].notes and _measure_signature(measures[j]) == sig:
            j += 1
        run_len = j - i
        if run_len >= 2:
            states[i + 1] = "start"
            for k in range(i + 2, j):
                states[k] = "continue"
            if j < n:
                states[j] = "stop"
        i = j
    return states


def _append_voice_tokens(
    measure_el: ET.Element,
    tokens: list[RhythmToken],
    voice_num: str,
    stem_dir: str,
    notation_map: dict[Any, InstrumentNotation],
) -> None:
    """Append <note> elements for all RhythmTokens in one voice."""
    for tok in tokens:
        dur_divs = int(tok.duration_16ths * Fraction(3, 1))  # divisions = 12 per quarter

        if tok.is_rest:
            note_el = ET.SubElement(measure_el, "note")
            if tok.is_full_measure_rest:
                ET.SubElement(note_el, "rest", {"measure": "yes"})
            else:
                ET.SubElement(note_el, "rest")
            ET.SubElement(note_el, "duration").text = str(dur_divs)
            ET.SubElement(note_el, "voice").text = voice_num
            if not tok.is_full_measure_rest:
                ET.SubElement(note_el, "type").text = tok.base_type
                for _ in range(tok.dots):
                    ET.SubElement(note_el, "dot")
            if tok.tuplet is not None:
                tm = ET.SubElement(note_el, "time-modification")
                ET.SubElement(tm, "actual-notes").text = str(tok.tuplet[0])
                ET.SubElement(tm, "normal-notes").text = str(tok.tuplet[1])
                if tok.tuplet_start or tok.tuplet_end:
                    nots = ET.SubElement(note_el, "notations")
                    if tok.tuplet_start:
                        ET.SubElement(nots, "tuplet", {"type": "start", "bracket": "yes"})
                    if tok.tuplet_end:
                        ET.SubElement(nots, "tuplet", {"type": "stop"})
            continue

        for idx, qnote in enumerate(tok.notes):
            spec = notation_map[qnote.instrument]
            note_el = ET.SubElement(measure_el, "note")
            if idx > 0:
                ET.SubElement(note_el, "chord")

            unpitched = ET.SubElement(note_el, "unpitched")
            ET.SubElement(unpitched, "display-step").text = spec.musicxml_display_step
            ET.SubElement(unpitched, "display-octave").text = str(spec.musicxml_display_octave)

            ET.SubElement(note_el, "duration").text = str(dur_divs)
            ET.SubElement(note_el, "instrument", {"id": f"P1-I{spec.gm_midi_note}"})
            ET.SubElement(note_el, "voice").text = voice_num
            ET.SubElement(note_el, "type").text = tok.base_type
            for _ in range(tok.dots):
                ET.SubElement(note_el, "dot")

            if tok.tuplet is not None:
                tm = ET.SubElement(note_el, "time-modification")
                ET.SubElement(tm, "actual-notes").text = str(tok.tuplet[0])
                ET.SubElement(tm, "normal-notes").text = str(tok.tuplet[1])

            ET.SubElement(note_el, "stem").text = stem_dir

            nh_attrs: dict[str, str] = {}
            if qnote.is_ghost:
                nh_attrs["parentheses"] = "yes"
            nh_el = ET.SubElement(note_el, "notehead", nh_attrs)
            nh_el.text = spec.musicxml_notehead

            need_tuplet_not = tok.tuplet is not None and (tok.tuplet_start or tok.tuplet_end) and idx == 0
            need_open = qnote.articulation == Articulation.OPEN or spec.articulation_mark == "open"
            if need_tuplet_not or need_open:
                nots = ET.SubElement(note_el, "notations")
                if need_tuplet_not:
                    if tok.tuplet_start:
                        ET.SubElement(nots, "tuplet", {"type": "start", "bracket": "yes"})
                    if tok.tuplet_end:
                        ET.SubElement(nots, "tuplet", {"type": "stop"})
                if need_open:
                    ET.SubElement(nots, "other-notation", {"type": "single"}).text = "open"


def write_musicxml(
    score: QuantizedScore,
    output_path: Path,
    measures_per_system: int = 4,
    show_tempo_marking: bool = True,
) -> Path:
    """Write a valid MusicXML 3.1 score-partwise file for QuantizedScore."""
    notation_map = load_notation_map()
    root = ET.Element("score-partwise", {"version": "3.1"})

    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = score.title

    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", {"id": "P1"})
    ET.SubElement(score_part, "part-name").text = "Drum Kit"
    for spec in notation_map.values():
        si = ET.SubElement(score_part, "score-instrument", {"id": f"P1-I{spec.gm_midi_note}"})
        ET.SubElement(si, "instrument-name").text = spec.label_en
    for spec in notation_map.values():
        mi = ET.SubElement(score_part, "midi-instrument", {"id": f"P1-I{spec.gm_midi_note}"})
        ET.SubElement(mi, "midi-channel").text = "10"
        ET.SubElement(mi, "midi-program").text = "1"
        ET.SubElement(mi, "midi-unpitched").text = str(spec.gm_midi_note + 1)

    part = ET.SubElement(root, "part", {"id": "P1"})

    num_str, den_str = score.time_signature.value.split("/")
    measure_16ths = 16 if score.time_signature.value == "4/4" else 12
    measure_divs = measure_16ths * 3  # divisions = 12 per quarter -> 3 per 16th

    repeat_states = _compute_repeat_flags(
        score.measures, score.use_repeat_bars, max(1, measures_per_system)
    )

    for m_idx, measure in enumerate(score.measures):
        ts = measure.time_signature or score.time_signature
        m_el = ET.SubElement(part, "measure", {"number": str(measure.measure_number)})

        if m_idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = "12"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = num_str
            ET.SubElement(time_el, "beat-type").text = den_str
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "percussion"
            ET.SubElement(clef, "line").text = "2"

            if show_tempo_marking:
                direction = ET.SubElement(m_el, "direction", {"placement": "above"})
                dt = ET.SubElement(direction, "direction-type")
                met = ET.SubElement(dt, "metronome")
                ET.SubElement(met, "beat-unit").text = "quarter"
                ET.SubElement(met, "per-minute").text = str(int(round(score.bpm)))
                ET.SubElement(direction, "sound", {"tempo": f"{score.bpm:.1f}"})
        elif show_tempo_marking and measure.bpm is not None:
            direction = ET.SubElement(m_el, "direction", {"placement": "above"})
            dt = ET.SubElement(direction, "direction-type")
            met = ET.SubElement(dt, "metronome")
            ET.SubElement(met, "beat-unit").text = "quarter"
            ET.SubElement(met, "per-minute").text = str(int(round(measure.bpm)))
            ET.SubElement(direction, "sound", {"tempo": f"{measure.bpm:.1f}"})

        rep_state = repeat_states[m_idx]
        if rep_state in ("start", "stop"):
            attrs = m_el.find("attributes")
            if attrs is None:
                attrs = ET.SubElement(m_el, "attributes")
            ms = ET.SubElement(attrs, "measure-style")
            if rep_state == "start":
                ET.SubElement(ms, "measure-repeat", {"type": "start"}).text = "1"
            else:
                ET.SubElement(ms, "measure-repeat", {"type": "stop"})

        hands_notes = [n for n in measure.notes if notation_map[n.instrument].voice == "hands"]
        feet_notes = [n for n in measure.notes if notation_map[n.instrument].voice == "feet"]

        hands_tokens = measure_to_rhythm_tokens(measure, hands_notes, ts, use_spacer_if_empty=False)
        feet_tokens = measure_to_rhythm_tokens(measure, feet_notes, ts, use_spacer_if_empty=False)

        _append_voice_tokens(m_el, hands_tokens, "1", "up", notation_map)
        backup = ET.SubElement(m_el, "backup")
        ET.SubElement(backup, "duration").text = str(measure_divs)
        _append_voice_tokens(m_el, feet_tokens, "2", "down", notation_map)

    ET.indent(root, space="  ")
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(xml_bytes)
    return out
