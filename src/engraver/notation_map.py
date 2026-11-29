"""Loader and typed accessor for contracts/drum_notation_map.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from contracts.models import DrumInstrument

_DEFAULT_MAP_PATH = (
    Path(__file__).resolve().parent.parent.parent / "contracts" / "drum_notation_map.json"
)


@dataclass(frozen=True)
class InstrumentNotation:
    """Notation, MIDI, LilyPond, and MusicXML mapping for one drum instrument."""

    instrument: DrumInstrument
    label_en: str
    label_ja: str
    voice: str  # "hands" | "feet"
    stem_direction: str  # "up" | "down"
    staff_step: str
    notehead: str  # "normal" | "x"
    gm_midi_note: int
    lilypond_drum: str
    musicxml_display_step: str
    musicxml_display_octave: int
    musicxml_notehead: str
    articulation_mark: str | None = None


@lru_cache(maxsize=1)
def load_notation_map(map_path: Path | None = None) -> dict[DrumInstrument, InstrumentNotation]:
    """Load contracts/drum_notation_map.json into a DrumInstrument-keyed dict."""
    path = map_path or _DEFAULT_MAP_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))
    instruments_raw = raw["instruments"]
    result: dict[DrumInstrument, InstrumentNotation] = {}
    for key, spec in instruments_raw.items():
        inst = DrumInstrument(key)
        result[inst] = InstrumentNotation(
            instrument=inst,
            label_en=spec["label_en"],
            label_ja=spec["label_ja"],
            voice=spec["voice"],
            stem_direction=spec["stem_direction"],
            staff_step=spec["staff_step"],
            notehead=spec["notehead"],
            gm_midi_note=int(spec["gm_midi_note"]),
            lilypond_drum=spec["lilypond_drum"],
            musicxml_display_step=spec["musicxml_display_step"],
            musicxml_display_octave=int(spec["musicxml_display_octave"]),
            musicxml_notehead=spec["musicxml_notehead"],
            articulation_mark=spec.get("articulation_mark"),
        )
    return result
