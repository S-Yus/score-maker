"""Synthetic Drum MIDI -> WAV Dataset Generator for Drum Score Maker.

Generates 24 diverse synthetic drum tracks covering:
- 8-beat, 16-beat, shuffle/triplet, fills, ghost notes
- Tempos from 70 to 180 BPM
- Time signatures: 4/4, 3/4, 6/8
- Tempo-drift cases (accelerando, ritardando, human wobble)

For each track, writes to `eval/data/`:
- `<track_id>_drums.wav`: isolated synthesized drum kit (44.1 kHz stereo PCM_16)
- `<track_id>_mix.wav`: drums + synthesized bass & guitar/chord accompaniment
- `<track_id>.mid`: standard MIDI file (drums + accompaniment)
- `<track_id>_events.json`: ground-truth `DrumEventList` JSON
- `<track_id>_beat_grid.json`: ground-truth `BeatGrid` JSON

Also writes `eval/data/manifest.json` summarizing all generated tracks.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mido
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

from contracts.models import (
    BeatGrid,
    DrumEvent,
    DrumEventList,
    DrumInstrument,
    TimeSignature,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTATION_MAP_PATH = REPO_ROOT / "contracts" / "drum_notation_map.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data"
SAMPLE_RATE = 44100


def _load_gm_midi_map() -> dict[DrumInstrument, int]:
    """Load GM MIDI note mapping from contracts/drum_notation_map.json."""
    with NOTATION_MAP_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    mapping: dict[DrumInstrument, int] = {}
    for key, info in data["instruments"].items():
        mapping[DrumInstrument(key)] = int(info["gm_midi_note"])
    return mapping


GM_MIDI_MAP = _load_gm_midi_map()


@dataclass(frozen=True)
class PatternNote:
    """A single note inside one bar, expressed in beat-relative units."""

    beat_offset: float  # 0.0 <= beat_offset < beats_per_bar
    instrument: DrumInstrument
    velocity: int = 100


@dataclass(frozen=True)
class TrackSpec:
    """Specification for a synthetic test track."""

    track_id: str
    category: str
    bpm: float
    time_signature: TimeSignature
    num_bars: int
    pattern_fn: Callable[[int, int], list[PatternNote]]
    tempo_drift: str = "none"  # "none" | "accel" | "ritard" | "wobble"
    has_ghost_notes: bool = False
    has_fills: bool = False
    seed: int = 42
    chord_roots: tuple[int, ...] = (48, 53, 55, 48)  # C3, F3, G3, C3


def _beats_per_bar(ts: TimeSignature) -> float:
    """Return quarter-note-equivalent beats per bar for beat_grid & pattern indexing.

    In 4/4 -> 4 beats per bar.
    In 3/4 -> 3 beats per bar.
    In 6/8 -> 6 eighth-note beats per bar (dotted-quarter = 3 eighth notes, or 6 eighth beats).
    Here we represent 6/8 with 6 eighth-note beats per bar so beat intervals are eighth notes,
    and beat_offset is in [0, 6).
    """
    if ts == TimeSignature.FOUR_FOUR:
        return 4.0
    if ts == TimeSignature.THREE_FOUR:
        return 3.0
    if ts == TimeSignature.SIX_EIGHT:
        return 6.0
    return 4.0


def _beat_duration_sec(bpm: float, ts: TimeSignature) -> float:
    """Duration of one beat in seconds."""
    if ts == TimeSignature.SIX_EIGHT:
        # BPM is dotted-quarter or quarter; standard 6/8 eighth-note pulse = 60 / (bpm * 2) if bpm=dotted-quarter,
        # or if bpm is eighth-note tempo. We treat bpm as quarter-note BPM, so eighth = 30 / bpm.
        return 30.0 / bpm
    return 60.0 / bpm


# ---------------------------------------------------------------------------
# Pattern Builders
# ---------------------------------------------------------------------------

def _pattern_8beat_classic(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    if bar_idx == 0:
        notes.append(PatternNote(0.0, DrumInstrument.CRASH, 112))
    for i in range(8):
        pos = i * 0.5
        if not (bar_idx == 0 and i == 0):
            notes.append(PatternNote(pos, DrumInstrument.HIHAT_CLOSED, 88 if i % 2 == 0 else 72))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 110),
        PatternNote(1.0, DrumInstrument.SNARE, 108),
        PatternNote(2.0, DrumInstrument.KICK, 105),
        PatternNote(2.5, DrumInstrument.KICK, 95),
        PatternNote(3.0, DrumInstrument.SNARE, 110),
    ])
    return notes


def _pattern_8beat_pop(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    for i in range(8):
        inst = DrumInstrument.HIHAT_OPEN if i == 7 else DrumInstrument.HIHAT_CLOSED
        notes.append(PatternNote(i * 0.5, inst, 92 if i % 2 == 0 else 74))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 112),
        PatternNote(1.0, DrumInstrument.SNARE, 106),
        PatternNote(1.5, DrumInstrument.KICK, 92),
        PatternNote(2.5, DrumInstrument.KICK, 102),
        PatternNote(3.0, DrumInstrument.SNARE, 108),
    ])
    return notes


def _pattern_8beat_ride(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    if bar_idx == 0:
        notes.append(PatternNote(0.0, DrumInstrument.CRASH, 115))
    for i in range(8):
        notes.append(PatternNote(i * 0.5, DrumInstrument.RIDE, 96 if i % 2 == 0 else 78))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 112),
        PatternNote(1.0, DrumInstrument.SNARE, 108),
        PatternNote(1.0, DrumInstrument.HIHAT_PEDAL, 75),
        PatternNote(2.0, DrumInstrument.KICK, 106),
        PatternNote(3.0, DrumInstrument.SNARE, 110),
        PatternNote(3.0, DrumInstrument.HIHAT_PEDAL, 75),
    ])
    return notes


def _pattern_16beat_funk(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    for i in range(16):
        pos = i * 0.25
        inst = DrumInstrument.HIHAT_OPEN if i == 14 else DrumInstrument.HIHAT_CLOSED
        vel = 95 if i % 4 == 0 else (76 if i % 2 == 0 else 60)
        notes.append(PatternNote(pos, inst, vel))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 112),
        PatternNote(0.75, DrumInstrument.KICK, 95),
        PatternNote(1.0, DrumInstrument.SNARE, 110),
        PatternNote(1.75, DrumInstrument.SNARE, 40),  # ghost
        PatternNote(2.25, DrumInstrument.SNARE, 38),  # ghost
        PatternNote(2.5, DrumInstrument.KICK, 105),
        PatternNote(3.0, DrumInstrument.SNARE, 112),
        PatternNote(3.75, DrumInstrument.KICK, 90),
    ])
    return notes


def _pattern_16beat_syncopated(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    for i in range(16):
        notes.append(PatternNote(i * 0.25, DrumInstrument.HIHAT_CLOSED, 90 if i % 4 == 0 else 66))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 114),
        PatternNote(0.5, DrumInstrument.KICK, 96),
        PatternNote(1.0, DrumInstrument.SNARE, 108),
        PatternNote(1.75, DrumInstrument.KICK, 100),
        PatternNote(2.25, DrumInstrument.KICK, 94),
        PatternNote(3.0, DrumInstrument.SNARE, 110),
        PatternNote(3.5, DrumInstrument.KICK, 98),
    ])
    return notes


def _pattern_shuffle(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    for beat in range(4):
        notes.append(PatternNote(beat + 0.0, DrumInstrument.HIHAT_CLOSED, 96))
        notes.append(PatternNote(beat + 2.0 / 3.0, DrumInstrument.HIHAT_CLOSED, 76))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 110),
        PatternNote(1.0, DrumInstrument.SNARE, 108),
        PatternNote(2.0, DrumInstrument.KICK, 104),
        PatternNote(2.0 + 2.0 / 3.0, DrumInstrument.KICK, 92),
        PatternNote(3.0, DrumInstrument.SNARE, 110),
    ])
    return notes


def _pattern_triplet_8_rock(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    for beat in range(4):
        for sub in range(3):
            pos = beat + sub / 3.0
            notes.append(PatternNote(pos, DrumInstrument.RIDE, 98 if sub == 0 else 72))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 112),
        PatternNote(1.0, DrumInstrument.SNARE, 110),
        PatternNote(2.0, DrumInstrument.KICK, 108),
        PatternNote(3.0, DrumInstrument.SNARE, 112),
    ])
    return notes


def _pattern_ghost_groove(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    for i in range(8):
        notes.append(PatternNote(i * 0.5, DrumInstrument.HIHAT_CLOSED, 90 if i % 2 == 0 else 72))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 110),
        PatternNote(0.75, DrumInstrument.SNARE, 32),  # ghost
        PatternNote(1.0, DrumInstrument.SNARE, 110),
        PatternNote(1.5, DrumInstrument.SNARE, 35),   # ghost
        PatternNote(2.0, DrumInstrument.KICK, 105),
        PatternNote(2.75, DrumInstrument.SNARE, 30),  # ghost
        PatternNote(3.0, DrumInstrument.SNARE, 112),
        PatternNote(3.75, DrumInstrument.SNARE, 36),  # ghost
    ])
    return notes


def _pattern_with_16th_fill(bar_idx: int, total_bars: int) -> list[PatternNote]:
    if bar_idx == total_bars - 1:
        # Full bar 4 with 16th-note tom fill on beats 3-4
        return [
            PatternNote(0.0, DrumInstrument.KICK, 110),
            PatternNote(0.0, DrumInstrument.HIHAT_CLOSED, 90),
            PatternNote(0.5, DrumInstrument.HIHAT_CLOSED, 74),
            PatternNote(1.0, DrumInstrument.SNARE, 108),
            PatternNote(1.0, DrumInstrument.HIHAT_CLOSED, 88),
            PatternNote(1.5, DrumInstrument.HIHAT_CLOSED, 74),
            PatternNote(2.0, DrumInstrument.SNARE, 105),
            PatternNote(2.25, DrumInstrument.SNARE, 98),
            PatternNote(2.5, DrumInstrument.TOM_HIGH, 102),
            PatternNote(2.75, DrumInstrument.TOM_HIGH, 96),
            PatternNote(3.0, DrumInstrument.TOM_LOW, 104),
            PatternNote(3.25, DrumInstrument.TOM_LOW, 98),
            PatternNote(3.5, DrumInstrument.TOM_FLOOR, 108),
            PatternNote(3.75, DrumInstrument.TOM_FLOOR, 102),
        ]
    return _pattern_8beat_classic(bar_idx, total_bars)


def _pattern_with_triplet_fill(bar_idx: int, total_bars: int) -> list[PatternNote]:
    if bar_idx == total_bars - 1:
        notes = [
            PatternNote(0.0, DrumInstrument.KICK, 110),
            PatternNote(0.0, DrumInstrument.CRASH, 112),
            PatternNote(1.0, DrumInstrument.SNARE, 108),
            PatternNote(2.0, DrumInstrument.SNARE, 104),
            PatternNote(2.0 + 1.0 / 3.0, DrumInstrument.TOM_HIGH, 100),
            PatternNote(2.0 + 2.0 / 3.0, DrumInstrument.TOM_HIGH, 96),
            PatternNote(3.0, DrumInstrument.TOM_LOW, 104),
            PatternNote(3.0 + 1.0 / 3.0, DrumInstrument.TOM_LOW, 98),
            PatternNote(3.0 + 2.0 / 3.0, DrumInstrument.TOM_FLOOR, 108),
        ]
        return notes
    return _pattern_8beat_pop(bar_idx, total_bars)


def _pattern_3_4_waltz(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = [
        PatternNote(0.0, DrumInstrument.KICK, 112),
        PatternNote(0.0, DrumInstrument.RIDE if bar_idx > 0 else DrumInstrument.CRASH, 98),
        PatternNote(1.0, DrumInstrument.SNARE, 94),
        PatternNote(1.0, DrumInstrument.HIHAT_PEDAL, 78),
        PatternNote(2.0, DrumInstrument.SNARE, 88),
        PatternNote(2.0, DrumInstrument.RIDE, 86),
    ]
    return notes


def _pattern_3_4_rock(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    for i in range(6):
        notes.append(PatternNote(i * 0.5, DrumInstrument.HIHAT_CLOSED, 92 if i % 2 == 0 else 72))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 112),
        PatternNote(1.0, DrumInstrument.SNARE, 106),
        PatternNote(1.5, DrumInstrument.KICK, 96),
        PatternNote(2.0, DrumInstrument.SNARE, 102),
    ])
    return notes


def _pattern_6_8_groove(bar_idx: int, total_bars: int) -> list[PatternNote]:
    # 6 eighth-note beats per bar (0..5)
    notes: list[PatternNote] = []
    for i in range(6):
        notes.append(PatternNote(float(i), DrumInstrument.HIHAT_CLOSED, 96 if i in (0, 3) else 74))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 112),
        PatternNote(2.0, DrumInstrument.KICK, 96),
        PatternNote(3.0, DrumInstrument.SNARE, 110),
        PatternNote(5.0, DrumInstrument.KICK, 92),
    ])
    return notes


def _pattern_6_8_ballad(bar_idx: int, total_bars: int) -> list[PatternNote]:
    notes: list[PatternNote] = []
    for i in range(6):
        inst = DrumInstrument.CRASH if (bar_idx == 0 and i == 0) else DrumInstrument.RIDE
        notes.append(PatternNote(float(i), inst, 94 if i in (0, 3) else 70))
    notes.extend([
        PatternNote(0.0, DrumInstrument.KICK, 108),
        PatternNote(3.0, DrumInstrument.SNARE, 104),
        PatternNote(4.0, DrumInstrument.SNARE, 36),  # ghost
    ])
    return notes


def build_track_specs() -> list[TrackSpec]:
    """Return 24 diverse synthetic test track specifications."""
    return [
        TrackSpec("track_01_8beat_70bpm", "8-beat", 70.0, TimeSignature.FOUR_FOUR, 4, _pattern_8beat_classic, seed=101),
        TrackSpec("track_02_8beat_92bpm", "8-beat", 92.0, TimeSignature.FOUR_FOUR, 4, _pattern_8beat_pop, seed=102),
        TrackSpec("track_03_8beat_120bpm", "8-beat", 120.0, TimeSignature.FOUR_FOUR, 4, _pattern_8beat_classic, seed=103),
        TrackSpec("track_04_8beat_ride_145bpm", "8-beat", 145.0, TimeSignature.FOUR_FOUR, 4, _pattern_8beat_ride, seed=104),
        TrackSpec("track_05_8beat_fast_180bpm", "8-beat", 180.0, TimeSignature.FOUR_FOUR, 4, _pattern_8beat_pop, seed=105),
        TrackSpec("track_06_16beat_funk_96bpm", "16-beat", 96.0, TimeSignature.FOUR_FOUR, 4, _pattern_16beat_funk, has_ghost_notes=True, seed=106),
        TrackSpec("track_07_16beat_sync_110bpm", "16-beat", 110.0, TimeSignature.FOUR_FOUR, 4, _pattern_16beat_syncopated, seed=107),
        TrackSpec("track_08_16beat_funk_128bpm", "16-beat", 128.0, TimeSignature.FOUR_FOUR, 4, _pattern_16beat_funk, has_ghost_notes=True, seed=108),
        TrackSpec("track_09_shuffle_84bpm", "shuffle", 84.0, TimeSignature.FOUR_FOUR, 4, _pattern_shuffle, seed=109),
        TrackSpec("track_10_shuffle_115bpm", "shuffle", 115.0, TimeSignature.FOUR_FOUR, 4, _pattern_shuffle, seed=110),
        TrackSpec("track_11_triplet_rock_136bpm", "triplet", 136.0, TimeSignature.FOUR_FOUR, 4, _pattern_triplet_8_rock, seed=111),
        TrackSpec("track_12_ghost_groove_88bpm", "ghost", 88.0, TimeSignature.FOUR_FOUR, 4, _pattern_ghost_groove, has_ghost_notes=True, seed=112),
        TrackSpec("track_13_ghost_groove_104bpm", "ghost", 104.0, TimeSignature.FOUR_FOUR, 4, _pattern_ghost_groove, has_ghost_notes=True, seed=113),
        TrackSpec("track_14_fill_16th_108bpm", "fill", 108.0, TimeSignature.FOUR_FOUR, 4, _pattern_with_16th_fill, has_fills=True, seed=114),
        TrackSpec("track_15_fill_16th_155bpm", "fill", 155.0, TimeSignature.FOUR_FOUR, 4, _pattern_with_16th_fill, has_fills=True, seed=115),
        TrackSpec("track_16_fill_triplet_118bpm", "fill", 118.0, TimeSignature.FOUR_FOUR, 4, _pattern_with_triplet_fill, has_fills=True, seed=116),
        TrackSpec("track_17_3_4_waltz_76bpm", "3/4", 76.0, TimeSignature.THREE_FOUR, 4, _pattern_3_4_waltz, seed=117),
        TrackSpec("track_18_3_4_rock_132bpm", "3/4", 132.0, TimeSignature.THREE_FOUR, 4, _pattern_3_4_rock, seed=118),
        TrackSpec("track_19_6_8_groove_100bpm", "6/8", 100.0, TimeSignature.SIX_EIGHT, 4, _pattern_6_8_groove, seed=119),
        TrackSpec("track_20_6_8_ballad_72bpm", "6/8", 72.0, TimeSignature.SIX_EIGHT, 4, _pattern_6_8_ballad, has_ghost_notes=True, seed=120),
        TrackSpec("track_21_drift_accel_110bpm", "tempo_drift", 110.0, TimeSignature.FOUR_FOUR, 4, _pattern_8beat_classic, tempo_drift="accel", seed=121),
        TrackSpec("track_22_drift_ritard_130bpm", "tempo_drift", 130.0, TimeSignature.FOUR_FOUR, 4, _pattern_8beat_pop, tempo_drift="ritard", seed=122),
        TrackSpec("track_23_drift_wobble_120bpm", "tempo_drift", 120.0, TimeSignature.FOUR_FOUR, 4, _pattern_16beat_syncopated, tempo_drift="wobble", seed=123),
        TrackSpec("track_24_full_kit_168bpm", "fill", 168.0, TimeSignature.FOUR_FOUR, 4, _pattern_with_16th_fill, has_fills=True, seed=124),
    ]


# ---------------------------------------------------------------------------
# Pure-Python Drum & Accompaniment Synthesis
# ---------------------------------------------------------------------------

def _butter_filter(data: np.ndarray, cutoff: float | tuple[float, float], btype: str, sr: int) -> np.ndarray:
    nyq = 0.5 * sr
    if isinstance(cutoff, tuple):
        wn = [max(1e-4, min(0.999, c / nyq)) for c in cutoff]
    else:
        wn = max(1e-4, min(0.999, cutoff / nyq))
    b, a = butter(2, wn, btype=btype)
    return lfilter(b, a, data)


def _synth_drum_hit(instrument: DrumInstrument, velocity: int, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a clean mono drum sample for the given instrument and velocity."""
    gain = (velocity / 127.0) ** 1.25

    if instrument == DrumInstrument.KICK:
        dur = 0.35
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        freq = 48.0 + 115.0 * np.exp(-t / 0.035)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        body = np.sin(phase) * np.exp(-t / 0.11)
        click = rng.normal(0, 0.25, len(t)) * np.exp(-t / 0.005)
        click = _butter_filter(click, (1500.0, 5000.0), "band", sr)
        return (body * 0.9 + click * 0.5) * gain

    if instrument == DrumInstrument.SNARE:
        dur = 0.28
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        tone = (np.sin(2 * np.pi * 185.0 * t) + 0.5 * np.sin(2 * np.pi * 330.0 * t)) * np.exp(-t / 0.065)
        noise = rng.normal(0, 1.0, len(t)) * np.exp(-t / 0.085)
        cutoff_hi = 4500.0 if velocity < 50 else 7500.0
        noise = _butter_filter(noise, (1200.0, cutoff_hi), "band", sr)
        return (tone * 0.45 + noise * 0.65) * gain

    if instrument == DrumInstrument.HIHAT_CLOSED:
        dur = 0.09
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        metal = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (312.0, 467.0, 623.0, 811.0, 1103.0)) / 5.0
        noise = rng.normal(0, 1.0, len(t))
        raw = (0.4 * metal + 0.6 * noise) * np.exp(-t / 0.022)
        return _butter_filter(raw, 6500.0, "high", sr) * 0.65 * gain

    if instrument == DrumInstrument.HIHAT_OPEN:
        dur = 0.45
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        metal = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (312.0, 467.0, 623.0, 811.0, 1103.0)) / 5.0
        noise = rng.normal(0, 1.0, len(t))
        raw = (0.45 * metal + 0.55 * noise) * np.exp(-t / 0.16)
        return _butter_filter(raw, 5500.0, "high", sr) * 0.65 * gain

    if instrument == DrumInstrument.HIHAT_PEDAL:
        dur = 0.06
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        noise = rng.normal(0, 1.0, len(t)) * np.exp(-t / 0.014)
        return _butter_filter(noise, (3000.0, 8500.0), "band", sr) * 0.6 * gain

    if instrument in (DrumInstrument.TOM_HIGH, DrumInstrument.TOM_LOW, DrumInstrument.TOM_FLOOR):
        f_start, f_end, decay = {
            DrumInstrument.TOM_HIGH: (220.0, 145.0, 0.14),
            DrumInstrument.TOM_LOW: (155.0, 98.0, 0.18),
            DrumInstrument.TOM_FLOOR: (105.0, 64.0, 0.24),
        }[instrument]
        dur = 0.40
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        freq = f_end + (f_start - f_end) * np.exp(-t / 0.04)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        body = np.sin(phase) * np.exp(-t / decay)
        attack = rng.normal(0, 0.15, len(t)) * np.exp(-t / 0.008)
        return (body * 0.85 + attack) * gain

    if instrument == DrumInstrument.CRASH:
        dur = 1.25
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        metal = sum(np.sin(2 * np.pi * f * t) for f in (412.0, 587.0, 829.0, 1189.0, 1650.0)) / 5.0
        noise = rng.normal(0, 1.0, len(t))
        raw = (0.35 * metal + 0.65 * noise) * np.exp(-t / 0.42)
        return _butter_filter(raw, 3000.0, "high", sr) * 0.7 * gain

    # RIDE
    dur = 0.75
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    bell = (0.5 * np.sin(2 * np.pi * 840.0 * t) + 0.3 * np.sin(2 * np.pi * 1510.0 * t) + 0.2 * np.sin(2 * np.pi * 2780.0 * t))
    noise = rng.normal(0, 0.4, len(t))
    raw = (0.65 * bell + 0.35 * noise) * np.exp(-t / 0.24)
    return _butter_filter(raw, 2200.0, "high", sr) * 0.65 * gain


def _midi_to_hz(midi_note: int) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def _synth_bass_note(midi_note: int, dur_sec: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.linspace(0, dur_sec, max(1, int(sr * dur_sec)), endpoint=False)
    f = _midi_to_hz(midi_note)
    wave = 0.65 * np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t)
    env = np.minimum(1.0, t / 0.01) * np.exp(-t / max(0.08, dur_sec * 0.7))
    return wave * env * 0.45


def _synth_chord_strum(root_midi: int, dur_sec: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.linspace(0, dur_sec, max(1, int(sr * dur_sec)), endpoint=False)
    # Major triad + octave in mid register
    intervals = (12, 16, 19, 24)
    acc = np.zeros_like(t)
    for idx, iv in enumerate(intervals):
        f = _midi_to_hz(root_midi + iv)
        # Sawtooth-like warm harmonic stack
        tone = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.15 * np.sin(6 * np.pi * f * t)
        delay = idx * 0.012
        env = np.where(t >= delay, np.exp(-(t - delay) / max(0.15, dur_sec * 0.65)), 0.0)
        acc += tone * env * 0.22
    return _butter_filter(acc, 3200.0, "low", sr) * 0.35


# ---------------------------------------------------------------------------
# Timing & Track Generation
# ---------------------------------------------------------------------------

def _compute_beat_times(spec: TrackSpec) -> tuple[list[float], list[float], float]:
    """Compute (beats_sec, downbeats_sec, total_duration_sec) respecting tempo_drift."""
    bpb = int(_beats_per_bar(spec.time_signature))
    total_beats = spec.num_bars * bpb
    base_beat_dur = _beat_duration_sec(spec.bpm, spec.time_signature)

    beats_sec: list[float] = []
    downbeats_sec: list[float] = []
    t = 0.10  # small 100ms lead-in so first onset is cleanly >= 0.05s

    for beat_idx in range(total_beats):
        beats_sec.append(round(t, 6))
        if beat_idx % bpb == 0:
            downbeats_sec.append(round(t, 6))

        frac = beat_idx / max(1, total_beats - 1)
        if spec.tempo_drift == "accel":
            # Speed up by ~12% over the track
            scale = 1.0 - 0.12 * frac
        elif spec.tempo_drift == "ritard":
            # Slow down by ~14% over the track
            scale = 1.0 + 0.14 * frac
        elif spec.tempo_drift == "wobble":
            scale = 1.0 + 0.03 * math.sin(2.0 * math.pi * frac * 2.0)
        else:
            scale = 1.0

        t += base_beat_dur * scale

    # Add tail for final cymbal/snare decay
    total_duration = round(t + 0.6, 6)
    return beats_sec, downbeats_sec, total_duration


def _beat_offset_to_time(bar_idx: int, beat_offset: float, beats_sec: list[float], bpb: int, tail_beat_dur: float) -> float:
    """Interpolate a bar-relative beat_offset into absolute seconds using beats_sec."""
    global_beat = bar_idx * bpb + beat_offset
    idx = int(math.floor(global_beat))
    frac = global_beat - idx
    if idx < 0:
        return beats_sec[0]
    if idx + 1 < len(beats_sec):
        return beats_sec[idx] + frac * (beats_sec[idx + 1] - beats_sec[idx])
    return beats_sec[-1] + (global_beat - (len(beats_sec) - 1)) * tail_beat_dur


def generate_track(spec: TrackSpec, output_dir: Path) -> dict[str, object]:
    """Generate WAVs, MIDI, DrumEventList JSON, and BeatGrid JSON for a single TrackSpec."""
    rng = np.random.default_rng(spec.seed)
    bpb = int(_beats_per_bar(spec.time_signature))
    beats_sec, downbeats_sec, duration_sec = _compute_beat_times(spec)
    tail_beat_dur = _beat_duration_sec(spec.bpm, spec.time_signature)

    events: list[DrumEvent] = []
    for bar_idx in range(spec.num_bars):
        bar_notes = spec.pattern_fn(bar_idx, spec.num_bars)
        for pn in bar_notes:
            t_sec = _beat_offset_to_time(bar_idx, pn.beat_offset, beats_sec, bpb, tail_beat_dur)
            events.append(
                DrumEvent(
                    time_sec=round(t_sec, 6),
                    instrument=pn.instrument,
                    velocity=pn.velocity,
                    confidence=1.0,
                )
            )
    events.sort(key=lambda e: e.time_sec)

    event_list = DrumEventList(
        model_name="synthetic_ground_truth",
        duration_sec=duration_sec,
        events=events,
    )
    beat_grid = BeatGrid(
        bpm=spec.bpm,
        time_signature=spec.time_signature,
        downbeats_sec=downbeats_sec,
        beats_sec=beats_sec,
        tracker_name="synthetic_ground_truth",
    )

    # Synthesize isolated drums (stereo)
    n_samples = int(math.ceil(duration_sec * SAMPLE_RATE))
    drums_mono = np.zeros(n_samples, dtype=np.float64)
    drums_stereo = np.zeros((n_samples, 2), dtype=np.float64)

    pan_map = {
        DrumInstrument.KICK: 0.0,
        DrumInstrument.SNARE: -0.08,
        DrumInstrument.HIHAT_CLOSED: -0.35,
        DrumInstrument.HIHAT_OPEN: -0.35,
        DrumInstrument.HIHAT_PEDAL: -0.35,
        DrumInstrument.TOM_HIGH: -0.20,
        DrumInstrument.TOM_LOW: 0.15,
        DrumInstrument.TOM_FLOOR: 0.35,
        DrumInstrument.CRASH: -0.45,
        DrumInstrument.RIDE: 0.40,
    }

    for ev in events:
        hit = _synth_drum_hit(ev.instrument, ev.velocity, rng, SAMPLE_RATE)
        start = int(round(ev.time_sec * SAMPLE_RATE))
        end = min(n_samples, start + len(hit))
        if start < n_samples and end > start:
            seg = hit[: end - start]
            drums_mono[start:end] += seg
            pan = pan_map.get(ev.instrument, 0.0)
            left_gain = math.sqrt(0.5 * (1.0 - pan))
            right_gain = math.sqrt(0.5 * (1.0 + pan))
            drums_stereo[start:end, 0] += seg * left_gain
            drums_stereo[start:end, 1] += seg * right_gain

    peak_drums = float(np.max(np.abs(drums_stereo)))
    if peak_drums > 1e-6:
        drums_stereo = drums_stereo * (0.89 / peak_drums)

    # Synthesize accompaniment (bass + chords)
    accomp_stereo = np.zeros((n_samples, 2), dtype=np.float64)
    for bar_idx in range(spec.num_bars):
        root = spec.chord_roots[bar_idx % len(spec.chord_roots)]
        bar_start_t = downbeats_sec[bar_idx]
        bar_end_t = downbeats_sec[bar_idx + 1] if bar_idx + 1 < len(downbeats_sec) else duration_sec - 0.5
        bar_dur = max(0.25, bar_end_t - bar_start_t)

        # Chord strum on downbeat
        chord_wav = _synth_chord_strum(root, bar_dur * 0.9, SAMPLE_RATE)
        c_start = int(round(bar_start_t * SAMPLE_RATE))
        c_end = min(n_samples, c_start + len(chord_wav))
        if c_end > c_start:
            accomp_stereo[c_start:c_end, 0] += chord_wav[: c_end - c_start] * 0.7
            accomp_stereo[c_start:c_end, 1] += chord_wav[: c_end - c_start] * 0.9

        # Bass notes on beats 0 and 2 (or 0 and 3 in 6/8)
        bass_beats = [0, 2] if bpb >= 4 else [0]
        if bpb == 6:
            bass_beats = [0, 3]
        for bb in bass_beats:
            note_midi = root - 12 if bb == 0 else root - 5
            b_t = _beat_offset_to_time(bar_idx, float(bb), beats_sec, bpb, tail_beat_dur)
            bass_wav = _synth_bass_note(note_midi, tail_beat_dur * 1.4, SAMPLE_RATE)
            b_start = int(round(b_t * SAMPLE_RATE))
            b_end = min(n_samples, b_start + len(bass_wav))
            if b_end > b_start:
                accomp_stereo[b_start:b_end, 0] += bass_wav[: b_end - b_start]
                accomp_stereo[b_start:b_end, 1] += bass_wav[: b_end - b_start]

    mix_stereo = drums_stereo * 0.78 + accomp_stereo * 0.55
    peak_mix = float(np.max(np.abs(mix_stereo)))
    if peak_mix > 1e-6:
        mix_stereo = mix_stereo * (0.89 / peak_mix)

    # Save WAVs
    drums_wav_path = output_dir / f"{spec.track_id}_drums.wav"
    mix_wav_path = output_dir / f"{spec.track_id}_mix.wav"
    sf.write(drums_wav_path, drums_stereo.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
    sf.write(mix_wav_path, mix_stereo.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")

    # Save MIDI using mido
    midi_path = output_dir / f"{spec.track_id}.mid"
    _write_midi_file(spec, events, downbeats_sec, duration_sec, midi_path)

    # Save ground-truth JSONs
    events_path = output_dir / f"{spec.track_id}_events.json"
    beat_grid_path = output_dir / f"{spec.track_id}_beat_grid.json"
    events_path.write_text(event_list.model_dump_json(indent=2), encoding="utf-8")
    beat_grid_path.write_text(beat_grid.model_dump_json(indent=2), encoding="utf-8")

    return {
        "track_id": spec.track_id,
        "category": spec.category,
        "bpm": spec.bpm,
        "time_signature": spec.time_signature.value,
        "tempo_drift": spec.tempo_drift,
        "has_ghost_notes": spec.has_ghost_notes,
        "has_fills": spec.has_fills,
        "duration_sec": duration_sec,
        "num_events": len(events),
        "drums_wav": drums_wav_path.name,
        "mix_wav": mix_wav_path.name,
        "midi": midi_path.name,
        "events_json": events_path.name,
        "beat_grid_json": beat_grid_path.name,
    }


def _write_midi_file(
    spec: TrackSpec,
    events: list[DrumEvent],
    downbeats_sec: list[float],
    duration_sec: float,
    midi_path: Path,
) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    drum_track = mido.MidiTrack()
    mid.tracks.append(drum_track)

    tempo_us = mido.bpm2tempo(spec.bpm)
    drum_track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    num, den = (int(x) for x in spec.time_signature.value.split("/"))
    drum_track.append(mido.MetaMessage("time_signature", numerator=num, denominator=den, time=0))

    # Convert seconds to ticks at nominal BPM
    def sec_to_ticks(sec: float) -> int:
        return max(0, int(round(mido.second2tick(sec, mid.ticks_per_beat, tempo_us))))

    midi_msgs: list[tuple[int, mido.Message]] = []
    for ev in events:
        note = GM_MIDI_MAP[ev.instrument]
        on_tick = sec_to_ticks(ev.time_sec)
        off_tick = on_tick + 60
        midi_msgs.append((on_tick, mido.Message("note_on", channel=9, note=note, velocity=ev.velocity, time=0)))
        midi_msgs.append((off_tick, mido.Message("note_off", channel=9, note=note, velocity=0, time=0)))

    midi_msgs.sort(key=lambda pair: pair[0])
    prev_tick = 0
    for tick, msg in midi_msgs:
        delta = max(0, tick - prev_tick)
        drum_track.append(msg.copy(time=delta))
        prev_tick = tick

    mid.save(str(midi_path))


def generate_dataset(output_dir: Path = DEFAULT_OUTPUT_DIR) -> list[dict[str, object]]:
    """Generate the full synthetic dataset in `output_dir` and return manifest entries."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = build_track_specs()
    manifest = [generate_track(spec, output_dir) for spec in specs]
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"version": "1.0", "tracks": manifest}, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic drum MIDI/WAV evaluation dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Target directory for dataset files.")
    args = parser.parse_args()
    manifest = generate_dataset(args.output_dir)
    print(f"Generated {len(manifest)} tracks in {args.output_dir}")


if __name__ == "__main__":
    main()
