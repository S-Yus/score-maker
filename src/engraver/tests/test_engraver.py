"""Comprehensive unit tests for Stage D (src/engraver)."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mido
import pytest
import yaml

from contracts.models import (
    Articulation,
    BeatGrid,
    DrumEvent,
    DrumEventList,
    DrumInstrument,
    ErrorCode,
    QuantizedMeasure,
    QuantizedNote,
    QuantizedScore,
    QuantizeResolution,
    RerenderRequest,
    TimeSignature,
)
from contracts.pipeline import PipelineError
from src.engraver import engrave_score, quantize_events
from src.engraver.notation_map import load_notation_map
from src.engraver.rhythm import measure_to_rhythm_tokens


@pytest.fixture()
def default_config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent.parent.parent / "config" / "default.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _write_inputs(
    tmp_path: Path,
    events: list[DrumEvent],
    duration_sec: float,
    bpm: float = 120.0,
    ts: TimeSignature = TimeSignature.FOUR_FOUR,
    downbeats_sec: list[float] | None = None,
) -> tuple[Path, Path, Path]:
    ev_path = tmp_path / "events.json"
    bg_path = tmp_path / "beat_grid.json"
    sc_path = tmp_path / "score.json"
    ev_path.write_text(
        DrumEventList(model_name="test", duration_sec=duration_sec, events=events).model_dump_json(),
        encoding="utf-8",
    )
    bg_path.write_text(
        BeatGrid(
            bpm=bpm,
            time_signature=ts,
            downbeats_sec=downbeats_sec or [],
        ).model_dump_json(),
        encoding="utf-8",
    )
    return ev_path, bg_path, sc_path


def _assert_musicxml_measure_durations_exact(musicxml_path: Path, expected_divs: int) -> None:
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    assert root.tag == "score-partwise"
    for measure in root.findall("./part/measure"):
        voice_totals: dict[str, int] = {}
        for note in measure.findall("note"):
            voice = note.findtext("voice") or "1"
            if note.find("chord") is not None:
                continue
            dur = int(note.findtext("duration") or "0")
            voice_totals[voice] = voice_totals.get(voice, 0) + dur
        assert voice_totals.get("1") == expected_divs, f"Measure {measure.get('number')} voice 1 mismatch"
        assert voice_totals.get("2") == expected_divs, f"Measure {measure.get('number')} voice 2 mismatch"


def test_quantize_4_4_jitter_and_ghost_notes(tmp_path: Path, default_config: dict) -> None:
    # 120 BPM => 1 quarter = 0.5s, 1 16th = 0.125s, 1 bar = 2.0s
    events = [
        DrumEvent(time_sec=0.008, instrument=DrumInstrument.KICK, velocity=110, confidence=0.95),
        DrumEvent(time_sec=0.242, instrument=DrumInstrument.HIHAT_CLOSED, velocity=85, confidence=0.9),
        DrumEvent(time_sec=0.505, instrument=DrumInstrument.SNARE, velocity=105, confidence=0.95),
        # Ghost note (velocity 30 <= 45) at 16th slot 7 (0.875s) with jitter
        DrumEvent(time_sec=0.883, instrument=DrumInstrument.SNARE, velocity=30, confidence=0.85),
        # Low confidence event (< 0.20) should be dropped
        DrumEvent(time_sec=1.250, instrument=DrumInstrument.CRASH, velocity=100, confidence=0.10),
        DrumEvent(time_sec=1.745, instrument=DrumInstrument.HIHAT_OPEN, velocity=95, confidence=0.9),
    ]
    ev_path, bg_path, sc_path = _write_inputs(tmp_path, events, duration_sec=2.0, bpm=120.0)
    score = quantize_events(ev_path, bg_path, sc_path, default_config)

    assert len(score.measures) == 1
    notes = score.measures[0].notes
    assert all(n.instrument != DrumInstrument.CRASH for n in notes)

    by_inst_pos = {(n.instrument, n.position_16th): n for n in notes}
    assert (DrumInstrument.KICK, 0.0) in by_inst_pos
    assert (DrumInstrument.HIHAT_CLOSED, 2.0) in by_inst_pos
    assert (DrumInstrument.SNARE, 4.0) in by_inst_pos

    ghost = by_inst_pos[(DrumInstrument.SNARE, 7.0)]
    assert ghost.is_ghost is True
    assert ghost.articulation == Articulation.GHOST

    hho = by_inst_pos[(DrumInstrument.HIHAT_OPEN, 14.0)]
    assert hho.articulation == Articulation.OPEN


def test_quantize_mixed_16th_and_triplet(tmp_path: Path, default_config: dict) -> None:
    # 120 BPM: beat 0 = straight 16ths (0.0, 0.125, 0.25), beat 1 = 8th triplets (0.5, 0.6667, 0.8333)
    events = [
        DrumEvent(time_sec=0.0, instrument=DrumInstrument.HIHAT_CLOSED, velocity=90, confidence=0.9),
        DrumEvent(time_sec=0.125, instrument=DrumInstrument.HIHAT_CLOSED, velocity=85, confidence=0.9),
        DrumEvent(time_sec=0.250, instrument=DrumInstrument.HIHAT_CLOSED, velocity=90, confidence=0.9),
        DrumEvent(time_sec=0.500, instrument=DrumInstrument.SNARE, velocity=100, confidence=0.9),
        DrumEvent(time_sec=0.500 + 0.5 / 3.0, instrument=DrumInstrument.SNARE, velocity=95, confidence=0.9),
        DrumEvent(time_sec=0.500 + 1.0 / 3.0, instrument=DrumInstrument.SNARE, velocity=95, confidence=0.9),
    ]
    ev_path, bg_path, sc_path = _write_inputs(tmp_path, events, duration_sec=2.0, bpm=120.0)
    score = quantize_events(ev_path, bg_path, sc_path, default_config)

    notes = score.measures[0].notes
    positions = [n.position_16th for n in notes]
    assert positions[0:3] == [0.0, 1.0, 2.0]
    assert positions[3] == 4.0
    assert abs(positions[4] - 5.3333) < 1e-3
    assert abs(positions[5] - 6.6667) < 1e-3
    assert notes[4].tuplet == "triplet_8"
    assert notes[5].tuplet == "triplet_8"


def test_quantize_and_engrave_3_4_and_6_8(tmp_path: Path, default_config: dict) -> None:
    for ts, sub_name in [(TimeSignature.THREE_FOUR, "ts_3_4"), (TimeSignature.SIX_EIGHT, "ts_6_8")]:
        work = tmp_path / sub_name
        work.mkdir()
        # 120 BPM: 3/4 bar = 1.5s (12 16ths), 6/8 bar = 1.5s (12 16ths)
        events = [
            DrumEvent(time_sec=0.0, instrument=DrumInstrument.KICK, velocity=110, confidence=0.95),
            DrumEvent(time_sec=0.25, instrument=DrumInstrument.HIHAT_CLOSED, velocity=80, confidence=0.9),
            DrumEvent(time_sec=0.50, instrument=DrumInstrument.SNARE, velocity=100, confidence=0.95),
            DrumEvent(time_sec=0.75, instrument=DrumInstrument.HIHAT_CLOSED, velocity=80, confidence=0.9),
            DrumEvent(time_sec=1.00, instrument=DrumInstrument.TOM_HIGH, velocity=95, confidence=0.9),
            DrumEvent(time_sec=1.25, instrument=DrumInstrument.TOM_FLOOR, velocity=95, confidence=0.9),
            DrumEvent(time_sec=1.50, instrument=DrumInstrument.KICK, velocity=110, confidence=0.95),
        ]
        ev_path, bg_path, sc_path = _write_inputs(
            work, events, duration_sec=3.0, bpm=120.0, ts=ts
        )
        score = quantize_events(ev_path, bg_path, sc_path, default_config)
        assert score.time_signature == ts
        assert len(score.measures) == 2

        out_dir = work / "engraved"
        outputs = engrave_score(sc_path, out_dir, default_config)

        pdf = Path(outputs.pdf_path)
        mid = Path(outputs.midi_path)
        mxml = Path(outputs.musicxml_path)
        assert pdf.is_file() and pdf.read_bytes().startswith(b"%PDF-")
        assert mid.is_file()
        assert mxml.is_file()
        _assert_musicxml_measure_durations_exact(mxml, expected_divs=36)


def test_rhythm_consolidation_exact_measure_totals() -> None:
    # Test all 16 combinations of a 4-16th beat in 4/4 sum to 16 16ths
    for mask in range(16):
        notes = [
            QuantizedNote(position_16th=float(bit), instrument=DrumInstrument.SNARE)
            for bit in range(4)
            if (mask >> bit) & 1
        ]
        measure = QuantizedMeasure(measure_number=1, notes=notes)
        tokens = measure_to_rhythm_tokens(measure, notes, TimeSignature.FOUR_FOUR)
        assert sum(t.duration_16ths for t in tokens) == Fraction(16, 1)

    # Test 3/4 with triplet beat
    trip_notes = [
        QuantizedNote(position_16th=0.0, instrument=DrumInstrument.SNARE),
        QuantizedNote(position_16th=1.3333, instrument=DrumInstrument.SNARE, tuplet="triplet_8"),
        QuantizedNote(position_16th=2.6667, instrument=DrumInstrument.SNARE, tuplet="triplet_8"),
    ]
    m34 = QuantizedMeasure(measure_number=1, notes=trip_notes)
    tokens_34 = measure_to_rhythm_tokens(m34, trip_notes, TimeSignature.THREE_FOUR)
    assert sum(t.duration_16ths for t in tokens_34) == Fraction(12, 1)

    # Test 6/8
    notes_68 = [
        QuantizedNote(position_16th=0.0, instrument=DrumInstrument.KICK),
        QuantizedNote(position_16th=3.0, instrument=DrumInstrument.SNARE),
        QuantizedNote(position_16th=6.0, instrument=DrumInstrument.TOM_LOW),
    ]
    m68 = QuantizedMeasure(measure_number=1, notes=notes_68)
    tokens_68 = measure_to_rhythm_tokens(m68, notes_68, TimeSignature.SIX_EIGHT)
    assert sum(t.duration_16ths for t in tokens_68) == Fraction(12, 1)


def test_repeat_bars_and_pdf_midi_musicxml_validity(tmp_path: Path, default_config: dict) -> None:
    # 4 identical bars of 4/4 at 120 BPM
    events: list[DrumEvent] = []
    for bar in range(4):
        b0 = bar * 2.0
        events.append(DrumEvent(time_sec=b0 + 0.0, instrument=DrumInstrument.KICK, velocity=110, confidence=0.95))
        events.append(DrumEvent(time_sec=b0 + 0.5, instrument=DrumInstrument.SNARE, velocity=100, confidence=0.95))
        events.append(DrumEvent(time_sec=b0 + 1.0, instrument=DrumInstrument.HIHAT_PEDAL, velocity=85, confidence=0.9))
        events.append(DrumEvent(time_sec=b0 + 1.5, instrument=DrumInstrument.RIDE, velocity=90, confidence=0.9))

    ev_path, bg_path, sc_path = _write_inputs(tmp_path, events, duration_sec=8.0, bpm=120.0)
    score = quantize_events(
        ev_path,
        bg_path,
        sc_path,
        default_config,
        overrides=RerenderRequest(use_repeat_bars=True),
    )
    assert score.use_repeat_bars is True

    progress_events: list[tuple[int, str]] = []
    out_dir = tmp_path / "out_rep"
    outputs = engrave_score(
        sc_path, out_dir, default_config, progress_cb=lambda p, m: progress_events.append((p, m))
    )
    assert progress_events[-1][0] == 100
    assert outputs.engine_name == "lilypond"

    ly_text = (out_dir / "score.ly").read_text(encoding="utf-8")
    assert "\\repeat percent 4" in ly_text

    # Verify PDF via pdfinfo
    pdf_info = subprocess.run(["pdfinfo", outputs.pdf_path], capture_output=True, text=True, check=True)
    assert "Pages:" in pdf_info.stdout

    # Verify MIDI GM drum notes on channel 9 (MIDI channel 10)
    mid = mido.MidiFile(outputs.midi_path)
    note_ons = [msg for msg in mid.tracks[0] if msg.type == "note_on" and msg.velocity > 0]
    notation_map = load_notation_map()
    expected_midi_notes = {
        notation_map[DrumInstrument.KICK].gm_midi_note,
        notation_map[DrumInstrument.SNARE].gm_midi_note,
        notation_map[DrumInstrument.HIHAT_PEDAL].gm_midi_note,
        notation_map[DrumInstrument.RIDE].gm_midi_note,
    }
    assert {m.note for m in note_ons} == expected_midi_notes
    assert all(m.channel == 9 for m in note_ons)

    # Verify MusicXML repeat markers and exact durations
    _assert_musicxml_measure_durations_exact(Path(outputs.musicxml_path), expected_divs=48)
    mxml_text = Path(outputs.musicxml_path).read_text(encoding="utf-8")
    assert '<measure-repeat type="start">1</measure-repeat>' in mxml_text

    # Re-render with use_repeat_bars=False
    sc_no_rep = tmp_path / "score_norep.json"
    quantize_events(
        ev_path,
        bg_path,
        sc_no_rep,
        default_config,
        overrides=RerenderRequest(use_repeat_bars=False, bpm=140.0),
    )
    out_norep = engrave_score(sc_no_rep, tmp_path / "out_norep", default_config)
    ly_norep = (tmp_path / "out_norep" / "score.ly").read_text(encoding="utf-8")
    assert "\\repeat percent" not in ly_norep
    assert "\\tempo 4 = 140" in ly_norep
    assert out_norep.metadata["bpm"] == 140.0


def test_error_handling_missing_input(tmp_path: Path, default_config: dict) -> None:
    with pytest.raises(PipelineError) as exc_info:
        quantize_events(
            tmp_path / "missing.json",
            tmp_path / "missing_bg.json",
            tmp_path / "out.json",
            default_config,
        )
    assert exc_info.value.error.code == ErrorCode.ENGRAVING_FAILED

    with pytest.raises(PipelineError) as exc_info2:
        engrave_score(tmp_path / "missing_score.json", tmp_path / "out", default_config)
    assert exc_info2.value.error.code == ErrorCode.ENGRAVING_FAILED


def test_6_8_downbeats_with_decay_tail_measure_count(tmp_path: Path, default_config: dict) -> None:
    # 4 bars of 6/8 at 100 BPM (1.8s/bar) with 0.1s lead-in and 0.6s decay tail (duration=7.9s)
    downbeats = [0.1, 1.9, 3.7, 5.5]
    events = []
    for db in downbeats:
        for eighth in range(6):
            events.append(
                DrumEvent(
                    time_sec=db + eighth * 0.3,
                    instrument=DrumInstrument.HIHAT_CLOSED,
                    velocity=90,
                    confidence=0.95,
                )
            )
    ev_path, bg_path, sc_path = _write_inputs(
        tmp_path,
        events,
        duration_sec=7.9,
        bpm=100.0,
        ts=TimeSignature.SIX_EIGHT,
        downbeats_sec=downbeats,
    )
    score = quantize_events(ev_path, bg_path, sc_path, default_config)
    assert len(score.measures) == 4


def test_triplet_carryover_to_next_beat_clears_tuplet(tmp_path: Path, default_config: dict) -> None:
    # 120 BPM (quarter = 0.5s): beat 0 has triplet notes + one late note at 0.49s snapping to beat 1 (4.0 16ths)
    events = [
        DrumEvent(time_sec=0.0, instrument=DrumInstrument.KICK, velocity=100, confidence=0.95),
        DrumEvent(time_sec=0.5 / 3.0, instrument=DrumInstrument.SNARE, velocity=95, confidence=0.95),
        DrumEvent(time_sec=0.49, instrument=DrumInstrument.HIHAT_CLOSED, velocity=90, confidence=0.95),
    ]
    ev_path, bg_path, sc_path = _write_inputs(tmp_path, events, duration_sec=2.0, bpm=120.0)
    score = quantize_events(
        ev_path,
        bg_path,
        sc_path,
        default_config,
        overrides=RerenderRequest(quantize_resolution=QuantizeResolution.TRIPLET_8),
    )
    by_pos = {n.position_16th: n for n in score.measures[0].notes}
    assert 4.0 in by_pos
    assert by_pos[4.0].tuplet == "none"


def test_trims_trailing_empty_measures_preserving_interior_empty_bars(
    tmp_path: Path, default_config: dict
) -> None:
    # 3 bars with notes in bar 1 and bar 3, empty bar 2, plus a 4th closing downbeat
    downbeats = [0.0, 2.0, 4.0, 6.0]
    events = [
        DrumEvent(time_sec=0.0, instrument=DrumInstrument.KICK, velocity=100, confidence=0.95),
        DrumEvent(time_sec=4.0, instrument=DrumInstrument.SNARE, velocity=100, confidence=0.95),
    ]
    ev_path, bg_path, sc_path = _write_inputs(
        tmp_path,
        events,
        duration_sec=6.5,
        bpm=120.0,
        ts=TimeSignature.FOUR_FOUR,
        downbeats_sec=downbeats,
    )
    score = quantize_events(ev_path, bg_path, sc_path, default_config)
    assert len(score.measures) == 3
    assert len(score.measures[0].notes) == 1
    assert len(score.measures[1].notes) == 0  # interior empty bar preserved
    assert len(score.measures[2].notes) == 1

    # Entirely empty score still keeps 1 measure
    ev_empty, bg_empty, sc_empty = _write_inputs(
        tmp_path / "empty" if False else tmp_path,
        [],
        duration_sec=4.0,
        bpm=120.0,
        ts=TimeSignature.FOUR_FOUR,
        downbeats_sec=[0.0, 2.0, 4.0],
    )
    empty_score = quantize_events(ev_empty, bg_empty, sc_empty, default_config)
    assert len(empty_score.measures) == 1


def test_local_tempo_changes_in_quantizer_lilypond_midi_musicxml(
    tmp_path: Path, default_config: dict
) -> None:
    # 4 bars of 4/4 accelerating: bar 1 = 120 BPM (2.0s), bar 2 = 120 BPM (2.0s),
    # bar 3 = 150 BPM (1.6s), bar 4 = 150 BPM (1.6s) -> downbeats at 0.0, 2.0, 4.0, 5.6, 7.2
    downbeats = [0.0, 2.0, 4.0, 5.6, 7.2]
    events = []
    for m_idx in range(4):
        b0 = downbeats[m_idx]
        bar_dur = downbeats[m_idx + 1] - b0
        events.append(DrumEvent(time_sec=b0, instrument=DrumInstrument.KICK, velocity=110, confidence=0.95))
        events.append(DrumEvent(time_sec=b0 + bar_dur * 0.25, instrument=DrumInstrument.SNARE, velocity=105, confidence=0.95))

    ev_path, bg_path, sc_path = _write_inputs(
        tmp_path,
        events,
        duration_sec=7.2,
        bpm=130.0,
        ts=TimeSignature.FOUR_FOUR,
        downbeats_sec=downbeats,
    )
    score = quantize_events(ev_path, bg_path, sc_path, default_config)
    assert len(score.measures) == 4
    assert score.bpm == 120.0
    assert score.measures[0].bpm is None
    assert score.measures[1].bpm is None
    assert score.measures[2].bpm == 150.0
    assert score.measures[3].bpm is None

    out_dir = tmp_path / "tempo_out"
    outputs = engrave_score(sc_path, out_dir, default_config)

    # LilyPond has both \tempo 4 = 120 and \tempo 4 = 150, and does NOT collapse bar 2+3 into % repeat
    ly_text = (out_dir / "score.ly").read_text(encoding="utf-8")
    assert "\\tempo 4 = 120" in ly_text
    assert "\\tempo 4 = 150" in ly_text
    assert "\\repeat percent 2" in ly_text  # bars 1-2 only, not crossing bar 3 tempo change

    # MIDI has both 120 BPM and 150 BPM set_tempo meta messages
    mid = mido.MidiFile(outputs.midi_path)
    tempos = [round(mido.tempo2bpm(msg.tempo), 1) for msg in mid.tracks[0] if msg.type == "set_tempo"]
    assert tempos == [120.0, 150.0]

    # MusicXML has both 120 and 150 sound tempos
    root = ET.parse(outputs.musicxml_path).getroot()
    xml_tempos = [s.get("tempo") for s in root.findall(".//sound")]
    assert xml_tempos == ["120.0", "150.0"]

    # Overriding BPM suppresses per-measure local tempos
    sc_ovr = tmp_path / "score_ovr.json"
    ovr_score = quantize_events(
        ev_path, bg_path, sc_ovr, default_config, overrides=RerenderRequest(bpm=140.0)
    )
    assert ovr_score.bpm == 140.0
    assert all(m.bpm is None for m in ovr_score.measures)




