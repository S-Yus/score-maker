"""Unit tests for dataset generation and evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import mido
import soundfile as sf

from contracts.models import (
    BeatGrid,
    DrumEvent,
    DrumEventList,
    DrumInstrument,
    QuantizedMeasure,
    QuantizedNote,
    QuantizedScore,
    TimeSignature,
)
from eval.generate_dataset import build_track_specs, generate_track
from eval.run_eval import (
    compute_onset_f1_by_group,
    evaluate_quantized_score,
    format_markdown_report,
    is_bpm_accurate,
    run_evaluation,
)


def test_dataset_specs_diversity() -> None:
    specs = build_track_specs()
    assert len(specs) >= 20
    bpms = [s.bpm for s in specs]
    assert min(bpms) <= 75.0
    assert max(bpms) >= 175.0

    time_sigs = {s.time_signature for s in specs}
    assert time_sigs == {TimeSignature.FOUR_FOUR, TimeSignature.THREE_FOUR, TimeSignature.SIX_EIGHT}

    categories = {s.category for s in specs}
    assert {"8-beat", "16-beat", "shuffle", "fill", "ghost", "tempo_drift"}.issubset(categories)
    assert any(s.tempo_drift != "none" for s in specs)
    assert any(s.has_ghost_notes for s in specs)
    assert any(s.has_fills for s in specs)


def test_generate_single_track_outputs(tmp_path: Path) -> None:
    specs = build_track_specs()
    entry = generate_track(specs[0], tmp_path)

    drums_wav = tmp_path / entry["drums_wav"]
    mix_wav = tmp_path / entry["mix_wav"]
    midi_file = tmp_path / entry["midi"]
    events_json = tmp_path / entry["events_json"]
    grid_json = tmp_path / entry["beat_grid_json"]

    assert drums_wav.exists() and mix_wav.exists()
    assert midi_file.exists() and events_json.exists() and grid_json.exists()

    data, sr = sf.read(drums_wav)
    assert sr == 44100
    assert data.ndim == 2 and data.shape[1] == 2

    mix_data, mix_sr = sf.read(mix_wav)
    assert mix_sr == 44100
    assert mix_data.shape == data.shape

    mid = mido.MidiFile(str(midi_file))
    assert len(mid.tracks) >= 1

    ev_list = DrumEventList.model_validate_json(events_json.read_text(encoding="utf-8"))
    assert len(ev_list.events) > 0
    grid = BeatGrid.model_validate_json(grid_json.read_text(encoding="utf-8"))
    assert grid.bpm == specs[0].bpm
    assert len(grid.downbeats_sec) == specs[0].num_bars


def test_onset_f1_by_group() -> None:
    gt = DrumEventList(
        model_name="gt",
        duration_sec=4.0,
        events=[
            DrumEvent(time_sec=0.50, instrument=DrumInstrument.KICK, velocity=100, confidence=1.0),
            DrumEvent(time_sec=1.00, instrument=DrumInstrument.SNARE, velocity=100, confidence=1.0),
            DrumEvent(time_sec=1.50, instrument=DrumInstrument.HIHAT_CLOSED, velocity=80, confidence=1.0),
        ],
    )
    # Within +/- 50ms tolerance for kick & snare; >50ms off for hihat
    est = DrumEventList(
        model_name="est",
        duration_sec=4.0,
        events=[
            DrumEvent(time_sec=0.53, instrument=DrumInstrument.KICK, velocity=100, confidence=0.9),
            DrumEvent(time_sec=0.97, instrument=DrumInstrument.SNARE, velocity=100, confidence=0.9),
            DrumEvent(time_sec=1.60, instrument=DrumInstrument.HIHAT_OPEN, velocity=80, confidence=0.9),
        ],
    )
    groups, overall = compute_onset_f1_by_group(gt, est, window=0.050)
    assert groups["kick"] == 1.0
    assert groups["snare"] == 1.0
    assert groups["hihat"] == 0.0
    assert groups["toms"] is None
    assert abs(overall - (2.0 / 3.0)) < 1e-6


def test_bpm_accuracy() -> None:
    assert is_bpm_accurate(120.0, 122.0) is True   # +1.67%
    assert is_bpm_accurate(120.0, 117.6) is True   # -2.0%
    assert is_bpm_accurate(120.0, 123.5) is False  # +2.9%
    assert is_bpm_accurate(120.0, None) is False


def test_quantized_score_evaluation_and_bar_errors() -> None:
    grid = BeatGrid(
        bpm=120.0,
        time_signature=TimeSignature.FOUR_FOUR,
        downbeats_sec=[0.0, 2.0],
        beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    )
    gt = DrumEventList(
        model_name="gt",
        duration_sec=4.0,
        events=[
            DrumEvent(time_sec=0.0, instrument=DrumInstrument.KICK, velocity=110, confidence=1.0),
            DrumEvent(time_sec=0.5, instrument=DrumInstrument.SNARE, velocity=110, confidence=1.0),
            DrumEvent(time_sec=2.0, instrument=DrumInstrument.KICK, velocity=110, confidence=1.0),
        ],
    )
    good_score = QuantizedScore(
        bpm=120.0,
        time_signature=TimeSignature.FOUR_FOUR,
        measures=[
            QuantizedMeasure(
                measure_number=1,
                notes=[
                    QuantizedNote(position_16th=0.0, instrument=DrumInstrument.KICK),
                    QuantizedNote(position_16th=4.0, instrument=DrumInstrument.SNARE),
                ],
            ),
            QuantizedMeasure(
                measure_number=2,
                notes=[
                    QuantizedNote(position_16th=0.0, instrument=DrumInstrument.KICK),
                ],
            ),
        ],
    )
    acc, errs = evaluate_quantized_score(good_score, gt, grid)
    assert acc == 1.0
    assert errs == 0

    overfull_score = QuantizedScore(
        bpm=120.0,
        time_signature=TimeSignature.FOUR_FOUR,
        measures=[
            QuantizedMeasure(
                measure_number=1,
                notes=[QuantizedNote(position_16th=16.5, instrument=DrumInstrument.KICK)],
            ),
            QuantizedMeasure(measure_number=2, notes=[]),
        ],
    )
    _, errs2 = evaluate_quantized_score(overfull_score, gt, grid)
    assert errs2 >= 1


def test_run_evaluation_dry_run(tmp_path: Path) -> None:
    out_md = tmp_path / "report.md"
    results = run_evaluation(output_path=out_md, max_tracks=3, dry_run=True)
    assert len(results) == 3
    assert all(r.error is None and r.overall_f1 == 1.0 for r in results)
    text = out_md.read_text(encoding="utf-8")
    assert "Drum Score Maker" in text
    assert "100.0%" in text
