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
    load_ground_truth_from_midi,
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


def _write_test_midi(midi_path: Path, bpm: float = 100.0, num: int = 3, den: int = 4) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    track.append(mido.MetaMessage("time_signature", numerator=num, denominator=den, time=0))
    # Add GM drum aliases at 0, 1, 2 beats
    notes = [
        (0, 35, 110),    # acoustic bass drum -> kick
        (0, 55, 100),    # splash -> crash
        (480, 37, 95),   # side stick -> snare
        (480, 42, 80),   # closed hihat
        (960, 43, 100),  # high floor tom -> tom_floor
        (960, 59, 90),   # ride cymbal 2 -> ride
    ]
    events = []
    for tick, note, vel in notes:
        events.append((tick, mido.Message("note_on", channel=9, note=note, velocity=vel, time=0)))
        events.append((tick + 60, mido.Message("note_off", channel=9, note=note, velocity=0, time=0)))
    events.sort(key=lambda pair: pair[0])
    prev = 0
    for tick, msg in events:
        track.append(msg.copy(time=tick - prev))
        prev = tick
    mid.save(str(midi_path))


def test_load_ground_truth_from_midi(tmp_path: Path) -> None:
    midi_path = tmp_path / "custom.mid"
    _write_test_midi(midi_path, bpm=100.0, num=3, den=4)

    events, grid = load_ground_truth_from_midi(midi_path)
    assert abs(grid.bpm - 100.0) < 0.1
    assert grid.time_signature == TimeSignature.THREE_FOUR
    assert len(grid.beats_sec) >= 2
    assert len(grid.downbeats_sec) >= 1

    instruments = {e.instrument for e in events.events}
    assert instruments == {
        DrumInstrument.KICK,
        DrumInstrument.CRASH,
        DrumInstrument.SNARE,
        DrumInstrument.HIHAT_CLOSED,
        DrumInstrument.TOM_FLOOR,
        DrumInstrument.RIDE,
    }


def test_run_evaluation_custom_manifest_with_midi(tmp_path: Path) -> None:
    import numpy as np

    sub = tmp_path / "real_eval"
    audio_dir = sub / "audio"
    midi_dir = sub / "midi"
    audio_dir.mkdir(parents=True)
    midi_dir.mkdir(parents=True)

    wav_path = audio_dir / "song1.wav"
    sf.write(wav_path, np.zeros((44100 * 3, 2), dtype=np.float32), 44100)
    midi_path = midi_dir / "song1.mid"
    _write_test_midi(midi_path, bpm=120.0, num=4, den=4)

    manifest_path = sub / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "tracks": [
                    {
                        "track_id": "real_song_1",
                        "audio_path": "audio/song1.wav",
                        "midi_path": "midi/song1.mid",
                        "category": "rock",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    out_md = tmp_path / "real_eval.md"
    results = run_evaluation(
        manifest_path=manifest_path,
        output_path=out_md,
        model_override="conformer_10class",
        dry_run=True,
    )
    assert len(results) == 1
    assert results[0].error is None
    assert results[0].track_id == "real_song_1"
    assert results[0].category == "rock"
    assert abs(results[0].duration_sec - 3.0) < 0.05
    assert results[0].overall_f1 == 1.0
    report = out_md.read_text(encoding="utf-8")
    assert "model=conformer_10class" in report
    assert "real_song_1" in report
