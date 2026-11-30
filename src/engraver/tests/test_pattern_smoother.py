"""Unit tests for beat-synchronous groove pattern smoothing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from contracts.models import (
    Articulation,
    DrumInstrument,
    QuantizedMeasure,
    QuantizedNote,
    QuantizedScore,
    TimeSignature,
)
from src.engraver.pattern_smoother import smooth_groove_patterns


@pytest.fixture()
def default_config() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent.parent.parent / "config" / "default.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _make_groove_bar(
    measure_number: int,
    *,
    drop_hh_at: float | None = None,
    extra_stray_hh_at: float | None = None,
    include_tom_fill: bool = False,
) -> QuantizedMeasure:
    notes: list[QuantizedNote] = [
        QuantizedNote(position_16th=0.0, instrument=DrumInstrument.KICK, velocity=110),
        QuantizedNote(position_16th=4.0, instrument=DrumInstrument.SNARE, velocity=105),
        QuantizedNote(position_16th=8.0, instrument=DrumInstrument.KICK, velocity=108),
        QuantizedNote(position_16th=12.0, instrument=DrumInstrument.SNARE, velocity=105),
    ]
    for pos in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0):
        if drop_hh_at is not None and abs(pos - drop_hh_at) < 1e-6:
            continue
        notes.append(QuantizedNote(position_16th=pos, instrument=DrumInstrument.HIHAT_CLOSED, velocity=85))

    if extra_stray_hh_at is not None:
        notes.append(
            QuantizedNote(position_16th=extra_stray_hh_at, instrument=DrumInstrument.HIHAT_CLOSED, velocity=70)
        )

    if include_tom_fill:
        notes.extend(
            [
                QuantizedNote(position_16th=12.0, instrument=DrumInstrument.TOM_HIGH, velocity=100),
                QuantizedNote(position_16th=14.0, instrument=DrumInstrument.TOM_FLOOR, velocity=102),
            ]
        )

    notes.sort(key=lambda n: (n.position_16th, n.instrument.value))
    return QuantizedMeasure(measure_number=measure_number, notes=notes)


def test_restores_dropped_hihat_in_8_bar_groove(default_config: dict) -> None:
    measures = [
        _make_groove_bar(i + 1, drop_hh_at=(6.0 if i == 3 else None))
        for i in range(8)
    ]
    score = QuantizedScore(bpm=120.0, time_signature=TimeSignature.FOUR_FOUR, measures=measures)

    smoothed = smooth_groove_patterns(score, default_config)
    bar4_hh = [
        n.position_16th
        for n in smoothed.measures[3].notes
        if n.instrument == DrumInstrument.HIHAT_CLOSED
    ]
    assert 6.0 in bar4_hh
    assert len(bar4_hh) == 8


def test_prunes_stray_false_positive_hihat(default_config: dict) -> None:
    measures = [
        _make_groove_bar(i + 1, extra_stray_hh_at=(3.0 if i == 2 else None))
        for i in range(8)
    ]
    score = QuantizedScore(bpm=120.0, time_signature=TimeSignature.FOUR_FOUR, measures=measures)

    smoothed = smooth_groove_patterns(score, default_config)
    bar3_hh = [
        n.position_16th
        for n in smoothed.measures[2].notes
        if n.instrument == DrumInstrument.HIHAT_CLOSED
    ]
    assert 3.0 not in bar3_hh
    assert len(bar3_hh) == 8


def test_preserves_intentional_tom_fill_bar(default_config: dict) -> None:
    measures = [_make_groove_bar(i + 1) for i in range(7)]
    # Bar 8 has an intentional tom fill + dropped hi-hat at 14.0
    measures.append(_make_groove_bar(8, drop_hh_at=14.0, include_tom_fill=True))
    score = QuantizedScore(bpm=120.0, time_signature=TimeSignature.FOUR_FOUR, measures=measures)

    smoothed = smooth_groove_patterns(score, default_config)
    bar8_insts = {(n.position_16th, n.instrument) for n in smoothed.measures[7].notes}
    assert (12.0, DrumInstrument.TOM_HIGH) in bar8_insts
    assert (14.0, DrumInstrument.TOM_FLOOR) in bar8_insts
    # Bar 8 was skipped by smoothing, so 14.0 hi-hat was NOT force-restored into the fill
    assert (14.0, DrumInstrument.HIHAT_CLOSED) not in bar8_insts


def test_respects_enabled_false(default_config: dict) -> None:
    cfg = {
        **default_config,
        "quantization": {
            **default_config["quantization"],
            "groove_smoothing": {
                **default_config["quantization"]["groove_smoothing"],
                "enabled": False,
            },
        },
    }
    measures = [
        _make_groove_bar(i + 1, drop_hh_at=(6.0 if i == 0 else None), extra_stray_hh_at=(3.0 if i == 1 else None))
        for i in range(8)
    ]
    score = QuantizedScore(bpm=120.0, time_signature=TimeSignature.FOUR_FOUR, measures=measures)

    smoothed = smooth_groove_patterns(score, cfg)
    bar1_hh = {n.position_16th for n in smoothed.measures[0].notes if n.instrument == DrumInstrument.HIHAT_CLOSED}
    bar2_hh = {n.position_16th for n in smoothed.measures[1].notes if n.instrument == DrumInstrument.HIHAT_CLOSED}
    assert 6.0 not in bar1_hh
    assert 3.0 in bar2_hh


def test_cymbal_consistency_unifies_dominant_ostinato(default_config: dict) -> None:
    # Bar 1: 6 rides + 2 closed hi-hats + 1 crash + 1 hihat_pedal -> hi-hats become ride
    bar1_notes = [
        QuantizedNote(position_16th=0.0, instrument=DrumInstrument.CRASH, velocity=115),
        QuantizedNote(position_16th=0.0, instrument=DrumInstrument.HIHAT_PEDAL, velocity=80),
        QuantizedNote(position_16th=0.0, instrument=DrumInstrument.RIDE, velocity=95),
        QuantizedNote(position_16th=2.0, instrument=DrumInstrument.RIDE, velocity=90),
        QuantizedNote(position_16th=4.0, instrument=DrumInstrument.HIHAT_CLOSED, velocity=85),
        QuantizedNote(position_16th=6.0, instrument=DrumInstrument.RIDE, velocity=90),
        QuantizedNote(position_16th=8.0, instrument=DrumInstrument.RIDE, velocity=95),
        QuantizedNote(position_16th=10.0, instrument=DrumInstrument.HIHAT_OPEN, velocity=88, articulation=Articulation.OPEN),
        QuantizedNote(position_16th=12.0, instrument=DrumInstrument.RIDE, velocity=90),
        QuantizedNote(position_16th=14.0, instrument=DrumInstrument.RIDE, velocity=90),
    ]
    # Bar 2: 6 closed hi-hats + 1 ride -> ride becomes hihat_closed
    bar2_notes = [
        QuantizedNote(position_16th=p, instrument=DrumInstrument.HIHAT_CLOSED, velocity=85)
        for p in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
    ] + [QuantizedNote(position_16th=12.0, instrument=DrumInstrument.RIDE, velocity=90)]

    score = QuantizedScore(
        bpm=120.0,
        time_signature=TimeSignature.FOUR_FOUR,
        measures=[
            QuantizedMeasure(measure_number=1, notes=bar1_notes),
            QuantizedMeasure(measure_number=2, notes=bar2_notes),
        ],
    )

    smoothed = smooth_groove_patterns(score, default_config)
    b1_insts = [n.instrument for n in smoothed.measures[0].notes]
    assert DrumInstrument.HIHAT_CLOSED not in b1_insts
    assert DrumInstrument.HIHAT_OPEN not in b1_insts
    assert b1_insts.count(DrumInstrument.RIDE) == 8
    assert DrumInstrument.CRASH in b1_insts
    assert DrumInstrument.HIHAT_PEDAL in b1_insts

    b2_insts = [n.instrument for n in smoothed.measures[1].notes]
    assert DrumInstrument.RIDE not in b2_insts
    assert b2_insts.count(DrumInstrument.HIHAT_CLOSED) == 7

    # Respects cymbal_consistency=False
    cfg_off = {
        **default_config,
        "quantization": {
            **default_config["quantization"],
            "groove_smoothing": {
                **default_config["quantization"]["groove_smoothing"],
                "cymbal_consistency": False,
            },
        },
    }
    unmodified = smooth_groove_patterns(score, cfg_off)
    assert any(n.instrument == DrumInstrument.HIHAT_CLOSED for n in unmodified.measures[0].notes)
    assert any(n.instrument == DrumInstrument.RIDE for n in unmodified.measures[1].notes)

