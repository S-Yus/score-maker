"""Evaluation Harness for Drum Score Maker.

Measures:
1. Per-instrument onset F1 (mir_eval, +/- 50ms) for kick, snare, hi-hat, toms, cymbals.
2. BPM accuracy (% within +/- 2% of ground truth).
3. Quantization slot accuracy (% of notes on correct 16th/triplet slot) & bar completeness
   (zero underfull/overfull bars).
4. Processing time & extrapolated 3-minute track budget.

Outputs a Markdown/ASCII report to stdout and `eval/results/latest_eval.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mir_eval
import numpy as np
import pretty_midi
import soundfile as sf
import yaml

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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_MANIFEST_PATH = DEFAULT_DATASET_DIR / "manifest.json"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "results" / "latest_eval.md"
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"
NOTATION_MAP_PATH = REPO_ROOT / "contracts" / "drum_notation_map.json"

ONSET_TOLERANCE_SEC = 0.050
BPM_TOLERANCE_RATIO = 0.02

# Standard GM percussion aliases supplementing contracts/drum_notation_map.json
GM_DRUM_ALIASES: dict[int, DrumInstrument] = {
    35: DrumInstrument.KICK,
    36: DrumInstrument.KICK,
    37: DrumInstrument.SNARE,
    38: DrumInstrument.SNARE,
    40: DrumInstrument.SNARE,
    41: DrumInstrument.TOM_FLOOR,
    42: DrumInstrument.HIHAT_CLOSED,
    43: DrumInstrument.TOM_FLOOR,
    44: DrumInstrument.HIHAT_PEDAL,
    45: DrumInstrument.TOM_LOW,
    46: DrumInstrument.HIHAT_OPEN,
    47: DrumInstrument.TOM_LOW,
    48: DrumInstrument.TOM_HIGH,
    49: DrumInstrument.CRASH,
    50: DrumInstrument.TOM_HIGH,
    51: DrumInstrument.RIDE,
    52: DrumInstrument.CRASH,
    53: DrumInstrument.RIDE,
    55: DrumInstrument.CRASH,
    57: DrumInstrument.CRASH,
    59: DrumInstrument.RIDE,
}


def _load_gm_note_to_instrument() -> dict[int, DrumInstrument]:
    """Build GM MIDI pitch -> DrumInstrument map from drum_notation_map.json + GM aliases."""
    mapping = dict(GM_DRUM_ALIASES)
    if NOTATION_MAP_PATH.exists():
        data = json.loads(NOTATION_MAP_PATH.read_text(encoding="utf-8"))
        for key, info in data.get("instruments", {}).items():
            mapping[int(info["gm_midi_note"])] = DrumInstrument(key)
    return mapping


GM_NOTE_TO_INSTRUMENT = _load_gm_note_to_instrument()

INSTRUMENT_GROUPS: dict[str, set[DrumInstrument]] = {
    "kick": {DrumInstrument.KICK},
    "snare": {DrumInstrument.SNARE},
    "hihat": {
        DrumInstrument.HIHAT_CLOSED,
        DrumInstrument.HIHAT_OPEN,
        DrumInstrument.HIHAT_PEDAL,
    },
    "toms": {
        DrumInstrument.TOM_HIGH,
        DrumInstrument.TOM_LOW,
        DrumInstrument.TOM_FLOOR,
    },
    "cymbals": {
        DrumInstrument.CRASH,
        DrumInstrument.RIDE,
    },
}

GROUP_NAMES = ("kick", "snare", "hihat", "toms", "cymbals")


@dataclass
class TrackEvalResult:
    """Evaluation metrics for a single track."""

    track_id: str
    category: str
    duration_sec: float
    gt_bpm: float
    est_bpm: float | None
    bpm_within_2pct: bool
    onset_f1: dict[str, float | None] = field(default_factory=dict)
    overall_f1: float = 0.0
    quantize_slot_acc: float | None = None
    bar_errors: int = 0
    processing_sec: float = 0.0
    extrapolated_3min_sec: float = 0.0
    error: str | None = None


def compute_onset_f1(ref_times: list[float], est_times: list[float], window: float = ONSET_TOLERANCE_SEC) -> float | None:
    """Compute onset F1 via mir_eval. Returns None if both ref and est are empty."""
    if not ref_times and not est_times:
        return None
    if not ref_times or not est_times:
        return 0.0
    f1, _, _ = mir_eval.onset.f_measure(
        np.asarray(sorted(ref_times), dtype=np.float64),
        np.asarray(sorted(est_times), dtype=np.float64),
        window=window,
    )
    return float(f1)


def compute_onset_f1_by_group(
    gt_events: DrumEventList,
    est_events: DrumEventList,
    window: float = ONSET_TOLERANCE_SEC,
) -> tuple[dict[str, float | None], float]:
    """Compute per-group onset F1 and overall onset F1 (ignoring instrument class)."""
    group_scores: dict[str, float | None] = {}
    for group_name, instruments in INSTRUMENT_GROUPS.items():
        ref_t = [e.time_sec for e in gt_events.events if e.instrument in instruments]
        est_t = [e.time_sec for e in est_events.events if e.instrument in instruments]
        group_scores[group_name] = compute_onset_f1(ref_t, est_t, window=window)

    all_ref = [e.time_sec for e in gt_events.events]
    all_est = [e.time_sec for e in est_events.events]
    overall = compute_onset_f1(all_ref, all_est, window=window)
    return group_scores, (overall if overall is not None else 1.0)


def is_bpm_accurate(gt_bpm: float, est_bpm: float | None, tol: float = BPM_TOLERANCE_RATIO) -> bool:
    """Return True if est_bpm is within +/- tol (default 2%) of gt_bpm."""
    if est_bpm is None or gt_bpm <= 0:
        return False
    return abs(est_bpm - gt_bpm) / gt_bpm <= tol + 1e-9


def _max_16ths_per_bar(ts: TimeSignature) -> float:
    if ts == TimeSignature.FOUR_FOUR:
        return 16.0
    if ts == TimeSignature.THREE_FOUR:
        return 12.0
    if ts == TimeSignature.SIX_EIGHT:
        return 12.0
    return 16.0


def _slot_key(measure_num: int, position_16th: float, instrument: DrumInstrument) -> tuple[int, int, str]:
    """Discretize position_16th to 1/12th of a 16th-note (exact for 16ths and triplets)."""
    group = next((g for g, insts in INSTRUMENT_GROUPS.items() if instrument in insts), instrument.value)
    return (measure_num, int(round(position_16th * 12.0)), group)


def events_to_reference_slots(events: DrumEventList, beat_grid: BeatGrid) -> set[tuple[int, int, str]]:
    """Map ground-truth DrumEventList + BeatGrid into expected quantized slot keys."""
    downbeats = beat_grid.downbeats_sec
    if not downbeats:
        return set()
    max_16th = _max_16ths_per_bar(beat_grid.time_signature)
    est_bar_dur = (
        (downbeats[1] - downbeats[0])
        if len(downbeats) >= 2
        else (60.0 / beat_grid.bpm) * (max_16th / 4.0)
    )

    slots: set[tuple[int, int, str]] = set()
    for ev in events.events:
        # Find measure index
        bar_idx = 0
        for i, db in enumerate(downbeats):
            if ev.time_sec >= db - 0.025:
                bar_idx = i
            else:
                break
        bar_start = downbeats[bar_idx]
        bar_end = downbeats[bar_idx + 1] if bar_idx + 1 < len(downbeats) else (bar_start + est_bar_dur)
        bar_dur = max(1e-4, bar_end - bar_start)
        rel_16th = max(0.0, min(max_16th - 1e-3, ((ev.time_sec - bar_start) / bar_dur) * max_16th))

        # Snap to nearest 16th or 8th-triplet grid
        nearest_16th = round(rel_16th)
        nearest_triplet = round(rel_16th * 1.5) / 1.5
        snapped = nearest_16th if abs(rel_16th - nearest_16th) <= abs(rel_16th - nearest_triplet) else nearest_triplet
        if snapped >= max_16th:
            snapped = max_16th - 1.0
        slots.add(_slot_key(bar_idx + 1, snapped, ev.instrument))
    return slots


def evaluate_quantized_score(
    score: QuantizedScore,
    gt_events: DrumEventList,
    gt_beat_grid: BeatGrid,
) -> tuple[float, int]:
    """Return (slot_accuracy_0_to_1, bar_error_count) for a QuantizedScore."""
    ref_slots = events_to_reference_slots(gt_events, gt_beat_grid)
    est_slots: set[tuple[int, int, str]] = set()
    bar_errors = 0

    expected_bars = len(gt_beat_grid.downbeats_sec)
    if expected_bars > 0 and abs(len(score.measures) - expected_bars) > 1:
        bar_errors += abs(len(score.measures) - expected_bars)

    for measure in score.measures:
        ts = measure.time_signature or score.time_signature
        max_16th = _max_16ths_per_bar(ts)
        for note in measure.notes:
            if note.position_16th < 0.0 or note.position_16th >= max_16th + 1e-4:
                bar_errors += 1
            est_slots.add(_slot_key(measure.measure_number, note.position_16th, note.instrument))

    if not ref_slots:
        return (1.0 if not est_slots else 0.0), bar_errors

    matched = len(ref_slots & est_slots)
    precision = matched / len(est_slots) if est_slots else 0.0
    recall = matched / len(ref_slots)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return f1, bar_errors


def _load_pipeline_stages() -> dict[str, Any]:
    """Import available pipeline stages without failing if some are not yet built."""
    stages: dict[str, Any] = {}
    try:
        from src.separator import separate_drums
        stages["separate_drums"] = separate_drums
    except Exception:
        stages["separate_drums"] = None

    try:
        from src.beat_tracker import estimate_beat_grid
        stages["estimate_beat_grid"] = estimate_beat_grid
    except Exception:
        stages["estimate_beat_grid"] = None

    try:
        from src.transcriber import transcribe_drums
        stages["transcribe_drums"] = transcribe_drums
    except Exception:
        stages["transcribe_drums"] = None

    try:
        from src.engraver import quantize_events, engrave_score
        stages["quantize_events"] = quantize_events
        stages["engrave_score"] = engrave_score
    except Exception:
        stages["quantize_events"] = None
        stages["engrave_score"] = None

    return stages


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    """Resolve `raw_path` relative to `base_dir` unless already absolute."""
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p)


def _midi_time_signature(pm: pretty_midi.PrettyMIDI) -> TimeSignature:
    """Map the initial MIDI time signature to contracts.models.TimeSignature."""
    if pm.time_signature_changes:
        ts = pm.time_signature_changes[0]
        if (ts.numerator, ts.denominator) == (3, 4):
            return TimeSignature.THREE_FOUR
        if (ts.numerator, ts.denominator) == (6, 8):
            return TimeSignature.SIX_EIGHT
    return TimeSignature.FOUR_FOUR


def load_ground_truth_from_midi(
    midi_path: Path,
    duration_sec: float | None = None,
) -> tuple[DrumEventList, BeatGrid]:
    """Parse GM drum notes and beat grid from a `.mid` file."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))

    drum_instruments = [inst for inst in pm.instruments if inst.is_drum]
    if not drum_instruments and pm.instruments:
        # Fallback if a single-track drum MIDI wasn't flagged as channel 9
        drum_instruments = pm.instruments

    events: list[DrumEvent] = []
    for inst in drum_instruments:
        for note in inst.notes:
            if note.velocity <= 0:
                continue
            mapped = GM_NOTE_TO_INSTRUMENT.get(int(note.pitch))
            if mapped is None:
                continue
            events.append(
                DrumEvent(
                    time_sec=round(float(note.start), 6),
                    instrument=mapped,
                    velocity=max(1, min(127, int(note.velocity))),
                    confidence=1.0,
                )
            )
    events.sort(key=lambda e: e.time_sec)

    _, tempi = pm.get_tempo_changes()
    bpm = float(tempi[0]) if len(tempi) > 0 else 120.0
    bpm = max(20.1, min(300.0, bpm))

    time_sig = _midi_time_signature(pm)
    beats_sec = [round(float(b), 6) for b in pm.get_beats()]
    downbeats_sec = [round(float(d), 6) for d in pm.get_downbeats()]

    total_dur = float(duration_sec) if duration_sec is not None else float(pm.get_end_time())
    if events:
        total_dur = max(total_dur, events[-1].time_sec + 0.1)

    event_list = DrumEventList(
        model_name="midi_ground_truth",
        duration_sec=max(0.0, total_dur),
        events=events,
    )
    beat_grid = BeatGrid(
        bpm=round(bpm, 3),
        time_signature=time_sig,
        downbeats_sec=downbeats_sec,
        beats_sec=beats_sec,
        tracker_name="midi_ground_truth",
    )
    return event_list, beat_grid


def _load_entry_ground_truth(entry: dict[str, Any], base_dir: Path, duration_sec: float | None) -> tuple[DrumEventList, BeatGrid]:
    """Load ground-truth DrumEventList and BeatGrid from JSONs or `.mid`."""
    if "events_json" in entry and "beat_grid_json" in entry:
        gt_events = DrumEventList.model_validate_json(
            _resolve_path(base_dir, str(entry["events_json"])).read_text(encoding="utf-8")
        )
        gt_grid = BeatGrid.model_validate_json(
            _resolve_path(base_dir, str(entry["beat_grid_json"])).read_text(encoding="utf-8")
        )
        return gt_events, gt_grid

    midi_key = "midi_path" if "midi_path" in entry else ("midi" if "midi" in entry else None)
    if midi_key is not None:
        return load_ground_truth_from_midi(
            _resolve_path(base_dir, str(entry[midi_key])),
            duration_sec=duration_sec,
        )

    raise KeyError(
        f"Manifest entry {entry.get('track_id', '<unknown>')} must provide either "
        "('events_json', 'beat_grid_json') or 'midi_path'."
    )


def evaluate_track(
    entry: dict[str, Any],
    dataset_dir: Path,
    config: dict[str, Any],
    stages: dict[str, Any],
    skip_separation: bool = False,
    dry_run: bool = False,
) -> TrackEvalResult:
    """Run pipeline stages (or dry-run) on a single dataset track and compute metrics."""
    raw_audio = entry.get("audio_path") or entry.get("mix_wav") or entry.get("drums_wav")
    track_id = str(entry.get("track_id") or (Path(str(raw_audio)).stem if raw_audio else "track"))
    category = str(entry.get("category", "real"))

    duration_override: float | None = float(entry["duration_sec"]) if "duration_sec" in entry else None
    if duration_override is None and raw_audio is not None:
        audio_p = _resolve_path(dataset_dir, str(raw_audio))
        if audio_p.exists():
            duration_override = float(sf.info(str(audio_p)).duration)

    gt_events, gt_grid = _load_entry_ground_truth(entry, dataset_dir, duration_override)
    duration_sec = duration_override if duration_override is not None else gt_events.duration_sec

    t0 = time.perf_counter()
    if dry_run:
        est_events = gt_events
        est_grid = gt_grid
        est_score: QuantizedScore | None = _build_dummy_quantized_score(gt_events, gt_grid)
        elapsed = time.perf_counter() - t0
        group_f1, overall_f1 = compute_onset_f1_by_group(gt_events, est_events)
        q_acc, bar_errs = evaluate_quantized_score(est_score, gt_events, gt_grid)
        return TrackEvalResult(
            track_id=track_id,
            category=category,
            duration_sec=duration_sec,
            gt_bpm=gt_grid.bpm,
            est_bpm=est_grid.bpm,
            bpm_within_2pct=is_bpm_accurate(gt_grid.bpm, est_grid.bpm),
            onset_f1=group_f1,
            overall_f1=overall_f1,
            quantize_slot_acc=q_acc,
            bar_errors=bar_errs,
            processing_sec=elapsed,
            extrapolated_3min_sec=(elapsed / max(0.1, duration_sec)) * 180.0,
        )

    try:
        with tempfile.TemporaryDirectory(prefix=f"eval_{track_id}_") as tmp_str:
            tmp = Path(tmp_str)
            if "audio_path" in entry:
                mix_wav = _resolve_path(dataset_dir, str(entry["audio_path"]))
                drums_wav = (
                    _resolve_path(dataset_dir, str(entry["drums_wav"]))
                    if "drums_wav" in entry
                    else mix_wav
                )
            else:
                drums_wav = _resolve_path(dataset_dir, str(entry["drums_wav"]))
                mix_wav = _resolve_path(dataset_dir, str(entry["mix_wav"]))

            # Stage A: Separation
            if not skip_separation and stages.get("separate_drums") is not None:
                sep_wav = tmp / "drums_sep.wav"
                stages["separate_drums"](mix_wav, sep_wav, config)
                audio_for_transcription = sep_wav
            else:
                audio_for_transcription = drums_wav

            # Stage B: Beat Tracking
            if stages.get("estimate_beat_grid") is None:
                raise RuntimeError("Stage B (src.beat_tracker.estimate_beat_grid) is not available.")
            grid_json = tmp / "beat_grid.json"
            est_grid: BeatGrid = stages["estimate_beat_grid"](
                mix_wav if not skip_separation else drums_wav,
                grid_json,
                config,
            )

            # Stage C: Transcription
            if stages.get("transcribe_drums") is None:
                raise RuntimeError("Stage C (src.transcriber.transcribe_drums) is not available.")
            events_json = tmp / "events.json"
            est_events: DrumEventList = stages["transcribe_drums"](
                audio_for_transcription,
                events_json,
                config,
            )

            # Stage D1: Quantization (optional if not yet implemented)
            q_acc: float | None = None
            bar_errs = 0
            if stages.get("quantize_events") is not None:
                score_json = tmp / "score.json"
                est_score = stages["quantize_events"](events_json, grid_json, score_json, config)
                q_acc, bar_errs = evaluate_quantized_score(est_score, gt_events, gt_grid)

        elapsed = time.perf_counter() - t0
        group_f1, overall_f1 = compute_onset_f1_by_group(gt_events, est_events)
        return TrackEvalResult(
            track_id=track_id,
            category=category,
            duration_sec=duration_sec,
            gt_bpm=gt_grid.bpm,
            est_bpm=est_grid.bpm,
            bpm_within_2pct=is_bpm_accurate(gt_grid.bpm, est_grid.bpm),
            onset_f1=group_f1,
            overall_f1=overall_f1,
            quantize_slot_acc=q_acc,
            bar_errors=bar_errs,
            processing_sec=elapsed,
            extrapolated_3min_sec=(elapsed / max(0.1, duration_sec)) * 180.0,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return TrackEvalResult(
            track_id=track_id,
            category=category,
            duration_sec=duration_sec,
            gt_bpm=gt_grid.bpm,
            est_bpm=None,
            bpm_within_2pct=False,
            processing_sec=elapsed,
            extrapolated_3min_sec=(elapsed / max(0.1, duration_sec)) * 180.0,
            error=str(exc),
        )


def _build_dummy_quantized_score(events: DrumEventList, beat_grid: BeatGrid) -> QuantizedScore:
    """Build a QuantizedScore directly from ground truth for dry-run harness verification."""
    downbeats = beat_grid.downbeats_sec
    max_16th = _max_16ths_per_bar(beat_grid.time_signature)
    est_bar_dur = (
        (downbeats[1] - downbeats[0])
        if len(downbeats) >= 2
        else (60.0 / beat_grid.bpm) * (max_16th / 4.0)
    )
    measures: list[QuantizedMeasure] = [
        QuantizedMeasure(measure_number=i + 1) for i in range(max(1, len(downbeats)))
    ]
    for ev in events.events:
        bar_idx = 0
        for i, db in enumerate(downbeats):
            if ev.time_sec >= db - 0.025:
                bar_idx = i
            else:
                break
        bar_start = downbeats[bar_idx]
        bar_end = downbeats[bar_idx + 1] if bar_idx + 1 < len(downbeats) else (bar_start + est_bar_dur)
        rel_16th = max(0.0, min(max_16th - 0.25, ((ev.time_sec - bar_start) / max(1e-4, bar_end - bar_start)) * max_16th))
        nearest_16th = round(rel_16th)
        nearest_triplet = round(rel_16th * 1.5) / 1.5
        snapped = nearest_16th if abs(rel_16th - nearest_16th) <= abs(rel_16th - nearest_triplet) else nearest_triplet
        if snapped >= max_16th:
            snapped = max_16th - 1.0
        measures[bar_idx].notes.append(
            QuantizedNote(position_16th=float(snapped), instrument=ev.instrument, velocity=ev.velocity)
        )
    return QuantizedScore(
        bpm=beat_grid.bpm,
        time_signature=beat_grid.time_signature,
        measures=measures,
    )


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def format_markdown_report(results: list[TrackEvalResult], mode_label: str = "full-pipeline") -> str:
    """Format evaluation results into a clean Markdown report."""
    valid = [r for r in results if r.error is None]
    lines: list[str] = [
        "# Drum Score Maker — Evaluation Report",
        "",
        f"- **Mode**: `{mode_label}`",
        f"- **Tracks evaluated**: {len(valid)}/{len(results)}",
    ]

    if valid:
        bpm_acc = sum(1 for r in valid if r.bpm_within_2pct) / len(valid)
        overall_f1 = sum(r.overall_f1 for r in valid) / len(valid)
        q_vals = [r.quantize_slot_acc for r in valid if r.quantize_slot_acc is not None]
        q_acc = (sum(q_vals) / len(q_vals)) if q_vals else None
        total_bar_errors = sum(r.bar_errors for r in valid)
        avg_3min = sum(r.extrapolated_3min_sec for r in valid) / len(valid)

        lines.extend([
            f"- **BPM Accuracy (±2%)**: {_fmt_pct(bpm_acc)}",
            f"- **Overall Onset F1 (±50ms)**: {_fmt_pct(overall_f1)}",
            f"- **Quantization Slot Accuracy**: {_fmt_pct(q_acc)}",
            f"- **Underfull/Overfull Bar Errors**: {total_bar_errors}",
            f"- **Avg Extrapolated 3-min Processing Time**: {avg_3min:.1f}s",
            "",
            "## Per-Instrument Onset F1 Summary",
            "",
            "| Instrument Group | Mean F1 (±50ms) | Tracks Present |",
            "| :--- | :---: | :---: |",
        ])
        for group in GROUP_NAMES:
            vals = [r.onset_f1[group] for r in valid if r.onset_f1.get(group) is not None]
            mean_val = (sum(vals) / len(vals)) if vals else None
            lines.append(f"| {group} | {_fmt_pct(mean_val)} | {len(vals)} |")

    lines.extend([
        "",
        "## Per-Track Breakdown",
        "",
        "| Track | Category | GT BPM | Est BPM | BPM ±2% | Overall F1 | Kick | Snare | HiHat | Toms | Cymbals | Quant Acc | Bar Err | Time (s) | 3-min Est (s) | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for r in results:
        est_bpm_str = f"{r.est_bpm:.1f}" if r.est_bpm is not None else "-"
        bpm_ok = "PASS" if r.bpm_within_2pct else "FAIL"
        status = "OK" if r.error is None else f"ERR: {r.error[:40]}"
        lines.append(
            f"| {r.track_id} | {r.category} | {r.gt_bpm:.1f} | {est_bpm_str} | {bpm_ok} | "
            f"{_fmt_pct(r.overall_f1)} | {_fmt_pct(r.onset_f1.get('kick'))} | "
            f"{_fmt_pct(r.onset_f1.get('snare'))} | {_fmt_pct(r.onset_f1.get('hihat'))} | "
            f"{_fmt_pct(r.onset_f1.get('toms'))} | {_fmt_pct(r.onset_f1.get('cymbals'))} | "
            f"{_fmt_pct(r.quantize_slot_acc)} | {r.bar_errors} | {r.processing_sec:.2f} | "
            f"{r.extrapolated_3min_sec:.1f} | {status} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    skip_separation: bool = False,
    max_tracks: int | None = None,
    dry_run: bool = False,
    manifest_path: Path | None = None,
    model_override: str | None = None,
) -> list[TrackEvalResult]:
    """Execute evaluation across a manifest dataset and write Markdown report."""
    if manifest_path is not None:
        resolved_manifest = manifest_path
        if not resolved_manifest.exists():
            raise FileNotFoundError(f"Manifest file not found: {resolved_manifest}")
        base_dir = resolved_manifest.parent
    else:
        resolved_manifest = dataset_dir / "manifest.json"
        base_dir = dataset_dir
        if not resolved_manifest.exists():
            from eval.generate_dataset import generate_dataset
            generate_dataset(dataset_dir)

    manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    tracks = manifest["tracks"] if isinstance(manifest, dict) else manifest
    if max_tracks is not None:
        tracks = tracks[:max_tracks]

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if model_override is not None:
        config.setdefault("transcription", {})["model"] = model_override
    stages = _load_pipeline_stages()

    mode_label = "dry-run (ground-truth)" if dry_run else ("drums-only" if skip_separation else "full-pipeline")
    if model_override is not None:
        mode_label = f"{mode_label}, model={model_override}"
    results = [
        evaluate_track(entry, base_dir, config, stages, skip_separation=skip_separation, dry_run=dry_run)
        for entry in tracks
    ]

    report = format_markdown_report(results, mode_label=mode_label)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(report)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Drum Score Maker evaluation harness.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--manifest", type=Path, default=None, help="Path to manifest.json (defaults to <dataset-dir>/manifest.json).")
    parser.add_argument("--model", type=str, default=None, help="Override config['transcription']['model'] (e.g. conformer_10class, adtof).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--skip-separation", action="store_true", help="Evaluate on isolated _drums.wav directly.")
    parser.add_argument("--max-tracks", type=int, default=None, help="Limit number of tracks evaluated.")
    parser.add_argument("--dry-run", action="store_true", help="Use ground truth to verify evaluation harness.")
    args = parser.parse_args()

    run_evaluation(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        config_path=args.config,
        skip_separation=args.skip_separation,
        max_tracks=args.max_tracks,
        dry_run=args.dry_run,
        manifest_path=args.manifest,
        model_override=args.model,
    )


if __name__ == "__main__":
    main()
