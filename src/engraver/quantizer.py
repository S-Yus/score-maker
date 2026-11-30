"""Stage D1: Quantize DrumEventList using BeatGrid into a QuantizedScore."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from contracts.models import (
    AppError,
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
from src.engraver.pattern_smoother import smooth_groove_patterns

logger = logging.getLogger("engraver")


def measure_geometry(time_signature: TimeSignature) -> tuple[float, float, int]:
    """Return (measure_16ths, beat_16ths, beats_per_measure) for a TimeSignature."""
    if time_signature == TimeSignature.FOUR_FOUR:
        return 16.0, 4.0, 4
    if time_signature == TimeSignature.THREE_FOUR:
        return 12.0, 4.0, 3
    if time_signature == TimeSignature.SIX_EIGHT:
        return 12.0, 2.0, 6
    raise PipelineError(
        AppError(
            code=ErrorCode.VALIDATION_ERROR,
            message=f"Unsupported time signature: {time_signature}",
        )
    )


def _time_to_measure_pos(
    time_sec: float,
    beat_grid: BeatGrid,
    bpm: float,
    measure_16ths: float,
    use_uniform_grid: bool,
) -> tuple[int, float]:
    """Map an onset timestamp (seconds) to (measure_idx, pos_in_measure_16ths)."""
    quarter_sec = 60.0 / bpm
    sixteenth_sec = quarter_sec / 4.0
    measure_sec = measure_16ths * sixteenth_sec

    downbeats = beat_grid.downbeats_sec
    if use_uniform_grid or len(downbeats) < 2:
        t0 = downbeats[0] if (downbeats and not use_uniform_grid) else 0.0
        rel_sec = max(0.0, time_sec - t0)
        global_16th = rel_sec / sixteenth_sec
        measure_idx = int(global_16th // measure_16ths)
        pos = global_16th - measure_idx * measure_16ths
        return measure_idx, pos

    # Piecewise linear interpolation along detected downbeats
    if time_sec <= downbeats[0]:
        # Small negative offset before first downbeat snaps to bar 0 beat 1
        return 0, 0.0

    for idx in range(len(downbeats) - 1):
        start_t = downbeats[idx]
        end_t = downbeats[idx + 1]
        if start_t <= time_sec < end_t:
            bar_dur = max(end_t - start_t, 1e-6)
            frac = (time_sec - start_t) / bar_dur
            return idx, frac * measure_16ths

    # After the last downbeat: extrapolate using median inter-downbeat duration
    bar_durations = sorted(downbeats[i + 1] - downbeats[i] for i in range(len(downbeats) - 1))
    nominal_bar_sec = max(bar_durations[len(bar_durations) // 2], 1e-6)
    last_idx = len(downbeats) - 1
    rel_after = time_sec - downbeats[-1]
    extra_bars = int(rel_after // nominal_bar_sec)
    rem_sec = rel_after - extra_bars * nominal_bar_sec
    return last_idx + extra_bars, (rem_sec / nominal_bar_sec) * measure_16ths


def _snap_value(val: float, grid: list[float]) -> tuple[float, float]:
    """Return (nearest_grid_value, abs_error)."""
    best = grid[0]
    best_err = abs(val - best)
    for g in grid[1:]:
        err = abs(val - g)
        if err < best_err:
            best = g
            best_err = err
    return best, best_err


def _quantize_beat_events(
    beat_positions: list[float],
    beat_len: float,
    time_signature: TimeSignature,
    resolution: QuantizeResolution,
    swing_snap_threshold: float,
) -> tuple[list[float], str]:
    """Quantize a list of beat-relative positions in [0, beat_len).

    Returns (snapped_positions, tuplet_tag) where snapped_positions may equal
    beat_len (meaning carry-over to the next beat/measure).
    """
    if time_signature == TimeSignature.SIX_EIGHT:
        # beat_len is 2.0 (one 8th-note beat)
        grid_8th = [0.0, 2.0]
        grid_16th = [0.0, 1.0, 2.0]
        grid_trip16 = [0.0, 2.0 / 3.0, 4.0 / 3.0, 2.0]

        if resolution in (QuantizeResolution.EIGHTH, QuantizeResolution.TRIPLET_8):
            return [_snap_value(p, grid_8th)[0] for p in beat_positions], "none"
        if resolution == QuantizeResolution.SIXTEENTH:
            return [_snap_value(p, grid_16th)[0] for p in beat_positions], "none"

        # MIXED_16TH_TRIPLET in 6/8: compare 16th vs triplet_16 per 8th-note beat
        snapped_16 = [_snap_value(p, grid_16th) for p in beat_positions]
        snapped_tr = [_snap_value(p, grid_trip16) for p in beat_positions]
        max_err_16 = max((e for _, e in snapped_16), default=0.0)
        max_err_tr = max((e for _, e in snapped_tr), default=0.0)
        norm_err_tr = max_err_tr / (2.0 / 3.0)
        if max_err_tr < max_err_16 and norm_err_tr <= swing_snap_threshold:
            return [round(v, 4) for v, _ in snapped_tr], "triplet_16"
        return [v for v, _ in snapped_16], "none"

    # 4/4 and 3/4: beat_len is 4.0 (one quarter-note beat)
    grid_8th = [0.0, 2.0, 4.0]
    grid_16th = [0.0, 1.0, 2.0, 3.0, 4.0]
    grid_trip8 = [0.0, 4.0 / 3.0, 8.0 / 3.0, 4.0]

    if resolution == QuantizeResolution.EIGHTH:
        return [_snap_value(p, grid_8th)[0] for p in beat_positions], "none"
    if resolution == QuantizeResolution.SIXTEENTH:
        return [_snap_value(p, grid_16th)[0] for p in beat_positions], "none"
    if resolution == QuantizeResolution.TRIPLET_8:
        return [round(_snap_value(p, grid_trip8)[0], 4) for p in beat_positions], "triplet_8"

    # MIXED_16TH_TRIPLET: per-beat selection between 16th and triplet_8
    snapped_16 = [_snap_value(p, grid_16th) for p in beat_positions]
    snapped_tr = [_snap_value(p, grid_trip8) for p in beat_positions]
    max_err_16 = max((e for _, e in snapped_16), default=0.0)
    max_err_tr = max((e for _, e in snapped_tr), default=0.0)
    norm_err_tr = max_err_tr / (4.0 / 3.0)

    if max_err_tr < max_err_16 and norm_err_tr <= swing_snap_threshold:
        return [round(v, 4) for v, _ in snapped_tr], "triplet_8"
    return [v for v, _ in snapped_16], "none"


def quantize_events(
    events_json_path: Path,
    beat_grid_json_path: Path,
    output_score_json_path: Path,
    config: dict[str, Any],
    overrides: RerenderRequest | None = None,
) -> QuantizedScore:
    """Quantize DrumEventList using BeatGrid and write QuantizedScore JSON."""
    events_path = Path(events_json_path)
    beat_grid_path = Path(beat_grid_json_path)
    out_path = Path(output_score_json_path)

    try:
        event_list = DrumEventList.model_validate_json(events_path.read_text(encoding="utf-8"))
        beat_grid = BeatGrid.model_validate_json(beat_grid_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, json.JSONDecodeError) as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.ENGRAVING_FAILED,
                message="Failed to load or validate transcription/beat-grid JSON",
                detail=str(exc),
            )
        ) from exc

    q_cfg = config.get("quantization", {})
    t_cfg = config.get("transcription", {})
    e_cfg = config.get("engraving", {})

    bpm = overrides.bpm if (overrides and overrides.bpm is not None) else beat_grid.bpm
    time_signature = (
        overrides.time_signature
        if (overrides and overrides.time_signature is not None)
        else beat_grid.time_signature
    )
    resolution = (
        overrides.quantize_resolution
        if (overrides and overrides.quantize_resolution is not None)
        else QuantizeResolution(q_cfg.get("resolution", QuantizeResolution.MIXED_16TH_TRIPLET.value))
    )
    use_repeat_bars = (
        overrides.use_repeat_bars
        if (overrides and overrides.use_repeat_bars is not None)
        else bool(e_cfg.get("use_repeat_bars", True))
    )

    drop_below = float(q_cfg.get("drop_low_confidence_below", 0.20))
    ghost_vel_max = int(t_cfg.get("ghost_note_velocity_max", 45))
    swing_snap_threshold = float(q_cfg.get("swing_snap_threshold", 0.20))
    emit_local_tempos = bool(q_cfg.get("emit_local_tempos", True))
    tempo_change_threshold_bpm = float(q_cfg.get("tempo_change_threshold_bpm", 3.0))

    measure_16ths, beat_16ths, beats_per_measure = measure_geometry(time_signature)

    use_uniform_grid = bool(
        (overrides and overrides.bpm is not None and abs(overrides.bpm - beat_grid.bpm) > 1e-6)
        or (
            overrides
            and overrides.time_signature is not None
            and overrides.time_signature != beat_grid.time_signature
        )
        or len(beat_grid.downbeats_sec) < 2
    )

    # Filter low-confidence events and map each to (measure_idx, beat_idx, beat_rel_pos, DrumEvent)
    # Keyed by (measure_idx, beat_idx)
    beat_buckets: dict[tuple[int, int], list[tuple[float, DrumEvent]]] = {}
    max_measure_idx = 0

    for ev in event_list.events:
        if ev.confidence < drop_below:
            continue
        m_idx, pos_in_bar = _time_to_measure_pos(
            ev.time_sec, beat_grid, bpm, measure_16ths, use_uniform_grid
        )
        # Clamp tiny floating-point overshoot
        if pos_in_bar >= measure_16ths - 1e-6:
            m_idx += 1
            pos_in_bar = 0.0
        b_idx = int(pos_in_bar // beat_16ths)
        if b_idx >= beats_per_measure:
            m_idx += 1
            b_idx = 0
            pos_in_bar = 0.0
        beat_rel = pos_in_bar - b_idx * beat_16ths
        beat_buckets.setdefault((m_idx, b_idx), []).append((beat_rel, ev))
        if m_idx > max_measure_idx:
            max_measure_idx = m_idx

    # Quantize per beat bucket and collect notes per measure
    # Deduplicate (measure_idx, pos_16th_rounded, instrument) keeping highest velocity
    measure_notes_map: dict[int, dict[tuple[float, DrumInstrument], QuantizedNote]] = {}

    for (m_idx, b_idx), items in beat_buckets.items():
        raw_positions = [pos for pos, _ in items]
        snapped_positions, tuplet_tag = _quantize_beat_events(
            raw_positions, beat_16ths, time_signature, resolution, swing_snap_threshold
        )

        for snapped_beat_pos, (_, ev) in zip(snapped_positions, items):
            target_m = m_idx
            pos_in_measure = b_idx * beat_16ths + snapped_beat_pos
            if pos_in_measure >= measure_16ths - 1e-6:
                target_m += 1
                pos_in_measure = 0.0
                note_tuplet = "none"
            else:
                # If snapped_beat_pos == 0.0 or snapped_beat_pos == beat_16ths, tuplet only
                # applies to interior triplet positions (or triplet beat)
                note_tuplet = tuplet_tag if (1e-6 < snapped_beat_pos < beat_16ths - 1e-6) else "none"

            pos_rounded = round(pos_in_measure, 4)
            if target_m > max_measure_idx:
                max_measure_idx = target_m

            is_ghost = ev.velocity <= ghost_vel_max
            if is_ghost:
                articulation = Articulation.GHOST
            elif ev.instrument == DrumInstrument.HIHAT_OPEN:
                articulation = Articulation.OPEN
            else:
                articulation = Articulation.NORMAL

            note = QuantizedNote(
                position_16th=pos_rounded,
                instrument=ev.instrument,
                articulation=articulation,
                is_ghost=is_ghost,
                velocity=ev.velocity,
                tuplet=note_tuplet,  # type: ignore[arg-type]
            )

            bar_dict = measure_notes_map.setdefault(target_m, {})
            dedup_key = (pos_rounded, ev.instrument)
            existing = bar_dict.get(dedup_key)
            if existing is None or note.velocity > existing.velocity:
                bar_dict[dedup_key] = note

    # Determine total measure count from downbeats (if tracked) or audio duration
    quarter_sec = 60.0 / bpm
    measure_sec = (measure_16ths / 4.0) * quarter_sec
    if not use_uniform_grid and len(beat_grid.downbeats_sec) >= 2:
        dbs = beat_grid.downbeats_sec
        bar_durs = sorted(dbs[i + 1] - dbs[i] for i in range(len(dbs) - 1))
        nominal_bar = max(bar_durs[len(bar_durs) // 2], 1e-6)
        # If the final downbeat sits right at the end of the audio, it closes the previous bar
        if event_list.duration_sec > 0 and dbs[-1] >= event_list.duration_sec - 0.1 * nominal_bar:
            downbeat_bars = max(1, len(dbs) - 1)
        else:
            downbeat_bars = len(dbs)
        total_measures = max(max_measure_idx + 1, downbeat_bars)
    else:
        duration_bars = (
            max(1, math.ceil((event_list.duration_sec - 1e-3) / measure_sec))
            if event_list.duration_sec > 0
            else 1
        )
        total_measures = max(max_measure_idx + 1, duration_bars)

    measures: list[QuantizedMeasure] = []
    for m_idx in range(total_measures):
        bar_dict = measure_notes_map.get(m_idx, {})
        sorted_notes = sorted(
            bar_dict.values(),
            key=lambda n: (n.position_16th, n.instrument.value),
        )
        measures.append(
            QuantizedMeasure(
                measure_number=m_idx + 1,
                notes=sorted_notes,
            )
        )

    # Trim trailing empty bars (e.g. from a closing downbeat or decay tail), keeping >= 1 bar
    while len(measures) > 1 and not measures[-1].notes:
        measures.pop()

    # Compute per-measure local tempos from downbeat intervals when not overridden
    score_bpm = bpm
    should_emit_local_tempos = (
        emit_local_tempos
        and not (overrides and overrides.bpm is not None)
        and not beat_grid.is_bpm_overridden
        and not use_uniform_grid
        and len(beat_grid.downbeats_sec) >= 2
    )
    if should_emit_local_tempos:
        dbs = beat_grid.downbeats_sec
        quarter_notes_per_bar = measure_16ths / 4.0
        first_dur = max(dbs[1] - dbs[0], 1e-3)
        first_bpm = min(300.0, max(20.1, round(60.0 * quarter_notes_per_bar / first_dur, 1)))
        score_bpm = first_bpm
        active_bpm = first_bpm
        for m_idx, measure in enumerate(measures):
            if m_idx == 0 or m_idx >= len(dbs) - 1:
                continue
            bar_dur = max(dbs[m_idx + 1] - dbs[m_idx], 1e-3)
            local_bpm = min(300.0, max(20.1, round(60.0 * quarter_notes_per_bar / bar_dur, 1)))
            if abs(local_bpm - active_bpm) >= tempo_change_threshold_bpm:
                measure.bpm = local_bpm
                active_bpm = local_bpm

    score = QuantizedScore(
        bpm=score_bpm,
        time_signature=time_signature,
        quantize_resolution=resolution,
        use_repeat_bars=use_repeat_bars,
        measures=measures,
    )
    score = smooth_groove_patterns(score, config)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(score.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Quantized %d events into %d measures (%s @ %.1f BPM)",
        len(event_list.events),
        len(measures),
        time_signature.value,
        bpm,
    )
    return score
