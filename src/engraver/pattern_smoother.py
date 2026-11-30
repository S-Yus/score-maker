"""Beat-synchronous groove pattern consensus smoothing for QuantizedScore."""

from __future__ import annotations

from collections import Counter
import statistics
from typing import Any

from contracts.models import (
    Articulation,
    DrumInstrument,
    QuantizedMeasure,
    QuantizedNote,
    QuantizedScore,
    TimeSignature,
)

CORE_GROOVE_INSTRUMENTS: frozenset[DrumInstrument] = frozenset(
    {
        DrumInstrument.KICK,
        DrumInstrument.SNARE,
        DrumInstrument.HIHAT_CLOSED,
        DrumInstrument.HIHAT_OPEN,
        DrumInstrument.RIDE,
    }
)

FILL_OR_CRASH_INSTRUMENTS: frozenset[DrumInstrument] = frozenset(
    {
        DrumInstrument.TOM_HIGH,
        DrumInstrument.TOM_LOW,
        DrumInstrument.TOM_FLOOR,
        DrumInstrument.CRASH,
    }
)

SlotKey = tuple[int, DrumInstrument]


def _slot_key(note: QuantizedNote) -> SlotKey:
    return (round(note.position_16th * 12), note.instrument)


def _jaccard(a: set[SlotKey], b: set[SlotKey]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _is_fill_or_crash_bar(measure: QuantizedMeasure) -> bool:
    return any(n.instrument in FILL_OR_CRASH_INSTRUMENTS for n in measure.notes)


def _apply_cymbal_consistency(measures: list[QuantizedMeasure]) -> list[QuantizedMeasure]:
    """Unify minority ride/hi-hat ostinato hits within a single measure when >= 2:1 dominant."""
    result: list[QuantizedMeasure] = []
    for measure in measures:
        ride_count = sum(1 for n in measure.notes if n.instrument == DrumInstrument.RIDE)
        hihat_count = sum(
            1
            for n in measure.notes
            if n.instrument in (DrumInstrument.HIHAT_CLOSED, DrumInstrument.HIHAT_OPEN)
        )
        target_inst: DrumInstrument | None = None
        source_insts: set[DrumInstrument] = set()
        if ride_count > 0 and hihat_count > 0:
            if ride_count >= 2 * hihat_count:
                target_inst = DrumInstrument.RIDE
                source_insts = {DrumInstrument.HIHAT_CLOSED, DrumInstrument.HIHAT_OPEN}
            elif hihat_count >= 2 * ride_count:
                target_inst = DrumInstrument.HIHAT_CLOSED
                source_insts = {DrumInstrument.RIDE}

        if target_inst is None:
            result.append(measure)
            continue

        dedup: dict[tuple[float, DrumInstrument], QuantizedNote] = {}
        for note in measure.notes:
            if note.instrument in source_insts:
                new_art = (
                    Articulation.NORMAL
                    if (target_inst == DrumInstrument.RIDE and note.articulation == Articulation.OPEN)
                    else note.articulation
                )
                converted = note.model_copy(
                    update={"instrument": target_inst, "articulation": new_art}
                )
            else:
                converted = note
            key = (converted.position_16th, converted.instrument)
            existing = dedup.get(key)
            if existing is None or converted.velocity > existing.velocity:
                dedup[key] = converted

        sorted_notes = sorted(dedup.values(), key=lambda n: (n.position_16th, n.instrument.value))
        result.append(measure.model_copy(update={"notes": sorted_notes}))
    return result


def smooth_groove_patterns(score: QuantizedScore, config: dict[str, Any]) -> QuantizedScore:
    """Apply song-wide beat-synchronous consensus smoothing to repetitive groove bars."""
    gs_cfg = config.get("quantization", {}).get("groove_smoothing", {})
    if not bool(gs_cfg.get("enabled", True)):
        return score

    cymbal_consistency = bool(gs_cfg.get("cymbal_consistency", True))
    base_measures = (
        _apply_cymbal_consistency(score.measures)
        if cymbal_consistency
        else [m.model_copy(deep=True) for m in score.measures]
    )

    min_cluster_bars = max(2, int(gs_cfg.get("min_cluster_bars", 3)))
    similarity_threshold = float(gs_cfg.get("similarity_threshold", 0.78))
    restore_consensus_ratio = float(gs_cfg.get("restore_consensus_ratio", 0.75))
    prune_outlier_ratio = float(gs_cfg.get("prune_outlier_ratio", 0.15))

    # Build clusters keyed by (TimeSignature, cluster_idx)
    # Each cluster stores: (ts, member_indices, slot_counts)
    clusters: list[tuple[TimeSignature, list[int], Counter[SlotKey]]] = []
    bar_core_slots: dict[int, set[SlotKey]] = {}

    for idx, measure in enumerate(base_measures):
        if not measure.notes or _is_fill_or_crash_bar(measure):
            continue
        core_slots = {
            _slot_key(n) for n in measure.notes if n.instrument in CORE_GROOVE_INSTRUMENTS
        }
        if not core_slots:
            continue

        bar_core_slots[idx] = core_slots
        ts = measure.time_signature or score.time_signature

        best_cluster_idx = -1
        best_sim = -1.0
        for c_idx, (c_ts, members, counts) in enumerate(clusters):
            if c_ts != ts:
                continue
            n_members = len(members)
            # Compare against majority consensus slots of the cluster
            rep_slots = {k for k, cnt in counts.items() if cnt * 2 >= n_members}
            if not rep_slots:
                rep_slots = set(counts.keys())
            sim = _jaccard(core_slots, rep_slots)
            if sim >= similarity_threshold and sim > best_sim:
                best_sim = sim
                best_cluster_idx = c_idx

        if best_cluster_idx >= 0:
            _, members, counts = clusters[best_cluster_idx]
            members.append(idx)
            counts.update(core_slots)
        else:
            clusters.append((ts, [idx], Counter(core_slots)))

    # Smooth each qualifying cluster
    updated_measures = [m.model_copy(deep=True) for m in base_measures]

    for _, members, counts in clusters:
        n_bars = len(members)
        if n_bars < min_cluster_bars:
            continue

        slot_notes: dict[SlotKey, list[QuantizedNote]] = {}
        for m_idx in members:
            for note in base_measures[m_idx].notes:
                if note.instrument in CORE_GROOVE_INSTRUMENTS:
                    slot_notes.setdefault(_slot_key(note), []).append(note)

        to_restore: dict[SlotKey, QuantizedNote] = {}
        to_prune: set[SlotKey] = set()

        for sk, cnt in counts.items():
            ratio = cnt / n_bars
            if ratio >= restore_consensus_ratio:
                candidates = slot_notes[sk]
                med_pos = round(statistics.median(n.position_16th for n in candidates), 4)
                med_vel = int(round(statistics.median(n.velocity for n in candidates)))
                mode_art = Counter(n.articulation for n in candidates).most_common(1)[0][0]
                mode_ghost = Counter(n.is_ghost for n in candidates).most_common(1)[0][0]
                mode_tuplet = Counter(n.tuplet for n in candidates).most_common(1)[0][0]
                to_restore[sk] = QuantizedNote(
                    position_16th=med_pos,
                    instrument=sk[1],
                    articulation=mode_art,
                    is_ghost=mode_ghost,
                    velocity=max(0, min(127, med_vel)),
                    tuplet=mode_tuplet,
                )
            elif ratio <= prune_outlier_ratio:
                to_prune.add(sk)

        for m_idx in members:
            measure = updated_measures[m_idx]
            new_notes: list[QuantizedNote] = []
            present_core: set[SlotKey] = set()

            for note in measure.notes:
                if note.instrument in CORE_GROOVE_INSTRUMENTS:
                    sk = _slot_key(note)
                    if sk in to_prune:
                        continue
                    present_core.add(sk)
                new_notes.append(note)

            for sk, template_note in to_restore.items():
                if sk not in present_core:
                    new_notes.append(template_note.model_copy())

            new_notes.sort(key=lambda n: (n.position_16th, n.instrument.value))
            measure.notes = new_notes

    return score.model_copy(update={"measures": updated_measures})
