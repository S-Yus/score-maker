"""Post-processing for transcribed drum events (thresholding, dedup, crash+kick)."""

from __future__ import annotations

from typing import Any

from contracts.models import DrumEvent, DrumInstrument

DEFAULT_THRESHOLDS: dict[str, float] = {
    "kick": 0.35,
    "snare": 0.35,
    "hihat_closed": 0.30,
    "hihat_open": 0.30,
    "hihat_pedal": 0.35,
    "tom_high": 0.40,
    "tom_low": 0.40,
    "tom_floor": 0.40,
    "crash": 0.40,
    "ride": 0.35,
}


def _get_threshold(thresholds: dict[str, Any], instrument: DrumInstrument) -> float:
    raw = thresholds.get(instrument.value, DEFAULT_THRESHOLDS.get(instrument.value, 0.35))
    return float(raw)


def _deduplicate_same_instrument(
    events: list[DrumEvent],
    dedup_window_sec: float,
) -> list[DrumEvent]:
    """Keep the highest-confidence event for each instrument within dedup_window_sec."""
    if dedup_window_sec <= 0.0 or not events:
        return list(events)

    by_inst: dict[DrumInstrument, list[DrumEvent]] = {}
    for ev in events:
        by_inst.setdefault(ev.instrument, []).append(ev)

    kept: list[DrumEvent] = []
    for inst_events in by_inst.values():
        inst_events.sort(key=lambda e: (e.time_sec, -e.confidence))
        cluster: list[DrumEvent] = [inst_events[0]]
        for ev in inst_events[1:]:
            if ev.time_sec - cluster[0].time_sec <= dedup_window_sec:
                cluster.append(ev)
            else:
                best = max(cluster, key=lambda e: (e.confidence, -e.time_sec))
                kept.append(best)
                cluster = [ev]
        best = max(cluster, key=lambda e: (e.confidence, -e.time_sec))
        kept.append(best)

    return kept


def _recover_crash_kick_coincidence(
    kept: list[DrumEvent],
    raw_candidates: list[DrumEvent],
    thresholds: dict[str, Any],
    coincidence_window_sec: float,
) -> list[DrumEvent]:
    """Ensure simultaneous crash and kick hits do not mask each other.

    When a crash is detected without a kick within ``coincidence_window_sec`` (or vice
    versa), recover a near-threshold counterpart from ``raw_candidates`` if its
    confidence is at least 70% of its normal threshold.
    """
    if coincidence_window_sec <= 0.0 or not raw_candidates:
        return kept

    kick_thresh = _get_threshold(thresholds, DrumInstrument.KICK)
    crash_thresh = _get_threshold(thresholds, DrumInstrument.CRASH)

    kicks = [e for e in kept if e.instrument == DrumInstrument.KICK]
    crashes = [e for e in kept if e.instrument == DrumInstrument.CRASH]

    raw_kicks = [
        e for e in raw_candidates
        if e.instrument == DrumInstrument.KICK and e.confidence >= 0.70 * kick_thresh
    ]
    raw_crashes = [
        e for e in raw_candidates
        if e.instrument == DrumInstrument.CRASH and e.confidence >= 0.75 * crash_thresh
    ]

    recovered: list[DrumEvent] = []

    for crash_ev in crashes:
        has_kick = any(abs(k.time_sec - crash_ev.time_sec) <= coincidence_window_sec for k in kicks)
        if not has_kick:
            near_raw = [
                k for k in raw_kicks
                if abs(k.time_sec - crash_ev.time_sec) <= coincidence_window_sec
            ]
            if near_raw:
                best_k = max(near_raw, key=lambda e: e.confidence)
                recovered.append(best_k)
                kicks.append(best_k)

    for kick_ev in kicks:
        has_crash = any(abs(c.time_sec - kick_ev.time_sec) <= coincidence_window_sec for c in crashes)
        if not has_crash:
            near_raw = [
                c for c in raw_crashes
                if abs(c.time_sec - kick_ev.time_sec) <= coincidence_window_sec
            ]
            if near_raw:
                best_c = max(near_raw, key=lambda e: e.confidence)
                recovered.append(best_c)
                crashes.append(best_c)

    return kept + recovered


OSTINATO_CYMBALS = {
    DrumInstrument.RIDE,
    DrumInstrument.HIHAT_CLOSED,
    DrumInstrument.HIHAT_OPEN,
}
TOM_INSTRUMENTS = {
    DrumInstrument.TOM_HIGH,
    DrumInstrument.TOM_LOW,
    DrumInstrument.TOM_FLOOR,
}


def _smooth_cymbal_ostinato(
    events: list[DrumEvent],
    cymbal_window_sec: float,
) -> list[DrumEvent]:
    """Unify isolated ride vs hi-hat misclassifications within +/- cymbal_window_sec/2."""
    if cymbal_window_sec <= 0.0 or not events:
        return events

    half_win = cymbal_window_sec / 2.0
    ostinato_indices = [i for i, e in enumerate(events) if e.instrument in OSTINATO_CYMBALS]
    if len(ostinato_indices) < 2:
        return events

    updated = list(events)
    for idx in ostinato_indices:
        ev = events[idx]
        n_ride = 0
        n_hh = 0
        for j in ostinato_indices:
            other = events[j]
            if abs(other.time_sec - ev.time_sec) <= half_win:
                if other.instrument == DrumInstrument.RIDE:
                    n_ride += 1
                else:
                    n_hh += 1
        total = n_ride + n_hh
        if total < 2:
            continue
        if n_ride / total >= 0.60 and ev.instrument != DrumInstrument.RIDE:
            updated[idx] = ev.model_copy(update={"instrument": DrumInstrument.RIDE})
        elif n_hh / total >= 0.60 and ev.instrument == DrumInstrument.RIDE:
            updated[idx] = ev.model_copy(update={"instrument": DrumInstrument.HIHAT_CLOSED})

    return updated


def postprocess_events(
    raw_events: list[DrumEvent],
    config: dict[str, Any],
) -> list[DrumEvent]:
    """Apply per-instrument thresholds, ghost snare recovery, dedup, crash+kick, and cymbal smoothing."""
    t_cfg = config.get("transcription", {}) if isinstance(config, dict) else {}
    thresholds = t_cfg.get("thresholds", {}) or {}
    dedup_window_sec = float(t_cfg.get("onset_dedup_window_ms", 35.0)) / 1000.0
    coincidence_window_sec = float(t_cfg.get("crash_kick_coincidence_window_ms", 45.0)) / 1000.0
    snare_ghost_threshold = float(t_cfg.get("snare_ghost_threshold", 0.22))
    ghost_vel_max = int(t_cfg.get("ghost_note_velocity_max", 45))
    cymbal_window_sec = float(t_cfg.get("cymbal_window_sec", 1.5))

    snare_thresh = _get_threshold(thresholds, DrumInstrument.SNARE)
    strong_snares = [
        e for e in raw_events
        if e.instrument == DrumInstrument.SNARE and e.confidence >= snare_thresh
    ]
    loud_toms = [
        e for e in raw_events
        if e.instrument in TOM_INSTRUMENTS and e.confidence >= _get_threshold(thresholds, e.instrument)
    ]

    # 1. Per-instrument confidence thresholding + soft ghost snare recovery
    filtered: list[DrumEvent] = []
    for ev in raw_events:
        thresh = _get_threshold(thresholds, ev.instrument)
        if ev.confidence >= thresh:
            filtered.append(ev)
        elif (
            ev.instrument == DrumInstrument.SNARE
            and snare_ghost_threshold <= ev.confidence < snare_thresh
        ):
            near_strong_snare = any(
                abs(ev.time_sec - s.time_sec) <= dedup_window_sec for s in strong_snares
            )
            near_loud_tom = any(
                abs(ev.time_sec - t.time_sec) <= dedup_window_sec for t in loud_toms
            )
            if not near_strong_snare and not near_loud_tom:
                filtered.append(
                    ev.model_copy(update={"velocity": min(ev.velocity, ghost_vel_max)})
                )

    # 2. Crash + kick simultaneous hit recovery (so neither masks the other)
    with_coincidence = _recover_crash_kick_coincidence(
        filtered, raw_events, thresholds, coincidence_window_sec
    )

    # 3. Same-instrument onset deduplication
    deduped = _deduplicate_same_instrument(with_coincidence, dedup_window_sec)

    # 4. Temporal ride vs hi-hat consistency smoothing
    smoothed = _smooth_cymbal_ostinato(deduped, cymbal_window_sec)

    # 5. Sort chronologically
    smoothed.sort(key=lambda e: (e.time_sec, e.instrument.value))
    return smoothed
