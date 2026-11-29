"""Shared rhythmic duration & rest consolidation for drum notation."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from contracts.models import QuantizedMeasure, QuantizedNote, TimeSignature


@dataclass(frozen=True)
class RhythmToken:
    """One rhythmic event (chord of simultaneous notes, rest, or spacer) in a voice."""

    duration_16ths: Fraction
    base_type: str  # "whole" | "half" | "quarter" | "eighth" | "16th"
    dots: int  # 0 or 1
    lilypond_dur: str  # e.g. "1", "2", "4.", "4", "8.", "8", "16"
    notes: tuple[QuantizedNote, ...]
    is_rest: bool
    is_spacer: bool = False
    is_full_measure_rest: bool = False
    tuplet: tuple[int, int] | None = None  # e.g. (3, 2)
    tuplet_start: bool = False
    tuplet_end: bool = False


_DUR_META: dict[int, tuple[str, int, str]] = {
    16: ("whole", 0, "1"),
    12: ("half", 1, "2."),
    8: ("half", 0, "2"),
    6: ("quarter", 1, "4."),
    4: ("quarter", 0, "4"),
    3: ("eighth", 1, "8."),
    2: ("eighth", 0, "8"),
    1: ("16th", 0, "16"),
}


def _make_straight_token(
    dur_16ths: int,
    notes: tuple[QuantizedNote, ...],
    is_spacer: bool = False,
    is_full_measure_rest: bool = False,
) -> RhythmToken:
    base_type, dots, ly_dur = _DUR_META[dur_16ths]
    return RhythmToken(
        duration_16ths=Fraction(dur_16ths, 1),
        base_type=base_type,
        dots=dots,
        lilypond_dur=ly_dur,
        notes=notes,
        is_rest=(len(notes) == 0),
        is_spacer=is_spacer,
        is_full_measure_rest=is_full_measure_rest,
    )


def _consolidate_4_16th_beat(slots: list[tuple[QuantizedNote, ...]]) -> list[RhythmToken]:
    """Convert 4 16th-note slots into readable RhythmTokens summing to 4 16ths."""
    mask = tuple(1 if s else 0 for s in slots)
    patterns: dict[tuple[int, int, int, int], list[tuple[int, int | None]]] = {
        (0, 0, 0, 0): [(4, None)],
        (1, 0, 0, 0): [(4, 0)],
        (1, 0, 1, 0): [(2, 0), (2, 2)],
        (1, 0, 0, 1): [(3, 0), (1, 3)],
        (1, 0, 1, 1): [(2, 0), (1, 2), (1, 3)],
        (1, 1, 0, 0): [(1, 0), (1, 1), (2, None)],
        (1, 1, 1, 0): [(1, 0), (1, 1), (2, 2)],
        (1, 1, 0, 1): [(1, 0), (1, 1), (1, None), (1, 3)],
        (1, 1, 1, 1): [(1, 0), (1, 1), (1, 2), (1, 3)],
        (0, 0, 1, 0): [(2, None), (2, 2)],
        (0, 0, 1, 1): [(2, None), (1, 2), (1, 3)],
        (0, 0, 0, 1): [(3, None), (1, 3)],
        (0, 1, 0, 0): [(1, None), (1, 1), (2, None)],
        (0, 1, 1, 0): [(1, None), (1, 1), (2, 2)],
        (0, 1, 0, 1): [(1, None), (1, 1), (1, None), (1, 3)],
        (0, 1, 1, 1): [(1, None), (1, 1), (1, 2), (1, 3)],
    }
    tokens: list[RhythmToken] = []
    for dur, idx in patterns[mask]:
        notes = slots[idx] if idx is not None else ()
        tokens.append(_make_straight_token(dur, notes))
    return tokens


def _merge_consecutive_quarter_rests(
    beat_tokens: list[list[RhythmToken]], time_signature: TimeSignature
) -> list[RhythmToken]:
    """Merge adjacent full-beat quarter rests on strong metric boundaries into half rests."""
    merged: list[RhythmToken] = []
    i = 0
    n = len(beat_tokens)
    while i < n:
        cur = beat_tokens[i]
        is_q_rest = len(cur) == 1 and cur[0].is_rest and cur[0].duration_16ths == Fraction(4, 1)
        can_pair = (
            (time_signature == TimeSignature.FOUR_FOUR and i in (0, 2))
            or (time_signature == TimeSignature.THREE_FOUR and i == 1)
        )
        if is_q_rest and can_pair and i + 1 < n:
            nxt = beat_tokens[i + 1]
            nxt_q_rest = len(nxt) == 1 and nxt[0].is_rest and nxt[0].duration_16ths == Fraction(4, 1)
            if nxt_q_rest:
                merged.append(_make_straight_token(8, ()))
                i += 2
                continue
        merged.extend(cur)
        i += 1
    return merged


def _build_4_or_3_beat(
    beat_notes: list[QuantizedNote],
    beat_start: float,
) -> list[RhythmToken]:
    """Build RhythmTokens for one 4-16th beat (straight 16ths or 8th-note triplets)."""
    if not beat_notes:
        return [_make_straight_token(4, ())]

    is_triplet = any(
        n.tuplet == "triplet_8"
        or abs((n.position_16th - beat_start) - round(n.position_16th - beat_start)) > 0.08
        for n in beat_notes
    )

    if is_triplet:
        trip_slots: list[list[QuantizedNote]] = [[], [], []]
        for n in beat_notes:
            rel = n.position_16th - beat_start
            idx = min(2, max(0, round(rel / (4.0 / 3.0))))
            trip_slots[idx].append(n)
        tokens: list[RhythmToken] = []
        for i, slot in enumerate(trip_slots):
            tokens.append(
                RhythmToken(
                    duration_16ths=Fraction(4, 3),
                    base_type="eighth",
                    dots=0,
                    lilypond_dur="8",
                    notes=tuple(slot),
                    is_rest=(len(slot) == 0),
                    tuplet=(3, 2),
                    tuplet_start=(i == 0),
                    tuplet_end=(i == 2),
                )
            )
        return tokens

    slots: list[list[QuantizedNote]] = [[], [], [], []]
    for n in beat_notes:
        rel = n.position_16th - beat_start
        idx = min(3, max(0, round(rel)))
        slots[idx].append(n)
    return _consolidate_4_16th_beat([tuple(s) for s in slots])


def _build_6_8_beat(
    beat_notes: list[QuantizedNote],
    beat_start: float,
) -> list[RhythmToken]:
    """Build RhythmTokens for one 6-16th (dotted-quarter) beat in 6/8."""
    if not beat_notes:
        return [_make_straight_token(6, ())]

    # Check if all notes sit at beat_start (dotted quarter)
    if all(abs(n.position_16th - beat_start) < 0.08 for n in beat_notes):
        return [_make_straight_token(6, tuple(beat_notes))]

    # Split into 3 eighth-note sub-beats of 2 16ths each
    tokens: list[RhythmToken] = []
    for sub in range(3):
        sub_start = beat_start + sub * 2.0
        sub_end = sub_start + 2.0
        sub_notes = [n for n in beat_notes if sub_start - 0.05 <= n.position_16th < sub_end - 0.05]
        if not sub_notes:
            tokens.append(_make_straight_token(2, ()))
            continue
        is_trip16 = any(
            n.tuplet == "triplet_16"
            or abs((n.position_16th - sub_start) - round(n.position_16th - sub_start)) > 0.08
            for n in sub_notes
        )
        if is_trip16:
            trip_slots: list[list[QuantizedNote]] = [[], [], []]
            for n in sub_notes:
                rel = n.position_16th - sub_start
                idx = min(2, max(0, round(rel / (2.0 / 3.0))))
                trip_slots[idx].append(n)
            for i, slot in enumerate(trip_slots):
                tokens.append(
                    RhythmToken(
                        duration_16ths=Fraction(2, 3),
                        base_type="16th",
                        dots=0,
                        lilypond_dur="16",
                        notes=tuple(slot),
                        is_rest=(len(slot) == 0),
                        tuplet=(3, 2),
                        tuplet_start=(i == 0),
                        tuplet_end=(i == 2),
                    )
                )
        else:
            s0 = tuple(n for n in sub_notes if abs((n.position_16th - sub_start)) < 0.5)
            s1 = tuple(n for n in sub_notes if abs((n.position_16th - sub_start) - 1.0) <= 0.5)
            if s0 and not s1:
                tokens.append(_make_straight_token(2, s0))
            elif s0 and s1:
                tokens.append(_make_straight_token(1, s0))
                tokens.append(_make_straight_token(1, s1))
            elif not s0 and s1:
                tokens.append(_make_straight_token(1, ()))
                tokens.append(_make_straight_token(1, s1))
            else:
                tokens.append(_make_straight_token(2, ()))

    # Consolidate two adjacent 8th rests into a quarter rest if possible
    consolidated: list[RhythmToken] = []
    i = 0
    while i < len(tokens):
        if (
            i + 1 < len(tokens)
            and tokens[i].is_rest
            and tokens[i + 1].is_rest
            and tokens[i].duration_16ths == Fraction(2, 1)
            and tokens[i + 1].duration_16ths == Fraction(2, 1)
            and tokens[i].tuplet is None
            and tokens[i + 1].tuplet is None
        ):
            consolidated.append(_make_straight_token(4, ()))
            i += 2
        else:
            consolidated.append(tokens[i])
            i += 1
    return consolidated


def measure_to_rhythm_tokens(
    measure: QuantizedMeasure,
    voice_notes: list[QuantizedNote],
    time_signature: TimeSignature,
    use_spacer_if_empty: bool = False,
) -> list[RhythmToken]:
    """Convert one voice's notes in a measure into exact-duration RhythmTokens."""
    if time_signature == TimeSignature.FOUR_FOUR:
        measure_16ths = 16
        beat_len = 4.0
        num_beats = 4
    elif time_signature == TimeSignature.THREE_FOUR:
        measure_16ths = 12
        beat_len = 4.0
        num_beats = 3
    else:  # SIX_EIGHT
        measure_16ths = 12
        beat_len = 6.0
        num_beats = 2

    if not voice_notes:
        return [
            _make_straight_token(
                measure_16ths,
                (),
                is_spacer=use_spacer_if_empty,
                is_full_measure_rest=True,
            )
        ]

    if time_signature == TimeSignature.SIX_EIGHT:
        tokens: list[RhythmToken] = []
        for b in range(num_beats):
            b_start = b * beat_len
            b_end = b_start + beat_len
            b_notes = [n for n in voice_notes if b_start - 0.05 <= n.position_16th < b_end - 0.05]
            tokens.extend(_build_6_8_beat(b_notes, b_start))
        return tokens

    beat_tokens: list[list[RhythmToken]] = []
    for b in range(num_beats):
        b_start = b * beat_len
        b_end = b_start + beat_len
        b_notes = [n for n in voice_notes if b_start - 0.05 <= n.position_16th < b_end - 0.05]
        beat_tokens.append(_build_4_or_3_beat(b_notes, b_start))

    return _merge_consecutive_quarter_rests(beat_tokens, time_signature)
