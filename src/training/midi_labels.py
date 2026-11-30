"""GM MIDI drum note mapping and frame-level onset/velocity target generation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mido
import numpy as np

from contracts.models import DrumEvent, DrumEventList, DrumInstrument

DRUM_CLASSES: tuple[DrumInstrument, ...] = (
    DrumInstrument.KICK,
    DrumInstrument.SNARE,
    DrumInstrument.HIHAT_CLOSED,
    DrumInstrument.HIHAT_OPEN,
    DrumInstrument.HIHAT_PEDAL,
    DrumInstrument.TOM_HIGH,
    DrumInstrument.TOM_LOW,
    DrumInstrument.TOM_FLOOR,
    DrumInstrument.CRASH,
    DrumInstrument.RIDE,
)

NUM_CLASSES: int = len(DRUM_CLASSES)
INSTRUMENT_TO_INDEX: dict[DrumInstrument, int] = {
    inst: idx for idx, inst in enumerate(DRUM_CLASSES)
}

# Canonical GM percussion MIDI note -> 10-class DrumInstrument mapping
GM_MIDI_TO_INSTRUMENT: dict[int, DrumInstrument] = {
    # Kick
    35: DrumInstrument.KICK,
    36: DrumInstrument.KICK,
    # Snare (side stick, acoustic snare, electric snare)
    37: DrumInstrument.SNARE,
    38: DrumInstrument.SNARE,
    40: DrumInstrument.SNARE,
    # Hi-hat closed / open / pedal
    42: DrumInstrument.HIHAT_CLOSED,
    46: DrumInstrument.HIHAT_OPEN,
    44: DrumInstrument.HIHAT_PEDAL,
    # High tom
    48: DrumInstrument.TOM_HIGH,
    50: DrumInstrument.TOM_HIGH,
    # Low / mid tom
    45: DrumInstrument.TOM_LOW,
    47: DrumInstrument.TOM_LOW,
    # Floor tom
    41: DrumInstrument.TOM_FLOOR,
    43: DrumInstrument.TOM_FLOOR,
    # Crash cymbals (crash 1, chinese, splash, crash 2)
    49: DrumInstrument.CRASH,
    52: DrumInstrument.CRASH,
    55: DrumInstrument.CRASH,
    57: DrumInstrument.CRASH,
    # Ride cymbals (ride 1, ride bell, ride 2)
    51: DrumInstrument.RIDE,
    53: DrumInstrument.RIDE,
    59: DrumInstrument.RIDE,
}


@dataclass(frozen=True)
class ParsedDrumHit:
    """Single parsed drum note onset."""

    time_sec: float
    instrument: DrumInstrument
    velocity: int  # 1..127


def map_midi_note_to_instrument(note: int) -> DrumInstrument | None:
    """Map a GM MIDI note number to one of the 10 canonical DrumInstrument classes."""
    return GM_MIDI_TO_INSTRUMENT.get(int(note))


def parse_drum_midi(
    midi_path: Path | str,
    *,
    drum_channel_only: bool | None = None,
) -> list[ParsedDrumHit]:
    """Parse drum note-on events from a MIDI file.

    Args:
        midi_path: Path to `.mid` / `.midi` file.
        drum_channel_only:
            - True: only read GM channel 10 (`channel == 9`).
            - False: read all channels (for single-track drum exports on channel 0).
            - None (default): prefer GM channel 10 if any channel-9 notes exist in the
              file, otherwise fall back to all channels (handles drum-only exports).
    """
    path = Path(midi_path)
    mid = mido.MidiFile(str(path))
    tpb = max(1, int(mid.ticks_per_beat))

    raw_notes: list[tuple[float, int, int, int]] = []  # (time_sec, channel, note, velocity)
    tempo_us = 500_000  # default 120 BPM
    elapsed_sec = 0.0

    for msg in mido.merge_tracks(mid.tracks):
        if msg.time:
            elapsed_sec += mido.tick2second(msg.time, tpb, tempo_us)
        if msg.type == "set_tempo":
            tempo_us = int(msg.tempo)
        elif msg.type == "note_on" and int(msg.velocity) > 0:
            raw_notes.append((elapsed_sec, int(msg.channel), int(msg.note), int(msg.velocity)))

    if not raw_notes:
        return []

    has_ch9 = any(ch == 9 for _, ch, _, _ in raw_notes)
    use_ch9_only = has_ch9 if drum_channel_only is None else drum_channel_only

    hits: list[ParsedDrumHit] = []
    for time_sec, channel, note, velocity in raw_notes:
        if use_ch9_only and channel != 9:
            continue
        inst = map_midi_note_to_instrument(note)
        if inst is None:
            continue
        hits.append(
            ParsedDrumHit(
                time_sec=max(0.0, float(time_sec)),
                instrument=inst,
                velocity=max(1, min(127, int(velocity))),
            )
        )

    hits.sort(key=lambda h: (h.time_sec, INSTRUMENT_TO_INDEX[h.instrument]))
    return hits


def hits_to_targets(
    hits: list[ParsedDrumHit],
    num_frames: int,
    sample_rate: int = 44100,
    hop_length: int = 441,
    radius_frames: int = 2,
    smoothing: Literal["gaussian", "triangular"] = "gaussian",
    time_offset_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert drum hits into frame-level onset and velocity targets.

    Returns:
        onset_targets: `(num_frames, 10)` float32 in `[0, 1]`.
        velocity_targets: `(num_frames, 10)` float32 in `[0, 1]`.
    """
    onset_targets = np.zeros((num_frames, NUM_CLASSES), dtype=np.float32)
    velocity_targets = np.zeros((num_frames, NUM_CLASSES), dtype=np.float32)

    if num_frames <= 0 or not hits:
        return onset_targets, velocity_targets

    fps = float(sample_rate) / float(max(1, hop_length))
    radius = max(0, int(radius_frames))
    sigma = max(0.75, radius / 2.0) if radius > 0 else 1.0

    for hit in hits:
        t_sec = hit.time_sec + time_offset_sec
        if t_sec < 0.0:
            continue
        center = int(round(t_sec * fps))
        if center < -radius or center >= num_frames + radius:
            continue

        cls_idx = INSTRUMENT_TO_INDEX[hit.instrument]
        vel_norm = float(hit.velocity) / 127.0

        for dt in range(-radius, radius + 1):
            frame_idx = center + dt
            if frame_idx < 0 or frame_idx >= num_frames:
                continue

            if dt == 0:
                weight = 1.0
            elif smoothing == "triangular":
                weight = max(0.0, 1.0 - abs(dt) / float(radius + 1))
            else:
                weight = math.exp(-0.5 * (dt / sigma) ** 2)

            if weight > onset_targets[frame_idx, cls_idx]:
                onset_targets[frame_idx, cls_idx] = float(weight)
            if vel_norm > velocity_targets[frame_idx, cls_idx]:
                velocity_targets[frame_idx, cls_idx] = float(vel_norm)

    return onset_targets, velocity_targets


def midi_to_targets(
    midi_path: Path | str,
    num_frames: int,
    train_cfg: dict[str, Any] | None = None,
    *,
    smoothing: Literal["gaussian", "triangular"] = "gaussian",
    time_offset_sec: float = 0.0,
    drum_channel_only: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a `.mid` file directly into `(onset_targets, velocity_targets)` tensors."""
    cfg = (
        train_cfg.get("training", train_cfg)
        if isinstance(train_cfg, dict)
        else {}
    )
    sample_rate = int(cfg.get("sample_rate", 44100))
    hop_length = int(cfg.get("hop_length", 441))
    radius_frames = int(cfg.get("onset_label_radius_frames", 2))

    hits = parse_drum_midi(midi_path, drum_channel_only=drum_channel_only)
    return hits_to_targets(
        hits=hits,
        num_frames=num_frames,
        sample_rate=sample_rate,
        hop_length=hop_length,
        radius_frames=radius_frames,
        smoothing=smoothing,
        time_offset_sec=time_offset_sec,
    )


def events_to_targets(
    events_or_path: DrumEventList | list[DrumEvent] | Path | str,
    num_frames: int,
    train_cfg: dict[str, Any] | None = None,
    *,
    smoothing: Literal["gaussian", "triangular"] = "gaussian",
    time_offset_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a `DrumEventList` or `_events.json` path into frame-level targets."""
    cfg = (
        train_cfg.get("training", train_cfg)
        if isinstance(train_cfg, dict)
        else {}
    )
    sample_rate = int(cfg.get("sample_rate", 44100))
    hop_length = int(cfg.get("hop_length", 441))
    radius_frames = int(cfg.get("onset_label_radius_frames", 2))

    if isinstance(events_or_path, (Path, str)):
        raw = json.loads(Path(events_or_path).read_text(encoding="utf-8"))
        event_list = DrumEventList.model_validate(raw)
        events = event_list.events
    elif isinstance(events_or_path, DrumEventList):
        events = events_or_path.events
    else:
        events = list(events_or_path)

    hits = [
        ParsedDrumHit(
            time_sec=float(ev.time_sec),
            instrument=ev.instrument,
            velocity=max(1, min(127, int(ev.velocity))),
        )
        for ev in events
        if ev.instrument in INSTRUMENT_TO_INDEX
    ]
    return hits_to_targets(
        hits=hits,
        num_frames=num_frames,
        sample_rate=sample_rate,
        hop_length=hop_length,
        radius_frames=radius_frames,
        smoothing=smoothing,
        time_offset_sec=time_offset_sec,
    )
