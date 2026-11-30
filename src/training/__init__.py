"""Phase 2 Artifact-Aware 10-Class Drum Conformer training package."""

from src.training.features import compute_log_mel, load_audio_mono
from src.training.midi_labels import (
    DRUM_CLASSES,
    GM_MIDI_TO_INSTRUMENT,
    INSTRUMENT_TO_INDEX,
    NUM_CLASSES,
    events_to_targets,
    map_midi_note_to_instrument,
    midi_to_targets,
    parse_drum_midi,
)
from src.training.model import (
    PRESETS,
    DrumConformerNet,
    load_checkpoint,
    save_checkpoint,
)

__all__ = [
    "DRUM_CLASSES",
    "DrumConformerNet",
    "GM_MIDI_TO_INSTRUMENT",
    "INSTRUMENT_TO_INDEX",
    "NUM_CLASSES",
    "PRESETS",
    "compute_log_mel",
    "events_to_targets",
    "load_audio_mono",
    "load_checkpoint",
    "map_midi_note_to_instrument",
    "midi_to_targets",
    "parse_drum_midi",
    "save_checkpoint",
]
