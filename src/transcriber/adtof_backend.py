"""ADTOF-pytorch Frame_RNN drum transcription backend with 10-class spectral refinement."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from contracts.models import AppError, DrumEvent, DrumInstrument, ErrorCode
from contracts.pipeline import PipelineError
from src.transcriber.spectral_features import (
    classify_cymbal,
    classify_hihat_or_ride,
    classify_tom,
    compute_track_peak_rms,
    estimate_velocity,
    extract_onset_features,
)

# ADTOF LABELS_5 order: [35: kick, 38: snare, 47: tom, 42: hihat, 49: cymbal]
ADTOF_FPS = 100
RAW_PRE_THRESHOLD = 0.14


def is_adtof_available() -> bool:
    """Return True if adtof_pytorch can be imported."""
    try:
        import adtof_pytorch  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_device(device_cfg: str) -> str:
    """Resolve 'auto' | 'cuda' | 'cpu' to a valid PyTorch device string."""
    req = (device_cfg or "auto").lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        return "cpu"
    if req in ("cpu", "cuda"):
        return req
    return "cpu"


@lru_cache(maxsize=2)
def _load_adtof_model(device: str) -> Any:
    """Load and cache the ADTOFFrameRNN model with bundled pretrained weights."""
    from adtof_pytorch import (
        calculate_n_bins,
        create_frame_rnn_model,
        get_default_weights_path,
        load_pytorch_weights,
    )

    n_bins = calculate_n_bins()
    model = create_frame_rnn_model(n_bins)
    model.eval()
    weights_path = get_default_weights_path()
    if weights_path and Path(weights_path).exists():
        model = load_pytorch_weights(model, str(weights_path), strict=False)
    model.to(device)
    return model


def _peak_confidence(act_1d: np.ndarray, time_sec: float, fps: int = ADTOF_FPS) -> float:
    """Read peak activation probability around time_sec in [0.0, 1.0]."""
    idx = int(round(time_sec * fps))
    lo = max(0, idx - 1)
    hi = min(act_1d.shape[0], idx + 2)
    if hi <= lo:
        return 0.0
    val = float(np.max(act_1d[lo:hi]))
    return max(0.0, min(1.0, val))


def transcribe_with_adtof(
    drums_wav_path: Path,
    y: np.ndarray,
    sr: int,
    config: dict[str, Any],
) -> tuple[list[DrumEvent], str]:
    """Run ADTOF-pytorch Frame_RNN and refine 5 base classes into 10 DrumInstruments."""
    try:
        from adtof_pytorch import LABELS_5, PeakPicker, load_audio_for_model
    except ImportError as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message="adtof-pytorch is not installed in the environment.",
                detail=str(exc),
                hint="Install adtof-pytorch or set transcription.model to 'hybrid_dsp'.",
            )
        ) from exc

    t_cfg = config.get("transcription", {}) if isinstance(config, dict) else {}
    device = resolve_device(str(t_cfg.get("device", "auto")))

    model = _load_adtof_model(device)
    x = load_audio_for_model(str(drums_wav_path)).to(device)

    with torch.no_grad():
        activations = model(x).cpu().numpy()  # shape: (1, T, 5)

    if activations.ndim != 3 or activations.shape[2] != len(LABELS_5):
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message=f"Unexpected ADTOF output shape: {activations.shape}",
            )
        )

    # Pick peaks with a permissive pre-threshold so postprocess_events can apply
    # per-instrument thresholds, ghost snare recovery, and crash+kick coincidence.
    pre_thresholds = [
        0.08 if lab == 38 else RAW_PRE_THRESHOLD
        for lab in LABELS_5
    ]
    picker = PeakPicker(thresholds=pre_thresholds, fps=ADTOF_FPS)
    peaks_by_label = picker.pick(activations, labels=LABELS_5, label_offset=0)[0]

    track_peak_rms = compute_track_peak_rms(y, sr)
    act_2d = activations[0]
    snare_times = [
        t for t in peaks_by_label.get(38, [])
        if _peak_confidence(act_2d[:, 1], t, fps=ADTOF_FPS) >= 0.45
    ]
    raw_events: list[DrumEvent] = []

    for class_idx, midi_label in enumerate(LABELS_5):
        times = peaks_by_label.get(int(midi_label), [])
        act_1d = act_2d[:, class_idx]
        for t_sec in times:
            if t_sec < 0.0:
                continue
            conf = _peak_confidence(act_1d, t_sec, fps=ADTOF_FPS)
            vel = estimate_velocity(y, sr, t_sec, track_peak_rms)

            if midi_label == 35:
                inst = DrumInstrument.KICK
            elif midi_label == 38:
                inst = DrumInstrument.SNARE
            else:
                feats = extract_onset_features(y, sr, t_sec)
                if midi_label == 47:
                    # Suppress snare-bleed false positives and calibrate ADTOF tom scale
                    tom_e = (
                        feats["tom_floor_energy"]
                        + feats["tom_low_energy"]
                        + feats["tom_high_energy"]
                    )
                    tom_to_high = tom_e / max(feats["high_energy"], 1e-6)
                    if any(abs(t_sec - st) <= 0.035 for st in snare_times) or tom_to_high < 25.0:
                        conf *= 0.55
                    elif tom_to_high >= 40.0:
                        conf = min(1.0, conf * 1.25)
                    inst = classify_tom(feats)
                elif midi_label == 42:
                    is_snare = any(abs(t_sec - st) <= 0.035 for st in snare_times)
                    inst = classify_hihat_or_ride(feats, is_snare_coincident=is_snare)
                else:  # 49
                    inst = classify_cymbal(feats)

            raw_events.append(
                DrumEvent(
                    time_sec=round(float(t_sec), 4),
                    instrument=inst,
                    velocity=vel,
                    confidence=round(conf, 4),
                )
            )

    return raw_events, "adtof-pytorch-frame-rnn"
