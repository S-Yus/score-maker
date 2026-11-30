"""Native 10-class Drum Conformer transcription backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import torch

from contracts.models import AppError, DrumEvent, DrumInstrument, ErrorCode
from contracts.pipeline import PipelineError
from src.transcriber.adtof_backend import resolve_device
from src.transcriber.postprocess import DEFAULT_THRESHOLDS
from src.transcriber.spectral_features import load_mono_audio

DEFAULT_CONFORMER_CHECKPOINT = "./data/checkpoints/conformer_10class.pt"


def get_conformer_checkpoint_path(config: dict[str, Any]) -> Path:
    """Resolve the configured Conformer checkpoint path."""
    t_cfg = config.get("transcription", {}) if isinstance(config, dict) else {}
    return Path(str(t_cfg.get("conformer_checkpoint", DEFAULT_CONFORMER_CHECKPOINT)))


def _run_chunked_inference(
    model: torch.nn.Module,
    mel: np.ndarray,
    device: str,
    chunk_frames: int = 3000,
    overlap_frames: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Run DrumConformerNet over `(T, n_mels)` in bounded-memory chunks if needed."""
    total_frames = mel.shape[0]
    if total_frames <= chunk_frames:
        x = torch.from_numpy(mel).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, vel = model(x)
            probs = torch.sigmoid(logits[0]).cpu().numpy()
            vels = vel[0].cpu().numpy()
        return probs, vels

    n_classes = model.n_classes  # type: ignore[attr-defined]
    probs_out = np.zeros((total_frames, n_classes), dtype=np.float32)
    vels_out = np.zeros((total_frames, n_classes), dtype=np.float32)
    weights = np.zeros((total_frames, 1), dtype=np.float32)

    stride = max(1, chunk_frames - overlap_frames)
    start = 0
    while start < total_frames:
        end = min(total_frames, start + chunk_frames)
        chunk = mel[start:end]
        x = torch.from_numpy(chunk).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, vel = model(x)
            p_chunk = torch.sigmoid(logits[0]).cpu().numpy()
            v_chunk = vel[0].cpu().numpy()

        w = np.ones((end - start, 1), dtype=np.float32)
        if start > 0:
            ramp_in = min(overlap_frames // 2, end - start)
            w[:ramp_in, 0] = np.linspace(0.0, 1.0, ramp_in, dtype=np.float32)
        if end < total_frames:
            ramp_out = min(overlap_frames // 2, end - start)
            w[-ramp_out:, 0] = np.linspace(1.0, 0.0, ramp_out, dtype=np.float32)

        probs_out[start:end] += p_chunk * w
        vels_out[start:end] += v_chunk * w
        weights[start:end] += w

        if end == total_frames:
            break
        start += stride

    weights = np.maximum(weights, 1e-6)
    return probs_out / weights, vels_out / weights


def transcribe_with_conformer(
    wav_path: Path,
    config: dict[str, Any],
) -> tuple[list[DrumEvent], str, float]:
    """Transcribe isolated drum audio using a trained 10-class DrumConformerNet checkpoint."""
    ckpt_path = get_conformer_checkpoint_path(config)
    if not ckpt_path.exists() or not ckpt_path.is_file():
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message=f"Conformer checkpoint not found: {ckpt_path}",
                hint=(
                    "Train or place a checkpoint at transcription.conformer_checkpoint "
                    "(e.g. ./data/checkpoints/conformer_10class.pt), or set transcription.model to 'auto' or 'adtof'."
                ),
            )
        )

    try:
        from src.training.features import compute_log_mel
        from src.training.model import load_checkpoint
    except ImportError as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message=f"Training/Conformer dependencies unavailable: {exc}",
                detail=str(exc),
            )
        ) from exc

    t_cfg = config.get("transcription", {}) if isinstance(config, dict) else {}
    device = resolve_device(str(t_cfg.get("device", "auto")))

    try:
        model, payload = load_checkpoint(ckpt_path, device=device)
    except Exception as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.TRANSCRIPTION_FAILED,
                message=f"Failed to load Conformer checkpoint '{ckpt_path}': {exc}",
                detail=str(exc),
            )
        ) from exc

    train_cfg = dict(config.get("training", {}) if isinstance(config, dict) else {})
    ckpt_train_cfg = payload.get("training_config")
    if isinstance(ckpt_train_cfg, dict):
        train_cfg = {**train_cfg, **ckpt_train_cfg}

    sample_rate = int(train_cfg.get("sample_rate", 44100))
    hop_length = int(train_cfg.get("hop_length", 441))
    fps = float(sample_rate) / float(max(1, hop_length))

    y, sr = load_mono_audio(Path(wav_path), target_sr=sample_rate)
    duration_sec = round(float(y.size) / float(sr), 6)

    mel = compute_log_mel(y, train_cfg)
    probs, vels = _run_chunked_inference(model, mel, device=device)

    instruments_raw = payload.get("instruments") or [inst.value for inst in DrumInstrument]
    thresholds_cfg = t_cfg.get("thresholds", {}) or {}
    snare_ghost_thresh = float(t_cfg.get("snare_ghost_threshold", 0.22))
    min_dist_frames = max(1, int(round(0.030 * fps)))

    raw_events: list[DrumEvent] = []
    for cls_idx, inst_name in enumerate(instruments_raw):
        if cls_idx >= probs.shape[1]:
            break
        try:
            inst = DrumInstrument(inst_name)
        except ValueError:
            continue

        thresh = float(thresholds_cfg.get(inst.value, DEFAULT_THRESHOLDS.get(inst.value, 0.35)))
        if inst == DrumInstrument.SNARE:
            thresh = min(thresh, snare_ghost_thresh)

        act_1d = probs[:, cls_idx]
        peaks, _ = scipy.signal.find_peaks(
            act_1d,
            height=thresh,
            distance=min_dist_frames,
        )
        for frame_idx in peaks:
            t_sec = float(frame_idx) / fps
            conf = float(np.clip(act_1d[frame_idx], 0.0, 1.0))
            vel_norm = float(np.clip(vels[frame_idx, cls_idx], 0.0, 1.0))
            vel = max(1, min(127, int(round(vel_norm * 127.0))))
            raw_events.append(
                DrumEvent(
                    time_sec=round(t_sec, 4),
                    instrument=inst,
                    velocity=vel,
                    confidence=round(conf, 4),
                )
            )

    preset = str(payload.get("preset", "base"))
    return raw_events, f"conformer_10class:{preset}", duration_sec
