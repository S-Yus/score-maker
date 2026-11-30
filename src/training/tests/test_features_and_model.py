"""Unit tests for log-mel features, DrumConformerNet, and checkpoint roundtrips."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pytest
import torch
import yaml

from src.training.features import compute_log_mel
from src.training.midi_labels import DRUM_CLASSES
from src.training.model import (
    PRESETS,
    DrumConformerNet,
    load_checkpoint,
    save_checkpoint,
)


def _train_cfg() -> dict:
    return yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))["training"]


def test_compute_log_mel_shape_dtype_and_silence() -> None:
    cfg = _train_cfg()
    sr = cfg["sample_rate"]
    # 2.0 seconds of synthetic drum-like impulse + noise
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    audio = 0.25 * np.sin(2.0 * np.pi * 100.0 * t)
    mel = compute_log_mel(audio, cfg)

    assert mel.ndim == 2
    assert mel.shape[1] == cfg["n_mels"]
    assert 195 <= mel.shape[0] <= 205
    assert mel.dtype == np.float32
    assert np.all(np.isfinite(mel))

    # Silent audio must remain finite and near zero
    silent = np.zeros(sr, dtype=np.float32)
    mel_silent = compute_log_mel(silent, cfg)
    assert mel_silent.shape[1] == cfg["n_mels"]
    assert np.all(np.isfinite(mel_silent))
    assert float(np.max(np.abs(mel_silent))) < 1e-3


def test_compute_log_mel_matches_librosa_within_1e4() -> None:
    cfg = _train_cfg()
    rng = np.random.default_rng(123)
    audio = rng.normal(0.0, 0.25, size=cfg["sample_rate"] * 3).astype(np.float32)

    fast_mel = compute_log_mel(audio, cfg)

    ref_pow = librosa.feature.melspectrogram(
        y=audio,
        sr=int(cfg["sample_rate"]),
        n_fft=int(cfg["n_fft"]),
        hop_length=int(cfg["hop_length"]),
        n_mels=int(cfg["n_mels"]),
        fmin=float(cfg["fmin"]),
        fmax=min(float(cfg["fmax"]), float(cfg["sample_rate"]) / 2.0),
        power=2.0,
    )
    ref_log = np.log(np.maximum(ref_pow, 1e-6)).astype(np.float32)
    ref_norm = ((ref_log - float(np.mean(ref_log))) / max(float(np.std(ref_log)), 1e-4)).T.astype(
        np.float32
    )

    assert fast_mel.shape == ref_norm.shape
    assert float(np.max(np.abs(fast_mel - ref_norm))) < 1e-4


@pytest.mark.parametrize("preset", list(PRESETS.keys()))
def test_conformer_forward_and_backward(preset: str) -> None:
    model = DrumConformerNet(n_mels=128, n_classes=10, preset=preset)
    x = torch.randn(2, 120, 128, requires_grad=True)
    onset_logits, vel_pred = model(x)

    assert onset_logits.shape == (2, 120, 10)
    assert vel_pred.shape == (2, 120, 10)
    assert float(vel_pred.detach().min()) >= 0.0
    assert float(vel_pred.detach().max()) <= 1.0

    loss = onset_logits.mean() + vel_pred.mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    cfg = _train_cfg()
    model = DrumConformerNet(n_mels=128, n_classes=10, preset="tiny")
    model.eval()

    x = torch.randn(1, 80, 128)
    with torch.no_grad():
        orig_onset, orig_vel = model(x)

    ckpt_path = tmp_path / "conformer_10class.pt"
    save_checkpoint(
        ckpt_path,
        model,
        preset="tiny",
        training_config=cfg,
        epoch=5,
        val_f1=0.8123,
    )
    assert ckpt_path.exists()

    loaded_model, payload = load_checkpoint(ckpt_path, device="cpu")
    assert payload["preset"] == "tiny"
    assert payload["epoch"] == 5
    assert payload["val_f1"] == pytest.approx(0.8123)
    assert payload["instruments"] == [inst.value for inst in DRUM_CLASSES]
    assert payload["training_config"]["n_mels"] == 128
    assert "model_state_dict" in payload

    with torch.no_grad():
        loaded_onset, loaded_vel = loaded_model(x)
    assert torch.allclose(orig_onset, loaded_onset, atol=1e-5)
    assert torch.allclose(orig_vel, loaded_vel, atol=1e-5)
