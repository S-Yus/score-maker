"""Unit tests for the native 10-class Drum Conformer transcription backend."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from contracts.models import DrumEventList, ErrorCode
from contracts.pipeline import PipelineError
from src.training.model import DrumConformerNet, save_checkpoint
from src.transcriber import transcribe_drums


def _make_dummy_wav(path: Path, dur_sec: float = 2.0, sr: int = 44100) -> None:
    t = np.arange(int(dur_sec * sr), dtype=np.float32) / sr
    y = 0.5 * np.sin(2.0 * np.pi * 100.0 * t) * np.exp(-t * 3.0)
    sf.write(str(path), y.astype(np.float32), sr)


def test_conformer_backend_transcribes_with_tiny_checkpoint(tmp_path: Path) -> None:
    cfg = yaml.safe_load(Path("config/default.yaml").read_text())
    train_cfg = cfg["training"]

    ckpt_path = tmp_path / "conformer_tiny.pt"
    model = DrumConformerNet(n_mels=int(train_cfg["n_mels"]), n_classes=10, preset="tiny")
    save_checkpoint(
        ckpt_path,
        model=model,
        preset="tiny",
        training_config=train_cfg,
        epoch=1,
        val_f1=0.5,
    )

    wav_path = tmp_path / "drums.wav"
    _make_dummy_wav(wav_path)

    cfg_conformer = copy.deepcopy(cfg)
    cfg_conformer["transcription"]["model"] = "conformer_10class"
    cfg_conformer["transcription"]["conformer_checkpoint"] = str(ckpt_path)

    out_json = tmp_path / "events_conformer.json"
    result = transcribe_drums(wav_path, out_json, cfg_conformer)
    assert isinstance(result, DrumEventList)
    assert result.model_name == "conformer_10class:tiny"
    assert result.duration_sec == pytest.approx(2.0, abs=0.05)
    assert out_json.exists()

    # Also verify "auto" selects conformer_10class when checkpoint exists
    cfg_auto = copy.deepcopy(cfg)
    cfg_auto["transcription"]["model"] = "auto"
    cfg_auto["transcription"]["conformer_checkpoint"] = str(ckpt_path)
    out_auto = tmp_path / "events_auto.json"
    result_auto = transcribe_drums(wav_path, out_auto, cfg_auto)
    assert result_auto.model_name == "conformer_10class:tiny"


def test_conformer_backend_missing_checkpoint_raises_pipeline_error(tmp_path: Path) -> None:
    cfg = yaml.safe_load(Path("config/default.yaml").read_text())
    wav_path = tmp_path / "drums.wav"
    _make_dummy_wav(wav_path)

    cfg_missing = copy.deepcopy(cfg)
    cfg_missing["transcription"]["model"] = "conformer_10class"
    cfg_missing["transcription"]["conformer_checkpoint"] = str(tmp_path / "does_not_exist.pt")

    with pytest.raises(PipelineError) as exc_info:
        transcribe_drums(wav_path, tmp_path / "out.json", cfg_missing)
    assert exc_info.value.error.code == ErrorCode.TRANSCRIPTION_FAILED
    assert "checkpoint not found" in exc_info.value.error.message.lower()
