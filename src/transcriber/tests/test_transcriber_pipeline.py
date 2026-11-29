"""Integration and contract tests for Stage C transcribe_drums."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from contracts.models import DrumEventList, DrumInstrument, ErrorCode
from contracts.pipeline import PipelineError
from src.transcriber import transcribe_drums


def _make_synthetic_drum_wav(path: Path, sr: int = 44100) -> None:
    t_total = 3.0
    y = np.zeros(int(t_total * sr), dtype=np.float32)
    rng = np.random.default_rng(123)

    # Kicks at 0.2, 1.2, 2.2
    for kt in [0.2, 1.2, 2.2]:
        idx = int(kt * sr)
        dur = int(0.15 * sr)
        tt = np.arange(dur, dtype=np.float32) / sr
        freq = 120.0 * np.exp(-tt * 25.0) + 48.0
        y[idx : idx + dur] += 0.85 * np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-tt * 14.0)

    # Snares at 0.7, 1.7, 2.7
    for st in [0.7, 1.7, 2.7]:
        idx = int(st * sr)
        dur = int(0.14 * sr)
        tt = np.arange(dur, dtype=np.float32) / sr
        y[idx : idx + dur] += (
            0.45 * np.sin(2.0 * np.pi * 185.0 * tt) + 0.50 * rng.normal(0, 1, dur)
        ).astype(np.float32) * np.exp(-tt * 20.0)

    sf.write(str(path), y, sr)


def test_transcribe_drums_adtof_and_hybrid_dsp(tmp_path: Path) -> None:
    wav_path = tmp_path / "drums.wav"
    _make_synthetic_drum_wav(wav_path)

    cfg = yaml.safe_load(Path("config/default.yaml").read_text())

    for model_key in ["adtof", "hybrid_dsp"]:
        cfg_run = json.loads(json.dumps(cfg))
        cfg_run["transcription"]["model"] = model_key
        out_json = tmp_path / f"events_{model_key}.json"

        progress_updates: list[tuple[int, str]] = []
        result = transcribe_drums(
            wav_path,
            out_json,
            cfg_run,
            progress_cb=lambda pct, msg: progress_updates.append((pct, msg)),
        )

        assert isinstance(result, DrumEventList)
        assert out_json.exists()
        loaded = DrumEventList.model_validate_json(out_json.read_text())
        assert loaded.model_name == result.model_name
        assert loaded.duration_sec == pytest.approx(3.0, abs=0.05)
        assert len(loaded.events) > 0
        assert all(isinstance(e.instrument, DrumInstrument) for e in loaded.events)
        assert all(0 <= e.velocity <= 127 for e in loaded.events)
        assert all(0.0 <= e.confidence <= 1.0 for e in loaded.events)

        assert progress_updates[0][0] >= 0
        assert progress_updates[-1][0] == 100
        pcts = [p for p, _ in progress_updates]
        assert pcts == sorted(pcts)


def test_transcribe_drums_error_modes(tmp_path: Path) -> None:
    cfg = yaml.safe_load(Path("config/default.yaml").read_text())

    # Missing audio file
    with pytest.raises(PipelineError) as exc1:
        transcribe_drums(tmp_path / "nope.wav", tmp_path / "out.json", cfg)
    assert exc1.value.error.code == ErrorCode.TRANSCRIPTION_FAILED

    # Unsupported model
    wav_path = tmp_path / "drums.wav"
    _make_synthetic_drum_wav(wav_path)
    cfg_bad = json.loads(json.dumps(cfg))
    cfg_bad["transcription"]["model"] = "omnizart"
    with pytest.raises(PipelineError) as exc2:
        transcribe_drums(wav_path, tmp_path / "out.json", cfg_bad)
    assert exc2.value.error.code == ErrorCode.TRANSCRIPTION_FAILED
