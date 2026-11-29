"""Unit and integration tests for Stage A (src/separator)."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

from contracts.models import ErrorCode
from contracts.pipeline import PipelineError
from src.separator import separate_drums
from src.separator.logging_utils import JsonLogFormatter
from src.separator.separator import compute_chunk_bounds, resolve_device


class _DummyIdentityDemucsModel(torch.nn.Module):
    """Lightweight mock Demucs model returning input audio as the 'drums' stem."""

    def __init__(self, samplerate: int = 44100, audio_channels: int = 2) -> None:
        super().__init__()
        self.sources = ["drums", "bass", "other", "vocals"]
        self.samplerate = samplerate
        self.audio_channels = audio_channels
        self.segment = 7.8

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        # mix: (batch, channels, samples) -> (batch, num_sources, channels, samples)
        zeros = torch.zeros_like(mix)
        return torch.stack([mix, zeros, zeros, zeros], dim=1)


def _base_config(
    *,
    model: str = "htdemucs",
    device: str = "cpu",
    segment_sec: float = 10.0,
    overlap: float = 0.25,
    shifts: int = 0,
    sample_rate: int = 44100,
) -> dict[str, Any]:
    return {
        "job_id": "test-job-001",
        "separation": {
            "model": model,
            "device": device,
            "segment_sec": segment_sec,
            "overlap": overlap,
            "shifts": shifts,
            "jobs": 0,
            "sample_rate": sample_rate,
        },
    }


def _write_sine_audio(
    path: Path,
    duration_sec: float = 1.5,
    sample_rate: int = 44100,
    channels: int = 2,
    fmt: str = "WAV",
) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(round(duration_sec * sample_rate)), endpoint=False)
    mono = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    if channels == 1:
        data = mono[:, np.newaxis]
    else:
        data = np.stack([mono, 0.5 * mono], axis=-1)
    sf.write(str(path), data, samplerate=sample_rate, format=fmt)
    return data


class TestChunking:
    def test_single_chunk_when_shorter_than_segment(self) -> None:
        bounds = compute_chunk_bounds(total_samples=44100 * 5, sample_rate=44100, segment_sec=10.0, overlap=0.25)
        assert bounds == [(0, 44100 * 5)]

    def test_long_6min_track_chunking_bounds(self) -> None:
        sr = 44100
        total_samples = sr * 360  # 6 minutes
        bounds = compute_chunk_bounds(total_samples=total_samples, sample_rate=sr, segment_sec=10.0, overlap=0.25)
        assert len(bounds) > 30
        assert bounds[0][0] == 0
        assert bounds[-1][1] == total_samples
        for start, end in bounds:
            assert 0 <= start < end <= total_samples
            assert (end - start) <= int(round(10.0 * sr))

    @pytest.mark.parametrize(
        ("total_samples", "sr", "seg", "overlap"),
        [
            (0, 44100, 10.0, 0.25),
            (44100, 0, 10.0, 0.25),
            (44100, 44100, 0.0, 0.25),
            (44100, 44100, 10.0, -0.1),
            (44100, 44100, 10.0, 1.0),
        ],
    )
    def test_invalid_chunk_params_raise(self, total_samples: int, sr: int, seg: float, overlap: float) -> None:
        with pytest.raises(PipelineError) as exc_info:
            compute_chunk_bounds(total_samples, sr, seg, overlap)
        assert exc_info.value.error.code == ErrorCode.SEPARATION_FAILED

    def test_overlap_add_reconstruction_with_mock_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dummy_model = _DummyIdentityDemucsModel(samplerate=16000, audio_channels=2)
        monkeypatch.setattr("src.separator.separator.load_demucs_model", lambda name, dev: dummy_model)
        monkeypatch.setattr(
            "src.separator.separator.apply_model",
            lambda model, mix, **kwargs: model(mix),
        )

        in_wav = tmp_path / "input.wav"
        out_wav = tmp_path / "out" / "drums.wav"
        expected = _write_sine_audio(in_wav, duration_sec=3.0, sample_rate=16000, channels=2)

        cfg = _base_config(segment_sec=1.0, overlap=0.25, sample_rate=16000)
        progress_events: list[tuple[int, str]] = []
        result = separate_drums(in_wav, out_wav, cfg, progress_cb=lambda p, m: progress_events.append((p, m)))

        assert result == out_wav
        assert out_wav.exists()
        actual, sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
        assert sr == 16000
        assert actual.shape == expected.shape
        assert np.allclose(actual, expected, atol=1e-3)
        assert progress_events[0][0] == 0
        assert progress_events[-1][0] == 100
        assert any("Processed chunk" in msg for _, msg in progress_events)


class TestDeviceResolution:
    def test_auto_falls_back_to_cpu_when_no_cuda(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert resolve_device("auto") == torch.device("cpu")

    def test_auto_uses_cuda_when_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert resolve_device("auto") == torch.device("cuda")

    def test_explicit_cuda_without_gpu_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(PipelineError) as exc_info:
            resolve_device("cuda")
        assert exc_info.value.error.code == ErrorCode.SEPARATION_FAILED

    def test_unknown_device_raises(self) -> None:
        with pytest.raises(PipelineError) as exc_info:
            resolve_device("tpu")
        assert exc_info.value.error.code == ErrorCode.SEPARATION_FAILED


class TestAudioFormatsAndResampling:
    @pytest.mark.parametrize(
        ("ext", "fmt", "src_sr", "channels"),
        [
            (".wav", "WAV", 22050, 1),
            (".flac", "FLAC", 44100, 2),
            (".mp3", "MP3", 44100, 2),
        ],
    )
    def test_supported_formats_and_resampling(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ext: str,
        fmt: str,
        src_sr: int,
        channels: int,
    ) -> None:
        dummy_model = _DummyIdentityDemucsModel(samplerate=44100, audio_channels=2)
        monkeypatch.setattr("src.separator.separator.load_demucs_model", lambda name, dev: dummy_model)
        monkeypatch.setattr(
            "src.separator.separator.apply_model",
            lambda model, mix, **kwargs: model(mix),
        )

        in_file = tmp_path / f"input{ext}"
        out_wav = tmp_path / "drums.wav"
        _write_sine_audio(in_file, duration_sec=0.8, sample_rate=src_sr, channels=channels, fmt=fmt)

        cfg = _base_config(sample_rate=44100)
        separate_drums(in_file, out_wav, cfg)

        info = sf.info(str(out_wav))
        assert info.format == "WAV"
        assert info.subtype == "PCM_16"
        assert info.samplerate == 44100
        assert info.channels == 2
        assert info.frames > 0


class TestErrorHandlingAndLogging:
    def test_missing_file_raises_separation_failed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        dummy_model = _DummyIdentityDemucsModel()
        monkeypatch.setattr("src.separator.separator.load_demucs_model", lambda name, dev: dummy_model)
        with pytest.raises(PipelineError) as exc_info:
            separate_drums(tmp_path / "missing.wav", tmp_path / "out.wav", _base_config())
        assert exc_info.value.error.code == ErrorCode.SEPARATION_FAILED

    def test_unsupported_extension_raises_separation_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dummy_model = _DummyIdentityDemucsModel()
        monkeypatch.setattr("src.separator.separator.load_demucs_model", lambda name, dev: dummy_model)
        bad_file = tmp_path / "audio.ogg"
        bad_file.write_bytes(b"not-a-valid-audio")
        with pytest.raises(PipelineError) as exc_info:
            separate_drums(bad_file, tmp_path / "out.wav", _base_config())
        assert exc_info.value.error.code == ErrorCode.SEPARATION_FAILED

    def test_corrupt_wav_raises_separation_failed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        dummy_model = _DummyIdentityDemucsModel()
        monkeypatch.setattr("src.separator.separator.load_demucs_model", lambda name, dev: dummy_model)
        corrupt = tmp_path / "corrupt.wav"
        corrupt.write_bytes(b"RIFF_CORRUPT_DATA")
        with pytest.raises(PipelineError) as exc_info:
            separate_drums(corrupt, tmp_path / "out.wav", _base_config())
        assert exc_info.value.error.code == ErrorCode.SEPARATION_FAILED

    def test_structured_json_logging(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        dummy_model = _DummyIdentityDemucsModel(samplerate=16000)
        monkeypatch.setattr("src.separator.separator.load_demucs_model", lambda name, dev: dummy_model)
        monkeypatch.setattr(
            "src.separator.separator.apply_model",
            lambda model, mix, **kwargs: model(mix),
        )

        stream = io.StringIO()
        logger = logging.getLogger("test_separator_json")
        logger.handlers.clear()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        in_wav = tmp_path / "in.wav"
        _write_sine_audio(in_wav, duration_sec=0.5, sample_rate=16000)
        separate_drums(in_wav, tmp_path / "out.wav", _base_config(sample_rate=16000), logger=logger)

        lines = [line for line in stream.getvalue().strip().splitlines() if line]
        assert len(lines) >= 3
        for line in lines:
            record = json.loads(line)
            assert set(record.keys()) >= {"timestamp", "level", "service", "job_id", "stage", "message", "extra"}
            assert record["service"] == "separator"
            assert record["stage"] == "separating"
            assert record["job_id"] == "test-job-001"


class TestRealDemucsIntegration:
    def test_real_htdemucs_short_audio_cpu(self, tmp_path: Path) -> None:
        """End-to-end test using real htdemucs on a short 2-second synthetic mix on CPU."""
        sr = 44100
        duration = 2.0
        t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)

        # Synthetic mix: kick-like low pulse + snare-like burst + harmonic bass tone
        rng = np.random.default_rng(42)
        mix = 0.2 * np.sin(2.0 * np.pi * 110.0 * t)
        for beat in (0.0, 0.5, 1.0, 1.5):
            idx = int(beat * sr)
            win_len = min(int(0.08 * sr), len(t) - idx)
            env = np.exp(-np.linspace(0.0, 8.0, win_len, dtype=np.float32))
            mix[idx : idx + win_len] += 0.5 * np.sin(2.0 * np.pi * 60.0 * t[:win_len]) * env
            mix[idx : idx + win_len] += 0.15 * rng.standard_normal(win_len).astype(np.float32) * env

        stereo = np.stack([mix, mix], axis=-1)
        in_wav = tmp_path / "mix.wav"
        out_wav = tmp_path / "drums.wav"
        sf.write(str(in_wav), stereo, samplerate=sr)

        cfg = _base_config(model="htdemucs", device="auto", segment_sec=10.0, overlap=0.25, shifts=0, sample_rate=44100)
        result = separate_drums(in_wav, out_wav, cfg)

        assert result == out_wav
        assert out_wav.exists()
        info = sf.info(str(out_wav))
        assert info.format == "WAV"
        assert info.subtype == "PCM_16"
        assert info.samplerate == 44100
        assert info.channels == 2
        assert abs(info.duration - duration) < 0.05
