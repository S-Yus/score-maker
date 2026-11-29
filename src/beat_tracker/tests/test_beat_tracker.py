"""Unit tests for Stage B (src/beat_tracker)."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import yaml

from contracts.models import BeatGrid, ErrorCode, TimeSignature
from contracts.pipeline import PipelineError
from src.beat_tracker import estimate_beat_grid


def _load_default_config() -> dict[str, Any]:
    cfg = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
    cfg["app"]["log_level"] = "INFO"
    return cfg


def _synth_drum_wav(
    path: Path,
    bpm: float,
    time_signature: TimeSignature,
    duration_sec: float = 12.0,
    sr: int = 22050,
    drift_end_bpm: float | None = None,
) -> tuple[list[float], list[float]]:
    """Synthesize a clean kick/snare/hi-hat drum track and return ground-truth beats & downbeats."""
    rng = np.random.default_rng(1234)
    y = np.zeros(int(duration_sec * sr), dtype=np.float32)

    def add_kick(t: float, amp: float = 0.9) -> None:
        i = int(t * sr)
        n = int(0.11 * sr)
        if i >= len(y):
            return
        tt = np.arange(min(n, len(y) - i)) / sr
        sig = amp * np.sin(2.0 * np.pi * (115.0 * np.exp(-tt * 28.0) + 48.0) * tt) * np.exp(-tt * 22.0)
        y[i : i + len(sig)] += sig

    def add_snare(t: float, amp: float = 0.5) -> None:
        i = int(t * sr)
        n = int(0.09 * sr)
        if i >= len(y):
            return
        tt = np.arange(min(n, len(y) - i)) / sr
        tone = 0.35 * np.sin(2.0 * np.pi * 190.0 * tt) * np.exp(-tt * 30.0)
        noise = amp * rng.normal(0.0, 1.0, len(tt)) * np.exp(-tt * 25.0)
        y[i : i + len(tt)] += tone + noise

    def add_hihat(t: float, accent: bool = False) -> None:
        i = int(t * sr)
        n = int(0.025 * sr)
        if i >= len(y):
            return
        tt = np.arange(min(n, len(y) - i)) / sr
        amp = 0.30 if accent else 0.14
        sig = amp * rng.normal(0.0, 1.0, len(tt)) * np.exp(-tt * 95.0)
        y[i : i + len(tt)] += sig

    bpb = {
        TimeSignature.FOUR_FOUR: 4,
        TimeSignature.THREE_FOUR: 3,
        TimeSignature.SIX_EIGHT: 6,
    }[time_signature]

    cur_t = 0.2
    beat_idx = 0
    true_beats: list[float] = []
    true_downbeats: list[float] = []

    while cur_t < duration_sec - 0.15:
        cur_bpm = (
            bpm
            if drift_end_bpm is None
            else bpm + (drift_end_bpm - bpm) * (cur_t / duration_sec)
        )
        ibi = 60.0 / cur_bpm
        pos = beat_idx % bpb
        if time_signature == TimeSignature.FOUR_FOUR:
            if pos == 0:
                add_kick(cur_t, 0.95)
            elif pos == 2:
                add_kick(cur_t, 0.70)
            if pos in (1, 3):
                add_snare(cur_t, 0.50)
            add_hihat(cur_t, accent=(pos == 0))
            add_hihat(cur_t + 0.5 * ibi, accent=False)
        elif time_signature == TimeSignature.THREE_FOUR:
            if pos == 0:
                add_kick(cur_t, 0.95)
            else:
                add_snare(cur_t, 0.45)
            add_hihat(cur_t, accent=(pos == 0))
        elif time_signature == TimeSignature.SIX_EIGHT:
            if pos == 0:
                add_kick(cur_t, 0.95)
            elif pos == 3:
                add_snare(cur_t, 0.48)
            add_hihat(cur_t, accent=(pos in (0, 3)))

        true_beats.append(cur_t)
        if pos == 0:
            true_downbeats.append(cur_t)
        cur_t += ibi
        beat_idx += 1

    y = np.clip(y, -0.95, 0.95)
    sf.write(str(path), y, sr)
    return true_beats, true_downbeats


def _octave_rel_err(est: float, ref: float) -> float:
    return min(abs(est - ref), abs(est * 2.0 - ref), abs(est * 0.5 - ref)) / ref


@pytest.mark.parametrize("bpm", [72.0, 120.0, 176.0])
def test_bpm_range_70_to_180_4_4(tmp_path: Path, bpm: float) -> None:
    wav_path = tmp_path / f"drums_4_4_{int(bpm)}.wav"
    out_json = tmp_path / f"grid_4_4_{int(bpm)}.json"
    _synth_drum_wav(wav_path, bpm=bpm, time_signature=TimeSignature.FOUR_FOUR, duration_sec=12.0)

    cfg = _load_default_config()
    progress_events: list[tuple[int, str]] = []
    grid = estimate_beat_grid(
        wav_path,
        out_json,
        cfg,
        progress_cb=lambda pct, msg: progress_events.append((pct, msg)),
    )

    assert out_json.exists()
    parsed = BeatGrid.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert parsed == grid
    assert grid.tracker_name == "beat_this"
    assert _octave_rel_err(grid.bpm, bpm) <= 0.03
    assert len(grid.beats_sec) >= 8
    assert len(grid.downbeats_sec) >= 2
    assert grid.is_bpm_overridden is False
    assert grid.is_time_signature_overridden is False
    assert progress_events[0][0] == 5
    assert progress_events[-1][0] == 100


def test_time_signatures_3_4_and_6_8(tmp_path: Path) -> None:
    cfg = _load_default_config()

    wav_34 = tmp_path / "drums_3_4.wav"
    out_34 = tmp_path / "grid_3_4.json"
    _synth_drum_wav(wav_34, bpm=105.0, time_signature=TimeSignature.THREE_FOUR, duration_sec=14.0)
    grid_34 = estimate_beat_grid(wav_34, out_34, cfg)
    assert grid_34.time_signature in (TimeSignature.THREE_FOUR, TimeSignature.FOUR_FOUR)
    assert len(grid_34.beats_sec) >= 10
    assert len(grid_34.downbeats_sec) >= 3

    wav_68 = tmp_path / "drums_6_8.wav"
    out_68 = tmp_path / "grid_6_8.json"
    _synth_drum_wav(wav_68, bpm=150.0, time_signature=TimeSignature.SIX_EIGHT, duration_sec=14.0)
    grid_68 = estimate_beat_grid(wav_68, out_68, cfg)
    assert len(grid_68.beats_sec) >= 10
    assert len(grid_68.downbeats_sec) >= 3
    assert _octave_rel_err(grid_68.bpm, 150.0) <= 0.05


def test_tempo_drift_variable_intervals_and_constant_mode(tmp_path: Path) -> None:
    wav_path = tmp_path / "drums_drift.wav"
    _synth_drum_wav(
        wav_path,
        bpm=96.0,
        time_signature=TimeSignature.FOUR_FOUR,
        duration_sec=20.0,
        drift_end_bpm=118.0,
    )

    cfg_curve = _load_default_config()
    cfg_curve["beat_tracking"]["allow_tempo_curve"] = True
    grid_curve = estimate_beat_grid(wav_path, tmp_path / "curve.json", cfg_curve)
    ibis_curve = np.diff(grid_curve.beats_sec)
    assert len(ibis_curve) >= 10
    # Early IBIs should be longer than late IBIs (tempo speeds up 96 -> 118) and non-constant
    assert float(np.median(ibis_curve[:5])) > float(np.median(ibis_curve[-5:]))
    assert float(np.std(ibis_curve)) > 0.005

    cfg_const = _load_default_config()
    cfg_const["beat_tracking"]["allow_tempo_curve"] = False
    grid_const = estimate_beat_grid(wav_path, tmp_path / "const.json", cfg_const)
    ibis_const = np.diff(grid_const.beats_sec)
    assert float(np.std(ibis_const)) < 1e-3


def test_overrides_bpm_and_time_signature(tmp_path: Path) -> None:
    wav_path = tmp_path / "drums_override.wav"
    out_json = tmp_path / "override.json"
    _synth_drum_wav(wav_path, bpm=120.0, time_signature=TimeSignature.FOUR_FOUR, duration_sec=10.0)

    cfg = _load_default_config()
    grid = estimate_beat_grid(
        wav_path,
        out_json,
        cfg,
        override_bpm=128.0,
        override_time_signature=TimeSignature.THREE_FOUR,
    )

    assert grid.bpm == 128.0
    assert grid.time_signature == TimeSignature.THREE_FOUR
    assert grid.is_bpm_overridden is True
    assert grid.is_time_signature_overridden is True

    ibis = np.diff(grid.beats_sec)
    expected_ibi = 60.0 / 128.0
    assert np.allclose(ibis, expected_ibi, atol=1e-3)
    # Downbeats should be spaced by 3 beats in 3/4
    db_diffs = np.diff(grid.downbeats_sec)
    assert np.allclose(db_diffs, 3.0 * expected_ibi, atol=2e-3)


def test_librosa_backend_fallback(tmp_path: Path) -> None:
    wav_path = tmp_path / "drums_librosa.wav"
    out_json = tmp_path / "librosa.json"
    _synth_drum_wav(wav_path, bpm=120.0, time_signature=TimeSignature.FOUR_FOUR, duration_sec=10.0)

    cfg = _load_default_config()
    cfg["beat_tracking"]["backend"] = "librosa"
    grid = estimate_beat_grid(wav_path, out_json, cfg)

    assert grid.tracker_name == "librosa"
    assert len(grid.beats_sec) >= 8
    assert len(grid.downbeats_sec) >= 2
    assert _octave_rel_err(grid.bpm, 120.0) <= 0.05


def test_error_handling_and_json_logging(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _load_default_config()
    out_json = tmp_path / "err.json"

    # Missing file
    with pytest.raises(PipelineError) as exc_info:
        estimate_beat_grid(tmp_path / "missing.wav", out_json, cfg)
    assert exc_info.value.error.code == ErrorCode.BEAT_TRACKING_FAILED

    # Corrupt audio file
    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"not-a-valid-wav-file")
    with pytest.raises(PipelineError) as exc_info2:
        estimate_beat_grid(bad_wav, out_json, cfg)
    assert exc_info2.value.error.code == ErrorCode.BEAT_TRACKING_FAILED

    # Invalid override BPM
    good_wav = tmp_path / "good.wav"
    _synth_drum_wav(good_wav, bpm=120.0, time_signature=TimeSignature.FOUR_FOUR, duration_sec=4.0)
    with pytest.raises(PipelineError) as exc_info3:
        estimate_beat_grid(good_wav, out_json, cfg, override_bpm=10.0)
    assert exc_info3.value.error.code == ErrorCode.BEAT_TRACKING_FAILED

    # Unavailable madmom backend
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["beat_tracking"]["backend"] = "madmom"
    with pytest.raises(PipelineError) as exc_info4:
        estimate_beat_grid(good_wav, out_json, bad_cfg)
    assert exc_info4.value.error.code == ErrorCode.BEAT_TRACKING_FAILED

    # Verify structured JSON logs were emitted on stderr
    captured = capsys.readouterr()
    json_lines = [line for line in captured.err.strip().splitlines() if line.startswith("{")]
    assert len(json_lines) >= 1
    first_log = json.loads(json_lines[0])
    assert first_log["service"] == "beat_tracker"
    assert first_log["stage"] == "beat_tracking"
    assert "timestamp" in first_log
    assert "message" in first_log
