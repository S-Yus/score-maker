"""API tests for FastAPI backend using TestClient and mocked pipeline stages."""

from __future__ import annotations

import io
import time
import wave
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from contracts.models import (
    AppError,
    BeatGrid,
    DrumEvent,
    DrumEventList,
    DrumInstrument,
    EngravedOutputs,
    ErrorCode,
    QuantizedMeasure,
    QuantizedNote,
    QuantizedScore,
    QuantizeResolution,
    RerenderRequest,
    TimeSignature,
)
from contracts.pipeline import PipelineError
from src.backend import worker as worker_mod
from src.backend.app import create_app


def _make_wav_bytes(duration_sec: float = 0.2, sample_rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _base_test_config(tmp_path: Path) -> dict[str, Any]:
    return {
        "app": {
            "max_audio_duration_sec": 360,
            "max_upload_size_mb": 10,
            "allowed_extensions": [".mp3", ".wav", ".flac"],
            "temp_file_ttl_sec": 3600,
            "log_level": "INFO",
            "log_format": "json",
        },
        "queue": {
            "backend": "local_thread",
            "redis_url": "redis://localhost:6379/0",
            "job_timeout_sec": 60,
            "worker_concurrency": 1,
        },
        "storage": {
            "jobs_dir": str(tmp_path / "jobs"),
        },
    }


@pytest.fixture()
def mocked_stages(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Mock Stages A, B, C, D1, D2 with contract-compliant side effects."""

    def _sep(input_audio_path: Path, output_wav_path: Path, config: dict, progress_cb=None) -> Path:
        if progress_cb:
            progress_cb(50, "Separating...")
            progress_cb(100, "Separated")
        output_wav_path.write_bytes(_make_wav_bytes(0.1))
        return output_wav_path

    def _beat(
        input_audio_path: Path,
        output_json_path: Path,
        config: dict,
        override_bpm=None,
        override_time_signature=None,
        progress_cb=None,
    ) -> BeatGrid:
        if progress_cb:
            progress_cb(100, "Beat grid ready")
        bg = BeatGrid(
            bpm=override_bpm or 120.0,
            time_signature=override_time_signature or TimeSignature.FOUR_FOUR,
            downbeats_sec=[0.0, 2.0],
            beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0],
            is_bpm_overridden=override_bpm is not None,
            is_time_signature_overridden=override_time_signature is not None,
            tracker_name="mock",
        )
        output_json_path.write_text(bg.model_dump_json(), encoding="utf-8")
        return bg

    def _transcribe(drums_wav_path: Path, output_json_path: Path, config: dict, progress_cb=None) -> DrumEventList:
        if progress_cb:
            progress_cb(100, "Transcribed")
        events = DrumEventList(
            model_name="mock",
            duration_sec=0.2,
            events=[
                DrumEvent(time_sec=0.0, instrument=DrumInstrument.KICK, velocity=100, confidence=0.95),
                DrumEvent(time_sec=0.5, instrument=DrumInstrument.SNARE, velocity=95, confidence=0.92),
            ],
        )
        output_json_path.write_text(events.model_dump_json(), encoding="utf-8")
        return events

    def _quantize(
        events_json_path: Path,
        beat_grid_json_path: Path,
        output_score_json_path: Path,
        config: dict,
        overrides: RerenderRequest | None = None,
    ) -> QuantizedScore:
        bpm = overrides.bpm if overrides and overrides.bpm else 120.0
        ts = overrides.time_signature if overrides and overrides.time_signature else TimeSignature.FOUR_FOUR
        res = (
            overrides.quantize_resolution
            if overrides and overrides.quantize_resolution
            else QuantizeResolution.MIXED_16TH_TRIPLET
        )
        rep = overrides.use_repeat_bars if overrides and overrides.use_repeat_bars is not None else True
        score = QuantizedScore(
            bpm=bpm,
            time_signature=ts,
            quantize_resolution=res,
            use_repeat_bars=rep,
            measures=[
                QuantizedMeasure(
                    measure_number=1,
                    notes=[QuantizedNote(position_16th=0.0, instrument=DrumInstrument.KICK)],
                )
            ],
        )
        output_score_json_path.write_text(score.model_dump_json(), encoding="utf-8")
        return score

    def _engrave(score_json_path: Path, output_dir: Path, config: dict, progress_cb=None) -> EngravedOutputs:
        if progress_cb:
            progress_cb(100, "Engraved")
        score = QuantizedScore.model_validate_json(score_json_path.read_text(encoding="utf-8"))
        pdf_p = output_dir / "score.pdf"
        mid_p = output_dir / "score.mid"
        xml_p = output_dir / "score.musicxml"
        pdf_p.write_bytes(f"%PDF-1.4 bpm={score.bpm}".encode("utf-8"))
        mid_p.write_bytes(b"MThd\x00\x00\x00\x06")
        xml_p.write_text(f"<score-partwise><bpm>{score.bpm}</bpm></score-partwise>", encoding="utf-8")
        return EngravedOutputs(pdf_path=str(pdf_p), midi_path=str(mid_p), musicxml_path=str(xml_p))

    mocks = {
        "separate_drums": MagicMock(side_effect=_sep),
        "estimate_beat_grid": MagicMock(side_effect=_beat),
        "transcribe_drums": MagicMock(side_effect=_transcribe),
        "quantize_events": MagicMock(side_effect=_quantize),
        "engrave_score": MagicMock(side_effect=_engrave),
    }

    monkeypatch.setattr(worker_mod, "_get_separate_drums", lambda: mocks["separate_drums"])
    monkeypatch.setattr(worker_mod, "_get_estimate_beat_grid", lambda: mocks["estimate_beat_grid"])
    monkeypatch.setattr(worker_mod, "_get_transcribe_drums", lambda: mocks["transcribe_drums"])
    monkeypatch.setattr(worker_mod, "_get_quantize_events", lambda: mocks["quantize_events"])
    monkeypatch.setattr(worker_mod, "_get_engrave_score", lambda: mocks["engrave_score"])
    return mocks


def _wait_for_terminal(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"done", "failed"}:
            return data
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def test_health_and_cors(tmp_path: Path) -> None:
    app = create_app(config=_base_test_config(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["queue_backend"] == "local_thread"
        assert isinstance(body["gpu_available"], bool)
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_full_job_lifecycle_and_downloads(tmp_path: Path, mocked_stages: dict[str, MagicMock]) -> None:
    app = create_app(config=_base_test_config(tmp_path))
    with TestClient(app) as client:
        wav_bytes = _make_wav_bytes(0.25)
        resp = client.post(
            "/jobs",
            files={"file": ("drums.wav", wav_bytes, "audio/wav")},
            data={
                "bpm": "128",
                "time_signature": "4/4",
                "quantize_resolution": "16th",
                "use_repeat_bars": "false",
            },
        )
        assert resp.status_code == 202
        created = resp.json()
        job_id = created["job_id"]
        assert created["filename"] == "drums.wav"
        assert created["applied_bpm"] == 128.0
        assert created["quantize_resolution"] == "16th"
        assert created["use_repeat_bars"] is False

        final = _wait_for_terminal(client, job_id)
        assert final["status"] == "done"
        assert final["progress_pct"] == 100
        assert final["applied_bpm"] == 128.0

        assert mocked_stages["separate_drums"].call_count == 1
        assert mocked_stages["estimate_beat_grid"].call_count == 1
        assert mocked_stages["transcribe_drums"].call_count == 1
        assert mocked_stages["quantize_events"].call_count == 1
        assert mocked_stages["engrave_score"].call_count == 1

        pdf_resp = client.get(f"/jobs/{job_id}/score.pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert b"bpm=128.0" in pdf_resp.content

        mid_resp = client.get(f"/jobs/{job_id}/score.mid")
        assert mid_resp.status_code == 200
        assert mid_resp.headers["content-type"] == "audio/midi"
        assert mid_resp.content.startswith(b"MThd")

        xml_resp = client.get(f"/jobs/{job_id}/score.musicxml")
        assert xml_resp.status_code == 200
        assert "musicxml" in xml_resp.headers["content-type"]
        assert "<bpm>128.0</bpm>" in xml_resp.text


def test_rerender_reuses_cached_stages_only(tmp_path: Path, mocked_stages: dict[str, MagicMock]) -> None:
    app = create_app(config=_base_test_config(tmp_path))
    with TestClient(app) as client:
        resp = client.post(
            "/jobs",
            files={"file": ("song.wav", _make_wav_bytes(0.2), "audio/wav")},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        _wait_for_terminal(client, job_id)

        rerender_resp = client.post(
            f"/jobs/{job_id}/rerender",
            json={"bpm": 140.0, "quantize_resolution": "8th", "use_repeat_bars": False},
        )
        assert rerender_resp.status_code == 202
        final = _wait_for_terminal(client, job_id)
        assert final["status"] == "done"
        assert final["applied_bpm"] == 140.0
        assert final["quantize_resolution"] == "8th"
        assert final["use_repeat_bars"] is False

        # Stages A, B, C must NOT be re-run; only Stage D (quantize + engrave) runs again
        assert mocked_stages["separate_drums"].call_count == 1
        assert mocked_stages["estimate_beat_grid"].call_count == 1
        assert mocked_stages["transcribe_drums"].call_count == 1
        assert mocked_stages["quantize_events"].call_count == 2
        assert mocked_stages["engrave_score"].call_count == 2

        pdf_resp = client.get(f"/jobs/{job_id}/score.pdf")
        assert b"bpm=140.0" in pdf_resp.content


def test_upload_validation_errors(tmp_path: Path) -> None:
    cfg = _base_test_config(tmp_path)
    cfg["app"]["max_upload_size_mb"] = 0.001  # ~1 KB limit for size test
    app = create_app(config=cfg)

    with TestClient(app) as client:
        # 1. Invalid extension
        r_ext = client.post(
            "/jobs",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r_ext.status_code == 400
        assert r_ext.json()["code"] == ErrorCode.INVALID_AUDIO_FORMAT.value

        # 2. File too large
        r_big = client.post(
            "/jobs",
            files={"file": ("big.wav", b"0" * 5000, "audio/wav")},
        )
        assert r_big.status_code == 400
        assert r_big.json()["code"] == ErrorCode.FILE_TOO_LARGE.value

        # 3. Invalid BPM
        r_bpm = client.post(
            "/jobs",
            files={"file": ("tiny.wav", _make_wav_bytes(0.01), "audio/wav")},
            data={"bpm": "999"},
        )
        assert r_bpm.status_code == 400
        assert r_bpm.json()["code"] == ErrorCode.VALIDATION_ERROR.value


def test_duration_over_6_min_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.backend.audio_utils.get_audio_duration_sec", lambda _p: 361.0)
    app = create_app(config=_base_test_config(tmp_path))
    with TestClient(app) as client:
        resp = client.post(
            "/jobs",
            files={"file": ("long.wav", _make_wav_bytes(0.1), "audio/wav")},
        )
        assert resp.status_code == 400
        body = resp.json()
        assert body["code"] == ErrorCode.AUDIO_TOO_LONG.value


def test_not_found_and_not_ready_responses(tmp_path: Path) -> None:
    app = create_app(config=_base_test_config(tmp_path))
    with TestClient(app) as client:
        assert client.get("/jobs/missing").status_code == 404
        assert client.get("/jobs/missing/score.pdf").status_code == 404
        assert client.post("/jobs/missing/rerender", json={"bpm": 120}).status_code == 404


def test_artifact_not_ready_returns_409(tmp_path: Path, mocked_stages: dict[str, MagicMock]) -> None:
    def _fail_sep(*_args, **_kwargs):
        raise PipelineError(
            AppError(code=ErrorCode.SEPARATION_FAILED, message="Demucs OOM", retryable=False)
        )

    mocked_stages["separate_drums"].side_effect = _fail_sep
    app = create_app(config=_base_test_config(tmp_path))
    with TestClient(app) as client:
        resp = client.post(
            "/jobs",
            files={"file": ("song.wav", _make_wav_bytes(0.1), "audio/wav")},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        final = _wait_for_terminal(client, job_id)
        assert final["status"] == "failed"
        assert final["error"]["code"] == ErrorCode.SEPARATION_FAILED.value

        pdf_resp = client.get(f"/jobs/{job_id}/score.pdf")
        assert pdf_resp.status_code == 409
        assert pdf_resp.json()["code"] == ErrorCode.ARTIFACT_NOT_READY.value

        rerender_resp = client.post(f"/jobs/{job_id}/rerender", json={"bpm": 120})
        assert rerender_resp.status_code == 409
        assert rerender_resp.json()["code"] == ErrorCode.ARTIFACT_NOT_READY.value

        score_json_resp = client.get(f"/jobs/{job_id}/score.json")
        assert score_json_resp.status_code == 409
        assert score_json_resp.json()["code"] == ErrorCode.ARTIFACT_NOT_READY.value

        put_score_resp = client.put(
            f"/jobs/{job_id}/score",
            json={"bpm": 120.0, "measures": []},
        )
        assert put_score_resp.status_code == 409
        assert put_score_resp.json()["code"] == ErrorCode.ARTIFACT_NOT_READY.value


def test_get_and_put_score_json_re_engraves(tmp_path: Path, mocked_stages: dict[str, MagicMock]) -> None:
    app = create_app(config=_base_test_config(tmp_path))
    with TestClient(app) as client:
        # 404 for missing job
        assert client.get("/jobs/missing/score.json").status_code == 404
        assert client.put("/jobs/missing/score", json={"bpm": 120.0, "measures": []}).status_code == 404

        resp = client.post(
            "/jobs",
            files={"file": ("song.wav", _make_wav_bytes(0.2), "audio/wav")},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        _wait_for_terminal(client, job_id)

        # GET score.json returns QuantizedScore
        get_resp = client.get(f"/jobs/{job_id}/score.json")
        assert get_resp.status_code == 200
        score_data = get_resp.json()
        assert score_data["bpm"] == 120.0
        assert len(score_data["measures"]) == 1

        # Validation error on invalid QuantizedScore (bpm > 300)
        bad_resp = client.put(
            f"/jobs/{job_id}/score",
            json={**score_data, "bpm": 999.0},
        )
        assert bad_resp.status_code == 400
        assert bad_resp.json()["code"] == ErrorCode.VALIDATION_ERROR.value

        # Valid PUT updates score.json, calls engrave_score synchronously, and updates JobState
        edited_score = {
            **score_data,
            "bpm": 135.0,
            "time_signature": "3/4",
            "quantize_resolution": "8th",
            "use_repeat_bars": False,
        }
        put_resp = client.put(f"/jobs/{job_id}/score", json=edited_score)
        assert put_resp.status_code == 200
        updated_state = put_resp.json()
        assert updated_state["applied_bpm"] == 135.0
        assert updated_state["applied_time_signature"] == "3/4"
        assert updated_state["quantize_resolution"] == "8th"
        assert updated_state["use_repeat_bars"] is False

        # engrave_score ran again synchronously; separation/beat/transcribe did not
        assert mocked_stages["engrave_score"].call_count == 2
        assert mocked_stages["separate_drums"].call_count == 1
        assert mocked_stages["quantize_events"].call_count == 1

        # Subsequent GET score.json and score.pdf reflect the edited score
        assert client.get(f"/jobs/{job_id}/score.json").json()["bpm"] == 135.0
        assert b"bpm=135.0" in client.get(f"/jobs/{job_id}/score.pdf").content
