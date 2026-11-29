"""Tests for JobQueue Redis fallback and TTL file cleanup."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from contracts.models import JobState, JobStatus
from src.backend.storage import (
    DRUMS_WAV_FILENAME,
    SCORE_PDF_FILENAME,
    cleanup_expired_files,
    save_job_state,
)
from src.backend.worker import JobQueue


def _make_job_state(job_id: str, status: JobStatus, age_sec: float) -> JobState:
    ts = datetime.now(timezone.utc) - timedelta(seconds=age_sec)
    return JobState(
        job_id=job_id,
        status=status,
        progress_pct=100 if status == JobStatus.DONE else 10,
        stage_message=status.value,
        filename="track.wav",
        created_at=ts,
        updated_at=ts,
    )


def test_cleanup_expired_files(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()

    # 1. Expired DONE job -> input.wav, drums.wav, *.tmp removed; score.pdf kept
    expired_dir = jobs_dir / "expired-done"
    expired_dir.mkdir()
    save_job_state(expired_dir, _make_job_state("expired-done", JobStatus.DONE, age_sec=7200))
    (expired_dir / "input.wav").write_bytes(b"audio")
    (expired_dir / DRUMS_WAV_FILENAME).write_bytes(b"drums")
    (expired_dir / "temp.tmp").write_bytes(b"tmp")
    (expired_dir / SCORE_PDF_FILENAME).write_bytes(b"%PDF")

    # 2. Fresh DONE job -> nothing removed
    fresh_dir = jobs_dir / "fresh-done"
    fresh_dir.mkdir()
    save_job_state(fresh_dir, _make_job_state("fresh-done", JobStatus.DONE, age_sec=60))
    (fresh_dir / "input.wav").write_bytes(b"audio")
    (fresh_dir / DRUMS_WAV_FILENAME).write_bytes(b"drums")

    # 3. Active job even if old -> not touched
    active_dir = jobs_dir / "active-old"
    active_dir.mkdir()
    save_job_state(active_dir, _make_job_state("active-old", JobStatus.SEPARATING, age_sec=7200))
    (active_dir / "input.wav").write_bytes(b"audio")

    deleted = cleanup_expired_files(jobs_dir, ttl_sec=3600, now=time.time())
    assert deleted == 3
    assert not (expired_dir / "input.wav").exists()
    assert not (expired_dir / DRUMS_WAV_FILENAME).exists()
    assert not (expired_dir / "temp.tmp").exists()
    assert (expired_dir / SCORE_PDF_FILENAME).exists()

    assert (fresh_dir / "input.wav").exists()
    assert (fresh_dir / DRUMS_WAV_FILENAME).exists()
    assert (active_dir / "input.wav").exists()


def test_job_queue_redis_unreachable_falls_back_to_local_thread() -> None:
    cfg = {
        "queue": {
            "backend": "redis",
            "redis_url": "redis://127.0.0.1:63999/0",
            "job_timeout_sec": 60,
            "worker_concurrency": 1,
        }
    }
    queue = JobQueue(cfg)
    try:
        assert queue.active_backend == "local_thread"
    finally:
        queue.shutdown(wait=False)


def test_enqueue_rerender_uses_unique_rq_job_ids(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from contracts.models import RerenderRequest

    enqueued_job_ids: list[str] = []
    mock_conn = MagicMock()
    mock_conn.ping.return_value = True

    class FakeQueue:
        def __init__(self, name, connection=None, default_timeout=None) -> None:
            pass

        def enqueue(self, fn, *args, job_id=None, **kwargs):
            enqueued_job_ids.append(job_id)
            return SimpleNamespace(id=job_id)

    fake_redis = SimpleNamespace(from_url=lambda *a, **kw: mock_conn)
    fake_rq = SimpleNamespace(Queue=FakeQueue)
    monkeypatch.setitem(sys.modules, "redis", fake_redis)
    monkeypatch.setitem(sys.modules, "rq", fake_rq)

    cfg = {
        "queue": {
            "backend": "redis",
            "redis_url": "redis://localhost:6379/0",
            "job_timeout_sec": 60,
            "worker_concurrency": 1,
        }
    }
    queue = JobQueue(cfg)
    try:
        req = RerenderRequest(bpm=125.0)
        queue.enqueue_rerender("job123", req)
        queue.enqueue_rerender("job123", req)
        assert len(enqueued_job_ids) == 2
        assert enqueued_job_ids[0].startswith("dsm-rerender-job123-")
        assert enqueued_job_ids[1].startswith("dsm-rerender-job123-")
        assert enqueued_job_ids[0] != enqueued_job_ids[1]
    finally:
        queue.shutdown(wait=False)
