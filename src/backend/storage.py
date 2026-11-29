"""Job state persistence, artifact paths, and TTL cleanup."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from contracts.models import JobState, JobStatus

_STATE_LOCK = threading.RLock()

STATE_FILENAME = "job_state.json"
DRUMS_WAV_FILENAME = "drums.wav"
BEAT_GRID_FILENAME = "beat_grid.json"
DRUM_EVENTS_FILENAME = "drum_events.json"
QUANTIZED_SCORE_FILENAME = "quantized_score.json"
SCORE_PDF_FILENAME = "score.pdf"
SCORE_MID_FILENAME = "score.mid"
SCORE_MUSICXML_FILENAME = "score.musicxml"


def get_jobs_dir(config: dict) -> Path:
    """Return resolved Path to storage.jobs_dir, creating it if needed."""
    raw = config.get("storage", {}).get("jobs_dir", "./data/jobs")
    jobs_dir = Path(raw)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    return jobs_dir


def get_job_dir(jobs_dir: Path, job_id: str) -> Path:
    """Return Path for a specific job directory (with basic traversal guard)."""
    safe_id = Path(job_id).name
    if not safe_id or safe_id != job_id or safe_id in {".", ".."}:
        raise ValueError(f"Invalid job_id: {job_id!r}")
    return jobs_dir / safe_id


def find_input_audio(job_dir: Path) -> Path | None:
    """Locate the uploaded input.<ext> audio file inside job_dir."""
    if not job_dir.is_dir():
        return None
    for p in sorted(job_dir.iterdir()):
        if p.is_file() and p.stem == "input":
            return p
    return None


def save_job_state(job_dir: Path, state: JobState) -> None:
    """Atomically persist JobState to job_dir/job_state.json."""
    job_dir.mkdir(parents=True, exist_ok=True)
    target = job_dir / STATE_FILENAME
    payload = state.model_dump_json(indent=2)

    with _STATE_LOCK:
        fd, tmp_name = tempfile.mkstemp(prefix=".job_state_", suffix=".tmp", dir=str(job_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise


def load_job_state(job_dir: Path) -> JobState | None:
    """Load JobState from job_dir/job_state.json, returning None if not found."""
    target = job_dir / STATE_FILENAME
    if not target.is_file():
        return None
    with _STATE_LOCK:
        raw = target.read_text(encoding="utf-8")
    return JobState.model_validate_json(raw)


def update_job_state(job_dir: Path, **updates: object) -> JobState:
    """Load, update fields + updated_at, and atomically save JobState."""
    with _STATE_LOCK:
        state = load_job_state(job_dir)
        if state is None:
            raise FileNotFoundError(f"JobState not found in {job_dir}")
        updates["updated_at"] = datetime.now(timezone.utc)
        new_state = state.model_copy(update=updates)
        save_job_state(job_dir, new_state)
        return new_state


def cleanup_expired_files(
    jobs_dir: Path,
    ttl_sec: int,
    now: float | None = None,
    logger: logging.Logger | None = None,
) -> int:
    """Remove expired temporary/audio files (input.*, drums.wav, *.tmp) older than ttl_sec.

    Returns the number of deleted files.
    """
    if ttl_sec <= 0 or not jobs_dir.is_dir():
        return 0

    now_ts = now if now is not None else time.time()
    deleted_count = 0
    active_statuses = {
        JobStatus.QUEUED,
        JobStatus.SEPARATING,
        JobStatus.TRANSCRIBING,
        JobStatus.ENGRAVING,
    }

    for job_dir in jobs_dir.iterdir():
        if not job_dir.is_dir():
            continue

        state = load_job_state(job_dir)
        if state is not None:
            if state.status in active_statuses:
                continue
            ref_ts = state.updated_at.timestamp()
        else:
            ref_ts = job_dir.stat().st_mtime

        if (now_ts - ref_ts) < ttl_sec:
            continue

        for item in job_dir.iterdir():
            if not item.is_file():
                continue
            is_temp_audio = (
                item.stem == "input"
                or item.name == DRUMS_WAV_FILENAME
                or item.suffix == ".tmp"
            )
            if is_temp_audio:
                try:
                    item.unlink()
                    deleted_count += 1
                    if logger:
                        logger.info(
                            "Cleaned up expired file %s",
                            item.name,
                            extra={"job_id": job_dir.name, "stage": "cleanup"},
                        )
                except OSError as exc:
                    if logger:
                        logger.warning(
                            "Failed to delete expired file %s: %s",
                            item,
                            exc,
                            extra={"job_id": job_dir.name, "stage": "cleanup"},
                        )

    return deleted_count
