"""Async job queue and pipeline worker for Drum Score Maker."""

from __future__ import annotations

import logging
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from contracts.models import (
    AppError,
    BeatGrid,
    ErrorCode,
    JobState,
    JobStatus,
    RerenderRequest,
    TimeSignature,
)
from contracts.pipeline import PipelineError, ProgressCallback
from src.backend.config import load_config
from src.backend.logging_utils import get_job_logger, get_logger
from src.backend.storage import (
    BEAT_GRID_FILENAME,
    DRUM_EVENTS_FILENAME,
    DRUMS_WAV_FILENAME,
    QUANTIZED_SCORE_FILENAME,
    find_input_audio,
    get_job_dir,
    get_jobs_dir,
    load_job_state,
    update_job_state,
)


def _get_separate_drums() -> Callable[..., Path]:
    from src.separator import separate_drums

    return separate_drums


def _get_estimate_beat_grid() -> Callable[..., BeatGrid]:
    from src.beat_tracker import estimate_beat_grid

    return estimate_beat_grid


def _get_transcribe_drums() -> Callable[..., Any]:
    from src.transcriber import transcribe_drums

    return transcribe_drums


def _get_quantize_events() -> Callable[..., Any]:
    from src.engraver import quantize_events

    return quantize_events


def _get_engrave_score() -> Callable[..., Any]:
    from src.engraver import engrave_score

    return engrave_score


def _make_progress_cb(
    job_dir: Path,
    start_pct: int,
    end_pct: int,
    status: JobStatus,
) -> ProgressCallback:
    """Create a ProgressCallback that scales 0..100 into [start_pct, end_pct]."""

    def _cb(pct: int, message: str) -> None:
        clamped = max(0, min(100, int(pct)))
        mapped = start_pct + int((end_pct - start_pct) * (clamped / 100.0))
        update_job_state(
            job_dir,
            status=status,
            progress_pct=mapped,
            stage_message=message,
        )

    return _cb


def _handle_job_failure(
    job_dir: Path,
    exc: BaseException,
    default_code: ErrorCode,
    job_logger: logging.LoggerAdapter,
) -> JobState:
    """Persist FAILED state with AppError payload."""
    if isinstance(exc, PipelineError):
        app_err = exc.error
    else:
        app_err = AppError(
            code=default_code,
            message=str(exc) or "Unexpected error during pipeline execution.",
            detail=traceback.format_exc(),
            retryable=False,
        )

    job_logger.error(
        "Job failed: %s (%s)",
        app_err.message,
        app_err.code.value,
        extra={"extra": {"error_code": app_err.code.value}},
    )
    return update_job_state(
        job_dir,
        status=JobStatus.FAILED,
        stage_message=app_err.message,
        error=app_err,
    )


def run_full_pipeline(
    job_id: str,
    config: dict[str, Any] | None = None,
    override_bpm: float | None = None,
    override_time_signature: TimeSignature | None = None,
) -> JobState:
    """Execute Stages A -> B -> C -> D for a job_id."""
    cfg = config if config is not None else load_config()
    app_cfg = cfg.get("app", {})
    base_logger = get_logger(
        "dsm.worker",
        service="worker",
        level=app_cfg.get("log_level", "INFO"),
        log_format=app_cfg.get("log_format", "json"),
    )

    jobs_dir = get_jobs_dir(cfg)
    job_dir = get_job_dir(jobs_dir, job_id)
    state = load_job_state(job_dir)
    if state is None:
        raise FileNotFoundError(f"Job {job_id} not found in {jobs_dir}")

    input_audio_path = find_input_audio(job_dir)
    if input_audio_path is None:
        err = PipelineError(
            AppError(
                code=ErrorCode.INTERNAL_ERROR,
                message="Input audio file not found in job directory.",
            )
        )
        return _handle_job_failure(
            job_dir,
            err,
            ErrorCode.INTERNAL_ERROR,
            get_job_logger(base_logger, job_id, stage="queued", service="worker"),
        )

    drums_wav_path = job_dir / DRUMS_WAV_FILENAME
    beat_grid_path = job_dir / BEAT_GRID_FILENAME
    drum_events_path = job_dir / DRUM_EVENTS_FILENAME
    quantized_score_path = job_dir / QUANTIZED_SCORE_FILENAME

    eff_bpm = override_bpm if override_bpm is not None else state.applied_bpm
    eff_ts = override_time_signature if override_time_signature is not None else state.applied_time_signature

    # Stage A: Separation (5% -> 35%)
    stage_logger = get_job_logger(base_logger, job_id, stage=JobStatus.SEPARATING.value, service="worker")
    try:
        update_job_state(
            job_dir,
            status=JobStatus.SEPARATING,
            progress_pct=5,
            stage_message="Separating drum stem...",
            error=None,
        )
        stage_logger.info("Starting Stage A: separation")
        separate_drums = _get_separate_drums()
        separate_drums(
            input_audio_path,
            drums_wav_path,
            cfg,
            progress_cb=_make_progress_cb(job_dir, 5, 35, JobStatus.SEPARATING),
        )
    except Exception as exc:
        return _handle_job_failure(job_dir, exc, ErrorCode.SEPARATION_FAILED, stage_logger)

    # Stage B: Beat tracking (35% -> 50%)
    stage_logger = get_job_logger(base_logger, job_id, stage=JobStatus.TRANSCRIBING.value, service="worker")
    try:
        update_job_state(
            job_dir,
            status=JobStatus.TRANSCRIBING,
            progress_pct=35,
            stage_message="Estimating tempo and beat grid...",
        )
        stage_logger.info("Starting Stage B: beat tracking")
        estimate_beat_grid = _get_estimate_beat_grid()
        beat_grid = estimate_beat_grid(
            input_audio_path,
            beat_grid_path,
            cfg,
            override_bpm=eff_bpm,
            override_time_signature=eff_ts,
            progress_cb=_make_progress_cb(job_dir, 35, 50, JobStatus.TRANSCRIBING),
        )
        state = update_job_state(
            job_dir,
            detected_bpm=beat_grid.bpm if not beat_grid.is_bpm_overridden else state.detected_bpm or beat_grid.bpm,
            detected_time_signature=(
                beat_grid.time_signature
                if not beat_grid.is_time_signature_overridden
                else state.detected_time_signature or beat_grid.time_signature
            ),
            applied_bpm=beat_grid.bpm,
            applied_time_signature=beat_grid.time_signature,
        )
    except Exception as exc:
        return _handle_job_failure(job_dir, exc, ErrorCode.BEAT_TRACKING_FAILED, stage_logger)

    # Stage C: Transcription (50% -> 75%)
    try:
        update_job_state(
            job_dir,
            status=JobStatus.TRANSCRIBING,
            progress_pct=50,
            stage_message="Transcribing drum events...",
        )
        stage_logger.info("Starting Stage C: transcription")
        transcribe_drums = _get_transcribe_drums()
        transcribe_drums(
            drums_wav_path,
            drum_events_path,
            cfg,
            progress_cb=_make_progress_cb(job_dir, 50, 75, JobStatus.TRANSCRIBING),
        )
    except Exception as exc:
        return _handle_job_failure(job_dir, exc, ErrorCode.TRANSCRIPTION_FAILED, stage_logger)

    # Stage D: Quantization + Engraving (75% -> 100%)
    return _run_stage_d(
        job_dir=job_dir,
        job_id=job_id,
        cfg=cfg,
        base_logger=base_logger,
        drum_events_path=drum_events_path,
        beat_grid_path=beat_grid_path,
        quantized_score_path=quantized_score_path,
        overrides=RerenderRequest(
            bpm=state.applied_bpm,
            time_signature=state.applied_time_signature,
            quantize_resolution=state.quantize_resolution,
            use_repeat_bars=state.use_repeat_bars,
        ),
    )


def run_rerender_pipeline(
    job_id: str,
    rerender_req: RerenderRequest | dict[str, Any],
    config: dict[str, Any] | None = None,
) -> JobState:
    """Re-run ONLY Stage D (quantize_events + engrave_score) using cached Stage B/C outputs."""
    cfg = config if config is not None else load_config()
    app_cfg = cfg.get("app", {})
    base_logger = get_logger(
        "dsm.worker",
        service="worker",
        level=app_cfg.get("log_level", "INFO"),
        log_format=app_cfg.get("log_format", "json"),
    )

    req = (
        rerender_req
        if isinstance(rerender_req, RerenderRequest)
        else RerenderRequest.model_validate(rerender_req)
    )

    jobs_dir = get_jobs_dir(cfg)
    job_dir = get_job_dir(jobs_dir, job_id)
    state = load_job_state(job_dir)
    if state is None:
        raise FileNotFoundError(f"Job {job_id} not found in {jobs_dir}")

    drum_events_path = job_dir / DRUM_EVENTS_FILENAME
    beat_grid_path = job_dir / BEAT_GRID_FILENAME
    quantized_score_path = job_dir / QUANTIZED_SCORE_FILENAME

    if not drum_events_path.is_file() or not beat_grid_path.is_file():
        err = PipelineError(
            AppError(
                code=ErrorCode.ARTIFACT_NOT_READY,
                message="Cached transcription or beat grid files are missing for rerender.",
            )
        )
        return _handle_job_failure(
            job_dir,
            err,
            ErrorCode.ARTIFACT_NOT_READY,
            get_job_logger(base_logger, job_id, stage=JobStatus.ENGRAVING.value, service="worker"),
        )

    eff_bpm = req.bpm if req.bpm is not None else state.applied_bpm
    eff_ts = req.time_signature if req.time_signature is not None else state.applied_time_signature
    eff_res = req.quantize_resolution if req.quantize_resolution is not None else state.quantize_resolution
    eff_rep = req.use_repeat_bars if req.use_repeat_bars is not None else state.use_repeat_bars

    update_job_state(
        job_dir,
        applied_bpm=eff_bpm,
        applied_time_signature=eff_ts,
        quantize_resolution=eff_res,
        use_repeat_bars=eff_rep,
        error=None,
    )

    merged_overrides = RerenderRequest(
        bpm=eff_bpm,
        time_signature=eff_ts,
        quantize_resolution=eff_res,
        use_repeat_bars=eff_rep,
    )

    return _run_stage_d(
        job_dir=job_dir,
        job_id=job_id,
        cfg=cfg,
        base_logger=base_logger,
        drum_events_path=drum_events_path,
        beat_grid_path=beat_grid_path,
        quantized_score_path=quantized_score_path,
        overrides=merged_overrides,
    )


def _run_stage_d(
    *,
    job_dir: Path,
    job_id: str,
    cfg: dict[str, Any],
    base_logger: logging.Logger,
    drum_events_path: Path,
    beat_grid_path: Path,
    quantized_score_path: Path,
    overrides: RerenderRequest,
) -> JobState:
    """Execute Stage D1 (quantize_events) and Stage D2 (engrave_score)."""
    stage_logger = get_job_logger(base_logger, job_id, stage=JobStatus.ENGRAVING.value, service="worker")
    try:
        update_job_state(
            job_dir,
            status=JobStatus.ENGRAVING,
            progress_pct=75,
            stage_message="Quantizing drum events...",
            error=None,
        )
        stage_logger.info("Starting Stage D1: quantization")
        quantize_events = _get_quantize_events()
        quantize_events(
            drum_events_path,
            beat_grid_path,
            quantized_score_path,
            cfg,
            overrides=overrides,
        )

        update_job_state(
            job_dir,
            status=JobStatus.ENGRAVING,
            progress_pct=82,
            stage_message="Engraving drum score (PDF/MIDI/MusicXML)...",
        )
        stage_logger.info("Starting Stage D2: engraving")
        engrave_score = _get_engrave_score()
        engrave_score(
            quantized_score_path,
            job_dir,
            cfg,
            progress_cb=_make_progress_cb(job_dir, 82, 99, JobStatus.ENGRAVING),
        )

        stage_logger.info("Pipeline completed successfully")
        return update_job_state(
            job_dir,
            status=JobStatus.DONE,
            progress_pct=100,
            stage_message="Completed",
            error=None,
        )
    except Exception as exc:
        return _handle_job_failure(job_dir, exc, ErrorCode.ENGRAVING_FAILED, stage_logger)


def is_redis_available(redis_url: str) -> bool:
    """Check whether Redis is reachable at redis_url."""
    try:
        import redis

        client = redis.from_url(redis_url, socket_connect_timeout=1.0, socket_timeout=1.0)
        return bool(client.ping())
    except Exception:
        return False


def is_gpu_available() -> bool:
    """Check whether a CUDA GPU is available via PyTorch."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class JobQueue:
    """Queue abstraction supporting Redis/RQ with local ThreadPoolExecutor fallback."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        queue_cfg = config.get("queue", {})
        self.configured_backend: str = str(queue_cfg.get("backend", "local_thread"))
        self.redis_url: str = str(queue_cfg.get("redis_url", "redis://localhost:6379/0"))
        self.job_timeout_sec: int = int(queue_cfg.get("job_timeout_sec", 600))
        self.concurrency: int = max(1, int(queue_cfg.get("worker_concurrency", 1)))
        self._executor = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="dsm-worker")
        self._logger = get_logger("dsm.queue", service="worker")

    @property
    def active_backend(self) -> str:
        """Return 'redis' if configured and reachable, otherwise 'local_thread'."""
        if self.configured_backend == "redis" and is_redis_available(self.redis_url):
            return "redis"
        return "local_thread"

    def enqueue_full(
        self,
        job_id: str,
        override_bpm: float | None = None,
        override_time_signature: TimeSignature | None = None,
    ) -> Future[Any] | Any:
        """Enqueue full pipeline execution (Stages A-D)."""
        if self.configured_backend == "redis":
            try:
                import redis
                from rq import Queue

                conn = redis.from_url(self.redis_url, socket_connect_timeout=1.0)
                conn.ping()
                q = Queue("default", connection=conn, default_timeout=self.job_timeout_sec)
                return q.enqueue(
                    run_full_pipeline,
                    job_id,
                    self.config,
                    override_bpm,
                    override_time_signature,
                    job_id=f"dsm-{job_id}",
                )
            except Exception as exc:
                self._logger.warning(
                    "Redis unavailable (%s); falling back to local_thread queue",
                    exc,
                    extra={"job_id": job_id, "stage": "queued"},
                )

        return self._executor.submit(
            run_full_pipeline,
            job_id,
            self.config,
            override_bpm,
            override_time_signature,
        )

    def enqueue_rerender(
        self,
        job_id: str,
        rerender_req: RerenderRequest,
    ) -> Future[Any] | Any:
        """Enqueue Stage D-only rerender execution."""
        if self.configured_backend == "redis":
            try:
                import redis
                from rq import Queue

                conn = redis.from_url(self.redis_url, socket_connect_timeout=1.0)
                conn.ping()
                q = Queue("default", connection=conn, default_timeout=self.job_timeout_sec)
                return q.enqueue(
                    run_rerender_pipeline,
                    job_id,
                    rerender_req.model_dump(mode="json"),
                    self.config,
                    job_id=f"dsm-rerender-{job_id}-{uuid.uuid4().hex[:8]}",
                )
            except Exception as exc:
                self._logger.warning(
                    "Redis unavailable (%s); falling back to local_thread queue",
                    exc,
                    extra={"job_id": job_id, "stage": "queued"},
                )

        return self._executor.submit(
            run_rerender_pipeline,
            job_id,
            rerender_req,
            self.config,
        )

    def shutdown(self, wait: bool = False) -> None:
        """Shut down the local thread pool."""
        self._executor.shutdown(wait=wait)
