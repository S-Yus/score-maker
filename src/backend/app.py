"""FastAPI HTTP API for Drum Score Maker."""

from __future__ import annotations

import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from contracts.models import (
    AppError,
    ErrorCode,
    JobCreateOptions,
    JobState,
    JobStatus,
    QuantizedScore,
    QuantizeResolution,
    RerenderRequest,
    TimeSignature,
)
from contracts.pipeline import PipelineError
from src.backend.audio_utils import validate_audio_duration, validate_audio_extension
from src.backend.config import load_config
from src.backend.logging_utils import get_logger
from src.backend.storage import (
    BEAT_GRID_FILENAME,
    DRUM_EVENTS_FILENAME,
    QUANTIZED_SCORE_FILENAME,
    SCORE_MID_FILENAME,
    SCORE_MUSICXML_FILENAME,
    SCORE_PDF_FILENAME,
    cleanup_expired_files,
    get_job_dir,
    get_jobs_dir,
    load_job_state,
    save_job_state,
    update_job_state,
)
from src.backend import worker as worker_mod
from src.backend.worker import JobQueue, is_gpu_available

DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

_CHUNK_SIZE = 64 * 1024  # 64 KiB


def _status_for_error_code(code: ErrorCode) -> int:
    if code == ErrorCode.JOB_NOT_FOUND:
        return status.HTTP_404_NOT_FOUND
    if code == ErrorCode.ARTIFACT_NOT_READY:
        return status.HTTP_409_CONFLICT
    if code in {
        ErrorCode.INVALID_AUDIO_FORMAT,
        ErrorCode.AUDIO_TOO_LONG,
        ErrorCode.FILE_TOO_LARGE,
        ErrorCode.VALIDATION_ERROR,
    }:
        return status.HTTP_400_BAD_REQUEST
    return status.HTTP_500_INTERNAL_SERVER_ERROR


def create_app(
    config: dict[str, Any] | None = None,
    queue: JobQueue | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = config if config is not None else load_config()
    app_cfg = cfg.get("app", {})
    logger = get_logger(
        "dsm.api",
        service="backend",
        level=app_cfg.get("log_level", "INFO"),
        log_format=app_cfg.get("log_format", "json"),
    )
    job_queue = queue if queue is not None else JobQueue(cfg)
    owns_queue = queue is None

    stop_cleanup = threading.Event()

    def _cleanup_loop() -> None:
        ttl_sec = int(app_cfg.get("temp_file_ttl_sec", 3600))
        interval = max(5, min(60, ttl_sec // 10 if ttl_sec > 0 else 60))
        while not stop_cleanup.wait(interval):
            try:
                jobs_dir = get_jobs_dir(cfg)
                cleanup_expired_files(jobs_dir, ttl_sec, logger=logger)
            except Exception as exc:
                logger.warning("TTL cleanup error: %s", exc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        get_jobs_dir(cfg)
        cleanup_thread = threading.Thread(
            target=_cleanup_loop,
            name="dsm-ttl-cleanup",
            daemon=True,
        )
        cleanup_thread.start()
        try:
            yield
        finally:
            stop_cleanup.set()
            cleanup_thread.join(timeout=2.0)
            if owns_queue:
                job_queue.shutdown(wait=False)

    application = FastAPI(
        title="Drum Score Maker API",
        version="1.0.0",
        description="Upload band audio (MP3/WAV/FLAC up to 6 min), separate & transcribe drums, and export PDF/MIDI/MusicXML.",
        lifespan=lifespan,
    )

    application.state.config = cfg
    application.state.queue = job_queue

    cors_origins = app_cfg.get("cors_origins", DEFAULT_CORS_ORIGINS)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(PipelineError)
    async def pipeline_error_handler(_request: Request, exc: PipelineError) -> JSONResponse:
        return JSONResponse(
            status_code=_status_for_error_code(exc.error.code),
            content=exc.error.model_dump(mode="json"),
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        err = AppError(
            code=ErrorCode.VALIDATION_ERROR,
            message="Request validation failed.",
            detail=str(exc.errors()),
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=err.model_dump(mode="json"),
        )

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "queue_backend": job_queue.active_backend,
            "gpu_available": is_gpu_available(),
        }

    @application.post("/jobs", status_code=status.HTTP_202_ACCEPTED, response_model=JobState)
    async def create_job(
        file: UploadFile = File(...),
        bpm: float | None = Form(default=None),
        time_signature: TimeSignature | None = Form(default=None),
        quantize_resolution: QuantizeResolution = Form(default=QuantizeResolution.MIXED_16TH_TRIPLET),
        use_repeat_bars: bool = Form(default=True),
    ) -> JobState:
        try:
            options = JobCreateOptions(
                bpm=bpm,
                time_signature=time_signature,
                quantize_resolution=quantize_resolution,
                use_repeat_bars=use_repeat_bars,
            )
        except ValidationError as exc:
            raise PipelineError(
                AppError(
                    code=ErrorCode.VALIDATION_ERROR,
                    message="Invalid job options.",
                    detail=str(exc),
                )
            ) from exc

        allowed_exts = app_cfg.get("allowed_extensions", [".mp3", ".wav", ".flac"])
        ext = validate_audio_extension(file.filename, allowed_exts)

        max_size_mb = float(app_cfg.get("max_upload_size_mb", 150))
        max_bytes = int(max_size_mb * 1024 * 1024)
        max_duration_sec = float(app_cfg.get("max_audio_duration_sec", 360))

        job_id = uuid.uuid4().hex[:12]
        jobs_dir = get_jobs_dir(cfg)
        job_dir = get_job_dir(jobs_dir, job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / f"input{ext}"

        try:
            total_bytes = 0
            with input_path.open("wb") as out_f:
                while True:
                    chunk = await file.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise PipelineError(
                            AppError(
                                code=ErrorCode.FILE_TOO_LARGE,
                                message=f"Uploaded file exceeds maximum size of {max_size_mb:.0f} MB.",
                                detail=f"max_upload_size_mb={max_size_mb}",
                                hint="Upload a smaller file or compress to MP3/FLAC.",
                            )
                        )
                    out_f.write(chunk)

            if total_bytes == 0:
                raise PipelineError(
                    AppError(
                        code=ErrorCode.INVALID_AUDIO_FORMAT,
                        message="Uploaded file is empty.",
                    )
                )

            duration_sec = validate_audio_duration(input_path, max_duration_sec)
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        finally:
            await file.close()

        now = datetime.now(timezone.utc)
        initial_state = JobState(
            job_id=job_id,
            status=JobStatus.QUEUED,
            progress_pct=0,
            stage_message="Queued",
            filename=file.filename or f"input{ext}",
            duration_sec=duration_sec,
            applied_bpm=options.bpm,
            applied_time_signature=options.time_signature,
            quantize_resolution=options.quantize_resolution,
            use_repeat_bars=options.use_repeat_bars,
            created_at=now,
            updated_at=now,
        )
        save_job_state(job_dir, initial_state)
        logger.info(
            "Accepted job %s (%s, %.2fs)",
            job_id,
            initial_state.filename,
            duration_sec,
            extra={"job_id": job_id, "stage": "queued"},
        )

        job_queue.enqueue_full(
            job_id,
            override_bpm=options.bpm,
            override_time_signature=options.time_signature,
        )
        return initial_state

    def _get_job_or_404(job_id: str) -> tuple[Path, JobState]:
        jobs_dir = get_jobs_dir(cfg)
        try:
            job_dir = get_job_dir(jobs_dir, job_id)
        except ValueError as exc:
            raise PipelineError(
                AppError(code=ErrorCode.JOB_NOT_FOUND, message=f"Job '{job_id}' not found.")
            ) from exc

        state = load_job_state(job_dir)
        if state is None:
            raise PipelineError(
                AppError(code=ErrorCode.JOB_NOT_FOUND, message=f"Job '{job_id}' not found.")
            )
        return job_dir, state

    def _serve_artifact(job_id: str, filename: str, media_type: str) -> FileResponse:
        job_dir, state = _get_job_or_404(job_id)
        artifact_path = job_dir / filename
        if state.status != JobStatus.DONE or not artifact_path.is_file():
            raise PipelineError(
                AppError(
                    code=ErrorCode.ARTIFACT_NOT_READY,
                    message=f"Artifact '{filename}' is not ready yet (status: {state.status.value}).",
                    retryable=state.status not in {JobStatus.FAILED, JobStatus.DONE},
                )
            )
        return FileResponse(
            path=str(artifact_path),
            media_type=media_type,
            filename=filename,
        )

    @application.get("/jobs/{job_id}", response_model=JobState)
    def get_job(job_id: str) -> JobState:
        _, state = _get_job_or_404(job_id)
        return state

    @application.get("/jobs/{job_id}/score.pdf")
    def get_score_pdf(job_id: str) -> FileResponse:
        return _serve_artifact(job_id, SCORE_PDF_FILENAME, "application/pdf")

    @application.get("/jobs/{job_id}/score.mid")
    def get_score_midi(job_id: str) -> FileResponse:
        return _serve_artifact(job_id, SCORE_MID_FILENAME, "audio/midi")

    @application.get("/jobs/{job_id}/score.musicxml")
    def get_score_musicxml(job_id: str) -> FileResponse:
        return _serve_artifact(
            job_id,
            SCORE_MUSICXML_FILENAME,
            "application/vnd.recordare.musicxml+xml",
        )

    @application.get("/jobs/{job_id}/score.json")
    def get_score_json(job_id: str) -> FileResponse:
        return _serve_artifact(
            job_id,
            QUANTIZED_SCORE_FILENAME,
            "application/json",
        )

    @application.put("/jobs/{job_id}/score", response_model=JobState)
    def update_score(job_id: str, score: QuantizedScore) -> JobState:
        job_dir, state = _get_job_or_404(job_id)
        if state.status != JobStatus.DONE:
            raise PipelineError(
                AppError(
                    code=ErrorCode.ARTIFACT_NOT_READY,
                    message=f"Base job is not completed yet (status: {state.status.value}).",
                    detail=f"status={state.status.value}",
                    retryable=state.status not in {JobStatus.FAILED, JobStatus.DONE},
                )
            )

        score_path = job_dir / QUANTIZED_SCORE_FILENAME
        score_path.write_text(score.model_dump_json(indent=2), encoding="utf-8")

        try:
            engrave_score = worker_mod._get_engrave_score()
            engrave_score(score_path, job_dir, cfg)
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(
                AppError(
                    code=ErrorCode.ENGRAVING_FAILED,
                    message=str(exc) or "Failed to re-engrave edited score.",
                )
            ) from exc

        updated = update_job_state(
            job_dir,
            applied_bpm=score.bpm,
            applied_time_signature=score.time_signature,
            quantize_resolution=score.quantize_resolution,
            use_repeat_bars=score.use_repeat_bars,
            stage_message="Score updated and re-engraved",
            error=None,
        )
        logger.info(
            "Updated and re-engraved score for job %s",
            job_id,
            extra={"job_id": job_id, "stage": "engraving"},
        )
        return updated

    @application.post(
        "/jobs/{job_id}/rerender",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=JobState,
    )
    def rerender_job(job_id: str, req: RerenderRequest) -> JobState:
        job_dir, state = _get_job_or_404(job_id)

        drum_events_path = job_dir / DRUM_EVENTS_FILENAME
        beat_grid_path = job_dir / BEAT_GRID_FILENAME
        active_statuses = {
            JobStatus.QUEUED,
            JobStatus.SEPARATING,
            JobStatus.TRANSCRIBING,
            JobStatus.ENGRAVING,
        }
        if (
            state.status in active_statuses
            or not drum_events_path.is_file()
            or not beat_grid_path.is_file()
        ):
            raise PipelineError(
                AppError(
                    code=ErrorCode.ARTIFACT_NOT_READY,
                    message="Base transcription is not completed yet; cannot rerender.",
                    detail=f"status={state.status.value}",
                    retryable=state.status in active_statuses,
                )
            )

        updated = update_job_state(
            job_dir,
            status=JobStatus.QUEUED,
            progress_pct=0,
            stage_message="Queued for rerender",
            applied_bpm=req.bpm if req.bpm is not None else state.applied_bpm,
            applied_time_signature=(
                req.time_signature if req.time_signature is not None else state.applied_time_signature
            ),
            quantize_resolution=(
                req.quantize_resolution
                if req.quantize_resolution is not None
                else state.quantize_resolution
            ),
            use_repeat_bars=(
                req.use_repeat_bars if req.use_repeat_bars is not None else state.use_repeat_bars
            ),
            error=None,
        )
        logger.info(
            "Accepted rerender for job %s",
            job_id,
            extra={"job_id": job_id, "stage": "queued"},
        )
        job_queue.enqueue_rerender(job_id, req)
        return updated

    return application


app = create_app()
