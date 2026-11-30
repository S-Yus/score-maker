# Contracts & Directory Ownership

> **Rule**: Only the Orchestrator may modify files under `contracts/` or `config/`.
> If a worker needs a contract change, **stop and report the reason on the swarm board**.

## 1. Directory Ownership (1 Directory = 1 Owner)

| Directory | Owner | Purpose |
| :--- | :--- | :--- |
| `contracts/` | Orchestrator | Data models, JSON Schemas, OpenAPI, notation map, pipeline signatures |
| `config/` | Orchestrator | Default runtime YAML configuration (`config/default.yaml`) |
| `src/separator/` | Worker A (`separator`) | Stage A: Demucs drum stem separation + unit tests (`src/separator/tests/`) |
| `src/beat_tracker/` | Worker B (`beat_tracker`) | Stage B: Tempo, beat, downbeat estimation + unit tests (`src/beat_tracker/tests/`) |
| `src/transcriber/` | Worker C (`transcriber`) | Stage C: Drum transcription + post-processing + model comparison + unit tests (`src/transcriber/tests/`) |
| `src/engraver/` | Worker D (`engraver`) | Stage D: Quantization + LilyPond/MuseScore engraving (PDF/MIDI/MusicXML) + unit tests (`src/engraver/tests/`) |
| `src/backend/` | Worker E (`backend`) | FastAPI HTTP API, Redis/RQ (with local fallback) async worker, job lifecycle, cleanup + unit tests (`src/backend/tests/`) |
| `frontend/` | Worker F (`frontend`) | Next.js (App Router, TypeScript) UI + component/unit tests |
| `eval/` | Worker G (`eval`) | Synthetic MIDI->WAV dataset generator, `mir_eval` F1/BPM/quantize metrics, Playwright E2E |
| `infra/` | Worker H (`infra`) | Dockerfiles, `docker-compose.yml`, `Makefile`, `README.md` |
| `src/training/` | Worker I (`trainer`) | Phase 2 Artifact-Aware 10-class Conformer training pipeline, E-GMD/Slakh2100 loaders, stem caching |
| `docs/licenses/` | Each worker writes `<worker>.md` | Library & model license notes (merged into `LICENSES.md` by Orchestrator) |

## 2. Logging Format

All Python modules must emit structured JSON logs to stdout/stderr:
```json
{
  "timestamp": "2026-11-30T00:00:00Z",
  "level": "INFO",
  "service": "separator",
  "job_id": "abc123",
  "stage": "separating",
  "message": "Processed chunk 1/6",
  "extra": {}
}
```
Use Python's `logging` module with a JSON formatter (or helper in `src/backend/logging_utils.py`, while standalone stages accept standard `logging.Logger`).

## 3. Error Handling

All pipeline stages raise `contracts.pipeline.PipelineError(AppError(...))` for known failure modes using `contracts.models.ErrorCode`.
