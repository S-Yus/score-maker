# Drum Score Maker

Upload band audio (`.mp3`, `.wav`, `.flac` up to 6 minutes), isolate the drum stem, transcribe drum hits, quantize to musical notation, and export engraved **PDF**, **MIDI**, and **MusicXML** drum scores.

---

## Architecture

Drum Score Maker is organized as a modular 4-stage pipeline behind a FastAPI + Redis/RQ backend and a Next.js web UI:

```text
  [ Next.js Frontend (:3000) ]
               |
               v
  [ FastAPI Backend (:8000) ] <---> [ Redis (:6379) ]
               |                           |
               v                           v
      [ data/jobs/<id>/ ] <------- [ RQ Worker ]
                                       |
          +----------------------------+----------------------------+
          |                            |                            |
          v                            v                            v
  Stage A: Separator           Stage B: Beat Tracker        Stage C: Transcriber
  (Demucs htdemucs)            (BPM, beats, downbeats)      (Drum onset + class)
          |                            |                            |
          +----------------------------+----------------------------+
                                       |
                                       v
                          Stage D: Quantizer & Engraver
                          (LilyPond -> PDF, MIDI, MusicXML)
```

### Key Directories

| Path | Purpose |
| :--- | :--- |
| `contracts/` | Shared Pydantic models, OpenAPI spec (`contracts/openapi.yaml`), notation map, stage protocols |
| `config/` | Runtime configuration (`config/default.yaml`) |
| `src/separator/` | Stage A — Drum stem separation (Demucs, chunked CPU/GPU processing) |
| `src/beat_tracker/` | Stage B — Tempo, beat grid, downbeat, and time signature estimation |
| `src/transcriber/` | Stage C — Isolated drum hit detection, classification, and post-processing |
| `src/engraver/` | Stage D — Rhythmic quantization and LilyPond/MIDI/MusicXML engraving |
| `src/backend/` | FastAPI HTTP API, Redis/RQ async worker (with local thread fallback), TTL cleanup |
| `frontend/` | Next.js (App Router, TypeScript) web interface with PDF preview and re-render controls |
| `eval/` | Synthetic MIDI-to-WAV dataset generator, `mir_eval` evaluation harness, Playwright E2E tests |
| `infra/` | Dockerfiles (`Dockerfile.api`, `Dockerfile.worker`, `Dockerfile.frontend`), GPU compose override |

---

## Prerequisites

### Option 1: Docker (Recommended)
- Docker Engine 24+ and Docker Compose v2 (`docker compose`)
- **Optional (GPU acceleration):** NVIDIA GPU + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

### Option 2: Local Development (Without Docker)
- Python **3.11** (with virtual environment at `.venv/`)
- Node.js **22 LTS** and `npm`
- System binaries:
  - `lilypond` (for PDF score engraving)
  - `ffmpeg` and `libsndfile1` (for MP3/FLAC/WAV decoding)
- Optional: Redis 7+ (if omitted, `queue.backend: local_thread` can be used for local dev)

---

## Quickstart with Docker Compose

1. **Create your environment file:**
   ```bash
   cp .env.example .env
   ```

2. **Start all services (CPU default):**
   ```bash
   make up
   # or: docker compose up --build -d
   ```

3. **Start with NVIDIA GPU acceleration (optional):**
   ```bash
   make up-gpu
   # or: docker compose -f docker-compose.yml -f infra/docker-compose.gpu.yml up --build -d
   ```

4. **Open the application:**
   - Web UI: [http://localhost:3000](http://localhost:3000)
   - API Docs (Swagger): [http://localhost:8000/docs](http://localhost:8000/docs)
   - Health Check: [http://localhost:8000/health](http://localhost:8000/health)

5. **Stop services:**
   ```bash
   make down
   ```

---

## Local Development (Without Docker)

Ensure `.venv` is set up with Python 3.11 dependencies and `frontend/node_modules` is installed:

```bash
# Terminal 1: Start FastAPI backend (port 8000)
make dev-api

# Terminal 2: Start pipeline worker
make dev-worker

# Terminal 3: Start Next.js frontend (port 3000)
make dev-frontend
```

### Testing, Evaluation & Training

```bash
# Run all Python unit tests (src/*/tests) and frontend unit tests
make test

# Run transcription & engraving evaluation harness against eval/data/
make eval

# Run evaluation against real-song / custom MIDI manifest (data/real_eval/manifest.json)
make eval-real

# Run Playwright E2E tests
make e2e

# Prepare training stems & run a 2-epoch tiny Conformer smoke train
make prepare-stems
make train-smoke
```

---

## Configuration Reference

Runtime behavior is controlled by `config/default.yaml` (override the path via `DSM_CONFIG`) and environment variables in `.env`:

### `config/default.yaml`

- **`app`**:
  - `max_audio_duration_sec` (`360`): Maximum allowed audio length in seconds (6 minutes).
  - `max_upload_size_mb` (`150`): Maximum upload payload size in MB.
  - `allowed_extensions`: `[".mp3", ".wav", ".flac"]`.
  - `temp_file_ttl_sec` (`3600`): TTL in seconds before expired job files are cleaned up.
- **`separation`**:
  - `model` (`htdemucs`): Demucs model variant (`htdemucs`, `htdemucs_ft`, `mdx_extra`).
  - `device` (`auto`): `auto`, `cuda`, or `cpu`.
  - `segment_sec` (`10.0`) & `overlap` (`0.25`): Chunked processing window for bounded memory.
- **`beat_tracking`**:
  - `backend` (`auto`): `auto`, `beat_this`, `madmom`, or `librosa`.
  - `min_bpm` (`50.0`), `max_bpm` (`220.0`), `default_time_signature` (`4/4`).
- **`transcription`**:
  - `model` (`auto`): `auto`, `adtof`, `omnizart`, or `hybrid_dsp`.
  - `onset_dedup_window_ms` (`35.0`), `crash_kick_coincidence_window_ms` (`45.0`), `ghost_note_velocity_max` (`45`).
  - `thresholds`: Per-instrument confidence thresholds (`kick`, `snare`, `hihat_closed`, `hihat_open`, `hihat_pedal`, `tom_high`, `tom_low`, `tom_floor`, `crash`, `ride`).
- **`quantization`**:
  - `resolution` (`mixed_16th_triplet`): `16th`, `mixed_16th_triplet`, `8th`, or `triplet_8`.
  - `swing_snap_threshold` (`0.20`), `drop_low_confidence_below` (`0.20`).
- **`engraving`**:
  - `engine` (`lilypond`): `lilypond` or `musescore`.
  - `measures_per_system` (`4`), `systems_per_page` (`5`), `use_repeat_bars` (`true`), `paper_size` (`a4`).
- **`queue` & `storage`**:
  - `backend` (`redis`): `redis` or `local_thread`.
  - `redis_url` (`redis://redis:6379/0`), `job_timeout_sec` (`600`), `jobs_dir` (`./data/jobs`).

### Environment Variables (`.env.example`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DSM_CONFIG` | `/app/config/default.yaml` | Path to YAML config file |
| `DSM_REDIS_URL` | `redis://redis:6379/0` | Redis connection URL |
| `DSM_JOBS_DIR` | `./data/jobs` | Shared job artifact directory |
| `DSM_DEVICE` | `auto` | Compute device override (`auto`, `cpu`, `cuda`) |
| `DSM_CORS_ORIGINS` | `http://localhost:3000` | Allowed CORS origins for API |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend API URL for Next.js client |
| `TORCH_INDEX_URL` | `https://download.pytorch.org/whl/cpu` | PyTorch wheel index for worker image |

---

## Known Limitations

- **Audio Limits:** Uploads are capped at 6 minutes (`360s`) and 150 MB to keep memory and queue latency predictable.
- **CPU Processing Time:** Running Demucs (`htdemucs`) on CPU is significantly slower than on CUDA GPUs; a 3–6 minute track may take several minutes on CPU-only hosts.
- **Heavy Bleed / Complex Mixes:** Dense cymbals, heavily distorted guitars, or extreme tempo rubato can reduce transcription precision; use the UI's **Re-render Score** controls to adjust BPM, time signature, or quantization resolution without re-running separation.
- **PDF Engraving Dependency:** PDF generation requires `lilypond` to be installed in the runtime environment (included in `Dockerfile.api` and `Dockerfile.worker`).
