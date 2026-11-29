# Backend Dependencies & Licenses (`src/backend/`)

| Package | Version | License | Purpose |
| :--- | :--- | :--- | :--- |
| `fastapi` | 0.165.0 | MIT | HTTP API framework (`src/backend/app.py`) |
| `uvicorn` | 0.55.0 | BSD-3-Clause | ASGI server |
| `starlette` | 1.10.0 | BSD-3-Clause | ASGI toolkit & CORS middleware (via FastAPI) |
| `pydantic` | 2.14.4 | MIT | Request/response & state validation |
| `pyyaml` | 6.0.4 | MIT | YAML config loader (`src/backend/config.py`) |
| `python-multipart` | 0.0.34 | Apache-2.0 | Multipart audio file upload parsing |
| `redis` | 8.2.0 | MIT | Redis client for job queue |
| `rq` | 3.0.1 | BSD-2-Clause | Redis Queue async worker integration |
| `soundfile` | 0.14.0 | BSD-3-Clause | WAV/FLAC audio duration inspection (wraps `libsndfile`, LGPL-2.1) |
| `mutagen` | 1.48.1 | GPL-2.0-or-later | MP3/audio metadata & duration inspection |
| `httpx` | 0.29.0 | BSD-3-Clause | HTTP client used by FastAPI `TestClient` |

> **Note**: `mutagen` is licensed under **GPL-2.0-or-later** and `libsndfile` (wrapped by `soundfile`) is **LGPL-2.1**. Keep this in mind for distribution/bundling compliance.
