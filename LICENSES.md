# Licenses & Commercial Usability (`LICENSES.md`)

## Executive Summary (Commercial Use)

| Component | Default Engine / Model | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Stage A: Source Separation** | `demucs` (`htdemucs`) | MIT | **Yes** | Permissive; bundled `libsndfile` is LGPL-2.1 (dynamic). |
| **Stage B: Beat Tracking** | `beat_this` (`1.1.0`) / `librosa` | MIT / ISC | **Yes** | Permissive. |
| **Stage C: Drum Transcription** | `adtof-pytorch` (`Frame_RNN`) / `conformer_10class` | **CC BY-NC-SA 4.0** (ADTOF) / **Permissive** (Conformer) | **No (ADTOF)** / **Yes (Conformer)** | Upstream `MZehren/ADTOF` weights are CC BY-NC-SA 4.0. Switching to self-trained `conformer_10class` (on E-GMD/Slakh2100 CC-BY 4.0) or `hybrid_dsp` enables commercial use. |
| **Stage D: Score Engraving** | GNU LilyPond (`2.24.4`) + `mido` | GPL-3.0-or-later (CLI) / MIT | **Yes (with GPL-3.0 compliance)** | Invoked via subprocess CLI; distributing LilyPond binaries requires GPLv3 source/notice compliance. |
| **Stage E: Backend API & Queue** | FastAPI, Uvicorn, Redis, RQ, Pydantic | MIT / BSD-3-Clause | **Yes** | Permissive. |
| **Stage F: Frontend Web App** | Next.js, React, Tailwind CSS, `pdfjs-dist` | MIT / Apache-2.0 | **Yes** | Permissive. |
| **Stage G: Evaluation & E2E** | `mir_eval`, `mido`, `playwright`, `pytest` | MIT / Apache-2.0 / BSD-3-Clause | **Yes** | Permissive (dev/test only). |
| **Stage H: Infrastructure** | Docker base images (`python:3.11-slim`, `node:22-alpine`, `redis:7-alpine`) | Various OSS (MIT/Apache/GPL/Debian) | **Yes** | Standard container distribution obligations apply. |
| **Phase 2: Training Pipeline** | PyTorch, `librosa`, `mido`, `pretty_midi` + E-GMD / Slakh2100 | BSD-3-Clause / MIT / ISC + **CC-BY 4.0** | **Yes** | Both E-GMD and Slakh2100 are CC-BY 4.0 (commercial use permitted with attribution). |

---
# Stage A (`separator`) — Libraries & Model Licenses

This document lists the Python packages, native libraries, and pretrained models used by `src/separator/` and their commercial usability.

## Libraries

| Package / Component | Version | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `demucs` | 4.1.0 | MIT License | Yes (Permissive) | Core source separation framework (`htdemucs` family). |
| `torch` | 2.15.0+cpu | BSD-3-Clause / Apache-2.0 / MIT | Yes (Permissive) | Tensor runtime and CPU/CUDA inference backend. |
| `torchaudio` | 2.11.1+cpu | BSD-2-Clause | Yes (Permissive) | Audio resampling (`torchaudio.functional.resample`) and fallback audio loader. |
| `soundfile` | 0.14.0 | BSD-3-Clause | Yes (Permissive) | Python wrapper for `libsndfile` (WAV/FLAC/MP3 read & WAV write without system `ffmpeg`). |
| `libsndfile` (bundled in `soundfile`) | Bundled | LGPL-2.1 | Yes (Dynamic/shared library) | Bundled as a shared library inside the `soundfile` wheel. |
| `numpy` | 2.4.6 | BSD-3-Clause | Yes (Permissive) | Numerical array operations for audio I/O. |
| `einops` | 0.8.2 | MIT License | Yes (Permissive) | Transitive dependency of `demucs`. |
| `julius` | 0.2.8 | MIT License | Yes (Permissive) | Transitive dependency of `demucs`. |
| `huggingface-hub` | 2.5.0 | Apache-2.0 | Yes (Permissive) | Transitive dependency of `demucs`. |
| `lameenc` | 1.9.0 | LGPL-3.0-or-later | Yes (with LGPL compliance) | Transitive dependency of `demucs` (MP3 encoding; not directly called by `src/separator`). |

## Pretrained Models

| Model | Source | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `htdemucs` (Hybrid Transformer Demucs) | Meta Research (`facebookresearch/demucs`) | MIT License | Yes (Permissive) | Default 4-stem (`drums`, `bass`, `other`, `vocals`) model used in Stage A. Pretrained weights are released under the MIT license in the official `demucs` repository. |
| `htdemucs_ft` / `mdx_extra` (optional config) | Meta Research (`facebookresearch/demucs`) | MIT License | Yes (Permissive) | Optional Demucs variants selectable via `config["separation"]["model"]`. |

---

# Stage B (`beat_tracker`) Licenses & Commercial Usability

| Component | Version / Source | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **beat-this** (`CPJKU/beat_this`) | `1.1.0` (`b95c8ab`) | **MIT License** | Yes | Permissive; pretrained `final0.ckpt` checkpoint distributed with the CPJKU Beat This! repository. |
| **rotary-embedding-torch** | `0.9.2` | **MIT License** | Yes | Dependency of `beat-this`. |
| **librosa** | `0.11.0` | **ISC License** | Yes | Permissive (equivalent to simplified BSD); used as fallback backend and audio loader fallback. |
| **soundfile** | `0.14.0` | **BSD-3-Clause** | Yes | Wraps `libsndfile` (LGPL-2.1, dynamically linked). |
| **soxr** | `1.2.0` | **LGPL-2.1-or-later** | Yes (dynamic linking) | Resampling dependency of `beat-this` and `librosa`. |
| **scipy** | `1.17.1` | **BSD-3-Clause** | Yes | Dependency of `librosa`. |
| **numba** | `0.68.1` | **BSD-2-Clause** | Yes | Dependency of `librosa`. |
| **PyTorch / torchaudio** | `2.15.0+cpu` / `2.11.1+cpu` | **BSD-3-Clause** | Yes | Shared runtime dependency. |

> Note: `madmom` (`0.16.1`, which carries a non-commercial/academic-restricted license on its models/components and fails to build on Python 3.11 / NumPy 2.x) is **not** installed or used.

---

# Licenses — Stage C: Drum Transcriber (`src/transcriber`)

## Python Libraries

| Package | Version | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `torch` | 2.15.0+cpu | BSD-3-Clause | Yes | PyTorch inference runtime |
| `librosa` | 0.11.0 | ISC | Yes | Audio resampling, STFT, framing |
| `soundfile` | 0.14.0 | BSD-3-Clause | Yes | WAV/FLAC audio I/O (wraps `libsndfile`, LGPL-2.1 dynamically linked) |
| `scipy` | 1.17.1 | BSD-3-Clause | Yes | Signal processing (`find_peaks`) |
| `numpy` | 2.4.6 | BSD-3-Clause | Yes | Numerical array operations |
| `pretty_midi` | 0.2.11.post0 | MIT | Yes | Transitive dependency of `adtof-pytorch` |
| `mir_eval` | 0.8.2 | MIT | Yes | Used for onset F1 benchmarking |
| `pydantic` | 2.14.4 | MIT | Yes | Contract schema validation (`DrumEvent`, `DrumEventList`) |
| `adtof-pytorch` | 0.1.0 | No explicit LICENSE file in repo (ports `MZehren/ADTOF` weights) | See Model Weights below | PyTorch port of ADTOF Frame_RNN (`xavriley/ADTOF-pytorch`) |

## Pretrained Model Weights

| Model | Upstream Source | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **ADTOF Frame_RNN (`adtof_frame_rnn_pytorch_weights.pth`)** | `MZehren/ADTOF` (via `xavriley/ADTOF-pytorch`) | **CC BY-NC-SA 4.0** (Attribution-NonCommercial-ShareAlike 4.0 International) | **No** (Non-Commercial) | Upstream `MZehren/ADTOF` repository is licensed under CC BY-NC-SA 4.0. For commercial deployment, either obtain a commercial license from the ADTOF authors, train a custom model on permissively licensed data, or set `transcription.model: "hybrid_dsp"` (pure permissive BSD/ISC DSP fallback). |
| **`hybrid_dsp` (in-house DSP)** | `src/transcriber/hybrid_dsp_backend.py` | Project license (BSD/ISC/MIT deps only) | Yes | Zero pretrained weights; uses `librosa`, `scipy`, `numpy`. |

---

# Engraver Stage (`src/engraver/`) Licenses

| Dependency | Version | License | Usage |
| :--- | :--- | :--- | :--- |
| **GNU LilyPond** | 2.24.4 | GPL-3.0-or-later | External CLI binary (`~/.local/lilypond/bin/lilypond`) invoked as a subprocess to compile `.ly` files into `score.pdf`. |
| **mido** | 1.3.3 | MIT | Standard MIDI File (`.mid`) generation on GM percussion channel 10. |
| **pydantic** | 2.14.4 | MIT | Data model validation (`QuantizedScore`, `EngravedOutputs`, `BeatGrid`, `DrumEventList`). |
| **pyyaml** | 6.0.4 | MIT | Configuration loading (`config/default.yaml`). |
| **Python stdlib (`xml.etree.ElementTree`, `fractions`, `subprocess`)** | 3.11.18 | PSF-2.0 | MusicXML 3.1 generation, exact rational rhythmic duration math, and CLI invocation. |

---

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

---

# Frontend Third-Party Licenses (`frontend/`)

All frontend packages are open-source and compatible with commercial and non-commercial distribution.

## Runtime Dependencies

| Package | Version | License | Purpose |
| :--- | :--- | :--- | :--- |
| `next` | `^15.1.6` | MIT | React framework (App Router, SSR/static build) |
| `react` | `^19.0.0` | MIT | UI component runtime |
| `react-dom` | `^19.0.0` | MIT | React DOM renderer |
| `pdfjs-dist` | `^4.10.38` | Apache-2.0 | Client-side PDF score preview & page rendering |
| `lucide-react` | `^0.469.0` | ISC | Studio UI iconography |

## Build & Test Dependencies (Dev-Only)

| Package | Version | License | Purpose |
| :--- | :--- | :--- | :--- |
| `tailwindcss` | `^4.0.0` | MIT | Utility-first CSS styling |
| `@tailwindcss/postcss` | `^4.0.0` | MIT | PostCSS plugin for Tailwind CSS v4 |
| `typescript` | `^5.7.3` | Apache-2.0 | Static type checking |
| `vitest` | `^3.0.4` | MIT | Unit and component test runner |
| `@vitejs/plugin-react` | `^4.3.4` | MIT | React JSX transform for Vitest |
| `@testing-library/react` | `^16.2.0` | MIT | React component testing utilities |
| `@testing-library/jest-dom` | `^6.6.3` | MIT | DOM assertion matchers |
| `@testing-library/user-event` | `^14.6.1` | MIT | User interaction simulation in tests |
| `jsdom` | `^26.0.0` | MIT | Browser DOM environment for Vitest |
| `@types/node`, `@types/react`, `@types/react-dom` | — | MIT | TypeScript type definitions |

---

# Evaluation & Dataset Generation Licenses (`eval`)

All dependencies and assets used by `eval/` (`eval/generate_dataset.py`, `eval/run_eval.py`, `eval/e2e/`) are permissive and compatible with commercial use:

| Component / Package | Version (installed) | License | Commercial Use | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| `mir_eval` | 0.8.2 | MIT | Yes | Onset F1 evaluation (`mir_eval.onset.f_measure`) |
| `mido` | 1.3.3 | MIT | Yes | Standard MIDI file generation for synthetic dataset |
| `pretty_midi` | 0.2.11.post0 | MIT | Yes | MIDI utilities / compatibility |
| `playwright` | 1.65.2 | Apache-2.0 | Yes | Browser E2E test automation (`eval/e2e/test_e2e.py`) |
| `numpy` | - | BSD-3-Clause | Yes | DSP synthesis and array math |
| `scipy` | - | BSD-3-Clause | Yes | Butterworth filtering for drum/accompaniment synthesis |
| `soundfile` | - | BSD-3-Clause | Yes | 44.1 kHz PCM_16 WAV file writing/reading |
| `pydantic` | - | MIT | Yes | Ground-truth `DrumEventList`, `BeatGrid`, `QuantizedScore` validation |
| `pyyaml` | - | MIT | Yes | Loading `config/default.yaml` |
| `pytest` | - | MIT | Yes | Running `eval/tests/` and `eval/e2e/` |
| Synthetic Audio Kit | N/A (in-repo) | Project License | Yes | Original pure-Python DSP drum & accompaniment synthesis (no external SoundFonts) |

---

# Infrastructure & Base Image Licenses

This document lists the container base images, system packages, and infrastructure tools configured by `infra/`, `docker-compose.yml`, and `Makefile`.

## Container Base Images

| Image | Upstream Project | License | Notes |
| :--- | :--- | :--- | :--- |
| `python:3.11-slim-bookworm` | Python & Debian 12 (Bookworm) | PSF-2.0 (Python) + Debian DFSG-free packages | Official Docker Python image. Contains minimal Debian userspace. |
| `node:22-bookworm-slim` | Node.js & Debian 12 (Bookworm) | MIT (Node.js) + Debian DFSG-free packages | Official Docker Node.js image for Next.js build and runtime. |
| `redis:7-alpine` | Redis & Alpine Linux | RSALv2 / SSPLv1 (Redis 7.4+) or BSD-3-Clause (Redis <=7.2); MIT/GPL (Alpine) | Note: Redis 7.4+ uses dual RSALv2/SSPLv1 licensing; review if offering as a managed SaaS. Pinning `redis:7.2-alpine` or replacing with Valkey (BSD-3-Clause) is an option for strict OSI compliance. |

## System Packages Installed in Dockerfiles

| Package | Where Installed | License | How Used |
| :--- | :--- | :--- | :--- |
| `lilypond` | `Dockerfile.api`, `Dockerfile.worker` | GPL-3.0-or-later | Invoked as an external CLI subprocess (`lilypond`) to compile `.ly` files into `.pdf`; not linked into Python code. |
| `ffmpeg` | `Dockerfile.api`, `Dockerfile.worker` | LGPL-2.1-or-later / GPL-2.0-or-later (Debian build) | Invoked as an external CLI/decoder for audio format conversion. |
| `libsndfile1` | `Dockerfile.api`, `Dockerfile.worker` | LGPL-2.1-or-later | Shared library used by `soundfile` for WAV/FLAC I/O. |
| `curl` | `Dockerfile.api`, `Dockerfile.worker` | curl License (MIT-like) | Used for container `HEALTHCHECK` probes. |
| `git` | `Dockerfile.worker` | GPL-2.0-only | Build/runtime utility for optional VCS-hosted packages. |

## Build & Orchestration Tooling

| Tool / Spec | License | Notes |
| :--- | :--- | :--- |
| `docker/dockerfile:1` | Apache-2.0 | BuildKit Dockerfile frontend syntax. |
| Docker Compose (`docker-compose.yml`, `infra/docker-compose.gpu.yml`) | Apache-2.0 (Compose Spec / CLI) | Service orchestration configuration. |
| GNU Make (`Makefile`) | GPL-3.0-or-later (tool itself) | Developer task runner; `Makefile` itself is project-owned. |

---

# Licenses — Phase 2 Training Pipeline (`src/training`)

This document tracks all Python libraries, source datasets, and trained model artifacts used or produced by `src/training/`.

## Python Libraries

| Package | Version (`.venv`) | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `torch` | 2.15.0+cpu | BSD-3-Clause | Yes (Permissive) | Neural network training, CUDA AMP, checkpointing |
| `torchaudio` | 2.11.1+cpu | BSD-2-Clause | Yes (Permissive) | Audio utilities / Demucs dependency |
| `librosa` | 0.11.0 | ISC | Yes (Permissive) | Mel spectrogram computation and resampling |
| `soundfile` | 0.14.0 | BSD-3-Clause | Yes (Permissive) | Audio I/O (wraps dynamically linked `libsndfile`, LGPL-2.1) |
| `mido` | 1.3.3 | MIT | Yes (Permissive) | Standard MIDI file parsing |
| `numpy` | 2.4.6 | BSD-3-Clause | Yes (Permissive) | Feature arrays, target tensors, `.npz` caching |
| `scipy` | 1.17.1 | BSD-3-Clause | Yes (Permissive) | Signal/numerical utilities |
| `pyyaml` | 6.0.4 | MIT | Yes (Permissive) | Reading `config/default.yaml` and Slakh `metadata.yaml` |
| `requests` | 2.34.2 | Apache-2.0 | Yes (Permissive) | Dataset downloader with resume support |
| `tqdm` | 4.70.1 | MPL-2.0 / MIT | Yes | Progress bars during dataset download |
| `demucs` (`src.separator`) | 4.1.0 | MIT | Yes (Permissive) | `htdemucs` stem separation for artifact-aware caching |

## Supported Training Datasets

| Dataset | Upstream Source | License | Commercial Use | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **E-GMD v1.0.0** | Magenta / Google (`magentadata`) | **CC BY 4.0** | Yes (with attribution) | Expanded Groove MIDI Dataset (~444 hours of electronic kit audio + MIDI). |
| **Slakh2100 FLAC Redux** | Ethereal / Zenodo (`4599666`) | **CC BY 4.0** | Yes (with attribution) | Multi-track synthesized mixes + clean stems + MIDI. |
| **Synthetic Eval (`eval/data/`)** | In-project generator (`eval/`) | Project license | Yes | Used for local CPU smoke training and automated tests. |

## Produced Model Weights

- **`DrumConformerNet` (`conformer_10class.pt`)**: Original architecture written in `src/training/model.py` using only permissively licensed PyTorch primitives (`BSD-3-Clause`). When trained on E-GMD (`CC BY 4.0`), Slakh2100 (`CC BY 4.0`), and/or custom user recordings, the resulting weights avoid ADTOF's `CC BY-NC-SA 4.0` non-commercial restriction (subject to dataset attribution requirements).
