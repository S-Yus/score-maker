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
