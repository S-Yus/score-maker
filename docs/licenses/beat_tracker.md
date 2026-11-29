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
