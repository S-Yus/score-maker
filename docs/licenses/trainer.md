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
