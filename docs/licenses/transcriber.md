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
