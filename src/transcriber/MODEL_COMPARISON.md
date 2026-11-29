# Drum Transcription Model Comparison (`src/transcriber`)

## 1. Candidate Approaches Evaluated

| Approach | Architecture / Method | Python 3.11 CPU Support | Dependencies | 10-Class Coverage |
| :--- | :--- | :--- | :--- | :--- |
| **`adtof` (Adopted)** | `adtof-pytorch` Frame_RNN (CNN + 3x BiGRU, pretrained on ADTOF) + spectral 10-class refiner & post-processing | Yes (native PyTorch CPU/CUDA) | `torch`, `librosa`, `pretty_midi`, `soundfile`, `scipy` | Full 10 classes via 5-class neural activations + spectral/decay sub-classification |
| **`hybrid_dsp`** | Multi-band spectral flux onset detection (5 bands) + spectral/decay classifier | Yes (pure NumPy/SciPy/librosa) | `librosa`, `scipy`, `numpy`, `soundfile` | Full 10 classes via rule-based spectral & decay features |
| **`omnizart`** | TensorFlow + `madmom` U-Net drum transcription | No (installation fails on Python 3.11) | `tensorflow`, `madmom==0.16.1`, `Cython` | N/A (build failure) |

### Why `omnizart` Was Excluded
Attempting to resolve `omnizart==0.6.3` in the Python 3.11 `.venv` fails during dependency resolution/build because `omnizart` requires `madmom==0.16.1`, which fails `get_requires_for_build_wheel` with `ModuleNotFoundError: No module named 'Cython'` and relies on legacy TensorFlow/NumPy APIs incompatible with Python 3.11.

---

## 2. Quantitative Benchmark on `eval/data/` (24 Synthetic Tracks)

Evaluated on all 24 isolated drum tracks (`*_drums.wav`, total audio duration **219.27 s**, 44.1 kHz stereo) from `eval/data/manifest.json` using `mir_eval.onset.f_measure` with a ±50 ms tolerance window and `config/default.yaml` post-processing settings (`onset_dedup_window_ms: 35.0`, `crash_kick_coincidence_window_ms: 45.0`).

### Grouped Onset F1 / Precision / Recall

| Instrument Group | Target F1 | `adtof` F1 (P / R) | `hybrid_dsp` F1 (P / R) | Winner |
| :--- | :---: | :---: | :---: | :--- |
| **Kick** (`kick`) | >= 0.85 | **0.9713** (0.9837 / 0.9609) | 0.6568 (0.5056 / 0.9948) | `adtof` (+0.3145) |
| **Snare** (`snare`) | >= 0.85 | **0.9302** (1.0000 / 0.8958) | 0.5926 (0.9405 / 0.5058) | `adtof` (+0.3376) |
| **Hi-Hat** (`hihat_closed`, `hihat_open`, `hihat_pedal`) | >= 0.80 | **0.8352** (0.8309 / 0.8492) | **0.8546** (0.8375 / 0.8887) | Tie / `hybrid_dsp` (+0.0194) |
| **Tom** (`tom_high`, `tom_low`, `tom_floor`) | >= 0.65 | **0.9268** (1.0000 / 0.8667) | 0.0000 (0.0000 / 0.0000) | `adtof` (+0.9268) |
| **Cymbal** (`crash`, `ride`) | >= 0.65 | **0.7690** (0.9091 / 0.7528) | 0.0934 (0.1919 / 0.3120) | `adtof` (+0.6756) |

### Runtime Performance (CPU: AMD Ryzen 9 9950X, no GPU)

| Model | Total Audio (s) | Total Proc Time (s) | Real-Time Factor (RTF) | Extrapolated 3-Min Track Time |
| :--- | :---: | :---: | :---: | :---: |
| **`adtof`** | 219.27 | 3.41 | 0.0156 | ~2.81 s |
| **`hybrid_dsp`** | 219.27 | 0.73 | 0.0033 | ~0.60 s |

---

## 3. Conclusion & Adopted Model

- **Adopted primary model (`transcription.model: "auto"` -> `"adtof"`)**: `adtof-pytorch` Frame_RNN combined with our spectral 10-class refiner (`classify_hihat`, `classify_tom`, `classify_cymbal`), tom snare-bleed suppression, and `postprocess_events`.
- It exceeds every target F1 threshold on the 24-track benchmark (`kick` 0.971, `snare` 0.930, `hihat` 0.835, `tom` 0.927, `cymbal` 0.769) while running ~64x faster than real-time on CPU.
- **`hybrid_dsp`** is retained as a lightweight, zero-neural-weight fallback when `transcription.model: "hybrid_dsp"` is explicitly configured or `adtof_pytorch` is unavailable.
