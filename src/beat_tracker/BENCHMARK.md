# Stage B Beat Tracker Benchmark (`beat_tracker`)

## 1. Candidate Backends Evaluated (Python 3.11, CPU)

| Backend | Package / Source | Installability (Python 3.11 + NumPy 2.4.6 + CPU) | Native Downbeat Support | Selected |
| :--- | :--- | :--- | :--- | :--- |
| **Beat This!** (`beat_this==1.1.0`) | `git+https://github.com/CPJKU/beat_this.git` (`final0.ckpt`) | Installs cleanly via `uv pip install` | Yes (framewise beat + downbeat transformer) | **Primary (`auto`)** |
| **librosa** (`librosa==0.11.0`) | PyPI `librosa` | Installs cleanly via `uv pip install` | No (beats + global tempo only; downbeats require heuristic) | **Fallback** |
| **madmom** (`madmom==0.16.1`) | PyPI `madmom` | **Failed to build**: `ModuleNotFoundError: No module named 'Cython'` during `get_requires_for_build_wheel`, plus known Python 3.10+ / NumPy 2.x incompatibilities (`np.float`, `np.int`, `collections.MutableSequence`) | Yes (DBN) | Rejected |

## 2. Quantitative Benchmark on `eval/data/` (24 Synthetic Tracks)

Evaluated using `estimate_beat_grid()` on all 24 tracks in `eval/data/manifest.json` (covering 8-beat, 16-beat, shuffle/triplet, fills, ghost notes, BPM 70–180, time signatures `4/4`, `3/4`, `6/8`, and tempo drift) on both isolated drum stems (`_drums.wav`) and full-mix tracks (`_mix.wav`) on CPU:

| Backend | Input | BPM ±2% (strict) | BPM ±2% (octave-flex) | Time Signature Acc | Beat F1 (±70 ms) | Downbeat F1 (±70 ms) | Mean Runtime / Track |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Beat This!** | `_drums.wav` | 19/24 (79.2%) | 21/24 (87.5%) | 21/24 (87.5%) | **0.934** | **0.792** | 0.094 s |
| **Beat This!** | `_mix.wav` | **20/24 (83.3%)** | **22/24 (91.7%)** | **24/24 (100.0%)** | **0.960** | **0.898** | 0.067 s |
| **librosa** | `_drums.wav` | 12/24 (50.0%) | 15/24 (62.5%) | 20/24 (83.3%) | 0.775 | 0.216 | 0.069 s |
| **librosa** | `_mix.wav` | 13/24 (54.2%) | 16/24 (66.7%) | 20/24 (83.3%) | 0.918 | 0.347 | 0.010 s |

### Key Observations
- **Beat accuracy & downbeats**: `Beat This!` achieves **0.960 Beat F1** and **0.898 Downbeat F1** on full mixes (and **0.934 Beat F1** / **0.792 Downbeat F1** on isolated drums), substantially outperforming `librosa` on both BPM accuracy (83.3% vs 54.2% strict) and downbeat alignment (0.898 vs 0.347).
- **Time signature inference**: With mode-based beats-per-downbeat-interval inference and phase-aligned downbeat regularization (`src/beat_tracker/grid.py`), `Beat This!` achieves **24/24 (100%)** time-signature accuracy on `_mix.wav`.
- **CPU latency**: `Beat This!` averages **< 0.10 s** per ~15 s track on CPU (well within the 3-minute track budget).
- **Decision**: `config["beat_tracking"]["backend"] = "auto"` selects `beat_this` as the primary backend and retains `librosa` as a zero-checkpoint fallback.
