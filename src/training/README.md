# Phase 2: Artifact-Aware 10-Class Drum Conformer Training Guide

This directory implements the end-to-end training pipeline for Drum Score Maker's native 10-class Conformer drum transcription model (`DrumConformerNet`). Unlike clean-stem-only models, it supports **artifact-aware training** on `htdemucs`-separated drum stems so the model learns to ignore Demucs bleed/warbling and accurately detect all 10 `DrumInstrument` classes:

`kick`, `snare`, `hihat_closed`, `hihat_open`, `hihat_pedal`, `tom_high`, `tom_low`, `tom_floor`, `crash`, `ride`.

---

## 1. Module Overview

- `src/training/midi_labels.py` — GM MIDI note -> 10-class `DrumInstrument` mapping and frame-level onset (Gaussian/triangular smoothed) + velocity `[0, 1]` targets.
- `src/training/features.py` — `compute_log_mel()` producing `(T, 128)` float32 normalized log-mel spectrograms (`44.1 kHz`, `hop_length=441`, `100 fps`, `n_fft=2048`, `20 Hz – 16 kHz`).
- `src/training/model.py` — `DrumConformerNet` (`tiny`, `base`, `large` presets) with Conv2d residual stem, Conformer blocks, BiGRU, and dual onset/velocity heads + `save_checkpoint` / `load_checkpoint`.
- `src/training/datasets.py` — Unified `DrumTrainingDataset` supporting E-GMD, Slakh2100, custom/real-song `manifest.json` / `meta.json`, `eval/data`, and automatic `separated_cache_dir` stem preference.
- `src/training/scripts/download_datasets.py` — Resumable E-GMD & Slakh2100 downloader + disk/URL preflight checker.
- `src/training/prepare_stems.py` — Runs `src.separator.separate_drums` (`htdemucs`) on mixed tracks (Slakh2100 mixes, custom mixes, or E-GMD drums mixed with backing tracks) and caches 44.1 kHz stems.
- `src/training/train.py` — Training CLI with CUDA AMP mixed precision, CPU fallback, AdamW + CosineAnnealingLR, onset F1 validation, `--resume`, and checkpoint export.

---

## 2. Local CPU Smoke Test

Before renting a GPU, verify the pipeline locally on `eval/data/`:

```bash
# Quick 2-epoch tiny Conformer smoke test (~15-30s on CPU)
make train-smoke
# Or explicitly to a test checkpoint directory:
.venv/bin/python -m src.training.train \
  --dataset-dir eval/data \
  --preset tiny \
  --epochs 2 \
  --batch-size 4 \
  --device cpu \
  --checkpoints-dir /tmp/dsm_smoke_ckpt
```

Check dataset URLs and local disk space (safe offline):

```bash
.venv/bin/python -m src.training.scripts.download_datasets --dataset all --check-only
```

---

## 3. Full GPU Training on RunPod / Vast.ai

### Recommended GPU Machine
- **GPU**: 1x RTX 4090 (24 GB VRAM) or A100 (40/80 GB) — `base` preset trains comfortably in `batch_size=16..32` with AMP (`~4-8 GB` VRAM).
- **Disk**: At least **500 GB** SSD/NVMe if downloading and extracting both E-GMD (~90 GiB archive) and Slakh2100 FLAC Redux (~97 GiB archive), or **250 GB** for E-GMD alone.
- **Image**: PyTorch 2.x + CUDA 12.x (`runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` or similar).

### Step A: Clone & Install Dependencies

```bash
git clone <your-repo-url> drum-score-maker
cd drum-score-maker
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install librosa soundfile mido pyyaml scipy numpy tqdm requests pydantic demucs mir_eval
```

### Step B: Download Datasets

```bash
# Check space & URLs first
python -m src.training.scripts.download_datasets --dataset all --check-only

# Download E-GMD (~90 GiB zip archive, CC BY 4.0)
python -m src.training.scripts.download_datasets --dataset egmd --output-dir ./data/datasets

# Optional (recommended for mix/artifact realism): Slakh2100 (~97 GiB tar.gz archive, CC BY 4.0)
python -m src.training.scripts.download_datasets --dataset slakh --output-dir ./data/datasets
```

### Step C: Pre-Separate Stems with `htdemucs` (Artifact-Aware Cache)

Running `htdemucs` once beforehand avoids re-separating during training epochs and teaches the Conformer to handle real Demucs artifacts:

```bash
# Separate Slakh2100 mixes (and/or custom mixes) into ./data/separated_cache
python -m src.training.prepare_stems \
  --dataset-dir ./data/datasets/slakh2100_flac_redux \
  --cache-dir ./data/separated_cache \
  --device cuda

# Optional: mix E-GMD clean drums with non-drum backing stems and separate via htdemucs
python -m src.training.prepare_stems \
  --dataset-dir ./data/datasets/e-gmd-v1.0.0 \
  --backing-dir ./data/datasets/backing_stems \
  --cache-dir ./data/separated_cache \
  --device cuda
```

Already-cached stems are automatically skipped if interrupted and restarted.

### Step D: Train `DrumConformerNet`

```bash
# Train base preset (192d, 4 layers, 4 heads) with CUDA AMP
python -m src.training.train \
  --dataset-dir ./data/datasets/e-gmd-v1.0.0 \
  --dataset-dir ./data/datasets/slakh2100_flac_redux \
  --separated-cache-dir ./data/separated_cache \
  --checkpoints-dir ./data/checkpoints \
  --preset base \
  --epochs 30 \
  --batch-size 16 \
  --lr 0.0003 \
  --device cuda \
  --num-workers 4
```

To resume from an interrupted run:

```bash
python -m src.training.train \
  --dataset-dir ./data/datasets/e-gmd-v1.0.0 \
  --dataset-dir ./data/datasets/slakh2100_flac_redux \
  --separated-cache-dir ./data/separated_cache \
  --checkpoints-dir ./data/checkpoints \
  --resume ./data/checkpoints/conformer_10class_last.pt \
  --epochs 30 \
  --device cuda
```

To fine-tune on custom real songs (`data/real_eval` or your own labeled tracks):

```bash
python -m src.training.train \
  --dataset-dir ./data/real_eval \
  --resume ./data/checkpoints/conformer_10class.pt \
  --epochs 15 \
  --batch-size 8 \
  --lr 0.0001 \
  --device cuda
```

---

## 4. Deploy Checkpoint Back to Local Project

Copy the best checkpoint from your GPU instance to `data/checkpoints/conformer_10class.pt` on your local machine (e.g. `yusei-lab/data/checkpoints/conformer_10class.pt`):

```bash
scp -P <PORT> root@<GPU_HOST>:/workspace/drum-score-maker/data/checkpoints/conformer_10class.pt \
  ./data/checkpoints/conformer_10class.pt
```

Once `data/checkpoints/conformer_10class.pt` exists, Stage C (`transcription.model: "auto"` in `config/default.yaml`) automatically uses the 10-class Conformer backend! You can benchmark it directly against `adtof` using:

```bash
.venv/bin/python -m eval.run_eval --model conformer_10class
.venv/bin/python -m eval.run_eval --manifest data/real_eval/manifest.json --model conformer_10class --output eval/results/real_eval.md
```
