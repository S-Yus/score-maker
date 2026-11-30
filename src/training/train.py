"""Phase 2 10-class Drum Conformer training CLI (`python -m src.training.train`)."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, Subset

from src.training.datasets import DrumTrainingDataset
from src.training.midi_labels import DRUM_CLASSES, NUM_CLASSES
from src.training.model import PRESETS, DrumConformerNet, load_checkpoint, save_checkpoint


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "level": record.levelname,
            "service": "training",
            "job_id": getattr(record, "job_id", ""),
            "stage": getattr(record, "stage", "training"),
            "message": record.getMessage(),
            "extra": getattr(record, "extra_data", {}),
        }
        return json.dumps(payload, ensure_ascii=False)


def _get_logger(level: str = "INFO", log_format: str = "json") -> logging.Logger:
    logger = logging.getLogger("training.train")
    numeric = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(numeric)
        if log_format.lower() == "json":
            handler.setFormatter(_JsonLogFormatter())
        else:
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def resolve_device(device_str: str) -> torch.device:
    normalized = (device_str or "auto").strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda), but no CUDA GPU is available.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{device_str}'. Use auto, cuda, or cpu.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_batch_losses(
    onset_logits: torch.Tensor,
    velocity_pred: torch.Tensor,
    onset_targets: torch.Tensor,
    velocity_targets: torch.Tensor,
    mask: torch.Tensor,
    loss_weights: torch.Tensor,
    pos_weight: float,
    velocity_loss_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked positive-weighted onset BCE + masked SmoothL1 velocity loss."""
    pw = torch.full((onset_logits.size(-1),), float(pos_weight), device=onset_logits.device, dtype=onset_logits.dtype)
    bce_per_elem = F.binary_cross_entropy_with_logits(
        onset_logits,
        onset_targets,
        pos_weight=pw,
        reduction="none",
    )  # (B, T, C)

    valid_mask = mask.unsqueeze(-1).to(dtype=onset_logits.dtype)  # (B, T, 1)
    sample_weights = loss_weights.view(-1, 1, 1).to(dtype=onset_logits.dtype)
    onset_weight_map = valid_mask * sample_weights
    onset_loss = (bce_per_elem * onset_weight_map).sum() / (
        onset_weight_map.sum().clamp(min=1.0) * float(onset_logits.size(-1))
    )

    vel_mask = (onset_targets >= 0.5) & mask.unsqueeze(-1)
    if torch.any(vel_mask):
        vel_l1 = F.smooth_l1_loss(velocity_pred, velocity_targets, reduction="none")
        vel_weight_map = vel_mask.to(dtype=onset_logits.dtype) * sample_weights
        vel_loss = (vel_l1 * vel_weight_map).sum() / vel_weight_map.sum().clamp(min=1.0)
    else:
        vel_loss = onset_loss.new_tensor(0.0)

    total_loss = onset_loss + float(velocity_loss_weight) * vel_loss
    return total_loss, onset_loss.detach(), vel_loss.detach()


def _pick_local_peaks(probs: np.ndarray, threshold: float = 0.35, radius: int = 2) -> np.ndarray:
    """Pick boolean peak mask `(T, C)` via non-maximum suppression over `+/- radius` frames."""
    t_len, n_cls = probs.shape
    peaks = np.zeros_like(probs, dtype=bool)
    if t_len == 0:
        return peaks

    for c in range(n_cls):
        col = probs[:, c]
        cand = np.where(col >= threshold)[0]
        if cand.size == 0:
            continue
        # Greedy highest-first NMS within +/- radius
        order = cand[np.argsort(col[cand])[::-1]]
        suppressed = np.zeros(t_len, dtype=bool)
        for idx in order:
            if suppressed[idx]:
                continue
            peaks[idx, c] = True
            lo = max(0, idx - radius)
            hi = min(t_len, idx + radius + 1)
            suppressed[lo:hi] = True
    return peaks


def evaluate_onset_f1(
    preds_probs: list[np.ndarray],
    targets_list: list[np.ndarray],
    masks_list: list[np.ndarray],
    *,
    threshold: float = 0.35,
    tolerance_frames: int = 5,
) -> dict[str, float]:
    """Compute micro-averaged Precision, Recall, and F1 within `+/- tolerance_frames`."""
    tp = 0
    fp = 0
    fn = 0

    for probs, targets, mask in zip(preds_probs, targets_list, masks_list):
        valid_len = int(np.sum(mask))
        if valid_len <= 0:
            continue
        p = probs[:valid_len]
        g = targets[:valid_len]

        pred_peaks = _pick_local_peaks(p, threshold=threshold, radius=2)
        # Exact ground-truth hit centers have target >= 0.99
        gt_peaks = _pick_local_peaks(g, threshold=0.99, radius=1)

        for c in range(g.shape[1]):
            pred_idx = np.where(pred_peaks[:, c])[0]
            gt_idx = np.where(gt_peaks[:, c])[0]
            if gt_idx.size == 0 and pred_idx.size == 0:
                continue
            if gt_idx.size == 0:
                fp += int(pred_idx.size)
                continue
            if pred_idx.size == 0:
                fn += int(gt_idx.size)
                continue

            matched_gt = set()
            for pi in pred_idx:
                best_gi = None
                best_dist = tolerance_frames + 1
                for gi in gt_idx:
                    if gi in matched_gt:
                        continue
                    dist = abs(int(pi) - int(gi))
                    if dist <= tolerance_frames and dist < best_dist:
                        best_dist = dist
                        best_gi = int(gi)
                if best_gi is not None:
                    matched_gt.add(best_gi)
                    tp += 1
                else:
                    fp += 1
            fn += int(gt_idx.size - len(matched_gt))

    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def _match_peak_indices(
    pred_idx: np.ndarray,
    gt_idx: np.ndarray,
    tolerance_frames: int,
) -> tuple[int, int, int]:
    """Greedy two-pointer matching between sorted 1D frame indices."""
    n_p = int(pred_idx.size)
    n_g = int(gt_idx.size)
    if n_g == 0 and n_p == 0:
        return 0, 0, 0
    if n_g == 0:
        return 0, n_p, 0
    if n_p == 0:
        return 0, 0, n_g

    tp = 0
    i = 0
    j = 0
    while i < n_p and j < n_g:
        diff = int(pred_idx[i]) - int(gt_idx[j])
        if abs(diff) <= tolerance_frames:
            tp += 1
            i += 1
            j += 1
        elif diff < -tolerance_frames:
            i += 1
        else:
            j += 1
    return tp, n_p - tp, n_g - tp


def accumulate_onset_counts_batch(
    probs: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    threshold: float = 0.35,
    tolerance_frames: int = 5,
    peak_radius: int = 2,
) -> tuple[int, int, int]:
    """Vectorized peak detection via `max_pool1d` + streaming `(tp, fp, fn)` counts."""
    probs_t = probs.transpose(1, 2)  # (B, C, T)
    targets_t = targets.transpose(1, 2)  # (B, C, T)
    mask_t = mask.unsqueeze(1)  # (B, 1, T)

    k = peak_radius * 2 + 1
    pooled_p = F.max_pool1d(probs_t, kernel_size=k, stride=1, padding=peak_radius)
    pred_peaks = (probs_t == pooled_p) & (probs_t >= threshold) & mask_t

    pooled_g = F.max_pool1d(targets_t, kernel_size=3, stride=1, padding=1)
    gt_peaks = (targets_t == pooled_g) & (targets_t >= 0.99) & mask_t

    pred_coords = torch.nonzero(pred_peaks, as_tuple=False).cpu().numpy()
    gt_coords = torch.nonzero(gt_peaks, as_tuple=False).cpu().numpy()

    # Group sorted time indices by (batch_idx, class_idx)
    pred_map: dict[tuple[int, int], list[int]] = {}
    for b, c, t in pred_coords:
        pred_map.setdefault((int(b), int(c)), []).append(int(t))

    gt_map: dict[tuple[int, int], list[int]] = {}
    for b, c, t in gt_coords:
        gt_map.setdefault((int(b), int(c)), []).append(int(t))

    tp_total = 0
    fp_total = 0
    fn_total = 0
    for key in set(pred_map.keys()) | set(gt_map.keys()):
        p_arr = np.asarray(pred_map.get(key, ()), dtype=np.int32)
        g_arr = np.asarray(gt_map.get(key, ()), dtype=np.int32)
        tp, fp, fn = _match_peak_indices(p_arr, g_arr, tolerance_frames)
        tp_total += tp
        fp_total += fp
        fn_total += fn

    return tp_total, fp_total, fn_total


def run_training(
    *,
    dataset_dirs: list[Path],
    config: dict[str, Any],
    preset: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    device_str: str = "auto",
    separated_cache_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    resume_path: Path | None = None,
    num_workers: int = 0,
    val_max_samples: int | None = None,
    use_amp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Train DrumConformerNet and save the best checkpoint."""
    app_cfg = config.get("app", {})
    train_cfg = dict(config.get("training", {}))

    resolved_preset = preset or str(train_cfg.get("preset", "base"))
    resolved_epochs = int(epochs if epochs is not None else train_cfg.get("epochs", 30))
    resolved_batch_size = int(batch_size if batch_size is not None else train_cfg.get("batch_size", 8))
    resolved_lr = float(learning_rate if learning_rate is not None else train_cfg.get("learning_rate", 3e-4))
    pos_weight = float(train_cfg.get("pos_weight", 8.0))
    velocity_loss_weight = float(train_cfg.get("velocity_loss_weight", 0.5))
    n_mels = int(train_cfg.get("n_mels", 128))

    out_ckpt_dir = Path(checkpoints_dir or train_cfg.get("checkpoints_dir", "./data/checkpoints"))
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_ckpt_dir / "conformer_10class.pt"
    last_ckpt_path = out_ckpt_dir / "conformer_10class_last.pt"

    logger = _get_logger(
        level=str(app_cfg.get("log_level", "INFO")),
        log_format=str(app_cfg.get("log_format", "json")),
    )
    set_seed(seed)
    device = resolve_device(device_str)
    amp_enabled = bool(use_amp and device.type == "cuda")

    train_ds = DrumTrainingDataset(
        dataset_dirs,
        train_cfg,
        split="train",
        separated_cache_dir=separated_cache_dir,
        seed=seed,
    )
    if len(train_ds) == 0:
        # Fallback when dataset only contains single split or small custom collection
        train_ds = DrumTrainingDataset(
            dataset_dirs,
            train_cfg,
            split="all",
            separated_cache_dir=separated_cache_dir,
            seed=seed,
        )
    if len(train_ds) == 0:
        raise RuntimeError(f"No training samples found in {[str(p) for p in dataset_dirs]}")

    val_ds = DrumTrainingDataset(
        dataset_dirs,
        train_cfg,
        split="val",
        separated_cache_dir=separated_cache_dir,
        seed=seed + 1,
        augment=False,
    )
    if len(val_ds) == 0:
        val_ds = DrumTrainingDataset(
            dataset_dirs,
            train_cfg,
            split="all",
            separated_cache_dir=separated_cache_dir,
            seed=seed + 1,
            augment=False,
        )

    if num_workers > 0:
        train_ds.preload_hits(max_workers=max(1, num_workers))
        val_ds.preload_hits(max_workers=max(1, num_workers))

    val_eval_ds: Dataset[dict[str, Any]] = val_ds
    if val_max_samples is not None and val_max_samples > 0 and len(val_ds) > val_max_samples:
        indices = np.linspace(0, len(val_ds) - 1, num=val_max_samples, dtype=int).tolist()
        val_eval_ds = Subset(val_ds, indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(resolved_batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_eval_ds,
        batch_size=min(resolved_batch_size, len(val_eval_ds)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    start_epoch = 1
    best_val_f1 = -1.0

    if resume_path is not None and resume_path.exists():
        model, payload = load_checkpoint(resume_path, device=device)
        resolved_preset = str(payload.get("preset", resolved_preset))
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_val_f1 = float(payload.get("val_f1", -1.0))
        model.train()
    else:
        model = DrumConformerNet(n_mels=n_mels, n_classes=NUM_CLASSES, preset=resolved_preset).to(device)
        payload = {}

    optimizer = torch.optim.AdamW(model.parameters(), lr=resolved_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, resolved_epochs)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    if payload.get("optimizer_state_dict"):
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if payload.get("scheduler_state_dict"):
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    logger.info(
        "Starting DrumConformerNet training",
        extra={
            "extra_data": {
                "preset": resolved_preset,
                "device": str(device),
                "amp": amp_enabled,
                "train_samples": len(train_ds),
                "val_samples": len(val_eval_ds),
                "epochs": resolved_epochs,
                "batch_size": resolved_batch_size,
                "best_checkpoint": str(best_ckpt_path),
            }
        },
    )

    history: list[dict[str, float]] = []
    final_epoch = start_epoch - 1

    for epoch in range(start_epoch, start_epoch + resolved_epochs):
        final_epoch = epoch
        model.train()
        total_train_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            mel = batch["mel"].to(device)
            onset_targets = batch["onset_targets"].to(device)
            vel_targets = batch["velocity_targets"].to(device)
            mask = batch["mask"].to(device)
            loss_weights = batch["loss_weight"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                onset_logits, vel_pred = model(mel, key_padding_mask=~mask)
                loss, _, _ = compute_batch_losses(
                    onset_logits,
                    vel_pred,
                    onset_targets,
                    vel_targets,
                    mask,
                    loss_weights,
                    pos_weight=pos_weight,
                    velocity_loss_weight=velocity_loss_weight,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += float(loss.detach().cpu())
            n_batches += 1

        scheduler.step()
        avg_train_loss = total_train_loss / max(1, n_batches)

        # Validation (streaming vectorized F1 to avoid holding full dataset in RAM)
        model.eval()
        total_val_loss = 0.0
        val_batches = 0
        val_tp = 0
        val_fp = 0
        val_fn = 0

        with torch.no_grad():
            for batch in val_loader:
                mel = batch["mel"].to(device)
                onset_targets = batch["onset_targets"].to(device)
                vel_targets = batch["velocity_targets"].to(device)
                mask = batch["mask"].to(device)
                loss_weights = batch["loss_weight"].to(device)

                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    onset_logits, vel_pred = model(mel, key_padding_mask=~mask)
                    v_loss, _, _ = compute_batch_losses(
                        onset_logits,
                        vel_pred,
                        onset_targets,
                        vel_targets,
                        mask,
                        loss_weights,
                        pos_weight=pos_weight,
                        velocity_loss_weight=velocity_loss_weight,
                    )
                total_val_loss += float(v_loss.detach().cpu())
                val_batches += 1

                b_tp, b_fp, b_fn = accumulate_onset_counts_batch(
                    torch.sigmoid(onset_logits),
                    onset_targets,
                    mask,
                )
                val_tp += b_tp
                val_fp += b_fp
                val_fn += b_fn

        avg_val_loss = total_val_loss / max(1, val_batches)
        val_precision = float(val_tp) / float(val_tp + val_fp) if (val_tp + val_fp) > 0 else 0.0
        val_recall = float(val_tp) / float(val_tp + val_fn) if (val_tp + val_fn) > 0 else 0.0
        val_f1 = (
            2.0 * val_precision * val_recall / (val_precision + val_recall)
            if (val_precision + val_recall) > 0
            else 0.0
        )

        epoch_stats = {
            "epoch": float(epoch),
            "train_loss": round(avg_train_loss, 5),
            "val_loss": round(avg_val_loss, 5),
            "val_f1": round(val_f1, 5),
            "val_precision": round(val_precision, 5),
            "val_recall": round(val_recall, 5),
        }
        history.append(epoch_stats)
        logger.info(
            f"Epoch {epoch} complete",
            extra={"extra_data": epoch_stats},
        )

        # Always save best (and ensure at least one checkpoint is written on first epoch)
        if val_f1 >= best_val_f1 or not best_ckpt_path.exists():
            best_val_f1 = max(best_val_f1, val_f1)
            save_checkpoint(
                best_ckpt_path,
                model,
                preset=resolved_preset,
                training_config=train_cfg,
                epoch=epoch,
                val_f1=val_f1,
                optimizer=optimizer,
                scheduler=scheduler,
            )

        save_checkpoint(
            last_ckpt_path,
            model,
            preset=resolved_preset,
            training_config=train_cfg,
            epoch=epoch,
            val_f1=val_f1,
            optimizer=optimizer,
            scheduler=scheduler,
        )

    return {
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "preset": resolved_preset,
        "epochs_completed": len(history),
        "final_epoch": final_epoch,
        "best_val_f1": max(0.0, best_val_f1),
        "instruments": [inst.value for inst in DRUM_CLASSES],
        "history": history,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Phase 2 10-class Drum Conformer")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        action="append",
        dest="dataset_dirs",
        help="Dataset root or manifest.json (can be passed multiple times)",
    )
    parser.add_argument("--separated-cache-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--val-max-samples",
        type=int,
        default=None,
        help="Optional cap on validation chunks evaluated per epoch (evenly spaced)",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    dataset_dirs = args.dataset_dirs or [
        Path(config.get("training", {}).get("datasets_dir", "./data/datasets"))
    ]

    summary = run_training(
        dataset_dirs=dataset_dirs,
        config=config,
        preset=args.preset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device_str=args.device,
        separated_cache_dir=args.separated_cache_dir,
        checkpoints_dir=args.checkpoints_dir,
        resume_path=args.resume,
        num_workers=args.num_workers,
        val_max_samples=args.val_max_samples,
        use_amp=not args.no_amp,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
