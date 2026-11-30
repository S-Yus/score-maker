"""CLI to pre-separate mixed audio into Demucs drum stems for artifact-aware training."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from src.separator import separate_drums
from src.training.datasets import DrumTrackRecord, discover_dataset_records, sanitize_track_id
from src.training.features import load_audio_mono

SUPPORTED_BACKING_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def _get_logger(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("training.prepare_stems")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def _mix_with_backing(
    drum_path: Path,
    backing_files: list[Path],
    out_mix_path: Path,
    sample_rate: int,
    snr_db_range: tuple[float, float],
    rng: random.Random,
) -> Path:
    drums, _ = load_audio_mono(drum_path, target_sr=sample_rate)
    backing_path = rng.choice(backing_files)
    backing, _ = load_audio_mono(backing_path, target_sr=sample_rate)

    if backing.size == 0:
        sf.write(str(out_mix_path), drums, sample_rate, subtype="PCM_16")
        return out_mix_path

    if backing.size < drums.size:
        reps = int(np.ceil(drums.size / max(1, backing.size)))
        backing = np.tile(backing, reps)[: drums.size]
    elif backing.size > drums.size:
        start = rng.randint(0, backing.size - drums.size)
        backing = backing[start : start + drums.size]

    drum_rms = float(np.sqrt(np.mean(drums ** 2))) + 1e-6
    back_rms = float(np.sqrt(np.mean(backing ** 2))) + 1e-6
    snr_db = rng.uniform(snr_db_range[0], snr_db_range[1])
    target_back_rms = drum_rms / (10.0 ** (snr_db / 20.0))
    scaled_back = backing * (target_back_rms / back_rms)

    mix = drums + scaled_back
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix = mix * (0.98 / peak)

    sf.write(str(out_mix_path), mix.astype(np.float32), sample_rate, subtype="PCM_16")
    return out_mix_path


def prepare_stems_for_datasets(
    dataset_paths: list[Path],
    config: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    backing_dir: Path | None = None,
    overwrite: bool = False,
    save_npz: bool = False,
    max_tracks: int | None = None,
    snr_db_range: tuple[float, float] = (0.0, 10.0),
    seed: int = 42,
) -> dict[str, int]:
    """Run Stage A (`htdemucs`) on mixed tracks and cache 44.1 kHz stems."""
    logger = _get_logger(str(config.get("app", {}).get("log_level", "INFO")))
    train_cfg = config.get("training", {})
    sep_cfg = dict(config.get("separation", {}))
    target_sr = int(train_cfg.get("sample_rate", sep_cfg.get("sample_rate", 44100)))
    sep_cfg["sample_rate"] = target_sr
    run_cfg = dict(config)
    run_cfg["separation"] = sep_cfg

    out_cache_dir = Path(cache_dir or train_cfg.get("separated_cache_dir", "./data/separated_cache"))
    out_cache_dir.mkdir(parents=True, exist_ok=True)

    backing_files: list[Path] = []
    if backing_dir is not None and backing_dir.exists():
        backing_files = sorted(
            p for p in backing_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_BACKING_EXTS
        )

    records: list[DrumTrackRecord] = []
    for ds_path in dataset_paths:
        if ds_path.exists():
            records.extend(discover_dataset_records(ds_path, separated_cache_dir=None, prefer_mix=True))

    if max_tracks is not None and max_tracks > 0:
        records = records[:max_tracks]

    rng = random.Random(seed)
    stats = {"total": len(records), "processed": 0, "skipped": 0, "failed": 0}

    with tempfile.TemporaryDirectory(prefix="dsm_prepare_stems_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, rec in enumerate(records, start=1):
            safe_id = sanitize_track_id(rec.track_id)
            stem_wav = out_cache_dir / f"{safe_id}.wav"
            stem_npz = out_cache_dir / f"{safe_id}.npz"
            sidecar_json = out_cache_dir / f"{safe_id}.json"

            already_cached = stem_wav.exists() and (not save_npz or stem_npz.exists()) and sidecar_json.exists()
            if already_cached and not overwrite:
                stats["skipped"] += 1
                continue

            source_audio = rec.mix_audio_path or rec.audio_path
            try:
                if rec.mix_audio_path is None and backing_files:
                    tmp_mix = tmp_root / f"{safe_id}_mix.wav"
                    source_audio = _mix_with_backing(
                        rec.audio_path, backing_files, tmp_mix, target_sr, snr_db_range, rng
                    )

                logger.info(f"[{idx}/{len(records)}] Separating {rec.track_id} from {source_audio.name}")
                separate_drums(source_audio, stem_wav, run_cfg)

                # Ensure cached stem is normalized to target_sr
                audio_mono, sr = load_audio_mono(stem_wav, target_sr=target_sr)
                if save_npz:
                    np.savez_compressed(
                        str(stem_npz),
                        audio=audio_mono.astype(np.float32),
                        sample_rate=np.int32(sr),
                        track_id=rec.track_id,
                    )

                sidecar_payload = {
                    "track_id": rec.track_id,
                    "source_audio": str(source_audio),
                    "label_path": str(rec.label_path),
                    "label_kind": rec.label_kind,
                    "split": rec.split,
                    "dataset_kind": rec.dataset_kind,
                    "loss_weight": rec.loss_weight,
                    "alignment_offset_sec": rec.alignment_offset_sec,
                    "sample_rate": sr,
                    "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                sidecar_json.write_text(json.dumps(sidecar_payload, indent=2), encoding="utf-8")
                stats["processed"] += 1
            except Exception as exc:
                logger.error(f"Failed to separate {rec.track_id}: {exc}")
                stats["failed"] += 1

    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run htdemucs separation to cache artifact-aware 44.1 kHz training stems"
    )
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        action="append",
        dest="dataset_dirs",
        help="Dataset directory or manifest.json (can pass multiple times)",
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override separated_cache_dir")
    parser.add_argument(
        "--backing-dir",
        type=Path,
        default=None,
        help="Optional directory of backing tracks to mix with drum-only tracks (e.g. E-GMD)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-separate even if cached")
    parser.add_argument("--save-npz", action="store_true", help="Also write compressed .npz audio cache")
    parser.add_argument("--max-tracks", type=int, default=None, help="Limit number of tracks processed")
    parser.add_argument("--device", type=str, default=None, help="Override separation.device (auto|cuda|cpu)")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    if args.device:
        config.setdefault("separation", {})["device"] = args.device

    dataset_dirs = args.dataset_dirs or [
        Path(config.get("training", {}).get("datasets_dir", "./data/datasets"))
    ]

    stats = prepare_stems_for_datasets(
        dataset_paths=dataset_dirs,
        config=config,
        cache_dir=args.cache_dir,
        backing_dir=args.backing_dir,
        overwrite=args.overwrite,
        save_npz=args.save_npz,
        max_tracks=args.max_tracks,
    )
    print(json.dumps(stats))
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
