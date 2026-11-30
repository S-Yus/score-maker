"""Unified Phase 2 dataset loader for E-GMD, Slakh2100, custom/real-song, and eval data."""

from __future__ import annotations

import csv
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf
import torch
import yaml
from torch.utils.data import Dataset

from src.training.features import compute_log_mel, load_audio_mono
from src.training.midi_labels import (
    NUM_CLASSES,
    ParsedDrumHit,
    events_to_targets,
    hits_to_targets,
    parse_drum_midi,
)

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
MIDI_EXTS = {".mid", ".midi"}


@dataclass
class DrumTrackRecord:
    """Discovered dataset item pointing to audio and ground-truth labels."""

    track_id: str
    audio_path: Path
    label_path: Path
    label_kind: Literal["midi", "events_json"]
    split: Literal["train", "val", "test"] = "train"
    dataset_kind: str = "custom"
    loss_weight: float = 1.0
    alignment_offset_sec: float = 0.0
    duration_sec: float | None = None
    mix_audio_path: Path | None = None
    is_separated_stem: bool = False


def sanitize_track_id(track_id: str) -> str:
    """Convert arbitrary track IDs into filesystem-safe cache filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", track_id.strip())
    return cleaned.strip("._") or "track"


def _normalize_split(raw: str | None, default: Literal["train", "val", "test"] = "train") -> Literal["train", "val", "test"]:
    val = (raw or "").strip().lower()
    if val in {"train", "tr"}:
        return "train"
    if val in {"val", "valid", "validation", "dev"}:
        return "val"
    if val in {"test", "eval"}:
        return "test"
    return default


def _probe_duration_sec(audio_path: Path) -> float | None:
    try:
        info = sf.info(str(audio_path))
        if info.samplerate > 0 and info.frames > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    return None


def _resolve_cached_stem(
    track_id: str,
    separated_cache_dir: Path | None,
) -> Path | None:
    if separated_cache_dir is None or not separated_cache_dir.exists():
        return None
    safe = sanitize_track_id(track_id)
    for ext in (".npz", ".wav", ".flac"):
        candidate = separated_cache_dir / f"{safe}{ext}"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _discover_egmd(root: Path) -> list[DrumTrackRecord]:
    records: list[DrumTrackRecord] = []
    csv_candidates = [root / "e-gmd-v1.0.0.csv", *sorted(root.glob("*.csv"))]
    csv_path = next((p for p in csv_candidates if p.exists() and p.is_file()), None)

    if csv_path is not None:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                audio_rel = (row.get("audio_filename") or "").strip()
                midi_rel = (row.get("midi_filename") or "").strip()
                if not audio_rel or not midi_rel:
                    continue
                audio_path = root / audio_rel
                midi_path = root / midi_rel
                if not audio_path.exists() or not midi_path.exists():
                    continue
                track_id = (row.get("id") or f"egmd_{idx:05d}").strip()
                split = _normalize_split(row.get("split"), "train")
                dur = None
                if row.get("duration"):
                    try:
                        dur = float(row["duration"])
                    except ValueError:
                        dur = None
                records.append(
                    DrumTrackRecord(
                        track_id=f"egmd_{track_id}",
                        audio_path=audio_path,
                        label_path=midi_path,
                        label_kind="midi",
                        split=split,
                        dataset_kind="egmd",
                        duration_sec=dur,
                    )
                )
        if records:
            return records

    # Fallback: recursive scan for .wav + .midi/.mid pairs
    for audio_path in sorted(root.rglob("*.wav")):
        midi_path = next(
            (audio_path.with_suffix(ext) for ext in (".midi", ".mid") if audio_path.with_suffix(ext).exists()),
            None,
        )
        if midi_path is None:
            continue
        rel_id = audio_path.relative_to(root).with_suffix("").as_posix().replace("/", "_")
        split: Literal["train", "val", "test"] = "val" if (len(records) % 10 == 9) else "train"
        records.append(
            DrumTrackRecord(
                track_id=f"egmd_{rel_id}",
                audio_path=audio_path,
                label_path=midi_path,
                label_kind="midi",
                split=split,
                dataset_kind="egmd",
                duration_sec=_probe_duration_sec(audio_path),
            )
        )
    return records


def _find_slakh_drum_midi(track_dir: Path) -> tuple[Path | None, Path | None]:
    """Return `(drum_midi_path, clean_drum_stem_path)` for a Slakh2100 TrackXXXXX dir."""
    meta_path = track_dir / "metadata.yaml"
    midi_dir = track_dir / "MIDI"
    stems_dir = track_dir / "stems"

    if meta_path.exists():
        try:
            meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
            stems = meta.get("stems") or {}
            for stem_id, stem_info in stems.items():
                if not isinstance(stem_info, dict):
                    continue
                is_drum = bool(stem_info.get("is_drum", False)) or (
                    str(stem_info.get("inst_class", "")).strip().lower() == "drums"
                )
                if not is_drum:
                    continue
                midi_candidate = midi_dir / f"{stem_id}.mid"
                if not midi_candidate.exists():
                    midi_candidate = midi_dir / f"{stem_id}.midi"
                if midi_candidate.exists():
                    stem_audio = None
                    for ext in (".flac", ".wav"):
                        cand = stems_dir / f"{stem_id}{ext}"
                        if cand.exists():
                            stem_audio = cand
                            break
                    return midi_candidate, stem_audio
        except Exception:
            pass

    for fallback_name in ("all_src.mid", "drums.mid"):
        cand = midi_dir / fallback_name
        if cand.exists():
            return cand, None
    return None, None


def _discover_slakh(root: Path) -> list[DrumTrackRecord]:
    records: list[DrumTrackRecord] = []
    search_roots: list[tuple[Literal["train", "val", "test"], Path]] = []
    for sub, split_name in (("train", "train"), ("validation", "val"), ("val", "val"), ("test", "test")):
        if (root / sub).is_dir():
            search_roots.append((split_name, root / sub))
    if not search_roots:
        search_roots.append(("train", root))

    for split_name, split_dir in search_roots:
        for track_dir in sorted(split_dir.glob("Track*")):
            if not track_dir.is_dir():
                continue
            mix_path = next(
                (track_dir / f"mix{ext}" for ext in (".flac", ".wav", ".mp3") if (track_dir / f"mix{ext}").exists()),
                None,
            )
            drum_midi, clean_stem = _find_slakh_drum_midi(track_dir)
            audio_path = clean_stem or mix_path
            if audio_path is None or drum_midi is None:
                continue
            records.append(
                DrumTrackRecord(
                    track_id=f"slakh_{track_dir.name}",
                    audio_path=audio_path,
                    label_path=drum_midi,
                    label_kind="midi",
                    split=split_name,
                    dataset_kind="slakh2100",
                    duration_sec=_probe_duration_sec(audio_path),
                    mix_audio_path=mix_path,
                )
            )
    return records


def _discover_manifest_json(manifest_path: Path, prefer_mix: bool = False) -> list[DrumTrackRecord]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw.get("tracks", raw) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []

    base_dir = manifest_path.parent
    records: list[DrumTrackRecord] = []
    total = len(entries)
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        track_id = str(entry.get("track_id") or f"track_{idx:04d}").strip()

        # Support eval/data/manifest.json and custom real_eval manifests
        audio_candidates = (
            [entry.get("mix_wav"), entry.get("audio_path"), entry.get("drums_wav")]
            if prefer_mix
            else [entry.get("drums_wav"), entry.get("audio_path"), entry.get("mix_wav")]
        )
        audio_rel = next((str(c) for c in audio_candidates if c), "")
        mix_rel = str(entry.get("mix_wav") or entry.get("mix_path") or "")
        if not audio_rel:
            continue
        audio_path = (base_dir / audio_rel) if not Path(audio_rel).is_absolute() else Path(audio_rel)
        if not audio_path.exists():
            continue

        mix_path = None
        if mix_rel:
            mp = (base_dir / mix_rel) if not Path(mix_rel).is_absolute() else Path(mix_rel)
            if mp.exists():
                mix_path = mp

        label_path: Path | None = None
        label_kind: Literal["midi", "events_json"] = "midi"
        for key, kind in (("midi_path", "midi"), ("midi", "midi"), ("events_json", "events_json")):
            val = entry.get(key)
            if val:
                cand = (base_dir / str(val)) if not Path(str(val)).is_absolute() else Path(str(val))
                if cand.exists():
                    label_path = cand
                    label_kind = kind  # type: ignore[assignment]
                    break
        if label_path is None:
            continue

        if "split" in entry and entry["split"]:
            split = _normalize_split(str(entry["split"]), "train")
        else:
            # Deterministic split when manifest lacks split tags (keeps at least 1 val if >= 2 tracks)
            split = "val" if (total >= 2 and (idx == total - 1 or (total >= 5 and idx % 5 == 4))) else "train"

        dur = float(entry["duration_sec"]) if entry.get("duration_sec") else _probe_duration_sec(audio_path)
        records.append(
            DrumTrackRecord(
                track_id=track_id,
                audio_path=audio_path,
                label_path=label_path,
                label_kind=label_kind,
                split=split,
                dataset_kind="manifest",
                loss_weight=float(entry.get("loss_weight", 1.0)),
                alignment_offset_sec=float(entry.get("alignment_offset_sec", 0.0)),
                duration_sec=dur,
                mix_audio_path=mix_path,
            )
        )
    return records


def _discover_custom_dir(root: Path, prefer_mix: bool = False) -> list[DrumTrackRecord]:
    manifest_json = root / "manifest.json"
    if manifest_json.exists():
        return _discover_manifest_json(manifest_json, prefer_mix=prefer_mix)

    records: list[DrumTrackRecord] = []

    # Check user_dataset meta.json subdirectories
    meta_files = sorted(root.glob("*/meta.json"))
    if meta_files:
        for meta_path in meta_files:
            track_dir = meta_path.parent
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            track_id = str(meta.get("track_id") or track_dir.name).strip()
            audio_file = str(meta.get("audio_file") or "drums_clean.wav").strip()
            midi_file = str(meta.get("midi_file") or "drums.mid").strip()
            audio_path = track_dir / audio_file
            midi_path = track_dir / midi_file
            if not audio_path.exists() or not midi_path.exists():
                continue
            mix_cand = next(
                (track_dir / f"mix{ext}" for ext in (".wav", ".flac", ".mp3") if (track_dir / f"mix{ext}").exists()),
                None,
            )
            records.append(
                DrumTrackRecord(
                    track_id=track_id,
                    audio_path=audio_path,
                    label_path=midi_path,
                    label_kind="midi",
                    split=_normalize_split(meta.get("split"), "train"),
                    dataset_kind="user_meta",
                    loss_weight=float(meta.get("loss_weight", 1.0)),
                    alignment_offset_sec=float(meta.get("alignment_offset_sec", 0.0)),
                    duration_sec=_probe_duration_sec(audio_path),
                    mix_audio_path=mix_cand,
                )
            )
        if records:
            return records

    # Check separated_cache sidecar JSON files
    sidecars = sorted(root.glob("*.json"))
    if sidecars and not manifest_json.exists():
        for sc in sidecars:
            try:
                meta = json.loads(sc.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(meta, dict) or "track_id" not in meta or "label_path" not in meta:
                continue
            stem_path = next(
                (sc.with_suffix(ext) for ext in (".npz", ".wav", ".flac") if sc.with_suffix(ext).exists()),
                None,
            )
            label_path = Path(meta["label_path"])
            if stem_path is None or not label_path.exists():
                continue
            records.append(
                DrumTrackRecord(
                    track_id=str(meta["track_id"]),
                    audio_path=stem_path,
                    label_path=label_path,
                    label_kind=meta.get("label_kind", "midi"),  # type: ignore[arg-type]
                    split=_normalize_split(meta.get("split"), "train"),
                    dataset_kind="separated_cache",
                    loss_weight=float(meta.get("loss_weight", 1.0)),
                    alignment_offset_sec=float(meta.get("alignment_offset_sec", 0.0)),
                    duration_sec=_probe_duration_sec(stem_path),
                    is_separated_stem=True,
                )
            )
        if records:
            return records

    # Generic recursive audio + .mid/.midi/_events.json discovery
    seen_ids: set[str] = set()
    for audio_path in sorted(root.rglob("*")):
        if not audio_path.is_file() or audio_path.suffix.lower() not in AUDIO_EXTS:
            continue
        stem_name = audio_path.stem
        base_stem = re.sub(r"_(drums|mix)$", "", stem_name)
        if prefer_mix and stem_name.endswith("_drums"):
            continue
        if not prefer_mix and stem_name.endswith("_mix") and audio_path.with_name(f"{base_stem}_drums{audio_path.suffix}").exists():
            continue

        label_path: Path | None = None
        label_kind: Literal["midi", "events_json"] = "midi"
        for cand_base in (stem_name, base_stem):
            for ext in (".mid", ".midi"):
                c = audio_path.with_name(f"{cand_base}{ext}")
                if c.exists():
                    label_path = c
                    label_kind = "midi"
                    break
            if label_path is not None:
                break
            ev_cand = audio_path.with_name(f"{cand_base}_events.json")
            if ev_cand.exists():
                label_path = ev_cand
                label_kind = "events_json"
                break

        if label_path is None:
            continue
        track_id = base_stem if base_stem not in seen_ids else audio_path.relative_to(root).with_suffix("").as_posix().replace("/", "_")
        seen_ids.add(track_id)
        split: Literal["train", "val", "test"] = "val" if (len(records) % 5 == 4) else "train"
        records.append(
            DrumTrackRecord(
                track_id=track_id,
                audio_path=audio_path,
                label_path=label_path,
                label_kind=label_kind,
                split=split,
                dataset_kind="custom_pairs",
                duration_sec=_probe_duration_sec(audio_path),
            )
        )
    return records


def discover_dataset_records(
    dataset_path: Path | str,
    *,
    separated_cache_dir: Path | str | None = None,
    prefer_mix: bool = False,
) -> list[DrumTrackRecord]:
    """Discover E-GMD, Slakh2100, or custom/eval tracks under `dataset_path`.

    When `separated_cache_dir` contains a cached `htdemucs`-separated stem for a
    `track_id`, `record.audio_path` is replaced with the cached stem automatically.
    """
    root = Path(dataset_path)
    cache_dir = Path(separated_cache_dir) if separated_cache_dir else None

    if not root.exists():
        raise FileNotFoundError(f"Dataset path not found: {root}")

    records: list[DrumTrackRecord] = []
    if root.is_file() and root.suffix.lower() == ".json":
        records = _discover_manifest_json(root, prefer_mix=prefer_mix)
    else:
        # Check for E-GMD layout (direct or nested e-gmd-v1.0.0/)
        egmd_dir = root if (root / "e-gmd-v1.0.0.csv").exists() else (root / "e-gmd-v1.0.0")
        slakh_dir = root if any(root.glob("**/Track*")) else (root / "slakh2100_flac_redux")

        if egmd_dir.is_dir() and ((egmd_dir / "e-gmd-v1.0.0.csv").exists() or "e-gmd" in root.name.lower()):
            records.extend(_discover_egmd(egmd_dir))
        if (root / "slakh2100_flac_redux").is_dir():
            records.extend(_discover_slakh(root / "slakh2100_flac_redux"))
        elif any((root / s).is_dir() and any((root / s).glob("Track*")) for s in ("train", "validation", "test")) or any(root.glob("Track*")):
            records.extend(_discover_slakh(slakh_dir))

        if not records:
            records = _discover_custom_dir(root, prefer_mix=prefer_mix)

    # Apply Artifact-Aware separated stem cache override when present
    for rec in records:
        cached = _resolve_cached_stem(rec.track_id, cache_dir)
        if cached is not None:
            rec.audio_path = cached
            rec.is_separated_stem = True

    return records


class DrumTrainingDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset returning fixed-length log-mel & 10-class onset/velocity chunks."""

    def __init__(
        self,
        dataset_paths: Path | str | list[Path | str],
        train_cfg: dict[str, Any],
        *,
        split: Literal["train", "val", "test", "all"] = "train",
        separated_cache_dir: Path | str | None = None,
        seed: int = 42,
        augment: bool | None = None,
    ) -> None:
        cfg = train_cfg.get("training", train_cfg) if isinstance(train_cfg, dict) else {}
        self.train_cfg = dict(cfg)
        self.sample_rate = int(cfg.get("sample_rate", 44100))
        self.n_mels = int(cfg.get("n_mels", 128))
        self.hop_length = int(cfg.get("hop_length", 441))
        self.chunk_sec = float(cfg.get("chunk_sec", 8.0))
        self.radius_frames = int(cfg.get("onset_label_radius_frames", 2))
        self.chunk_samples = max(self.hop_length, int(round(self.chunk_sec * self.sample_rate)))
        self.chunk_frames = max(1, int(round(self.chunk_sec * self.sample_rate / self.hop_length)))
        self.split = split
        self.augment = (split == "train") if augment is None else bool(augment)
        self.rng = random.Random(seed)

        cache_dir = separated_cache_dir or cfg.get("separated_cache_dir")
        paths = [dataset_paths] if isinstance(dataset_paths, (Path, str)) else list(dataset_paths)

        all_records: list[DrumTrackRecord] = []
        for p in paths:
            all_records.extend(discover_dataset_records(p, separated_cache_dir=cache_dir))

        if split == "all":
            self.records = all_records
        else:
            self.records = [r for r in all_records if r.split == split]

        # Build chunk index: (record_idx, fixed_start_sec_or_None)
        self.index: list[tuple[int, float | None]] = []
        for rec_idx, rec in enumerate(self.records):
            dur = rec.duration_sec or self.chunk_sec
            n_windows = max(1, int(round(dur / max(1.0, self.chunk_sec))))
            n_windows = min(n_windows, 16)
            if split == "train":
                for _ in range(n_windows):
                    self.index.append((rec_idx, None))
            else:
                for w in range(n_windows):
                    start_sec = float(w) * self.chunk_sec
                    if dur > self.chunk_sec and start_sec + 1.0 >= dur:
                        break
                    self.index.append((rec_idx, start_sec))

        self._hits_cache: dict[Path, list[ParsedDrumHit]] = {}

    def preload_hits(self, max_workers: int = 16) -> int:
        """Parse all unique MIDI label files into `_hits_cache` before DataLoader forks.

        Uses `ProcessPoolExecutor` when there are >= 100 unique MIDI files so
        forked DataLoader workers share the populated cache via OS copy-on-write.
        """
        unique_midis = list(
            dict.fromkeys(
                rec.label_path
                for rec in self.records
                if rec.label_kind == "midi" and rec.label_path not in self._hits_cache
            )
        )
        if not unique_midis:
            return 0

        if len(unique_midis) >= 100 and max_workers > 1:
            workers = min(max_workers, len(unique_midis))
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for path, hits in zip(
                    unique_midis,
                    executor.map(parse_drum_midi, unique_midis, chunksize=32),
                ):
                    self._hits_cache[path] = hits
        else:
            for path in unique_midis:
                self._hits_cache[path] = parse_drum_midi(path)

        return len(unique_midis)

    def __len__(self) -> int:
        return len(self.index)

    def _load_hits(self, rec: DrumTrackRecord) -> list[ParsedDrumHit]:
        if rec.label_kind == "midi":
            if rec.label_path not in self._hits_cache:
                self._hits_cache[rec.label_path] = parse_drum_midi(rec.label_path)
            return self._hits_cache[rec.label_path]
        return []

    def _load_audio_chunk(self, rec: DrumTrackRecord, start_sec: float | None) -> tuple[np.ndarray, float]:
        path = rec.audio_path
        if path.suffix.lower() == ".npz":
            with np.load(str(path), allow_pickle=False) as data:
                audio = np.asarray(data["audio"], dtype=np.float32)
                sr = int(data["sample_rate"]) if "sample_rate" in data else self.sample_rate
                if sr != self.sample_rate:
                    audio, _ = load_audio_mono(path, target_sr=self.sample_rate)
            total_samples = audio.shape[0]
            return self._slice_array(audio, total_samples, start_sec)

        # Fast partial read via soundfile when possible
        try:
            info = sf.info(str(path))
            if info.samplerate == self.sample_rate and info.frames > 0:
                total_samples = int(info.frames)
                if start_sec is None:
                    max_start = max(0, total_samples - self.chunk_samples)
                    start_sample = self.rng.randint(0, max_start) if max_start > 0 else 0
                else:
                    start_sample = min(max(0, int(round(start_sec * self.sample_rate))), max(0, total_samples - 1))
                with sf.SoundFile(str(path)) as f:
                    f.seek(start_sample)
                    chunk = f.read(self.chunk_samples, dtype="float32", always_2d=False)
                if chunk.ndim > 1:
                    chunk = np.mean(chunk, axis=1, dtype=np.float32)
                chunk = np.nan_to_num(np.asarray(chunk, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                return chunk, float(start_sample) / float(self.sample_rate)
        except Exception:
            pass

        audio, _ = load_audio_mono(path, target_sr=self.sample_rate)
        return self._slice_array(audio, audio.shape[0], start_sec)

    def _slice_array(
        self, audio: np.ndarray, total_samples: int, start_sec: float | None
    ) -> tuple[np.ndarray, float]:
        if start_sec is None:
            max_start = max(0, total_samples - self.chunk_samples)
            start_sample = self.rng.randint(0, max_start) if max_start > 0 else 0
        else:
            start_sample = min(max(0, int(round(start_sec * self.sample_rate))), max(0, total_samples - 1))
        end_sample = min(total_samples, start_sample + self.chunk_samples)
        return audio[start_sample:end_sample], float(start_sample) / float(self.sample_rate)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec_idx, fixed_start = self.index[idx]
        rec = self.records[rec_idx]

        audio_chunk, actual_start_sec = self._load_audio_chunk(rec, fixed_start)

        if self.augment and audio_chunk.size > 0:
            gain = float(self.rng.uniform(0.75, 1.25))
            audio_chunk = audio_chunk * gain

        mel = compute_log_mel(audio_chunk, self.train_cfg)  # (T_raw, n_mels)
        t_raw = mel.shape[0]

        if rec.label_kind == "midi":
            hits = self._load_hits(rec)
            onset_t, vel_t = hits_to_targets(
                hits=hits,
                num_frames=t_raw,
                sample_rate=self.sample_rate,
                hop_length=self.hop_length,
                radius_frames=self.radius_frames,
                time_offset_sec=rec.alignment_offset_sec - actual_start_sec,
            )
        else:
            onset_t, vel_t = events_to_targets(
                rec.label_path,
                num_frames=t_raw,
                train_cfg=self.train_cfg,
                time_offset_sec=rec.alignment_offset_sec - actual_start_sec,
            )

        # Pad or crop cleanly to exact self.chunk_frames
        t_target = self.chunk_frames
        if t_raw >= t_target:
            mel_out = mel[:t_target]
            onset_out = onset_t[:t_target]
            vel_out = vel_t[:t_target]
            mask = np.ones((t_target,), dtype=bool)
        else:
            mel_out = np.zeros((t_target, self.n_mels), dtype=np.float32)
            onset_out = np.zeros((t_target, NUM_CLASSES), dtype=np.float32)
            vel_out = np.zeros((t_target, NUM_CLASSES), dtype=np.float32)
            mask = np.zeros((t_target,), dtype=bool)
            mel_out[:t_raw] = mel
            onset_out[:t_raw] = onset_t
            vel_out[:t_raw] = vel_t
            mask[:t_raw] = True

        return {
            "mel": torch.from_numpy(mel_out),
            "onset_targets": torch.from_numpy(onset_out),
            "velocity_targets": torch.from_numpy(vel_out),
            "mask": torch.from_numpy(mask),
            "loss_weight": torch.tensor(float(rec.loss_weight), dtype=torch.float32),
            "track_id": rec.track_id,
        }
