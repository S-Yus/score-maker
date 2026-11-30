"""Unit tests for E-GMD, Slakh2100, custom datasets, download CLI, and prepare_stems."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf
import yaml

from src.training.datasets import DrumTrainingDataset, discover_dataset_records, sanitize_track_id
from src.training.prepare_stems import prepare_stems_for_datasets
from src.training.scripts.download_datasets import run_cli as download_run_cli


def _write_wav(path: Path, sr: int = 44100, sec: float = 1.5, freq: float = 110.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    audio = 0.2 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return path


def _write_drum_midi(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
    tr.append(mido.Message("note_on", channel=9, note=38, velocity=100, time=240))
    mid.save(str(path))
    return path


def _train_cfg() -> dict:
    return yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))


def test_discover_egmd_and_prefer_separated_cache(tmp_path: Path) -> None:
    egmd = tmp_path / "e-gmd-v1.0.0"
    egmd.mkdir(parents=True)
    _write_wav(egmd / "drummer1/session1/01_rock.wav")
    _write_drum_midi(egmd / "drummer1/session1/01_rock.midi")

    with (egmd / "e-gmd-v1.0.0.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "audio_filename", "midi_filename", "split", "duration"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "id": "track_a",
                "audio_filename": "drummer1/session1/01_rock.wav",
                "midi_filename": "drummer1/session1/01_rock.midi",
                "split": "train",
                "duration": "1.5",
            }
        )

    records = discover_dataset_records(egmd)
    assert len(records) == 1
    assert records[0].dataset_kind == "egmd"
    assert records[0].split == "train"
    assert not records[0].is_separated_stem

    # Add cached stem -> discover_dataset_records must prefer it
    cache_dir = tmp_path / "separated_cache"
    cached_wav = _write_wav(cache_dir / f"{sanitize_track_id(records[0].track_id)}.wav")
    cached_records = discover_dataset_records(egmd, separated_cache_dir=cache_dir)
    assert cached_records[0].audio_path == cached_wav
    assert cached_records[0].is_separated_stem


def test_discover_slakh2100_layout(tmp_path: Path) -> None:
    slakh = tmp_path / "slakh2100_flac_redux"
    track_dir = slakh / "validation" / "Track00001"
    (track_dir / "MIDI").mkdir(parents=True)
    _write_wav(track_dir / "mix.flac", sec=1.5)
    _write_drum_midi(track_dir / "MIDI" / "S01.mid")
    (track_dir / "metadata.yaml").write_text(
        yaml.safe_dump(
            {
                "stems": {
                    "S00": {"inst_class": "Bass", "is_drum": False},
                    "S01": {"inst_class": "Drums", "is_drum": True},
                }
            }
        ),
        encoding="utf-8",
    )

    records = discover_dataset_records(slakh)
    assert len(records) == 1
    assert records[0].dataset_kind == "slakh2100"
    assert records[0].split == "val"
    assert records[0].label_path.name == "S01.mid"

    ds = DrumTrainingDataset(slakh, _train_cfg(), split="val")
    assert len(ds) == 1
    item = ds[0]
    assert item["mel"].shape == (800, 128)
    assert item["onset_targets"].shape == (800, 10)
    assert item["velocity_targets"].shape == (800, 10)
    assert item["mask"].shape == (800,)


def test_prepare_stems_caches_and_skips_existing(tmp_path: Path) -> None:
    ds_dir = tmp_path / "custom"
    _write_wav(ds_dir / "song1_mix.wav", sec=1.2)
    _write_drum_midi(ds_dir / "song1.mid")
    backing_dir = tmp_path / "backing"
    _write_wav(backing_dir / "pad.wav", sec=1.2, freq=220.0)
    cache_dir = tmp_path / "cache"

    cfg = _train_cfg()

    def _fake_separate(input_path: Path, out_wav: Path, _config: dict) -> Path:
        return _write_wav(out_wav, sec=1.2, freq=90.0)

    with patch("src.training.prepare_stems.separate_drums", side_effect=_fake_separate) as mock_sep:
        stats1 = prepare_stems_for_datasets(
            [ds_dir],
            cfg,
            cache_dir=cache_dir,
            backing_dir=backing_dir,
            save_npz=True,
        )
        assert stats1["processed"] == 1
        assert stats1["skipped"] == 0
        assert stats1["failed"] == 0
        assert mock_sep.call_count == 1
        assert (cache_dir / "song1.wav").exists()
        assert (cache_dir / "song1.npz").exists()
        assert (cache_dir / "song1.json").exists()

        # Second run skips already-cached track
        stats2 = prepare_stems_for_datasets(
            [ds_dir],
            cfg,
            cache_dir=cache_dir,
            save_npz=True,
        )
        assert stats2["processed"] == 0
        assert stats2["skipped"] == 1
        assert mock_sep.call_count == 1


def test_download_datasets_check_only_offline_safe(tmp_path: Path) -> None:
    with patch("src.training.scripts.download_datasets.requests.head", side_effect=OSError("offline")):
        # requests.head raising RequestException is caught; simulate RequestException
        import requests

        with patch(
            "src.training.scripts.download_datasets.requests.head",
            side_effect=requests.ConnectionError("offline"),
        ):
            rc = download_run_cli(["--dataset", "all", "--output-dir", str(tmp_path), "--check-only"])
            assert rc == 0


def test_preload_hits_populates_cache_parallel_and_sequential(tmp_path: Path) -> None:
    cfg = _train_cfg()
    midi_dir = tmp_path / "many"
    wav_path = _write_wav(midi_dir / "shared.wav", sec=1.0)
    midi_path = _write_drum_midi(midi_dir / "shared.mid")

    # Small (<100) path using eval/data
    ds_small = DrumTrainingDataset(Path("eval/data"), cfg, split="all")
    loaded_small = ds_small.preload_hits(max_workers=4)
    assert loaded_small > 0
    assert ds_small.preload_hits(max_workers=4) == 0  # already cached

    # >= 100 unique MIDI files triggers ProcessPoolExecutor
    from src.training.datasets import DrumTrackRecord

    ds_many = DrumTrainingDataset(Path("eval/data"), cfg, split="val")
    ds_many._hits_cache.clear()
    ds_many.records = []
    for i in range(105):
        p = midi_dir / f"t_{i:03d}.mid"
        p.write_bytes(midi_path.read_bytes())
        ds_many.records.append(
            DrumTrackRecord(
                track_id=f"t_{i:03d}",
                audio_path=wav_path,
                label_path=p,
                label_kind="midi",
                split="train",
                duration_sec=1.0,
            )
        )
    loaded_many = ds_many.preload_hits(max_workers=4)
    assert loaded_many == 105
    assert len(ds_many._hits_cache) == 105
