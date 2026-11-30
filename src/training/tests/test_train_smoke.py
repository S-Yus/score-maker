"""End-to-end 2-epoch tiny Conformer smoke training test on eval/data/."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.training.midi_labels import DRUM_CLASSES
from src.training.model import load_checkpoint
from src.training.train import run_training


def test_two_epoch_tiny_smoke_train_on_eval_data(tmp_path: Path) -> None:
    cfg = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
    ckpt_dir = tmp_path / "checkpoints"

    summary = run_training(
        dataset_dirs=[Path("eval/data")],
        config=cfg,
        preset="tiny",
        epochs=2,
        batch_size=4,
        learning_rate=1e-3,
        device_str="cpu",
        checkpoints_dir=ckpt_dir,
        use_amp=False,
    )

    best_ckpt = Path(summary["best_checkpoint"])
    last_ckpt = Path(summary["last_checkpoint"])
    assert best_ckpt.exists()
    assert last_ckpt.exists()
    assert summary["epochs_completed"] == 2
    assert summary["final_epoch"] == 2
    assert len(summary["history"]) == 2
    assert summary["history"][0]["train_loss"] > 0.0

    model, payload = load_checkpoint(best_ckpt, device="cpu")
    assert payload["preset"] == "tiny"
    assert payload["instruments"] == [inst.value for inst in DRUM_CLASSES]
    assert model.n_classes == 10

    # Verify --resume continues cleanly from epoch 2 -> epoch 3 with num_workers>0 and val_max_samples
    resumed = run_training(
        dataset_dirs=[Path("eval/data")],
        config=cfg,
        preset="tiny",
        epochs=1,
        batch_size=4,
        learning_rate=1e-3,
        device_str="cpu",
        checkpoints_dir=ckpt_dir,
        resume_path=last_ckpt,
        num_workers=2,
        val_max_samples=2,
        use_amp=False,
    )
    assert resumed["final_epoch"] == 3
