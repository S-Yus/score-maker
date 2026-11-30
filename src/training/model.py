"""10-class Drum Conformer neural network and checkpoint serialization helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.training.midi_labels import DRUM_CLASSES, NUM_CLASSES

# (d_model, num_layers, nhead)
PRESETS: dict[str, tuple[int, int, int]] = {
    "tiny": (64, 2, 2),
    "base": (192, 4, 4),
    "large": (256, 6, 8),
}


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding added to `(B, T, D)` sequences."""

    def __init__(self, d_model: int, max_len: int = 8192) -> None:
        super().__init__()
        self.d_model = d_model
        self.register_buffer("pe", self._build_pe(max_len, d_model), persistent=False)

    @staticmethod
    def _build_pe(length: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(length, d_model, dtype=torch.float32)
        position = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, length, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        pe: torch.Tensor = self.pe  # type: ignore[assignment]
        if seq_len > pe.size(1):
            pe = self._build_pe(seq_len, self.d_model).to(device=x.device, dtype=x.dtype)
            self.pe = pe
        return x + pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device)


class Conv2dResidualBlock(nn.Module):
    """2D residual block preserving spatial `(T, F)` dimensions."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class FeedForwardModule(nn.Module):
    """Conformer feed-forward module with pre-LayerNorm and expansion factor 4."""

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DepthwiseSeparableConvModule(nn.Module):
    """Conformer convolution module (pointwise -> GLU -> depthwise -> BN -> SiLU -> pointwise)."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to preserve time resolution T")
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pointwise_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        y = self.norm(x).transpose(1, 2)  # (B, D, T)
        y = self.glu(self.pointwise_in(y))
        y = self.act(self.bn(self.depthwise(y)))
        y = self.drop(self.pointwise_out(y)).transpose(1, 2)
        return y


class ConformerBlock(nn.Module):
    """Macaron-style Conformer block preserving `(B, T, d_model)`."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        conv_kernel_size: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, expansion=4, dropout=dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)
        self.conv_mod = DepthwiseSeparableConvModule(
            d_model, kernel_size=conv_kernel_size, dropout=dropout
        )
        self.ffn2 = FeedForwardModule(d_model, expansion=4, dropout=dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        attn_in = self.attn_norm(x)
        attn_out, _ = self.attn(
            attn_in,
            attn_in,
            attn_in,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.attn_drop(attn_out)
        x = x + self.conv_mod(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class DrumConformerNet(nn.Module):
    """Artifact-aware 10-class Drum Conformer transcription network.

    Input:
        `mel`: `(B, T, n_mels)` float32 normalized log-mel spectrogram.
    Output:
        `(onset_logits, velocity_pred)` where both tensors have shape `(B, T, n_classes)`.
    """

    def __init__(
        self,
        n_mels: int = 128,
        n_classes: int = NUM_CLASSES,
        preset: str = "base",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(PRESETS)}")

        d_model, num_layers, nhead = PRESETS[preset]
        self.n_mels = int(n_mels)
        self.n_classes = int(n_classes)
        self.preset = preset
        self.d_model = d_model

        c1 = max(32, d_model // 4)
        c2 = max(48, d_model // 2)

        # Conv2d residual stem preserving time resolution T while downsampling frequency x4
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            Conv2dResidualBlock(c1),
            nn.Conv2d(c1, c2, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            Conv2dResidualBlock(c2),
            nn.Conv2d(c2, c2, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
        )

        # Compute exact frequency dimension after two stride-(1, 2) layers
        freq_out = self._stem_freq_dim(self.n_mels)
        self.proj = nn.Sequential(
            nn.Linear(c2 * freq_out, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.pos_enc = PositionalEncoding(d_model)
        self.conformer_layers = nn.ModuleList(
            [
                ConformerBlock(d_model=d_model, nhead=nhead, conv_kernel_size=15, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.gru_norm = nn.LayerNorm(d_model)
        self.onset_head = nn.Linear(d_model, self.n_classes)
        self.velocity_head = nn.Sequential(
            nn.Linear(d_model, self.n_classes),
            nn.Sigmoid(),
        )

    @staticmethod
    def _stem_freq_dim(n_mels: int) -> int:
        f1 = (n_mels + 2 - 3) // 2 + 1
        f2 = (f1 + 2 - 3) // 2 + 1
        return max(1, f2)

    def forward(
        self,
        mel: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # mel: (B, T, n_mels)
        if mel.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, n_mels), got shape {tuple(mel.shape)}")

        x = mel.unsqueeze(1)  # (B, 1, T, n_mels)
        x = self.stem(x)  # (B, C, T, F')
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)  # (B, T, C*F')
        x = self.proj(x)
        x = self.pos_enc(x)

        for layer in self.conformer_layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        gru_out, _ = self.gru(x)
        x = self.gru_norm(x + gru_out)

        onset_logits = self.onset_head(x)
        velocity_pred = self.velocity_head(x)
        return onset_logits, velocity_pred


def save_checkpoint(
    checkpoint_path: Path | str,
    model: DrumConformerNet,
    preset: str,
    training_config: dict[str, Any],
    epoch: int,
    val_f1: float,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model checkpoint in the canonical Phase 2 format."""
    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "preset": preset,
        "n_mels": model.n_mels,
        "n_classes": model.n_classes,
        "training_config": dict(training_config),
        "instruments": [inst.value for inst in DRUM_CLASSES],
        "epoch": int(epoch),
        "val_f1": float(val_f1),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra:
        payload["extra"] = dict(extra)

    torch.save(payload, str(out_path))
    return out_path


def load_checkpoint(
    checkpoint_path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[DrumConformerNet, dict[str, Any]]:
    """Load a saved DrumConformerNet checkpoint onto `device`."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    resolved_device = torch.device(device)
    payload = torch.load(str(ckpt_path), map_location=resolved_device, weights_only=False)

    preset = str(payload.get("preset", "base"))
    train_cfg = payload.get("training_config", {})
    n_mels = int(payload.get("n_mels", train_cfg.get("n_mels", 128)))
    instruments = payload.get("instruments") or [inst.value for inst in DRUM_CLASSES]
    n_classes = int(payload.get("n_classes", len(instruments)))

    model = DrumConformerNet(n_mels=n_mels, n_classes=n_classes, preset=preset)
    model.load_state_dict(payload["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    return model, payload
