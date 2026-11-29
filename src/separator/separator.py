"""Stage A: Demucs-based drum stem separation with chunked overlap-add processing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model

from contracts.models import AppError, ErrorCode
from contracts.pipeline import PipelineError, ProgressCallback
from src.separator.audio_io import load_audio, save_wav
from src.separator.logging_utils import get_separator_logger

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _raise_separation_error(
    message: str,
    detail: str | None = None,
    hint: str | None = None,
    retryable: bool = False,
) -> None:
    raise PipelineError(
        AppError(
            code=ErrorCode.SEPARATION_FAILED,
            message=message,
            detail=detail,
            hint=hint,
            retryable=retryable,
        )
    )


def resolve_device(device_cfg: str) -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into a torch.device."""
    normalized = (device_cfg or "auto").strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            _raise_separation_error(
                "CUDA device requested for separation, but no GPU is available.",
                hint="Set separation.device to 'auto' or 'cpu'.",
            )
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    _raise_separation_error(
        f"Unsupported separation device: '{device_cfg}'",
        hint="Use 'auto', 'cuda', or 'cpu'.",
    )
    raise AssertionError("unreachable")


def load_demucs_model(model_name: str, device: torch.device) -> Any:
    """Load and cache a Demucs pretrained model on the target device."""
    cache_key = (model_name, str(device))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    try:
        model = get_model(model_name)
        model.to(device)
        model.eval()
    except Exception as exc:
        _raise_separation_error(
            f"Failed to load Demucs model '{model_name}'",
            detail=str(exc),
            hint="Verify model name (e.g. 'htdemucs') and network/cache availability.",
            retryable=True,
        )

    _MODEL_CACHE[cache_key] = model
    return model


def get_drum_stem_index(model: Any) -> int:
    """Return the index of the 'drums' stem in model.sources."""
    sources = getattr(model, "sources", None)
    if not sources or "drums" not in sources:
        _raise_separation_error(
            "Loaded Demucs model does not expose a 'drums' stem.",
            detail=f"Available sources: {sources}",
        )
    return list(sources).index("drums")


def compute_chunk_bounds(
    total_samples: int,
    sample_rate: int,
    segment_sec: float,
    overlap: float,
) -> list[tuple[int, int]]:
    """Compute (start, end) sample ranges for chunked overlap-add processing."""
    if total_samples <= 0:
        _raise_separation_error("Cannot chunk empty audio (0 samples).")
    if sample_rate <= 0:
        _raise_separation_error(f"Invalid sample rate: {sample_rate}")
    if segment_sec <= 0.0:
        _raise_separation_error(f"Invalid segment_sec: {segment_sec}. Must be > 0.")
    if not (0.0 <= overlap < 1.0):
        _raise_separation_error(f"Invalid overlap: {overlap}. Must be in [0.0, 1.0).")

    segment_samples = max(1, int(round(segment_sec * sample_rate)))
    if total_samples <= segment_samples:
        return [(0, total_samples)]

    stride = max(1, int(round(segment_samples * (1.0 - overlap))))
    bounds: list[tuple[int, int]] = []
    start = 0
    while start < total_samples:
        end = min(start + segment_samples, total_samples)
        bounds.append((start, end))
        if end >= total_samples:
            break
        start += stride
    return bounds


def make_overlap_window(length: int) -> torch.Tensor:
    """Create a symmetric triangular fade window with strictly positive weights."""
    if length <= 1:
        return torch.ones(max(1, length), dtype=torch.float32)
    half = length // 2
    ramp_up = torch.linspace(1e-4, 1.0, steps=half, dtype=torch.float32)
    ramp_down = torch.linspace(1.0, 1e-4, steps=length - half, dtype=torch.float32)
    return torch.cat([ramp_up, ramp_down])


def _emit_progress(progress_cb: ProgressCallback | None, pct: int, message: str) -> None:
    if progress_cb is not None:
        clamped = max(0, min(100, int(pct)))
        progress_cb(clamped, message)


def _log(
    logger: logging.Logger,
    level: int,
    message: str,
    job_id: str = "",
    extra_data: dict[str, Any] | None = None,
) -> None:
    logger.log(
        level,
        message,
        extra={
            "service": "separator",
            "job_id": job_id,
            "stage": "separating",
            "extra_data": extra_data or {},
        },
    )


def separate_drums(
    input_audio_path: Path,
    output_wav_path: Path,
    config: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Extract the drum stem from input_audio_path and write a WAV to output_wav_path."""
    log = logger or get_separator_logger()
    sep_cfg = config.get("separation", {})
    job_id = str(config.get("job_id", ""))

    model_name = str(sep_cfg.get("model", "htdemucs"))
    device_cfg = str(sep_cfg.get("device", "auto"))
    segment_sec = float(sep_cfg.get("segment_sec", 10.0))
    overlap = float(sep_cfg.get("overlap", 0.25))
    shifts = int(sep_cfg.get("shifts", 1))
    jobs = int(sep_cfg.get("jobs", 0))
    target_sample_rate = int(sep_cfg.get("sample_rate", 44100))

    input_path = Path(input_audio_path)
    output_path = Path(output_wav_path)

    _emit_progress(progress_cb, 0, "Initializing drum separation")
    device = resolve_device(device_cfg)
    _log(
        log,
        logging.INFO,
        f"Starting drum separation with model={model_name} on device={device}",
        job_id=job_id,
        extra_data={"model": model_name, "device": str(device), "input": str(input_path)},
    )

    model = load_demucs_model(model_name, device)
    drum_idx = get_drum_stem_index(model)
    model_sr = int(getattr(model, "samplerate", 44100))
    model_channels = int(getattr(model, "audio_channels", 2))

    _emit_progress(progress_cb, 5, "Loading audio")
    waveform, _ = load_audio(input_path, target_sample_rate=model_sr, target_channels=model_channels)
    total_samples = waveform.shape[-1]

    chunks = compute_chunk_bounds(total_samples, model_sr, segment_sec, overlap)
    num_chunks = len(chunks)
    _log(
        log,
        logging.INFO,
        f"Prepared {num_chunks} chunk(s) for separation",
        job_id=job_id,
        extra_data={
            "total_samples": total_samples,
            "model_sr": model_sr,
            "num_chunks": num_chunks,
            "segment_sec": segment_sec,
            "overlap": overlap,
        },
    )

    out_drums = torch.zeros((model_channels, total_samples), dtype=torch.float32)
    weight_sum = torch.zeros((total_samples,), dtype=torch.float32)

    try:
        with torch.no_grad():
            for idx, (start, end) in enumerate(chunks, start=1):
                chunk = waveform[:, start:end]
                chunk_len = end - start
                mix = chunk.unsqueeze(0)  # (1, C, T_chunk)

                # Let Demucs use its native trained segment length (segment=None) inside each outer chunk
                # so HTDemucs transformer segment limits are never exceeded even if segment_sec > 7.8s.
                sources = apply_model(
                    model,
                    mix,
                    shifts=shifts,
                    split=True,
                    overlap=overlap,
                    device=device,
                    num_workers=jobs,
                    segment=None,
                    progress=False,
                )
                # sources shape: (1, num_sources, C, T_chunk)
                drum_chunk = sources[0, drum_idx, :, :chunk_len].detach().cpu().to(torch.float32)

                win = make_overlap_window(chunk_len)
                out_drums[:, start:end] += drum_chunk * win.unsqueeze(0)
                weight_sum[start:end] += win

                del mix, sources, drum_chunk, chunk

                pct = 10 + int(80 * idx / num_chunks)
                msg = f"Processed chunk {idx}/{num_chunks}"
                _emit_progress(progress_cb, pct, msg)
                _log(log, logging.INFO, msg, job_id=job_id, extra_data={"chunk": idx, "total_chunks": num_chunks})
    except PipelineError:
        raise
    except Exception as exc:
        _log(log, logging.ERROR, f"Demucs inference failed: {exc}", job_id=job_id)
        _raise_separation_error(
            "Drum separation inference failed",
            detail=str(exc),
            hint="Check audio integrity or try CPU mode / smaller segment_sec.",
            retryable=True,
        )

    # Normalize overlap-add buffer
    out_drums /= weight_sum.clamp_min(1e-8).unsqueeze(0)

    if target_sample_rate != model_sr:
        _emit_progress(progress_cb, 93, f"Resampling drums to {target_sample_rate} Hz")
        out_drums = torchaudio.functional.resample(
            out_drums, orig_freq=model_sr, new_freq=target_sample_rate
        )

    _emit_progress(progress_cb, 96, "Writing separated drum stem WAV")
    try:
        save_wav(out_drums, output_path, sample_rate=target_sample_rate)
    except Exception as exc:
        _raise_separation_error(
            f"Failed to write output WAV to {output_path}",
            detail=str(exc),
        )

    _emit_progress(progress_cb, 100, "Drum separation complete")
    _log(
        log,
        logging.INFO,
        f"Saved separated drum stem to {output_path}",
        job_id=job_id,
        extra_data={"output_wav_path": str(output_path), "sample_rate": target_sample_rate},
    )
    return output_path
