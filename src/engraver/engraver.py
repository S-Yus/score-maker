"""Stage D2: Engrave QuantizedScore into score.pdf, score.mid, and score.musicxml."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import subprocess
from typing import Any

from pydantic import ValidationError

from contracts.models import AppError, EngravedOutputs, ErrorCode, QuantizedScore
from contracts.pipeline import PipelineError, ProgressCallback
from src.engraver.lilypond_engraver import render_lilypond_pdf
from src.engraver.midi_writer import write_midi
from src.engraver.musicxml_writer import write_musicxml

logger = logging.getLogger("engraver")


def _report(progress_cb: ProgressCallback | None, pct: int, msg: str) -> None:
    if progress_cb is not None:
        progress_cb(pct, msg)


def _render_musescore_pdf(
    musicxml_path: Path,
    output_pdf_path: Path,
    config: dict[str, Any],
) -> Path:
    """Render score.musicxml to score.pdf via MuseScore CLI."""
    e_cfg = config.get("engraving", {})
    configured_bin = str(e_cfg.get("musescore_bin", "mscore"))
    ms_bin = (
        shutil.which(configured_bin)
        or shutil.which("musescore")
        or shutil.which("mscore3")
        or shutil.which("mscore4")
    )
    if not ms_bin:
        raise PipelineError(
            AppError(
                code=ErrorCode.ENGRAVING_FAILED,
                message="MuseScore CLI binary not found",
                detail=f"Checked PATH for '{configured_bin}', 'musescore', 'mscore3', 'mscore4'",
                hint="Use engine='lilypond' or install MuseScore CLI",
            )
        )

    out_pdf = Path(output_pdf_path)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ms_bin, "-o", str(out_pdf), str(musicxml_path)]
    logger.info("Running MuseScore CLI: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_pdf.is_file():
        raise PipelineError(
            AppError(
                code=ErrorCode.ENGRAVING_FAILED,
                message="MuseScore PDF rendering failed",
                detail=proc.stderr.strip() or proc.stdout.strip(),
            )
        )
    return out_pdf


def engrave_score(
    score_json_path: Path,
    output_dir: Path,
    config: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> EngravedOutputs:
    """Render QuantizedScore JSON to score.pdf, score.mid, and score.musicxml in output_dir."""
    score_path = Path(score_json_path)
    out_dir = Path(output_dir)

    try:
        score = QuantizedScore.model_validate_json(score_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, json.JSONDecodeError) as exc:
        raise PipelineError(
            AppError(
                code=ErrorCode.ENGRAVING_FAILED,
                message="Failed to load or validate QuantizedScore JSON",
                detail=str(exc),
            )
        ) from exc

    e_cfg = config.get("engraving", {})
    engine = str(e_cfg.get("engine", "lilypond")).lower()
    measures_per_system = max(1, int(e_cfg.get("measures_per_system", 4)))
    show_tempo_marking = bool(e_cfg.get("show_tempo_marking", True))

    out_dir.mkdir(parents=True, exist_ok=True)
    midi_path = out_dir / "score.mid"
    musicxml_path = out_dir / "score.musicxml"
    pdf_path = out_dir / "score.pdf"

    _report(progress_cb, 15, "Generating MIDI file")
    write_midi(score, midi_path)

    _report(progress_cb, 40, "Generating MusicXML file")
    write_musicxml(
        score,
        musicxml_path,
        measures_per_system=measures_per_system,
        show_tempo_marking=show_tempo_marking,
    )

    _report(progress_cb, 65, f"Engraving PDF with {engine}")
    if engine == "lilypond":
        render_lilypond_pdf(score, pdf_path, config)
    elif engine == "musescore":
        _render_musescore_pdf(musicxml_path, pdf_path, config)
    else:
        raise PipelineError(
            AppError(
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported engraving engine: {engine}",
                hint="Supported engines: 'lilypond', 'musescore'",
            )
        )

    _report(progress_cb, 100, "Engraving complete")
    return EngravedOutputs(
        pdf_path=str(pdf_path),
        midi_path=str(midi_path),
        musicxml_path=str(musicxml_path),
        engine_name=engine,
        metadata={
            "measures": len(score.measures),
            "bpm": score.bpm,
            "time_signature": score.time_signature.value,
            "use_repeat_bars": score.use_repeat_bars,
        },
    )
