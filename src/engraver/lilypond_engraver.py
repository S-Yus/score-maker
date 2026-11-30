"""LilyPond \\drummode generator and PDF compiler for Stage D2."""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
import subprocess
from typing import Any

from contracts.models import AppError, ErrorCode, QuantizedMeasure, QuantizedNote, QuantizedScore, TimeSignature
from contracts.pipeline import PipelineError
from src.engraver.notation_map import InstrumentNotation, load_notation_map
from src.engraver.rhythm import RhythmToken, measure_to_rhythm_tokens

logger = logging.getLogger("engraver")


def resolve_lilypond_bin(configured_bin: str = "lilypond") -> str:
    """Resolve LilyPond executable from PATH or ~/.local/lilypond/bin/lilypond."""
    found = shutil.which(configured_bin)
    if found:
        return found
    local_bin = Path.home() / ".local" / "lilypond" / "bin" / "lilypond"
    if local_bin.is_file():
        return str(local_bin)
    raise PipelineError(
        AppError(
            code=ErrorCode.ENGRAVING_FAILED,
            message="LilyPond binary not found",
            detail=f"Checked PATH for '{configured_bin}' and {local_bin}",
            hint="Install LilyPond or set config['engraving']['lilypond_bin']",
        )
    )


def _format_note_pitch(note: QuantizedNote, notation_map: dict[Any, InstrumentNotation]) -> str:
    """Format a single QuantizedNote in LilyPond \\drummode, with ghost parentheses."""
    drum_name = notation_map[note.instrument].lilypond_drum
    if note.is_ghost:
        return f"\\parenthesize {drum_name}"
    return drum_name


def _format_token(tok: RhythmToken, ts: TimeSignature, notation_map: dict[Any, InstrumentNotation]) -> str:
    """Format one RhythmToken into LilyPond \\drummode syntax."""
    if tok.is_full_measure_rest:
        prefix = "s" if tok.is_spacer else "R"
        if ts == TimeSignature.FOUR_FOUR:
            return f"{prefix}1"
        if ts == TimeSignature.THREE_FOUR:
            return f"{prefix}1*3/4"
        return f"{prefix}1*6/8"

    if tok.is_rest:
        prefix = "s" if tok.is_spacer else "r"
        return f"{prefix}{tok.lilypond_dur}"

    if len(tok.notes) == 1:
        pitch = _format_note_pitch(tok.notes[0], notation_map)
        return f"{pitch}{tok.lilypond_dur}"

    pitches = " ".join(_format_note_pitch(n, notation_map) for n in tok.notes)
    return f"<{pitches}>{tok.lilypond_dur}"


def _format_tokens_list(
    tokens: list[RhythmToken], ts: TimeSignature, notation_map: dict[Any, InstrumentNotation]
) -> str:
    """Format a measure's RhythmTokens into a LilyPond music string, wrapping tuplets."""
    parts: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.tuplet is not None and tok.tuplet_start:
            tuplet_items: list[str] = []
            while i < len(tokens):
                t_cur = tokens[i]
                tuplet_items.append(_format_token(t_cur, ts, notation_map))
                i += 1
                if t_cur.tuplet_end:
                    break
            parts.append(f"\\tuplet {tok.tuplet[0]}/{tok.tuplet[1]} {{ {' '.join(tuplet_items)} }}")
        else:
            parts.append(_format_token(tok, ts, notation_map))
            i += 1
    return " ".join(parts)


def _measure_signature(measure: QuantizedMeasure) -> tuple[Any, ...]:
    """Canonical hashable representation of a measure for repeat-bar detection."""
    return (
        measure.bpm,
        measure.time_signature,
        tuple(
            (n.position_16th, n.instrument.value, n.articulation.value, n.is_ghost, n.tuplet)
            for n in measure.notes
        ),
    )


def _group_repeat_runs(
    measures: list[QuantizedMeasure],
    use_repeat_bars: bool,
    measures_per_system: int,
) -> list[tuple[int, int]]:
    """Group measures into (start_idx, count) runs, splitting at system boundaries."""
    n = len(measures)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not use_repeat_bars or not measures[i].notes:
            runs.append((i, 1))
            i += 1
            continue
        sig = _measure_signature(measures[i])
        sys_end = ((i // measures_per_system) + 1) * measures_per_system
        j = i + 1
        while j < min(n, sys_end) and measures[j].notes and _measure_signature(measures[j]) == sig:
            j += 1
        runs.append((i, j - i))
        i = j
    return runs


def generate_lilypond_source(score: QuantizedScore, config: dict[str, Any]) -> str:
    """Generate complete LilyPond (.ly) source for QuantizedScore."""
    notation_map = load_notation_map()
    e_cfg = config.get("engraving", {})
    measures_per_system = max(1, int(e_cfg.get("measures_per_system", 4)))
    systems_per_page = max(1, int(e_cfg.get("systems_per_page", 5)))
    show_measure_numbers = bool(e_cfg.get("show_measure_numbers", True))
    show_tempo_marking = bool(e_cfg.get("show_tempo_marking", True))
    paper_size = str(e_cfg.get("paper_size", "a4")).lower()

    ts = score.time_signature
    runs = _group_repeat_runs(score.measures, score.use_repeat_bars, measures_per_system)

    hands_lines: list[str] = []
    feet_lines: list[str] = []

    for start_idx, count in runs:
        measure = score.measures[start_idx]
        m_ts = measure.time_signature or ts
        hands_notes = [n for n in measure.notes if notation_map[n.instrument].voice == "hands"]
        feet_notes = [n for n in measure.notes if notation_map[n.instrument].voice == "feet"]

        hands_tokens = measure_to_rhythm_tokens(measure, hands_notes, m_ts, use_spacer_if_empty=False)
        # Use spacer rest in feet voice if hands is active so staff stays clean
        feet_spacer = len(hands_notes) > 0 or len(feet_notes) == 0
        feet_tokens = measure_to_rhythm_tokens(measure, feet_notes, m_ts, use_spacer_if_empty=feet_spacer)

        h_str = _format_tokens_list(hands_tokens, m_ts, notation_map)
        f_str = _format_tokens_list(feet_tokens, m_ts, notation_map)

        if show_tempo_marking and measure.bpm is not None and measure.measure_number > 1:
            h_str = f"\\tempo 4 = {int(round(measure.bpm))} {h_str}"

        end_bar_num = start_idx + count
        break_suffix = " \\break" if (end_bar_num % measures_per_system == 0 and end_bar_num < len(score.measures)) else ""

        if count >= 2:
            hands_lines.append(f"  \\repeat percent {count} {{ {h_str} | }}{break_suffix}")
            # Spacer/percent repeat in feet voice keeps bar counts synchronized
            if len(feet_notes) == 0:
                spacer_bar = _format_tokens_list(feet_tokens, m_ts, notation_map)
                feet_lines.append(f"  \\repeat unfold {count} {{ {spacer_bar} | }}")
            else:
                feet_lines.append(f"  \\repeat percent {count} {{ {f_str} | }}")
        else:
            hands_lines.append(f"  {h_str} |{break_suffix}")
            feet_lines.append(f"  {f_str} |")

    tempo_line = f"  \\tempo 4 = {int(round(score.bpm))}" if show_tempo_marking else ""
    bar_num_override = (
        "  \\override Score.BarNumber.break-visibility = #end-of-line-invisible"
        if show_measure_numbers
        else "  \\omit Score.BarNumber"
    )

    ly_title = score.title.replace('"', '\\"')
    hands_body = "\n".join(hands_lines)
    feet_body = "\n".join(feet_lines)

    return f'''\\version "2.24.4"
#(set-global-staff-size 16)

#(define myDrums
  '(
    (bassdrum        default   #f           -3)
    (pedalhihat      cross     #f           -5)
    (lowfloortom     default   #f           -1)
    (snare           default   #f            1)
    (lowtom          default   #f            2)
    (hightom         default   #f            3)
    (ridecymbal      cross     #f            4)
    (closedhihat     cross     #f            5)
    (hihat           cross     #f            5)
    (openhihat       cross     open          5)
    (crashcymbal     cross     #f            6)
  ))

\\header {{
  title = "{ly_title}"
  tagline = ##f
}}

\\paper {{
  #(set-paper-size "{paper_size}")
  systems-per-page = #{systems_per_page}
  ragged-last = ##f
}}

handsMusic = \\drummode {{
  \\numericTimeSignature
  \\time {ts.value}
{tempo_line}
{hands_body}
}}

feetMusic = \\drummode {{
  \\numericTimeSignature
  \\time {ts.value}
{feet_body}
}}

\\score {{
  \\new DrumStaff \\with {{
    drumStyleTable = #(alist->hash-table myDrums)
    \\override StaffSymbol.line-count = #5
  }} <<
    \\new DrumVoice {{ \\voiceOne \\handsMusic }}
    \\new DrumVoice {{ \\voiceTwo \\feetMusic }}
  >>
  \\layout {{
    indent = 0\\mm
    \\context {{
      \\Score
      \\override NonMusicalPaperColumn.line-break-permission = ##f
{bar_num_override}
    }}
  }}
}}
'''


def render_lilypond_pdf(score: QuantizedScore, output_pdf_path: Path, config: dict[str, Any]) -> Path:
    """Write LilyPond source and compile it to output_pdf_path."""
    e_cfg = config.get("engraving", {})
    ly_bin = resolve_lilypond_bin(str(e_cfg.get("lilypond_bin", "lilypond")))

    out_pdf = Path(output_pdf_path)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    ly_path = out_pdf.with_suffix(".ly")
    ly_source = generate_lilypond_source(score, config)
    ly_path.write_text(ly_source, encoding="utf-8")

    out_prefix = str(out_pdf.with_suffix(""))
    cmd = [ly_bin, "--pdf", "-o", out_prefix, str(ly_path)]
    logger.info("Running LilyPond: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_pdf.is_file():
        raise PipelineError(
            AppError(
                code=ErrorCode.ENGRAVING_FAILED,
                message="LilyPond PDF compilation failed",
                detail=proc.stderr.strip() or proc.stdout.strip(),
            )
        )
    return out_pdf
