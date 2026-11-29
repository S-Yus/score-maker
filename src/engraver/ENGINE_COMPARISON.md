# Drum Engraving Engine Comparison: LilyPond vs. MusicXML + MuseScore CLI

This document compares the two engraving backends supported by Stage D (`src/engraver/`) for rendering `QuantizedScore` to `score.pdf`:

1. **LilyPond (`\drummode`)** — direct `.ly` generation compiled with `lilypond --pdf`
2. **MusicXML + MuseScore CLI (`mscore`)** — `.musicxml` generation rendered via `mscore -o score.pdf score.musicxml`

## 1. Visual & Engraving Comparison

| Criterion | LilyPond 2.24.4 (`\drummode`) | MusicXML 3.1 -> MuseScore CLI |
| :--- | :--- | :--- |
| **Drum Staff Mapping** | Exact 1:1 control via custom `drumStyleTable` (`myDrums`) matching `contracts/drum_notation_map.json` (staff position, `cross` vs `default` notehead, `open` articulation). | Relies on MusicXML `<unpitched>` + `<notehead>` interpretation by MuseScore's drumset XML importer, which can override stem directions or notehead styles unless a MuseScore-specific `.drm` drumset is also bundled. |
| **Two-Voice Separation** | Clean `\voiceOne` (hands, stem up) + `\voiceTwo` (feet, stem down) with automatic beam & rest placement and zero stem collisions. | Supported via `<voice>1</voice>` and `<voice>2</voice>` with `<backup>`, but rest vertical placement in percussion staves often collides without manual `<display-step>` rest offsets. |
| **Ghost Notes & Open Hi-Hat** | Native `\parenthesize sn16` produces crisp parentheses around individual ghost noteheads even inside chords (`<hhc \parenthesize sn>`), and `hho` renders the `o` open circle cleanly above the staff. | `<notehead parentheses="yes">` and `<other-notation>open</other-notation>` are valid MusicXML 3.1, though some renderers ignore `other-notation` or misplace `o` relative to beams. |
| **Repeat Bars (`%`)** | Native `\repeat percent N { ... }` renders publication-grade `%` bar repeats cleanly across 4-bar systems. | Uses `<measure-style><measure-repeat>`, which requires explicit `start`/`stop` bookkeeping and varies in rendering across MusicXML viewers. |
| **System & Page Layout** | Deterministic 4 measures per system via `\override Score.NonMusicalPaperColumn.line-break-permission = ##f` + `\break` and `systems-per-page = #5` on A4 (`global-staff-size 16`). | Layout depends on MuseScore's auto-reflow unless `<print new-system="yes"/>` and explicit scaling are injected. |
| **Headless Linux Deployment** | Self-contained static binary (`~/.local/lilypond/bin/lilypond`, ~50 MB, no X11/Qt/GUI dependencies). | Requires Qt/display server (`xvfb-run` or `QT_QPA_PLATFORM=offscreen`) and a much larger AppImage/package (~150+ MB); not installed in headless container by default. |
| **Compilation Speed** | ~1.2–2.0 s for an 8–32 bar score on CPU. | ~3–6 s startup overhead per invocation due to Qt/GUI initialization. |

## 2. Visual Verification (LilyPond 2.24.4)

A sample 8-bar `4/4` score at `120 BPM` (including crash on beat 1, 8th-note closed/open hi-hat, ghost snare notes at velocity 30, kick/snare groove, and consecutive identical bars) was compiled with `lilypond 2.24.4` and rasterized with `pdftoppm` (`150 DPI`, A4 `595.28 x 841.89 pts`):

- **System layout**: Exactly 4 measures per system (bars 1–4 on system 1, bars 5–8 on system 2), with measure number `5` aligned at the start of system 2.
- **Header & markings**: Numeric `4/4` time signature and `♩ = 120` tempo marking at bar 1.
- **Notation fidelity**: `x` noteheads for hi-hat/crash, `o` open circle above `hho` in bar 4, `(●)` parentheses on ghost snare notes, stem-up hands / stem-down feet, and crisp `%` repeat symbols on bars 3, 6, 7, and 8.

## 3. Decision

**Adopted default engine: `lilypond`** (`config["engraving"]["engine"] = "lilypond"`).

LilyPond produces superior publication-quality drum engraving with deterministic 4-bar-per-system layout, exact `contracts/drum_notation_map.json` compliance, and zero headless-GUI dependencies. `score.musicxml` is always generated alongside `score.pdf` and `score.mid`, and `config["engraving"]["engine"] = "musescore"` remains supported for environments with MuseScore CLI installed.
