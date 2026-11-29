# Engraver Stage (`src/engraver/`) Licenses

| Dependency | Version | License | Usage |
| :--- | :--- | :--- | :--- |
| **GNU LilyPond** | 2.24.4 | GPL-3.0-or-later | External CLI binary (`~/.local/lilypond/bin/lilypond`) invoked as a subprocess to compile `.ly` files into `score.pdf`. |
| **mido** | 1.3.3 | MIT | Standard MIDI File (`.mid`) generation on GM percussion channel 10. |
| **pydantic** | 2.14.4 | MIT | Data model validation (`QuantizedScore`, `EngravedOutputs`, `BeatGrid`, `DrumEventList`). |
| **pyyaml** | 6.0.4 | MIT | Configuration loading (`config/default.yaml`). |
| **Python stdlib (`xml.etree.ElementTree`, `fractions`, `subprocess`)** | 3.11.18 | PSF-2.0 | MusicXML 3.1 generation, exact rational rhythmic duration math, and CLI invocation. |
