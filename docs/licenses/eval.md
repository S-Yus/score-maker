# Evaluation & Dataset Generation Licenses (`eval`)

All dependencies and assets used by `eval/` (`eval/generate_dataset.py`, `eval/run_eval.py`, `eval/e2e/`) are permissive and compatible with commercial use:

| Component / Package | Version (installed) | License | Commercial Use | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| `mir_eval` | 0.8.2 | MIT | Yes | Onset F1 evaluation (`mir_eval.onset.f_measure`) |
| `mido` | 1.3.3 | MIT | Yes | Standard MIDI file generation for synthetic dataset |
| `pretty_midi` | 0.2.11.post0 | MIT | Yes | MIDI utilities / compatibility |
| `playwright` | 1.65.2 | Apache-2.0 | Yes | Browser E2E test automation (`eval/e2e/test_e2e.py`) |
| `numpy` | - | BSD-3-Clause | Yes | DSP synthesis and array math |
| `scipy` | - | BSD-3-Clause | Yes | Butterworth filtering for drum/accompaniment synthesis |
| `soundfile` | - | BSD-3-Clause | Yes | 44.1 kHz PCM_16 WAV file writing/reading |
| `pydantic` | - | MIT | Yes | Ground-truth `DrumEventList`, `BeatGrid`, `QuantizedScore` validation |
| `pyyaml` | - | MIT | Yes | Loading `config/default.yaml` |
| `pytest` | - | MIT | Yes | Running `eval/tests/` and `eval/e2e/` |
| Synthetic Audio Kit | N/A (in-repo) | Project License | Yes | Original pure-Python DSP drum & accompaniment synthesis (no external SoundFonts) |
