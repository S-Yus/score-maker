# Drum Score Maker — Evaluation Report

- **Mode**: `full-pipeline`
- **Tracks evaluated**: 24/24
- **BPM Accuracy (±2%)**: 91.7%
- **Overall Onset F1 (±50ms)**: 97.0%
- **Quantization Slot Accuracy**: 93.1%
- **Underfull/Overfull Bar Errors**: 0
- **Avg Extrapolated 3-min Processing Time**: 33.8s

## Per-Instrument Onset F1 Summary

| Instrument Group | Mean F1 (±50ms) | Tracks Present |
| :--- | :---: | :---: |
| kick | 99.1% | 24 |
| snare | 96.4% | 24 |
| hihat | 88.9% | 23 |
| toms | 84.8% | 4 |
| cymbals | 92.3% | 11 |

## Per-Track Breakdown

| Track | Category | GT BPM | Est BPM | BPM ±2% | Overall F1 | Kick | Snare | HiHat | Toms | Cymbals | Quant Acc | Bar Err | Time (s) | 3-min Est (s) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| track_01_8beat_70bpm | 8-beat | 70.0 | 69.8 | PASS | 98.1% | 100.0% | 100.0% | 96.8% | N/A | 100.0% | 98.1% | 0 | 4.56 | 57.0 | OK |
| track_02_8beat_92bpm | 8-beat | 92.0 | 90.9 | PASS | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 100.0% | 0 | 2.10 | 34.0 | OK |
| track_03_8beat_120bpm | 8-beat | 120.0 | 120.0 | PASS | 98.1% | 100.0% | 100.0% | 96.8% | N/A | 100.0% | 98.1% | 0 | 1.47 | 30.5 | OK |
| track_04_8beat_ride_145bpm | 8-beat | 145.0 | 142.9 | PASS | 88.2% | 100.0% | 100.0% | 18.2% | N/A | 88.1% | 87.1% | 0 | 1.41 | 34.8 | OK |
| track_05_8beat_fast_180bpm | 8-beat | 180.0 | 176.5 | PASS | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 100.0% | 0 | 1.37 | 41.0 | OK |
| track_06_16beat_funk_96bpm | 16-beat | 96.0 | 96.8 | PASS | 97.3% | 100.0% | 81.5% | 100.0% | N/A | N/A | 97.3% | 0 | 1.99 | 33.6 | OK |
| track_07_16beat_sync_110bpm | 16-beat | 110.0 | 111.1 | PASS | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 100.0% | 0 | 1.43 | 27.4 | OK |
| track_08_16beat_funk_128bpm | 16-beat | 128.0 | 130.4 | PASS | 95.1% | 96.8% | 66.7% | 100.0% | N/A | N/A | 95.7% | 0 | 1.44 | 31.6 | OK |
| track_09_shuffle_84bpm | shuffle | 84.0 | 83.3 | PASS | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 100.0% | 0 | 2.16 | 32.0 | OK |
| track_10_shuffle_115bpm | shuffle | 115.0 | 115.4 | PASS | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 100.0% | 0 | 1.46 | 29.0 | OK |
| track_11_triplet_rock_136bpm | triplet | 136.0 | 136.4 | PASS | 92.4% | 100.0% | 100.0% | N/A | N/A | 89.7% | 95.1% | 0 | 1.41 | 32.6 | OK |
| track_12_ghost_groove_88bpm | ghost | 88.0 | 88.2 | PASS | 96.8% | 100.0% | 90.9% | 100.0% | N/A | N/A | 96.8% | 0 | 2.10 | 32.6 | OK |
| track_13_ghost_groove_104bpm | ghost | 104.0 | 103.5 | PASS | 95.9% | 100.0% | 88.4% | 100.0% | N/A | N/A | 96.8% | 0 | 1.40 | 25.4 | OK |
| track_14_fill_16th_108bpm | fill | 108.0 | 107.1 | PASS | 95.4% | 95.2% | 100.0% | 94.5% | 76.9% | 100.0% | 93.6% | 0 | 1.41 | 26.4 | OK |
| track_15_fill_16th_155bpm | fill | 155.0 | 157.9 | PASS | 95.4% | 95.2% | 100.0% | 96.3% | 85.7% | 100.0% | 95.4% | 0 | 1.41 | 36.9 | OK |
| track_16_fill_triplet_118bpm | fill | 118.0 | 120.0 | PASS | 98.0% | 95.2% | 100.0% | 100.0% | 90.9% | 100.0% | 98.0% | 0 | 1.39 | 28.3 | OK |
| track_17_3_4_waltz_76bpm | 3/4 | 76.0 | 76.9 | PASS | 93.6% | 100.0% | 100.0% | 50.0% | N/A | 54.5% | 68.1% | 0 | 2.12 | 37.4 | OK |
| track_18_3_4_rock_132bpm | 3/4 | 132.0 | 130.4 | PASS | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 100.0% | 0 | 1.39 | 40.6 | OK |
| track_19_6_8_groove_100bpm | 6/8 | 100.0 | 100.0 | PASS | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 100.0% | 0 | 1.45 | 33.1 | OK |
| track_20_6_8_ballad_72bpm | 6/8 | 72.0 | 71.4 | PASS | 91.2% | 100.0% | 85.7% | 0.0% | N/A | 82.9% | 74.6% | 0 | 2.14 | 36.0 | OK |
| track_21_drift_accel_110bpm | tempo_drift | 110.0 | 115.4 | FAIL | 98.1% | 100.0% | 100.0% | 96.8% | N/A | 100.0% | 78.8% | 0 | 1.49 | 30.2 | OK |
| track_22_drift_ritard_130bpm | tempo_drift | 130.0 | 125.0 | FAIL | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 80.8% | 0 | 1.49 | 31.2 | OK |
| track_23_drift_wobble_120bpm | tempo_drift | 120.0 | 120.0 | PASS | 100.0% | 100.0% | 100.0% | 100.0% | N/A | N/A | 85.9% | 0 | 1.47 | 30.4 | OK |
| track_24_full_kit_168bpm | fill | 168.0 | 166.7 | PASS | 95.4% | 95.2% | 100.0% | 96.3% | 85.7% | 100.0% | 95.4% | 0 | 1.40 | 39.3 | OK |
