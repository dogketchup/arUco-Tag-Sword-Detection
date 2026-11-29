# Benchmark @ `d40378cbc3`

Commit `d40378cbc3`: ROI re-detection of undecoded cubes; fix point-filter restart crash  
Run 2026-11-28 21:54, first 900 frames of every video, 12 parallel jobs, 32.4 min. Reproduce: `git checkout d40378cbc3 && make bench BENCH_FRAMES=900`.

## Configurations (the switches in `head.flags`)

| config | Kalman | filter | confidences | contours | shaft lines | blur | ROI |
|---|---|---|---|---|---|---|---|
| points | on | points | fixed | on | off | off | off |
| rigid+adapt | on | rigid | adaptive | on | off | off | off |
| rigid+lines | on | rigid | adaptive | on | on | off | off |
| points+roi | on | points | fixed | on | off | off | on |
| rigid+adapt+roi | on | rigid | adaptive | on | off | off | on |
| rigid+lines+roi | on | rigid | adaptive | on | on | off | on |

## Summary per configuration (median over all video x sword pairs)

Lower is better for jitter, jumps and length spread; coverage higher is better; NIS ~2.4 = consistent.

| config | pairs | coverage % | jitter med (mm) | jitter p90 (mm) | jumps/100 | len spread (mm) | speed p95 (m/s) | ghost % | NIS | fps |
|---|---|---|---|---|---|---|---|---|---|---|
| points | 17 | 72.6 | 9.8 | 51.0 | 0.57 | 12.1 | 1.71 | 0.0 | 0.000 | 5.3 |
| rigid+adapt | 17 | 72.6 | 11.8 | 49.9 | 0.56 | 0.0 | 1.43 | 16.8 | 0.060 | 5.2 |
| rigid+lines | 17 | 74.8 | 15.1 | 62.4 | 0.61 | 0.0 | 1.72 | 13.1 | 0.080 | 3.6 |
| points+roi | 17 | 72.6 | 9.7 | 53.1 | 0.44 | 13.9 | 1.85 | 0.0 | 0.000 | 3.4 |
| rigid+adapt+roi | 18 | 72.4 | 9.6 | 49.0 | 0.54 | 0.0 | 1.42 | 21.1 | 0.055 | 3.7 |
| rigid+lines+roi | 18 | 74.7 | 11.9 | 54.8 | 0.36 | 0.0 | 1.62 | 17.4 | 0.065 | 2.9 |

## iPhone mono

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | points | rigid+adapt | rigid+lines | points+roi | rigid+adapt+roi | rigid+lines+roi |
|---|---|---|---|---|---|---|---|---|
| IMG_7601 | sword_2 | 57 | 72 / 26 / 1.8 | 72 / 34 / 1.2 | 78 / 57 / 4.4 | 72 / 28 / 1.8 | 72 / 35 / 1.2 | 78 / 57 / 4.4 |
| IMG_7602 | sword_2 | 44 | 56 / 30 / 2.1 | 56 / 39 / 1.1 | 57 / 42 / 1.0 | 56 / 44 / 2.1 | 56 / 39 / 1.1 | 57 / 42 / 1.0 |
| IMG_7606 | sword_2 | 61 | 73 / 29 / 1.5 | 73 / 30 / 1.2 | 75 / 32 / 1.3 | 73 / 30 / 1.5 | 73 / 30 / 1.2 | 75 / 32 / 1.3 |
| IMG_7607 | sword_2 | 61 | 71 / 33 / 1.2 | 71 / 31 / 1.2 | 75 / 36 / 0.9 | 71 / 33 / 1.2 | 71 / 31 / 1.2 | 75 / 36 / 0.9 |
| IMG_7608 | sword_2 | 71 | 78 / 14 / 0.6 | 78 / 13 / 0.3 | 81 / 14 / 0.3 | 78 / 14 / 0.6 | 78 / 13 / 0.3 | 81 / 14 / 0.3 |

## stereo live

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | points | rigid+adapt | rigid+lines | points+roi | rigid+adapt+roi | rigid+lines+roi |
|---|---|---|---|---|---|---|---|---|
| session_20261127_165235 | sword_1 | 46 | 50 / 101 / 0.0 | 50 / 97 / 0.0 | 54 / 164 / 0.0 | 54 / 119 / 0.0 | 53 / 100 / 0.0 | 56 / 131 / 0.0 |
| session_20261127_165235 | sword_2 | 89 | 92 / 116 / 0.0 | 92 / 99 / 0.0 | 94 / 100 / 0.0 | 92 / 132 / 0.0 | 92 / 99 / 0.0 | 94 / 108 / 0.0 |
| session_20261127_170748 | sword_1 | 51 | 53 / 162 / 0.0 | 53 / 153 / 0.0 | 59 / 270 / 0.0 | 56 / 159 / 0.0 | 56 / 146 / 0.0 | 60 / 189 / 0.0 |
| session_20261127_170748 | sword_2 | 42 | 47 / 140 / 0.0 | 47 / 131 / 0.0 | 52 / 180 / 0.0 | 49 / 148 / 0.0 | 49 / 143 / 0.0 | 53 / 162 / 0.0 |
| session_20261127_171339 | sword_1 | 89 | 91 / 170 / 0.0 | 91 / 172 / 0.0 | 94 / 215 / 0.0 | 95 / 211 / 0.0 | 96 / 165 / 0.0 | 95 / 178 / 0.0 |
| session_20261127_171339 | sword_2 | 18 | 22 / 87 / 0.0 | 22 / 96 / 0.0 | 26 / 337 / 0.0 | 24 / 94 / 0.0 | 25 / 120 / 0.0 | 26 / 170 / 0.0 |

## stereo take (stereo_v2.json)

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | points | rigid+adapt | rigid+lines | points+roi | rigid+adapt+roi | rigid+lines+roi |
|---|---|---|---|---|---|---|---|---|
| sword1_basecube | sword_1 | 100 | 100 / 35 / 0.3 | 100 / 50 / 1.8 | 100 / 50 / 2.2 | 100 / 35 / 0.3 | 100 / 50 / 1.7 | 100 / 52 / 2.1 |
| sword1_tipcube | sword_1 | 97 | 99 / 51 / 1.0 | 99 / 41 / 0.6 | 99 / 48 / 0.5 | 99 / 53 / 0.6 | 99 / 48 / 0.8 | 99 / 45 / 0.5 |
| sword1_tipcube | sword_2 | 1 | – | – | – | – | 5 / 11 / 0.0 | 5 / 11 / 0.0 |
| sword1_tipcube_redo | sword_1 | 70 | 73 / 7 / 0.5 | 73 / 6 / 0.3 | 73 / 7 / 0.6 | 73 / 7 / 0.0 | 73 / 7 / 0.0 | 73 / 8 / 0.0 |
| sword2_basecube | sword_2 | 100 | 100 / 68 / 2.9 | 100 / 80 / 5.4 | 100 / 82 / 5.3 | 100 / 65 / 2.8 | 100 / 71 / 4.3 | 100 / 77 / 4.1 |
| sword2_tipcube | sword_2 | 98 | 100 / 33 / 1.6 | 100 / 48 / 4.3 | 100 / 62 / 5.0 | 100 / 25 / 0.4 | 100 / 38 / 3.4 | 100 / 51 / 5.0 |
| sword2_turnaround_full | sword_2 | 23 | 26 / 96 / 6.4 | 26 / 96 / 6.4 | 26 / 176 / 13.2 | 26 / 109 / 6.4 | 26 / 120 / 8.1 | 26 / 162 / 13.2 |

## Not scored

- `recordings/iphone_20261128/IMG_7598.MOV`: 1440x1920: no calibration for this format
- `recordings/iphone_20261128/IMG_7599.MOV`: 1440x1920: no calibration for this format
- `recordings/iphone_20261128/IMG_7600.MOV`: 1440x1920: no calibration for this format
- IMG_7603 (iPhone mono): no sword measured
- IMG_7604 (iPhone mono): no sword measured
- IMG_7605 (iPhone mono): no sword measured
- IMG_7609 (iPhone mono): no sword measured

## Metric definitions

- coverage: frames with a valid pose; measured: frames with a cube measurement (same for all configs except contours). Ghost frames (the filter's prediction while lost) are not counted as valid.
- jitter: tip |second difference| over consecutive valid frames (mm); jumps: second differences above 300 m/s² x dt² + 6 cm, per 100 valid frames.
- len spread: p95 - p5 of the base-to-tip distance (0 for the rigid filter by construction).
- NIS: median normalised innovation squared of accepted cube measurements (3 numbers: ~2.4 if the filter is consistent).

Raw numbers: `bench_d40378cbc3.csv`.
