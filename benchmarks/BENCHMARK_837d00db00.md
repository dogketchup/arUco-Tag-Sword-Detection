# Benchmark @ `837d00db00`

Commit `837d00db00`: Adaptive ROI zoom from the Kalman prediction: covariance ellipse window, far-depth zoom, pixel budget  
Run 2026-11-28 22:24, first 900 frames of every video, 12 parallel jobs, 20.5 min. Reproduce: `git checkout 837d00db00 && make bench BENCH_FRAMES=900`.

## Configurations (the switches in `head.flags`)

| config | Kalman | filter | confidences | contours | shaft lines | blur | ROI |
|---|---|---|---|---|---|---|---|
| rigid+adapt | on | rigid | adaptive | on | off | off | off |
| rigid+lines | on | rigid | adaptive | on | on | off | off |
| rigid+adapt+roi | on | rigid | adaptive | on | off | off | on |
| rigid+lines+roi | on | rigid | adaptive | on | on | off | on |

## Summary per configuration (median over all video x sword pairs)

Lower is better for jitter, jumps and length spread; coverage higher is better; NIS ~2.4 = consistent.

| config | pairs | coverage % | jitter med (mm) | jitter p90 (mm) | jumps/100 | len spread (mm) | speed p95 (m/s) | ghost % | NIS | fps |
|---|---|---|---|---|---|---|---|---|---|---|
| rigid+adapt | 17 | 72.6 | 11.8 | 49.9 | 0.56 | 0.0 | 1.43 | 16.8 | 0.060 | 5.2 |
| rigid+lines | 17 | 74.8 | 15.1 | 62.4 | 0.61 | 0.0 | 1.72 | 13.1 | 0.080 | 4.0 |
| rigid+adapt+roi | 18 | 72.6 | 9.6 | 48.6 | 0.76 | 0.0 | 1.45 | 21.1 | 0.062 | 4.3 |
| rigid+lines+roi | 18 | 74.9 | 11.8 | 59.0 | 0.58 | 0.0 | 1.90 | 17.2 | 0.075 | 3.3 |

## iPhone mono

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | rigid+adapt | rigid+lines | rigid+adapt+roi | rigid+lines+roi |
|---|---|---|---|---|---|---|
| IMG_7601 | sword_2 | 57 | 72 / 34 / 1.2 | 78 / 57 / 4.4 | 73 / 36 / 1.2 | 78 / 59 / 4.9 |
| IMG_7602 | sword_2 | 44 | 56 / 39 / 1.1 | 57 / 42 / 1.0 | 56 / 39 / 1.1 | 57 / 42 / 1.0 |
| IMG_7606 | sword_2 | 61 | 73 / 30 / 1.2 | 75 / 32 / 1.3 | 73 / 30 / 1.2 | 75 / 32 / 1.3 |
| IMG_7607 | sword_2 | 62 | 71 / 31 / 1.2 | 75 / 36 / 0.9 | 71 / 31 / 1.2 | 75 / 40 / 0.9 |
| IMG_7608 | sword_2 | 71 | 78 / 13 / 0.3 | 81 / 14 / 0.3 | 78 / 13 / 0.3 | 81 / 14 / 0.3 |

## stereo live

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | rigid+adapt | rigid+lines | rigid+adapt+roi | rigid+lines+roi |
|---|---|---|---|---|---|---|
| session_20261127_165235 | sword_1 | 46 | 50 / 97 / 0.0 | 54 / 164 / 0.0 | 55 / 110 / 0.0 | 56 / 143 / 0.0 |
| session_20261127_165235 | sword_2 | 90 | 92 / 99 / 0.0 | 94 / 100 / 0.0 | 92 / 100 / 0.0 | 94 / 104 / 0.0 |
| session_20261127_170748 | sword_1 | 51 | 53 / 153 / 0.0 | 59 / 270 / 0.0 | 55 / 144 / 0.0 | 61 / 235 / 0.0 |
| session_20261127_170748 | sword_2 | 44 | 47 / 131 / 0.0 | 52 / 180 / 0.0 | 50 / 128 / 0.0 | 54 / 196 / 0.0 |
| session_20261127_171339 | sword_1 | 91 | 91 / 172 / 0.0 | 94 / 215 / 0.0 | 95 / 166 / 0.0 | 97 / 184 / 0.0 |
| session_20261127_171339 | sword_2 | 20 | 22 / 96 / 0.0 | 26 / 337 / 0.0 | 26 / 104 / 0.0 | 30 / 214 / 0.0 |

## stereo take (stereo_v2.json)

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | rigid+adapt | rigid+lines | rigid+adapt+roi | rigid+lines+roi |
|---|---|---|---|---|---|---|
| sword1_basecube | sword_1 | 100 | 100 / 50 / 1.8 | 100 / 50 / 2.2 | 100 / 50 / 1.8 | 100 / 53 / 2.1 |
| sword1_tipcube | sword_1 | 96 | 99 / 41 / 0.6 | 99 / 48 / 0.5 | 99 / 47 / 1.8 | 99 / 59 / 1.8 |
| sword1_tipcube | sword_2 | 1 | – | – | 4 / 41 / 0.0 | 4 / 53 / 0.0 |
| sword1_tipcube_redo | sword_1 | 70 | 73 / 6 / 0.3 | 73 / 7 / 0.6 | 73 / 7 / 0.5 | 74 / 8 / 0.0 |
| sword2_basecube | sword_2 | 100 | 100 / 80 / 5.4 | 100 / 82 / 5.3 | 100 / 76 / 4.9 | 100 / 74 / 4.4 |
| sword2_tipcube | sword_2 | 98 | 100 / 48 / 4.3 | 100 / 62 / 5.0 | 100 / 35 / 3.1 | 100 / 46 / 3.8 |
| sword2_turnaround_full | sword_2 | 22 | 26 / 96 / 6.4 | 26 / 176 / 13.2 | 26 / 122 / 8.1 | 26 / 178 / 14.1 |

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

Raw numbers: `bench_837d00db00.csv`.
