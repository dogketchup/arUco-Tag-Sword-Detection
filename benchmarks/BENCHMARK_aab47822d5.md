# Benchmark @ `aab47822d5`

Commit `aab47822d5`: bench: one thread per job (26% faster on 12 cores, identical results); --threads-per-job  
Run 2026-11-28 21:06, first 900 frames of every video, 12 parallel jobs, 46.9 min. Reproduce: `git checkout aab47822d5 && make bench BENCH_FRAMES=900`.

## Configurations (the switches in `head.flags`)

| config | Kalman | filter | confidences | contours | shaft lines | blur |
|---|---|---|---|---|---|---|
| raw | off | points | fixed | on | off | off |
| points | on | points | fixed | on | off | off |
| points+adapt | on | points | adaptive | on | off | off |
| points+lines | on | points | adaptive | on | on | off |
| rigid | on | rigid | fixed | on | off | off |
| rigid+adapt | on | rigid | adaptive | on | off | off |
| rigid+lines | on | rigid | adaptive | on | on | off |
| rigid+lines+blur | on | rigid | adaptive | on | on | on |
| rigid+lines+blur-contours | on | rigid | adaptive | off | on | on |

## Summary per configuration (median over all video x sword pairs)

Lower is better for jitter, jumps and length spread; coverage higher is better; NIS ~2.4 = consistent.

| config | pairs | coverage % | jitter med (mm) | jitter p90 (mm) | jumps/100 | len spread (mm) | speed p95 (m/s) | ghost % | NIS | fps |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | 17 | 61.2 | 16.8 | 61.9 | 1.00 | 0.0 | 1.49 | 0.0 | 0.000 | 6.0 |
| points | 17 | 72.6 | 9.8 | 51.0 | 0.57 | 12.1 | 1.71 | 0.0 | 0.000 | 6.3 |
| points+adapt | 17 | 72.6 | 9.8 | 56.3 | 0.57 | 14.0 | 1.73 | 0.0 | 0.000 | 6.3 |
| points+lines | 16 | 75.8 | 12.9 | 63.1 | 0.49 | 19.4 | 2.34 | 0.0 | 0.000 | 4.2 |
| rigid | 17 | 72.6 | 11.1 | 63.3 | 0.56 | 0.0 | 1.49 | 16.8 | 0.000 | 6.1 |
| rigid+adapt | 17 | 72.6 | 11.8 | 49.9 | 0.56 | 0.0 | 1.43 | 16.8 | 0.060 | 6.2 |
| rigid+lines | 17 | 74.8 | 15.1 | 62.4 | 0.61 | 0.0 | 1.72 | 13.1 | 0.080 | 4.0 |
| rigid+lines+blur | 17 | 74.8 | 15.3 | 81.5 | 0.91 | 0.0 | 2.00 | 13.1 | 0.080 | 3.3 |
| rigid+lines+blur-contours | 17 | 76.4 | 19.2 | 152.1 | 1.20 | 0.0 | 2.76 | 11.7 | 0.080 | 3.5 |

## iPhone mono

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | raw | points | points+adapt | points+lines | rigid | rigid+adapt | rigid+lines | rigid+lines+blur | rigid+lines+blur-contours |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IMG_7601 | sword_2 | 56 | 57 / 27 / 1.9 | 72 / 26 / 1.8 | 72 / 26 / 1.8 | 76 / 36 / 2.5 | 72 / 27 / 1.2 | 72 / 34 / 1.2 | 78 / 57 / 4.4 | 78 / 57 / 4.4 | 76 / 49 / 2.2 |
| IMG_7602 | sword_2 | 44 | 44 / 32 / 1.0 | 56 / 30 / 2.1 | 56 / 30 / 2.1 | 56 / 32 / 2.1 | 56 / 42 / 1.1 | 56 / 39 / 1.1 | 57 / 42 / 1.0 | 57 / 44 / 1.0 | 56 / 63 / 1.6 |
| IMG_7606 | sword_2 | 58 | 61 / 31 / 1.3 | 73 / 29 / 1.5 | 73 / 29 / 1.5 | 77 / 35 / 1.4 | 73 / 30 / 1.2 | 73 / 30 / 1.2 | 75 / 32 / 1.3 | 75 / 32 / 1.5 | 75 / 48 / 1.9 |
| IMG_7607 | sword_2 | 57 | 61 / 38 / 1.3 | 71 / 33 / 1.2 | 71 / 33 / 1.2 | 75 / 44 / 1.5 | 71 / 35 / 0.9 | 71 / 31 / 1.2 | 75 / 36 / 0.9 | 75 / 36 / 0.9 | 77 / 77 / 1.7 |
| IMG_7608 | sword_2 | 71 | 71 / 15 / 0.3 | 78 / 14 / 0.6 | 78 / 14 / 0.6 | 82 / 16 / 0.5 | 78 / 14 / 0.3 | 78 / 13 / 0.3 | 81 / 14 / 0.3 | 81 / 14 / 0.3 | 83 / 19 / 0.4 |

## stereo live

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | raw | points | points+adapt | points+lines | rigid | rigid+adapt | rigid+lines | rigid+lines+blur | rigid+lines+blur-contours |
|---|---|---|---|---|---|---|---|---|---|---|---|
| session_20261127_165235 | sword_1 | 32 | 42 / 81 / 0.0 | 50 / 101 / 0.0 | 50 / 101 / 0.0 | 54 / 160 / 0.4 | 50 / 103 / 0.0 | 50 / 97 / 0.0 | 54 / 164 / 0.0 | 52 / 152 / 0.0 | 49 / 338 / 1.1 |
| session_20261127_165235 | sword_2 | 81 | 89 / 112 / 0.0 | 92 / 116 / 0.0 | 92 / 116 / 0.0 | 93 / 124 / 0.0 | 92 / 104 / 0.0 | 92 / 99 / 0.0 | 94 / 100 / 0.0 | 94 / 108 / 0.0 | 91 / 295 / 0.1 |
| session_20261127_170748 | sword_1 | 39 | 46 / 144 / 0.0 | 53 / 162 / 0.0 | 53 / 162 / 0.0 | 58 / 236 / 0.0 | 53 / 161 / 0.0 | 53 / 153 / 0.0 | 59 / 270 / 0.0 | 58 / 274 / 0.0 | 54 / 382 / 0.0 |
| session_20261127_170748 | sword_2 | 38 | 38 / 117 / 0.0 | 47 / 140 / 0.0 | 47 / 140 / 0.0 | 51 / 258 / 0.0 | 47 / 122 / 0.0 | 47 / 131 / 0.0 | 52 / 180 / 0.0 | 51 / 190 / 0.0 | 51 / 281 / 0.0 |
| session_20261127_171339 | sword_1 | 77 | 85 / 148 / 0.0 | 91 / 170 / 0.0 | 91 / 170 / 0.0 | 93 / 189 / 0.0 | 91 / 167 / 0.0 | 91 / 172 / 0.0 | 94 / 215 / 0.0 | 94 / 220 / 0.0 | 89 / 301 / 0.0 |
| session_20261127_171339 | sword_2 | 13 | 16 / 113 / 0.0 | 22 / 87 / 0.0 | 22 / 87 / 0.0 | 26 / 205 / 0.0 | 22 / 94 / 0.0 | 22 / 96 / 0.0 | 26 / 337 / 0.0 | 26 / 342 / 0.0 | 23 / 399 / 0.0 |

## stereo take (stereo_v2.json)

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | raw | points | points+adapt | points+lines | rigid | rigid+adapt | rigid+lines | rigid+lines+blur | rigid+lines+blur-contours |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sword1_basecube | sword_1 | 98 | 100 / 62 / 1.7 | 100 / 35 / 0.3 | 100 / 35 / 0.3 | 100 / 39 / 0.3 | 100 / 41 / 0.6 | 100 / 50 / 1.8 | 100 / 50 / 2.2 | 100 / 50 / 2.2 | 100 / 95 / 6.1 |
| sword1_tipcube | sword_1 | 89 | 89 / 59 / 1.4 | 99 / 51 / 1.0 | 99 / 56 / 1.2 | 99 / 57 / 1.1 | 99 / 69 / 3.8 | 99 / 41 / 0.6 | 99 / 48 / 0.5 | 99 / 50 / 1.1 | 99 / 44 / 0.8 |
| sword1_tipcube_redo | sword_1 | 69 | 70 / 9 / 0.0 | 73 / 7 / 0.5 | 73 / 9 / 0.5 | 74 / 13 / 0.5 | 73 / 9 / 0.3 | 73 / 6 / 0.3 | 73 / 7 / 0.6 | 73 / 9 / 0.9 | 74 / 17 / 1.2 |
| sword2_basecube | sword_2 | 92 | 100 / 122 / 8.2 | 100 / 68 / 2.9 | 100 / 68 / 2.9 | 100 / 69 / 2.8 | 100 / 63 / 3.0 | 100 / 80 / 5.4 | 100 / 82 / 5.3 | 100 / 82 / 5.3 | 100 / 152 / 10.3 |
| sword2_tipcube | sword_2 | 89 | 95 / 38 / 1.2 | 100 / 33 / 1.6 | 100 / 42 / 2.1 | – | 100 / 39 / 4.1 | 100 / 48 / 4.3 | 100 / 62 / 5.0 | 100 / 349 / 17.1 | 100 / 219 / 13.6 |
| sword2_turnaround_full | sword_2 | 16 | 21 / 143 / 8.1 | 26 / 96 / 6.4 | 26 / 94 / 4.7 | 26 / 110 / 7.7 | 26 / 104 / 7.3 | 26 / 96 / 6.4 | 26 / 176 / 13.2 | 26 / 276 / 18.4 | 26 / 536 / 25.6 |

## Not scored

- `recordings/iphone_20261128/IMG_7598.MOV`: 1440x1920: no calibration for this format
- `recordings/iphone_20261128/IMG_7599.MOV`: 1440x1920: no calibration for this format
- `recordings/iphone_20261128/IMG_7600.MOV`: 1440x1920: no calibration for this format
- IMG_7603 (iPhone mono): no sword measured
- IMG_7604 (iPhone mono): no sword measured
- IMG_7605 (iPhone mono): no sword measured
- IMG_7609 (iPhone mono): no sword measured
- sword2_tipcube (stereo take (stereo_v2.json)): ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The detected shape was (6,) + inhomogeneous part.

## Metric definitions

- coverage: frames with a valid pose; measured: frames with a cube measurement (same for all configs except contours). Ghost frames (the filter's prediction while lost) are not counted as valid.
- jitter: tip |second difference| over consecutive valid frames (mm); jumps: second differences above 300 m/s² x dt² + 6 cm, per 100 valid frames.
- len spread: p95 - p5 of the base-to-tip distance (0 for the rigid filter by construction).
- NIS: median normalised innovation squared of accepted cube measurements (3 numbers: ~2.4 if the filter is consistent).

Raw numbers: `bench_aab47822d5.csv`.
