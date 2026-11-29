# Benchmark @ `95f17403ea-dirty`

Commit `95f17403ea`: Texture: gap filler only (no texture update in frames where a cube decoded)  
**Working tree had uncommitted changes.**  Run 2026-11-29 12:08, first 900 frames of every video, 12 parallel jobs, 10.7 min. Reproduce: `git checkout 95f17403ea && make bench BENCH_FRAMES=900`.

## Configurations (the switches in `head.flags`)

| config | Kalman | filter | confidences | contours | shaft lines | blur | ROI |
|---|---|---|---|---|---|---|---|
| rigid+lines+roi | on | rigid | adaptive | on | on | off | on |
| rigid+lines+roi+tex | on | rigid | adaptive | on | on | off | on |

## Summary per configuration (median over all video x sword pairs)

Lower is better for jitter, jumps and length spread; coverage higher is better; NIS ~2.4 = consistent.

| config | pairs | coverage % | jitter med (mm) | jitter p90 (mm) | jumps/100 | len spread (mm) | speed p95 (m/s) | ghost % | NIS | fps |
|---|---|---|---|---|---|---|---|---|---|---|
| rigid+lines+roi | 20 | 74.4 | 24.1 | 113.1 | 0.53 | 0.0 | 2.10 | 21.5 | 0.080 | 4.1 |
| rigid+lines+roi+tex | 19 | 80.9 | 16.5 | 112.6 | 0.72 | 0.0 | 1.95 | 13.0 | 0.080 | 4.0 |

## iPhone mono

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | rigid+lines+roi | rigid+lines+roi+tex |
|---|---|---|---|---|
| IMG_7601 | sword_2 | 57 | 78 / 59 / 4.9 | 87 / 83 / 4.7 |
| IMG_7602 | sword_2 | 44 | 57 / 42 / 1.0 | 65 / 56 / 2.5 |
| IMG_7606 | sword_2 | 61 | 75 / 32 / 1.3 | 81 / 41 / 1.9 |
| IMG_7607 | sword_2 | 62 | 75 / 40 / 0.9 | 82 / 52 / 1.8 |
| IMG_7608 | sword_2 | 71 | 81 / 14 / 0.3 | 89 / 23 / 0.5 |

## stereo live

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | rigid+lines+roi | rigid+lines+roi+tex |
|---|---|---|---|---|
| session_20261127_165235 | sword_1 | 44 | 56 / 144 / 0.0 | 64 / 182 / 0.0 |
| session_20261127_165235 | sword_2 | 90 | 94 / 112 / 0.0 | 97 / 113 / 0.0 |
| session_20261127_170748 | sword_1 | 50 | 61 / 286 / 0.0 | 64 / 297 / 0.0 |
| session_20261127_170748 | sword_2 | 43 | 53 / 171 / 0.0 | 60 / 203 / 0.0 |
| session_20261127_171339 | sword_1 | 91 | 97 / 192 / 0.0 | 99 / 221 / 0.0 |
| session_20261127_171339 | sword_2 | 18 | 30 / 213 / 0.0 | 39 / 398 / 0.0 |
| session_20261129_002053 | sword_2 | 31 | 43 / 1477 / 0.0 | 51 / 1172 / 0.0 |
| session_20261129_002526 | sword_2 | 34 | 36 / 1229 / 0.0 | 39 / 1138 / 0.0 |

## stereo take (stereo_v2.json)

Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.

| video | sword | measured % | rigid+lines+roi | rigid+lines+roi+tex |
|---|---|---|---|---|
| sword1_basecube | sword_1 | 100 | 100 / 69 / 4.1 | 100 / 69 / 4.1 |
| sword1_tipcube | sword_1 | 96 | 99 / 54 / 0.8 | 99 / 57 / 1.7 |
| sword1_tipcube | sword_2 | 1 | 4 / 202 / 21.2 | – |
| sword1_tipcube_redo | sword_1 | 70 | 74 / 8 / 0.1 | 77 / 8 / 0.7 |
| sword2_basecube | sword_2 | 100 | 100 / 114 / 8.3 | 100 / 114 / 8.3 |
| sword2_tipcube | sword_2 | 97 | 100 / 38 / 1.2 | 100 / 45 / 2.8 |
| sword2_turnaround_full | sword_2 | 23 | 26 / 150 / 12.0 | 26 / 160 / 13.7 |

## Not scored

- `recordings/iphone_20261128/IMG_7598.MOV`: 1440x1920: no calibration for this format
- `recordings/iphone_20261128/IMG_7599.MOV`: 1440x1920: no calibration for this format
- `recordings/iphone_20261128/IMG_7600.MOV`: 1440x1920: no calibration for this format
- IMG_7604 (iPhone mono): no sword measured
- IMG_7605 (iPhone mono): no sword measured
- IMG_7603 (iPhone mono): no sword measured
- IMG_7609 (iPhone mono): no sword measured

## Metric definitions

- coverage: frames with a valid pose; measured: frames with a cube measurement (same for all configs except contours). Ghost frames (the filter's prediction while lost) are not counted as valid.
- jitter: tip |second difference| over consecutive valid frames (mm); jumps: second differences above 300 m/s² x dt² + 6 cm, per 100 valid frames.
- len spread: p95 - p5 of the base-to-tip distance (0 for the rigid filter by construction).
- NIS: median normalised innovation squared of accepted cube measurements (3 numbers: ~2.4 if the filter is consistent).

Raw numbers: `bench_95f17403ea-dirty.csv`.
