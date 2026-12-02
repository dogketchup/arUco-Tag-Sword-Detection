# Benchmark: OpenCV ArUco vs YOLO pose for locating the opponent

Built 2026-12-02 05:51 by `analysis/bench_opencv_yolo.py` on `data/fights/shinai_takes_20261129` (sparring takes, camera worn by one fencer). **ArUco** = the tag tracker's opponent-sword hilt where its cube was decoded; **YOLO** = YOLOv8n-pose hands (OpenCV DNN), on the same ~20 Hz timeline.

## Current calibration: `calibration/stereo.json`

| take | s | ArUco | YOLO | both | either | YOLO stereo | hands vs hilt median (m) | p75 | range bias (m) |
|---|---|---|---|---|---|---|---|---|---|
| 132904 | 72 | 3 % | 74 % | 3 % | 74 % | 52 % | 0.41 | 0.65 | 0.16 |
| 133104 | 29 | 8 % | 73 % | 7 % | 74 % | 47 % | 0.32 | 0.41 | 0.26 |
| 133136 | 16 | 11 % | 87 % | 10 % | 88 % | 63 % | 0.24 | 0.28 | -0.05 |
| 133155 | 32 | 1 % | 81 % | 1 % | 81 % | 67 % | 0.14 | 0.16 | 0.02 |
| 133231 | 18 | 0 % | 90 % | 0 % | 90 % | 75 % | - | - | - |
| 133809 | 53 | 5 % | 86 % | 5 % | 86 % | 71 % | 0.69 | 0.83 | 0.58 |
| **all** | | **4 %** | **80 %** | 4 % | **80 %** | 61 % | 0.43 (n=174) | | 0.26 |

## Baseline calibration: `data/datasets/shinai_takes_20261129/calibration/stereo.json`

| take | s | ArUco | YOLO | both | either | YOLO stereo | hands vs hilt median (m) | p75 | range bias (m) |
|---|---|---|---|---|---|---|---|---|---|
| 132904 | 72 | 3 % | 74 % | 3 % | 74 % | 1 % | 0.62 | 1.40 | 0.37 |
| 133104 | 29 | 7 % | 73 % | 7 % | 74 % | 0 % | 0.80 | 0.94 | 0.72 |
| 133136 | 16 | 11 % | 87 % | 10 % | 88 % | 1 % | 0.40 | 0.52 | 0.33 |
| 133155 | 32 | 1 % | 81 % | 1 % | 81 % | 0 % | 0.54 | 0.61 | 0.47 |
| 133231 | 18 | 0 % | 90 % | 0 % | 90 % | 0 % | - | - | - |
| 133809 | 53 | 5 % | 86 % | 5 % | 86 % | 0 % | 0.92 | 1.08 | 0.83 |
| **all** | | **4 %** | **80 %** | 4 % | **80 %** | 1 % | 0.71 (n=165) | | 0.59 |

## Speed

40 frames of `raw125_20261129_133104` (800x600 per eye), 2 OpenCV threads, no OpenCL, this machine (`Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz`), load average 8.6 while measuring (absolute times rise with other load; the ratio is the point).

| step | ms per stereo frame |
|---|---|
| ArUco detection, both eyes | 11.2 |
| YOLOv8n-pose, both eyes (640x640) | 252.5 |
| whole tag tracker (detect + ROI + poses + filters + decode, from track.json) | 72.0 |

## Reading it

- **Coverage:** YOLO finds the opponent in 80 % of the samples, the tags in 4 %: at this resolution the opponent's tags are ~10 px, the person is ~300 px. Together: 80 %.
- **Accuracy:** where both see the opponent, the YOLO hands are 0.43 m from the tag-measured hilt (median; range bias 0.26 m). The tags are the accurate measurement (cm level when decoded); YOLO is the always-on, coarse one.
- **Calibration:** YOLO stereo depth was usable in 1 % of the samples with the baseline calibration and 61 % with the current one; tag coverage 4 % -> 4 %.
- **Cost:** YOLO costs 22.5x the ArUco detection per frame on this CPU: fine offline, too slow for the live 120 fps tracker without a GPU.
