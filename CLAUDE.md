# Project rules for Claude

## Prompt log (mandatory)
- Every user command/prompt given to Claude in this repo MUST be appended verbatim to `PROMPT_LOG.md`
  (newest at the bottom), with the date, before or while doing the work.
- After finishing the work for that prompt, append a short **Summary of what was done** under the same
  entry: files created/changed, commands run that matter, results/numbers, and open issues.
- Never rewrite or delete earlier entries; only append.
- Prompts sent as "btw" side questions are logged too, with the label **"(btw side question)"** in the heading:
  the question verbatim (if it isn't visible in the main conversation, reconstruct it and say so) and a short
  summary of the answer, like any other prompt.

## Project context
- Overall spec: `Prompt.txt` (shinai ArUco pose pipeline -> Kalman -> UDP/MuJoCo, C++ port, web UI, tutorials).
- Python env: `.venv/` (create with `uv venv .venv && uv pip install --python .venv/bin/python opencv-python numpy`).
- Stereo camera: "3D USB Camera" (USB 32e4:2b10) is ONE V4L2 device (`/dev/video2`) streaming both
  eyes side by side (MJPG 3200x1200 / 2560x720 / 1600x600 / 1280x480 / 640x240). Left half = camera 1.
  `/dev/video0` is a separate mono HD webcam.
- MeshCalibrate's `stereo_calibrate.py --webcam A B` expects two devices; for the SBS camera use
  `calibration/capture_sbs_pairs.py` and then `--left/--right`.
- Calibration rig "Target 1" = tags 80-91 (DICT_ARUCO_ORIGINAL, 35 mm, 100 mm faces);
  "Target 2" = tags 92-103.
- Layout: `shinai/` Python tracker (+ `web/`), `viz/mujoco_viewer.py`, `cpp/` C++ port (keep it in sync with
  `shinai/pose.py` + `kalman.py`; `tests/test_cpp_parity.py` checks it), `tests/` synthetic stereo tests
  (`.venv/bin/python -m pytest tests -q`). After editing `swords.json` run `python -m shinai export-model`.
