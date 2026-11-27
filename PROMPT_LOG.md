# Prompt log

Every prompt given to Claude in this repo, verbatim, followed by a summary of what was done.
(Rule defined in `CLAUDE.md`.)

---

## Prompt 0 — original project spec (`Prompt.txt`, verbatim)

> I have a four faced cube with 4 aruCo tags per face totaling 16 detectable ArUcoTags at the forte or base of a kendo shinai
> at the tip of the shinai I have smaller cube with 4 arUco tags to label the orientation of the tip
>
> For cameras I want to be able to specify a web or stereo camera and use the calibration script generated with the AruCo planes from the mesh calibrate repo
>
> my goal is to have a pipeline where camera-> detects aruco tags-> detects camera pose from visible tags and orientation-> deducts the shania position and velocity-> smoothes and estimates said pose with a kalman filter->
> output a stream of sword poses
>
>  this stream should have a visualize option for where a UDP stream pipes into a mujocu sword simulator
>
>  the stream should denote (head, point 1 position, point 2 position, point 1 velocity, point 2 velocity) where depth should be taken from the calibrated stereo camera
>
>  there should be  mujocu UI element for saving the stream to a csv file for a svm classifier
>
>  Once the base case is written in python I want a c++ header and source file  doing essentially the same thing for streaming the pose(use a callback function in main so I can edit later where the stream goes/poses do)
>  and create a web UI that shows the webcamera or stereo display with a 3js representation of the mujocu swords
>
>  the web ui should have a /tutorial endpoint explaining all the math homography and localization /tracking used in this project
>
>  create a tutorial md file for how to run this along with a docker compose file and a place holder cloudflare
>
> I'm attaching an image of the arUco tag shinai, and the smallest number should represet the flase edge of a messer or the spine of a katana
>
> data should also be able to be saved for an imitation policy training set where a judge starts the record, the blade/shinai interactions and poses are logged, and when the jusge stops recording they select (draw, point left, point right, dismiss) as options to add metadata labels for when an RL policy is run on the imitation

---

## 2026-11-27 — Prompt 1

> follow the prompt.txt file, also add a rule to log every command down including this, then summarize what was done in the prompt log, first task is to calibrate the stereo camera attached to this computer and see if the arUco tag stero calibration script generated on /home/yukimi/code/vision/arUco-Tag-Sword-Detection/ArucoPrintModels/Camera Calibration and Target 1 can return camera pose, by viewing the attached rig

### Summary of what was done
**Rule added:** `CLAUDE.md` now requires that every prompt be appended verbatim to this file, followed by a summary.

**Hardware found**
- `/dev/video2`: "3D USB Camera" (32e4:2b10). It is a single side-by-side stereo device: MJPG 3200x1200 = two 1600x1200 eyes, at up to 60 fps.
- `/dev/video0`: a mono USB2.0 HD webcam.

**Environment:** `.venv/` was created with uv (opencv-python 5.1.0, numpy). `.venv/` is listed in `.gitignore`.

**Problem with the generated script:** `stereo_calibrate(1).py --webcam A B` opens two separate devices, so it can't drive this SBS camera.
- Added `calibration/capture_sbs_pairs.py`. It grabs SBS frames and writes `left_XXX.png` and `right_XXX.png` (interactive mode, or `--auto N` for headless).

**Stereo calibration:** `stereo_calibrate(1).py --left 'stereo_frames/left_*.png' --right 'stereo_frames/right_*.png'` (Target 1 rig, tags 80-91, method `planes`), run on 10 pairs. Outputs are `calibration/stereo.json`, `stereo.yaml` and `annotated/`.
- Camera 1: fx 865.8, fy 863.4, cx 774.0, cy 598.1. HFOV about 85.5°.
- Camera 2: fx 867.6, fy 864.5, cx 827.3, cy 586.6.
- Baseline 59.06 mm, relative rotation 0.60°, T = (-59.00, 0.23, -2.55) mm.
- Stereo reprojection RMS 1.22 px. Epipolar Sampson error: mean 0.23 px, max 2.74 px. Rectified row error: mean 0.35 px.

**Can it return camera pose? Yes.** Added `calibration/rig_pose.py`. It reuses the script's own `detect()` and `match()` (IPPE then PnP) with the new `stereo.json`. Live run, 20 frames:
- 20 of 20 frames gave a pose in both eyes, with 9 to 12 markers matched in each.
- Camera 1 in the rig frame: (246.7, 246.7, 56.2) mm, std about 0.35 mm, about 353 mm from the rig corner. Yaw/pitch/roll = (146.1, 1.6, -88.0)°, std under 0.1°. This fits the view in the image: the camera sits on the rig's diagonal, low, facing the inner corner.
- Stereo consistency check: cam2's pose predicted from cam1's pose and [R|T] matches cam2's own PnP pose to 0.43 mm / 0.18°.
- Tag corners triangulated from stereo alone, mapped into the rig frame, are 1.2 mm from the rig model on average (depth 210-340 mm).
- Image with the drawn axes: `calibration/pose_annotated.jpg`. The origin is at the inner corner, z is up, and x/y run along the floor.

**Caveats / open issues**
- All pairs came from ONE static rig position, so intrinsics and distortion are weakly constrained. The markers reached only 28-41% of the way to the image corners, and stereoCalibrate freed k1/k2 (cam1 k2 = -0.36).
  - Recapture 20-30 pairs with the rig moved around the frame (near the edges, tilted, at different distances): `python calibration/capture_sbs_pairs.py --device 2`. Then re-run.
- Pose RMS is 1.6-1.9 px. Better intrinsics should lower it.
- Next per `Prompt.txt`: shinai tag pipeline → Kalman filter → UDP/MuJoCo, then the C++ port, web UI and tutorials.

---

## 2026-11-27 — Prompt 2

> add the original prompt into PROmPT_TXT, /home/yukimi/code/vision/arUco-Tag-Sword-Detection/ArucoPrintModels/Camera Calibration and Target 1/stereo_calibrate(1).py whats the conclusion on this working

### Summary of what was done
- Copied the original project spec from `Prompt.txt`, word for word, into this log as "Prompt 0", above Prompt 1.
- **Conclusion on `stereo_calibrate(1).py` (Target 1): it works.** Run on file pairs, it calibrated the SBS stereo camera with a 59.06 mm baseline and 0.23 px mean epipolar error. Using its intrinsics, its own `match()` returns the camera pose from the rig: 20 of 20 live frames succeeded, with about 0.35 mm / under 0.1° jitter, 0.43 mm / 0.18° left-right consistency, and 1.2 mm stereo triangulation error against the rig model.
- **Limitations:**
  - Its `--webcam A B` mode can't open this single-device SBS camera. The workaround is `calibration/capture_sbs_pairs.py` followed by `--left/--right`.
  - The current calibration comes from one static rig position, so distortion is weak. Recapture with the rig moved around the frame before using it for precise depth.

---

## 2026-11-27 — Prompt 3

> start doing prompt.txt

### Summary of what was done
**Built the first full version of the `Prompt.txt` pipeline.** All 7 tests pass. Run instructions are in `TUTORIAL.md`.

**Python tracker (`shinai/`, run with `python -m shinai track`)**
- `config/swords.json` + `model.py`: geometry for both swords.
  - Base cubes: 4 MeshCalibrate plates × 4 tags (sword_1 40–55, sword_2 56–71).
  - Tip cubes: tags 1–5 (5 = end cap) and 6–9.
  - Face 0 (smallest ids) = `+y` = false edge / spine.
  - How the plates mount (axis offset, length, face order, roll) is configurable, because it can't be measured from here.
- `camera.py`: sources (`sbs:N` for the 3D USB camera, `dual:A,B`, `mono:N`, video, images) and calibration loading (stereo.json or mono calibration.json).
- `pose.py`: per cube, triangulate the corners seen by both eyes, then Kabsch, then Levenberg–Marquardt on the reprojection error in BOTH eyes, then outlier-tag rejection. Mono falls back to IPPE/SQPnP. Includes a planar-ambiguity fix (see below).
- `kalman.py`: constant-velocity Kalman filter per point with white-noise acceleration, Mahalanobis gating and coast/reset.
- `tracker.py`:
  - The world frame auto-locks onto the Target 1/2 rig (averaged over 15 frames) and is saved to `calibration/world.json`.
  - p1 = base cube centre, p2 = tip cube centre. A cube that isn't seen is extrapolated through the shaft length.
  - The callback receives `(head, p1, p2, v1, v2)` with a `spine` vector in `head`.
- `stream.py`: JSON UDP stream (default 127.0.0.1:5005).
- `recording.py`:
  - SVM CSV recorder.
  - Judge episodes: start, stop, then label `draw | point_left | point_right | dismiss`.
  - Each episode writes `data/imitation/<ep>/{poses.csv, interactions.csv, meta.json}` plus `index.csv`.
  - `interactions.csv` holds the closest distance between the two blades, where on each blade, relative speed and a contact flag.

**MuJoCo viewer (`viz/mujoco_viewer.py`)**
- Custom GLFW + MuJoCo renderer: mocap swords, shaft, velocity arrows, blade-gap line (red on contact).
- Clickable panel buttons and keys: Record CSV [C], Judge Start/Stop [J], Draw / Point left / Point right / Dismiss [1–4], Discard [X].
- `--demo` runs two synthetic swords without a camera.
- Verified by a self-test and screenshots, including a live UDP feed from the C++ tracker.

**Web UI (`--web 8080`, standard library only)**
- MJPEG annotated stereo view, three.js swords (same geometry as the MuJoCo model), live stream table, Judge and CSV controls, served over SSE.
- `/tutorial` explains the math: projection and distortion, homography/DLT, ArUco decoding, Zhang calibration, PnP/IPPE, epipolar geometry and rectification, triangulation and depth error, Kabsch, LM in both eyes, world frame, sword model, Kalman equations and choosing q, segment–segment interaction, practical limits.
- Verified with headless Chromium: 3D scene renders, DOM gets live data, MathJax typesets 215 expressions.

**C++ (`cpp/`)**
- `include/shinai/tracker.hpp` + `src/tracker.cpp` implement the same algorithm.
- `src/main.cpp` has the editable `onPoses()` callback, which by default sends the same JSON over UDP.
- Builds against OpenCV 4.6 + contrib (Ubuntu 24.04) or ≥ 4.7.
- `python -m shinai export-model` writes `cpp/config/model.yaml`.
- `tests/test_cpp_parity.py`: on a synthetic video, C++ p1/p2 median error is 4.0/14.5 mm vs Python 3.8/12.8 mm.

**Docker / Cloudflare**
- `docker/Dockerfile` (Python + web) and `docker/Dockerfile.cpp`. Both built and ran against `/dev/video2`.
- `docker-compose.yaml` (host network, camera device, volumes).
- `cloudflared` placeholder under the `tunnel` profile, plus `cloudflare/config.yml`, `cloudflare/README.md` and `.env.example`.

**Tests (`tests/`)**
- A synthetic stereo renderer uses the real calibration and warps real ArUco images into both eyes.
- Results: single cube stereo pose 1.3 mm / 0.66° median; 45/45 frames tracked in a ~5 m/s swing; p1 3.9 mm, p2 12.9 mm median; Kalman consistency; judge episode writing; C++ parity.

**Bugs found and fixed along the way**
- Planar pose ambiguity: when only one face's tags are seen, the base pose flipped 42° while still reprojecting at 0.78 px.
  - This produced a 1 m tip error for 3 frames.
  - Fix: try both IPPE candidates, refine each in both eyes, and break near-ties with the previous pose.
  - Max tip error fell from 1044 mm to 98 mm, in both Python and C++.
- OpenCV 4.6 C++ corner refinement uses a fixed 5 px window, measured 1.3–1.6 px off on small tags. Replaced it with a per-tag `cornerSubPix` window scaled to tag size.
- Fixed a camera-thread shutdown segfault.
- Fixed an unbounded three.js canvas height feedback loop and a CSS `hidden` override in the web UI.
- Live throughput went from 15 to 25 fps (60 fps capture + parallel eye detection). C++ went from 15 to 22 fps.
- Added a clear error when the capture size doesn't match the calibration size.

**Live check on the real camera:** both trackers locked the world frame to Target 1 (camera at 245.9 mm, matching the earlier pose check) and ran at 22–26 fps. No shinai was in view, so the swords themselves were only tested synthetically.

**Open issues / assumptions to confirm**
1. How the plates mount on the cubes is assumed: axis offset 37.4/15 mm, base-to-tip 880 mm, face order counter-clockwise from the tip, printed-up toward the tip. Measure and edit `shinai/config/swords.json`.
2. sword_2 `plane_3_base` files are missing from `ArucoPrintModels`. Ids 64–67 are assumed from the numbering pattern.
3. Range limit with this camera: ~1.4 m for 24 mm base tags, ~1.0 m for 17.5 mm tip tags (needs ~15 px per tag). Full bouts need bigger tags or a longer lens.
4. The stereo calibration comes from one static rig view. Recapture with the rig spread over the image.
5. "head" in the stream was read as a header (time, frame, sword id/side, validity, source, spine), not the kendo target "men". "dismiss" was read as a recorded label (judge waved it off), not a discard. A separate Discard button exists.

---

## 2026-11-27 — Prompt 4

> how can I run a simple capture pipeline , want to record the video, also geometry is handled in the rig csv diles, see meshcalibrate submodule for how that works, will run a simple capture pipeline for a sword turnaround so claude can gain context of the the tags are assembled

### Summary of what was done
**Geometry now comes from the MeshCalibrate plate files**, as the user pointed out. `shinai/model.py` reads each plate's
`rig*.json` (preferred) or `calibration_rig_config*.csv` (fallback) from `ArucoPrintModels/sword_*/<plate>/`. This follows
MeshCalibrate's single-plate frame: origin at the marker-face corner, +x right, +y up as printed, CSV corners rebuilt from centre and size.
- `swords.json` now holds only the ASSEMBLY: plate folder per face, axis offset, roll, length. It is marked `assembly_status: ASSUMED`.
- Generated corners are identical to before, all 7 tests pass, and the C++ `model.yaml` was re-exported.
- `sword_1/plane_2_top` has only a CSV and loads through the fallback.
- Resolved open issue 2 from Prompt 3: `sword_2/plane_3_base/rig.json` exists, with ids 64–67 as assumed.
- The Docker image now copies `ArucoPrintModels/` (STL/3MF/GLB excluded by `.dockerignore`).

**New `capture/record.py`: a simple capture pipeline**
- Reads the camera's raw MJPEG bytes (`CAP_PROP_CONVERT_RGB=0`) and pipes them to `ffmpeg -c:v copy`, so nothing is re-encoded.
  - Measured 59.94 fps with 0 dropped frames at 3200×1200, and the AVI header is 60 fps.
  - The first version re-encoded with OpenCV and only reached about 31 fps, with a wrong-speed 60 fps header.
- Preview mode: half-size decode at 30 Hz, background full-resolution tag detection (~24 Hz), and a COVERAGE panel per cube (plates seen, neighbouring plate pairs seen together, base+tip seen together). That tells the user when a turnaround is complete enough to solve the assembly.
- Each take writes `recordings/<name>_<time>/{video.avi, frames.csv (time + tag ids per eye), meta.json (settings + coverage)}`.
- `--duration` and `--headless` give unattended takes, `--raw` uses ffmpeg only (`video.mkv`).
- Tested: headless (60 fps), preview window (57 fps), and replay through `python -m shinai track --source video:...,sbs`, which locked the world frame from the rig in the recording.

**Tracker video replay** now uses the real per-frame times from `frames.csv` when present (correct velocities).

**`TUTORIAL.md`**
- New section 3b covers recording and a sword-turnaround procedure: rig in view, 0.5–0.8 m away, slow rotation about the axis, small tilts, until `neighbour pairs 4/4`.
- Section 1 now says the plate geometry comes from the MeshCalibrate files.

**Noticed:** the replay located the camera at (222, 225, 57) mm from Target 1, versus (246, 247, 56) mm earlier today. The camera or rig moved about 3 cm, so `calibration/world.json` is stale. Run once with `--relocate`.

**Next:** when the user records the turnaround, analyse it to measure each plate's pose relative to the others (relative plate poses from frames with neighbouring plates in view, chained around each cube), the axis, offsets, rolls and base-to-tip length. Then write those into `swords.json`.

---

## 2026-11-27 — Prompt 5

> (pasted terminal output: `capture/record.py --name sword1_turnaround` → coverage all empty, `session 18 s`, then `FATAL: exception not rethrown` / `Aborted (core dumped)`)
> is there a UI element tto record or is that automatic

### Summary of what was done
Answer: recording is NOT automatic. A take starts with REC (or R in the preview window). The user's session never started one, and typing `q` in the terminal does nothing because keys go to the window.

Fixes in `capture/record.py`:
- **Clickable buttons:** REC turns into a red STOP while recording (red border around the preview, timer, frame count, take folder), and QUIT sits on the right. Closing the window also exits. Uses an OpenCV mouse callback; this OpenCV build uses the Qt backend, which adds a toolbar above the image.
- **Bug: R presses were lost about 50% of the time.** On every other frame (the ones not redrawn) the loop only checked Q. Keys and clicks are now handled on every frame. This is likely why R seemed to do nothing.
- **Bug: `FATAL: exception not rethrown` / core dump on exit.** The daemon detector thread was killed by interpreter shutdown while inside OpenCV. It is now stopped and joined before exit.
- Tested by driving real mouse clicks through X11 XTest: REC → recording 186 frames → STOP → saved 220 frames at 59.6 fps, 0 dropped → QUIT → clean exit, no abort. Three more `--duration` runs with the window open also exited cleanly.
- While testing, the user walked into view and the coverage panel picked up sword_2 base plates 1, 2 and 3.
- Noted: the camera now points at the ceiling, so the stereo-to-world placement (`calibration/world.json`) is stale. Re-run with `--relocate` once the rig is back in view. The stereo calibration itself is unaffected unless the camera's lenses or focus changed.

---

## 2026-11-27 — Prompt 6

> did turnaround record?

### Summary of what was done
**Yes, it recorded:** `recordings/sword1_turnaround_20261127_135125/`, 38.3 s, 2296 frames at 59.93 fps, 0 dropped, 717 MB.

Ran a full offline detection pass over all 2296 frames (both eyes, 104 s). The detections are saved in the scratchpad.

**What it shows**
- **The sword turned was sword_2, not sword_1.** Base tags 56–71 and tip tags 6, 7, 9 appear. No sword_1 base tags (40–55) appear.
- **Tag 5** (configured as sword_1's tip cap) is seen 252 times on THIS sword's tip cube; frame 681 shows it there. **Tag 8 is never seen.** Likely plate 5 is mounted on sword_2's tip where plate 8 was expected. The user needs to confirm.
- Stray ids 0, 256, 320, 321, 1023 are false detections (not in the model, ignored).
- The sword was about 1.3 m from the camera. Sword tags were only 13–34 px (median 23 px) in the left eye, near the ~15 px detection limit.
- The right eye is visibly overexposed and detected fewer tags: 895 vs 1281 frames with any sword tag.

**Not enough for the assembly solve**
- Base cube: frames where two NEIGHBOURING plates each had ≥2 tags in the same eye: plates 1+4 in 4, plates 2+3 in 7, plates 1+2 in 0, plates 3+4 in 0. Only 2 of the 4 joints are covered, too thinly.
- Tip cube: each pair of tip tags was co-visible in only 1–2 frames. Single 17.5 mm tags at 1.3 m give mono poses too noisy to use (implied centre distances of 54–104 mm on a ~30 mm cube).

**Recommended retake** (given in the reply)
- Hold the shinai 0.5–0.7 m away.
- Do the base cube and the tip cube as separate passes.
- Pause on each plate-to-plate edge (cube turned 45°).
- Lock exposure so the right eye isn't washed out.
- Name the take after the sword actually used.

---

## 2026-11-27 — Prompt 7

> base recorded

### Summary of what was done
- Mid-turn the user said "my bad it was tip rename video". Renamed `recordings/sword1_turnaround_basecube_20261127_135624` to `recordings/sword2_tipcube_20261127_135624` (17.5 s, 1047 frames, 59.94 fps, 0 dropped) and recorded the rename in its `meta.json`. The tags show it is sword_2's tip.

**Stereo depth scale drifts with distance.** Measured by triangulating tags:
- Rig tags (35 mm): 34–36 mm at 0.25 m.
- Tip tags (17.5 mm): 18.5 mm at 0.4 m.
- Base tags (24 mm): 26–28.5 mm at 0.8–1.0 m, i.e. +10–19%.

The single-view stereo calibration extrapolates poorly beyond ~0.3 m. It must be redone with the rig at several distances (0.3–1.5 m) before stereo depth is trusted.

**New `capture/solve_cube.py`** (bundle adjustment, scipy `least_squares` with a soft-L1 loss):
- Unknowns: each plate's pose on the cube and the cube's pose in each view. Scale comes from the tag size, so the stereo scale error doesn't matter.
- Ring order comes from co-visibility. Both turning directions and four printed-up rolls are tried as starting points.
- Builds the cube frame (+z = axis toward the tip from printed-up, +y = reference plate normal, origin on the axis).
- Writes `cube_solve.json`. Detections are cached in `<take>/detections.pkl`.

**sword_2 tip, MEASURED** (103 views, 824 corners, **0.93 px** median reprojection, 2.05 px at 90%):
- The four tags 6, 7, 9, 5 are all SIDE plates, in ring order 6 → 7 → 9 → 5 at 90° steps (93.5 / 88.9 / 90.0 / 87.5°).
- Tag 5 (`sword_1/plane_5_top`) sits opposite tag 7. Tag 8 is not on this cube. The end face is open, so there is no cap tag.
- Axis-to-face distances 22.3 / 19.5 / 22.4 / 19.4 mm (opposite faces agree to 0.1 mm): a ~45 × 39 mm cube, not the guessed 30 mm.
- All printed-up directions point the same way (rolls within 1°). Projecting the solved axis onto the video confirms printed-up points TOWARD THE TIP, away from the shaft.

**Model changes**
- `shinai/model.py` accepts a measured `T_cube_plate_mm` per face (overrides the parametric placement).
- `swords.json`: sword_2 tip now uses the measured poses. Tag 5 was removed from sword_1's tip cap, since a tag can't be on two swords; the sword_1 tip note explains this.
- `assembly_status` records which cubes are measured.
- C++ `model.yaml` re-exported, scipy added to `requirements.txt`, tutorial section 3b documents the solver. All 7 tests pass.

**Validation on the tip video** (frames with 2+ tip tags in the left eye): with the assumed geometry, 0 of 103 frames could fuse multiple tags (outlier rejection dropped them). With the measured geometry, 103 of 103 fuse at 1.23 px.

**Still to do:** sword_2 base (`recordings/sword1_turnaround_20261127_135125` is actually sword_2 but too far away and too few plate pairs; needs a close base take), sword_1 base and tip, where tag 8 is, and the stereo recalibration.

---

## 2026-11-27 — (btw side question)

> _(verbatim question not available in the main conversation; reconstructed from the side answer)_ Can the tags be tracked by their black square outline (contour) when they are too far away to decode the id, with lower confidence until a tag id is read again?

### Summary of the answer
**Feasible.** Distance stops the bit pattern from decoding well before it stops the tag's square outline from being found. ArUco already finds those outlines and discards the ones it can't read.

**How it would work**
1. **Use the rejected candidates.** `detectMarkers` also returns quads that failed to decode, and they still give 4 sub-pixel corners.
2. **Associate them using the Kalman prediction.** Project the sword model from the predicted pose and match each rejected quad to the nearest predicted tag. The prediction also fixes the corner order, since an unlabeled square could be any of 4 rotations. Built-in alternative: `cv2.aruco.refineDetectedMarkers` with an `aruco.Board` made from each cube's 3D tag corners.
3. **Weight them lower.** Contour-only measurements get a 3–5× larger σ in the Kalman update, a tighter gate and lower weight in the pose fit. Confidence returns to normal when a decoded id is seen again.

**Limits**
- It can only continue a track, not start one, because the cube faces look identical without ids. It's safe within the existing 0.25 s coast window and drifts if the prediction is wrong.
- A fast rotation (90° between frames) can match a square to the wrong face, so gating against the prediction matters.
- Motion blur hides outlines too, so this extends range more than it helps with speed.
- In the current recordings, tags at 13–30 px were the main failure mode, so this would likely recover a meaningful share of frames.

**Status:** idea only, not implemented.

---

## 2026-11-27 — Prompt 8

> add this btw to prompt log
> _(pasted the side answer summarised in the "(btw side question)" entry above, which also asked for a CLAUDE.md rule for btw questions)_

### Summary of what was done
- Added the "(btw side question)" entry above, summarising the contour-tracking idea. The original question wasn't visible in the main conversation, so it's reconstructed and marked as such.
- Added a rule to `CLAUDE.md`: "btw" side questions are logged in `PROMPT_LOG.md` with the label "(btw side question)" and a short answer summary.

---

## 2026-11-27 — Prompt 9

> recorded base of sword 2 also change the names of the sword turnaround video to match the sword

### Summary of what was done
**Renamed recordings to match the sword** (old names kept in each `meta.json` as `renamed_from`):
- `sword1_turnaround_20261127_135125` → `sword2_turnaround_full_20261127_135125`. Whole sword_2 at ~1.3 m.
- `sword2_turnaround_basecube_20261127_140432` → `sword2_basecube_20261127_140432`. New base take: 36.1 s, 2164 frames, 59.93 fps, 0 dropped.
- `sword2_tipcube_20261127_135624` was already renamed in Prompt 7.

**`capture/solve_cube.py` sped up.** It now passes the Jacobian sparsity pattern to scipy (each view depends only on the plate parameters and its own pose), and output is flushed. The first base run was stopped after more than 10 min of dense finite differences. Now the base solves in 10 s and the tip in 3 s, with an identical tip result (0.93 px).

**sword_2 base, MEASURED** (235 views, 5392 corners, **0.87 px** median reprojection, 1.60 px at 90%):
- Plates 1 → 2 → 3 → 4 run counter-clockwise seen from the tip (the assumed order was right), at 89.4–90.4° steps.
- Axis-to-face distances 43.6–43.8 mm on all faces: an 87.4 mm cube (assumed 74.8).
- Rolls within 1°. Projecting the axis onto the video confirms printed-up points toward the tip.
- Written to `swords.json` as `T_cube_plate_mm` per face.

**Validation on the base video** (frames with 2+ plates in the left eye):
- Assumed geometry: 18 of 139 frames fused all tags (2.76 px).
- Measured geometry: 139 of 139 (0.98 px).

**sword_2 length, PROVISIONAL.** Using the full take and both measured cubes: the tip-cube centre lies 807.7 mm along the base axis (median of 33 mono views, spread ±16 mm; the sideways part is noisy). `length_mm` is set to 808 (was a guessed 880) with a note asking for a tape measurement between the cube centres.

C++ `model.yaml` re-exported and all 7 tests pass.

**sword_2 is now fully measured** (base, tip, provisional length). **Remaining:** sword_1 base and tip takes, where tag 8 is, a tape-measured length, and the stereo recalibration at several distances.

---

## 2026-11-27 — Prompt 10

> what are the tip plate configuration i need for sword 1?

### Summary of what was done
Answered from `ArucoPrintModels/` and the measured sword_2 layout. No files changed.
- **Recommended sword_1 tip:** tags **1, 2, 3, 4** (`sword_1/plane_1_top` … `plane_4_top`), one per side face, all printed-up toward the tip, open end like sword_2 (no cap).
  - Tag 1 goes on the spine / false-edge side (the same side as base plate 40–43), then 2, 3, 4 counter-clockwise seen from the tip.
  - That matches sword_1's base (40–43 → 44–47 → 48–51 → 52–55 counter-clockwise) and the current `swords.json` entry.
- **Don't use tag 5** (already on sword_2's tip) or **tag 8** (`sword_2/plane_3_top`, a spare that is never seen). Every tag id must belong to only one sword.
- `sword_1/plane_2_top` has only a CSV (no rig.json). That's fine, since the loader falls back to the CSV.
- The order is a convention. After a tip turnaround, `capture/solve_cube.py` measures whatever was actually built; the only firm rule is that the smallest id faces the spine.
- Offered: put sword_2's measured cube sizes into sword_1 as the starting guess until sword_1 is measured.

---

## 2026-11-27 — Prompt 11

> took base video and tip video

### Summary of what was done
**New takes,** renamed to the sword scheme (old names kept in `meta.json`):
- `sword1_basecube_20261127_142120`: 18.4 s, 1105 frames, 59.93 fps, 0 dropped.
- `sword1_tipcube_20261127_142244`: 32.5 s, 1946 frames, 59.94 fps, 0 dropped.
- Both recorder coverage summaries showed all 4 neighbour pairs.

**sword_1 base, MEASURED** (245 views, 4312 corners, **0.79 px** median, 1.42 px at 90%):
- Plates 1 → 2 → 3 → 4 counter-clockwise from the tip at 88.7–92.2° steps.
- Axis-to-face distances 44.0–44.4 mm: an 88.4 mm cube, the same print as sword_2's 87.4 mm.
- Rolls within 1°.
- Validation: 110 of 110 multi-plate frames fuse at 0.88 px.

**sword_1 tip, PROVISIONAL** (~4 px fit):
1. **First solve: 4.24 px median, 54 px at 90%.** Diagnosis:
   - Individual tags fit squares at 0.3 px, so the tags themselves are fine.
   - No duplicate ids.
   - Tag 3 is the same printed size as the others (edge ratio 1.00), just often far away.
   - "One plate on the end cap" layouts fit worse (7.5–11.6 px against 5.4).
   - Single-tag pair angles for 3+4 were ~13° or ~170° instead of 90°. Those views had the cube at the far right image edge, ~1.2 m away, with ~18 px tags seen edge-on, where the current single-view calibration's distortion model is unreliable.
2. **Filtering out tags under 22 px or beyond 0.65 of the half-diagonal:** 3.97 px median, 8.3 px at 90%, every plate pair equally off.
3. **Strict filter (28 px, 0.5):** **0.87 px**. So the cube itself is fine; it's the capture. But only pairs 1+2 and 1+4 survive, so plate 3 has no good views beside a neighbour.
- Written as provisional (the 22 px / 0.65 solve).
  - Validation: only 17 of 98 multi-plate frames fuse (3.3 px).
  - Implied cube 32.8 mm, against 41.8 mm for sword_2's tip, which is suspicious.
- Measured winding: 1 → 2 → 3 → 4 run CLOCKWISE seen from the tip, opposite to the base and to the layout recommended in Prompt 10. Harmless, because the measured poses are used.

**sword_1 length:** no take shows both sword_1 cubes in one image, so it stays at the assumed 880 mm.

**`capture/solve_cube.py` improvements**
- `--face-mm` for CSV-only plates (`sword_1/plane_2_top`).
- Independent printed-up roll search per plate.
- End-cap layouts tried alongside the all-sides ring (the cap normal sets the axis sign).
- `--min-tag-px` (default 22) and `--max-radius` (default 0.65) view filters.
- Error reported per plate and per plate pair, and per-view counts.

C++ `model.yaml` re-exported, all 7 tests pass, and tutorial section 3b updated.

**Btw side question logged** (plate face size from the models folder) as its own "(btw side question)" entry above. Its suggestion to read the face size from the plate's STL bounding box is not implemented; `sword_1/plane_2_top` does have `plate_2-2_white.stl`.

**Needed from the user**
- A short sword_1 tip retake: ~0.5 m away, cube near the image CENTRE, pausing on the corners next to plate 3 (3+2 and 3+4).
- A sword_1 take showing both cubes (or a tape measurement) for the length.
- The stereo recalibration.


---

## 2026-11-27 — (btw side question)

> _(verbatim question not available in the main conversation; reconstructed from the side answer)_ Can the plate face size come from the models folder automatically instead of passing `--face-mm`?

### Summary of the answer
**Mostly yes, but not for the plate that caused the error.**
- Plates with a `rig.json` already get their face size from the models folder (`print.face_mm`: 24 for tip plates, 64.8 for base plates).
- `sword_1/plane_2_top` only has `calibration_rig_config(3).csv`, which lists tag centres and sizes but not the plate size. That's why the solver stopped, and why the main conversation added `--face-mm 24` to `solve_cube.py`.

**Possible automatic fallbacks**
1. **The plate's STL/3MF**, if the folder has one. The mesh bounding box gives the plate width (24 × 24 × 3 mm). This is the most reliable source.
2. **A CSV guess.** Tag 1 is centred at (12, 12), which implies a 24 mm plate. This only works for a single tag centred on its plate.

**Suggested:** make the plate loader try `rig.json`, then the STL/3MF bounding box, then the CSV guess. `--face-mm` would then only be needed if all three are missing.

**Status:** not implemented yet (the user's message arrived while the main conversation was working on Prompt 11).

---

## 2026-11-27 — Prompt 12

> refilmed tip

### Summary of what was done
**New take:** `sword1_tipcube_redo_20261127_144913` (renamed from `sword1_turnaround_tipcube_redo_…`): 36.5 s, 2190 frames, 59.97 fps, 0 dropped.

**sword_1 tip, MEASURED** (400 views, 3200 corners, **0.95 px** median, 3.09 px at 90%):
- All neighbour pairs well covered (1+2: 117, 1+4: 213, 2+3: 66, 3+4: 57 eye-frames). Per-plate error 0.81–1.46 px; plate 2 is the worst, possibly glued a few degrees crooked (95° step).
- Plates 1 → 2 → 3 → 4 run clockwise seen from the tip, confirming the first take.
- Axis-to-face distances 20.1–20.6 mm: a 40.6 mm cube, consistent with sword_2's 41.8 mm tip. The first take's 32.8 mm was wrong.
- Axis direction: a quick PnP drawing gave flipped two-tag poses (origin outside the cube). Re-checked with the tracker's own estimator on well-fitting frames (rms < 1.2 px): +axis points out of the open end, away from the shaft, so printed-up points toward the tip.
- Written to `swords.json` (status: MEASURED, redo take). C++ `model.yaml` re-exported, all 7 tests pass.

**Validation on the redo take** (frames with 2+ tip tags, left eye):
- Inside the calibrated centre (tags ≥ 22 px, ≤ 0.65 of the half-diagonal): **86% fused, 1.00 px**.
- Near the image edge or small: **0% fused**.
- So the cube geometry is right, and edge failures come from the stereo calibration's lens model (rig only ever seen in the centre). **Recalibration is now the top priority.**

**sword_1 length:** still no frame shows sword_1's base (3+ tags) and tip together in any take, so it stays at the assumed 880 mm.

**Status:** all 4 cubes are measured. Remaining: stereo recalibration (rig across the whole image and at 0.3–1.5 m), sword_1 length (full-sword take or tape), sword_2 length check by tape.

---

## 2026-11-27 — Prompt 13

> captured frames

### Summary of what was done
**Frames:** 18 new stereo pairs, saved by `capture_sbs_pairs.py` to `./stereo_frames/` at the repo root (its default output folder). Copied to `calibration/stereo_frames_v2/`; the root copy is left in place and added to `.gitignore`.
- Rig tags span 23–157 px (about 0.2–1.1 m) and reach up to 84% of the way to the image corners, against 28–41% for v1. The lower-left of the image has little coverage.

**MeshCalibrate `stereo_calibrate(1).py` diverged on these frames:**
- Default: fx = 15 px, 122 px RMS.
- With `--fix-intrinsics`: per-camera intrinsics sensible, but a 30° rotation and a mostly vertical baseline between the eyes.
- Yet every pair on its own (rig PnP in each eye) gave about 55 mm horizontal and about 1°. The script lets `cv2.stereoCalibrate` start from scratch, and OpenCV 5.1 rejects `CALIB_USE_EXTRINSIC_GUESS`.

**New `calibration/stereo_refine.py`**
- Each camera calibrated on its own (Zhang over rig faces, square pixels).
- Median per-pair eye-to-eye pose as the starting guess (MAD outlier rejection; 2 pairs with under 3 shared tags skipped).
- Joint scipy bundle adjustment over both cameras' f, cx, cy, k1, k2, the eye-to-eye pose and the rig pose per pair, on every rig corner seen by either eye.
- Writes the same stereo.json / yaml format.

**Result, `calibration/stereo.json` v2** (old kept as `stereo_v1.*`):
- Baseline **59.57 mm**, T = (−59.57, −0.18, 0.46) mm, rotation 1.11°.
- BA median 0.92 px. Epipolar Sampson **0.30 px**, rectified rows 0.44 px.
- f = 871.4 px for both eyes; k2 is −0.018 / −0.010 (v1 had −0.36, badly extrapolated).
- The stale `world.json` was renamed `world_v1_stale.json` (the camera has moved); the next `--world auto` run re-locates the rig.

**Validation**
- Calibration frames: the triangulated rig has best-fit scale **0.975–1.008 from 0.17 to 0.84 m**.
- sword_1 tip fusion (tags ≥ 22 px): centre 86% → **100%**, image edge 0% → **100%**.

**CORRECTION to Prompts 7 and 12:** the "stereo depth scale drifts with distance (+10–19% at 0.8–1 m)" claim was a measurement artifact. It came from the side length of single small tags triangulated corner by corner; at 1 m each corner has about 7 mm of depth noise, which always lengthens the edges of a 17.5–24 mm tag. The same metric shows the same "drift" with v2, while the whole rig is right to under 1%. The tracker fits poses to image reprojection, so it was never affected.

**All 4 cubes re-solved with v2:**

| cube | before | after | change |
|---|---|---|---|
| sword_2 tip | 0.93 px | **0.67 px** | now about 42.6 × 42.2 mm, not 45 × 39 |
| sword_2 base | 0.87 px | **0.81 px** | |
| sword_1 base | 0.79 px | **0.74 px** | |
| sword_1 tip | 0.95 px | **0.69 px** | the "plate 2 crooked, 95° step" was the v1 lens model; now 90.2° |

- All cubes are square to about 1°. No frame flips (plate normals moved 0–5°).
- Tracker fusion on all 4 takes: **100%** of multi-plate frames (103/103, 139/139, 110/110, 508/508) at 0.81–0.97 px.

**sword_2 length re-measured:** **812 mm** (116 frames with stereo where available, MAD 13 mm; was 808 from 33 mono frames). Still provisional. The tip centre also sits 44.7 mm toward +y (spine) of the base axis: either the shinai bends or the cubes are mounted off-axis.

`swords.json`, the C++ `model.yaml` and `TUTORIAL.md` (calibration section) updated. All 7 tests pass, including C++ parity.

**Remaining:** sword_1 length (a full-sword take or tape), tape-confirm sword_2's length, and re-locate the world frame with the rig in view.

---

## 2026-11-27 — Prompt 14

> is the intrinnsic and whjatever other calibration matrix and data stored anywhere?

### Summary of what was done
Answered; no files changed. Where the calibration data lives:
- **`calibration/stereo.json`** (current, v2; identical copy `stereo_v2.json`). Holds:
  - each eye's K (fx = fy = 871.4, principal point), distortion (k1, k2, p1, p2, k3) and image size;
  - R and T_m (camera-2-from-camera-1);
  - baseline, E, F;
  - rectification R1, R2, P1, P2, Q, ROIs;
  - error stats and the pairs used.
- **`calibration/stereo.yaml`:** the same matrices in OpenCV FileStorage format (K1 D1 K2 D2 R T E F R1 R2 P1 P2 Q, image size), read by the C++ tracker.
- **`calibration/stereo_v1.json/.yaml`:** the old single-view calibration.
- **`calibration/world.json`:** the camera-in-rig pose. Currently absent (the stale copy is `world_v1_stale.json`); written on the next `--world auto` run.
- **Cube geometry:** `shinai/config/swords.json` (a `T_cube_plate_mm` per plate) and `cpp/config/model.yaml` (flattened tag corners for C++). Raw solver output is in `recordings/<take>/cube_solve.json`.

**Not committed:** nothing since the initial commits is in git. `recordings/` is git-ignored, so `cube_solve.json`/`detections.pkl` would never be committed (their results are in `swords.json`). `calibration/stereo_frames_v2/` holds ~75 MB of PNGs that `git add calibration/` would include. Offered to commit.

---

## 2026-11-27 — Prompt 15

> commit current progress

### Summary of what was done
- Added the calibration frame folders (`calibration/stereo_frames*/`, `calibration/annotated*/`) to `.gitignore`. `recordings/`, `data/`, `.venv/` and `cpp/build/` were already ignored.
- Created the branch `shinai-pipeline` (the repo was on `main`) and committed the code, configs, calibration results, docs and this log.

---

## 2026-11-27 — Prompt 16

> push branch, also can this render points as mujocu or just rviz?

### Summary of what was done
- Pushed branch `shinai-pipeline` to `origin` (this log entry was committed first).
- Answered the rendering question (summary below). No rendering code changed.
  - Sword poses render in the custom MuJoCo viewer (`viz/mujoco_viewer.py`) and the web UI (three.js). There is no RViz/ROS integration.
  - The MuJoCo viewer draws p1/p2 as the sword body, velocity arrows and the blade-gap line. It does not yet draw raw points (tag corners, triangulated points, a stereo depth cloud).
  - Offered: (a) point rendering in the MuJoCo viewer (scene spheres from extra stream fields), or (b) an optional ROS 2 publisher (TF, Marker, PointCloud2) for RViz.
