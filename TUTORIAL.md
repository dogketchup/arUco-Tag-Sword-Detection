# Shinai tracker: how to run it

This pipeline tracks two ArUco-tagged shinai with a stereo camera:

```
camera ─▶ ArUco tags ─▶ cube poses (stereo) ─▶ world frame (calibration rig) ─▶ Kalman ─▶ stream (head, p1, p2, v1, v2)
                                                                                             ├─▶ UDP ─▶ MuJoCo viewer (CSV / judge recording)
                                                                                             ├─▶ web UI (camera + three.js + judge recording)
                                                                                             └─▶ your callback (Python or C++)
```

The math behind each step (homography, PnP, stereo, Kabsch, Kalman) is on the web UI's **`/tutorial`** page.

---

## 1. Hardware and the sword model

| item | tags | where in the repo |
|---|---|---|
| sword_1 (side **left**) base cube | 40–55 (4 plates × 4 tags, 24 mm) | `ArucoPrintModels/sword_1/Plane_*_base` |
| sword_1 tip cube | 1–4 (sides) + 5 (end cap), 17.5 mm | `ArucoPrintModels/sword_1/plane_*_top` |
| sword_2 (side **right**) base cube | 56–71 | `ArucoPrintModels/sword_2/plane_*_base` |
| sword_2 tip cube | 6–9 | `ArucoPrintModels/sword_2/plane_*_top` |
| calibration rig Target 1 / 2 | 80–91 / 92–103, 35 mm | `ArucoPrintModels/Camera Calibration and Target 1|2` |

**The plate with the smallest ids (40–43, 56–59; tip tags 1 and 6) must face the false edge of a messer
or the spine (mune) of a katana.** This face defines the sword's `+y` and the stream's `spine` vector.

**Where the geometry comes from:**

- **Tag layout within each plate** is read from that plate's MeshCalibrate files in `ArucoPrintModels/sword_*/<plate>/`. `rig*.json` is preferred, with `calibration_rig_config*.csv` as the fallback. Regenerate a plate in MeshCalibrate and the tracker picks it up.
- **How the plates are assembled on each cube** is the only thing in `shinai/config/swords.json`:
  - each face's plate folder (face 0 = spine, then counter-clockwise looking from the tip),
  - `face_offset_mm` (shaft axis to tag surface),
  - `roll_deg` (if a plate is mounted rotated),
  - `length_mm` (base cube centre to tip cube centre).

  These are **assumed** until they're measured from a turnaround recording (section 3b).

Run `python -m shinai print-model` to check the generated tag coordinates. After any change, run
`python -m shinai export-model` to update the C++ model file.

---

## 2. Setup

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt   # or: python -m venv .venv && pip install -r requirements.txt
source .venv/bin/activate
python -m pytest tests -q        # synthetic stereo tests (+ C++ parity if cpp/build exists)
```

The stereo camera ("3D USB Camera") is **one** V4L2 device that streams both eyes side by side (`/dev/video2`,
3200×1200 = two 1600×1200 eyes, 60 fps). List devices with `v4l2-ctl --list-devices`.

---

## 3. Calibrate the stereo camera (once, or after the camera changes)

```bash
# capture 20–30 pairs: move the corner rig (Target 1) around the WHOLE image, tilted, near and far
python calibration/capture_sbs_pairs.py --device 2 --size 3200x1200 --out calibration/stereo_frames
# SPACE keeps a pair, Q quits

python "ArucoPrintModels/Camera Calibration and Target 1/stereo_calibrate(1).py" \
    --left 'calibration/stereo_frames/left_*.png' --right 'calibration/stereo_frames/right_*.png' \
    --out calibration/stereo.json --yaml calibration/stereo.yaml --annotate calibration/annotated

# if that diverges (it did here: fx = 15 px, or a 30 deg "rotation" between the eyes), use the robust refiner,
# which starts from the median per-pair pose and bundle-adjusts both cameras together:
python calibration/stereo_refine.py --left 'calibration/stereo_frames/left_*.png' --right 'calibration/stereo_frames/right_*.png' \
    --out calibration/stereo.json --yaml calibration/stereo.yaml

python calibration/rig_pose.py --frames 30      # check: camera pose, stereo consistency, triangulation error
```

Aim for an epipolar (Sampson) error of about 0.3 px or less and a `rig_pose.py` triangulation error of a few mm.
The calibration is tied to its resolution: track at the same `--size` you calibrated at.

> The current `calibration/stereo.json` (v2) comes from 18 pairs with the rig from 0.2 to 1.1 m, reaching 84% of the way
> to the image corners: 59.6 mm baseline, 0.30 px epipolar error. The rig's triangulated size is right to ±0.8% from 0.2 to
> 0.8 m. The first single-view calibration is kept as `stereo_v1.json`; its lens model failed near the image edges.
> After recalibrating, re-run `capture/solve_cube.py` for each cube, since cube geometry depends on the lens model.

---

## 3b. Record video (and the sword turnaround)

```bash
python capture/record.py                                   # live preview: click REC / STOP (or R in the window), QUIT (or Q)
python capture/record.py --name sword1_turnaround --duration 60     # records straight away for 60 s
```

Each take goes to `recordings/<name>_<time>/`:

- `video.avi`: side-by-side stereo. These are the camera's own MJPEG frames, copied by ffmpeg without re-encoding, so the full 60 fps and quality are kept.
- `frames.csv`: per-frame capture time and the tag ids seen in each eye.
- `meta.json`: settings and a plate-coverage summary.

The preview has a **coverage panel**. For each cube it shows every plate (`.` not seen, `+` seen, `#` seen
5+ times), how many *neighbouring* plates have been seen in the same frame (`neighbour pairs 3/4`), and
whether the base and tip cubes were seen together.

**Sword turnaround (to measure how the plates are assembled):**

1. Put the calibration rig in view and keep the camera still.
2. Hold the shinai about 0.5–0.8 m from the camera, roughly across the view, base and tip both in frame.
3. Rotate it slowly (about 10 s per turn) about its own axis, two full turns.
4. Tilt it toward and away from the camera a little, so the tip cap and the edges between plates are seen at an angle.
5. Repeat for the other sword, then stop when every cube shows `neighbour pairs 4/4`.
6. Use bright, even light. Motion blur is the enemy, so turn slowly.

**Solve the assembly** from a take, one cube at a time. List the plates, reference (spine) plate first:

```bash
python capture/solve_cube.py recordings/sword2_tipcube_<time>/ \
    --plates sword_2/plane_1_top sword_2/plane_2_top sword_2/plane_4_top sword_1/plane_5_top
```

It works out the ring order from which plates are seen together, then runs a bundle adjustment: every
plate's pose on the cube plus the cube pose in every frame, fitted to all tag corners. The tag size sets the
scale. It prints each plate's angle around the axis, axis offset and roll, and writes `cube_solve.json`.
It also tries layouts with one plate on the end cap and keeps the best. By default it ignores tags under
22 px (`--min-tag-px`) or far from the image centre (`--max-radius 0.65`), because small or edge-of-image tags
were measured to wreck the fit. It prints the error per plate and per plate pair: under about 1.5 px is a good
cube. `--face-mm 24` gives the plate size for plates that only have a CSV.
Copy each plate's `T_cube_plate_mm` into that face in `swords.json`, which overrides the guessed placement,
then run `python -m shinai export-model`.

Replay a take through the tracker (it uses the real frame times from `frames.csv`):

```bash
python -m shinai track --source "video:recordings/<take>/video.avi,sbs" --show --relocate
```

`--raw` records with ffmpeg alone (`video.mkv`, no preview). The recorder needs `ffmpeg` for the
no-re-encode path. Without it, it falls back to OpenCV re-encoding at about 30–40 fps.

If the camera or rig moves, the saved `calibration/world.json` is stale. Add `--relocate` once to find the rig again.

## 4. Run the tracker (Python)

```bash
# leave the calibration rig in view for ~1 s the first time: it defines the world frame
# (origin at the rig's inner corner, z up) and is saved to calibration/world.json
python -m shinai track --source sbs:2 --size 3200x1200 --web 8080 --show --print
```

| option | meaning |
|---|---|
| `--source sbs:2` | side-by-side stereo device 2. Also `dual:A,B` (two cameras), `mono:0` (a webcam, needs `--calib` from `calibrate.py`), `video:file.avi,sbs` |
| `--world auto` | find a rig, lock and save the world frame (default). `--relocate` searches again. `--world camera` uses the camera frame |
| `--udp host:port` | pose stream destination (default `127.0.0.1:5005`, `''` = off) |
| `--web 8080` | web UI at <http://localhost:8080> and the math at <http://localhost:8080/tutorial> |
| `--q 200` | Kalman acceleration noise: higher follows fast cuts, lower gives smoother velocities |
| `--csv out.csv --label men` | record the stream to a CSV from the start |

**Mono webcam:** calibrate it with `ArucoPrintModels/.../calibrate.py --webcam 0 --out calibration/webcam.json`,
then run `python -m shinai track --source mono:0 --size 1280x720 --calib calibration/webcam.json`. Depth then
comes only from tag size, so it's much less accurate than stereo.

### The stream

One UDP datagram (JSON) per sword per frame:

```json
{"head": {"t": 1795813753.18, "frame": 71, "sword": "sword_1", "side": "left", "valid": true,
          "source": "stereo", "tip_seen": true, "n_tags": 6, "rms_px": 0.8,
          "spine": [0.0, 0.1, 0.99], "frame_id": "target_1"},
 "p1": [x, y, z],  "p2": [x, y, z],      // base-cube centre, tip-cube centre (m, world frame)
 "v1": [x, y, z],  "v2": [x, y, z]}      // Kalman velocities (m/s)
```

`source` is `stereo` (depth from both eyes), `mono`/`mono2` (one eye), `predicted` (no tags this frame,
the Kalman filter is coasting) or `lost` (no tags for more than 0.25 s; then `valid` is false).

In Python, `Tracker.run(source, callback=fn)` calls `fn(msgs)` every frame.

---

## 5. MuJoCo sword viewer, CSV and judge recording

```bash
python viz/mujoco_viewer.py                 # listens on UDP 5005
python viz/mujoco_viewer.py --demo          # try the UI without a camera (two synthetic swords)
```

The right-hand panel has clickable buttons, each with a key:

| button / key | what it records |
|---|---|
| **Record CSV** `C` | `data/svm/stream_*.csv`: one row per sword per frame (`t, frame, sword, side, valid, source, p1, p2, v1, v2, spine, label`). Set the label column with `--csv-label men` |
| **Judge: Start / Stop** `J` | starts an imitation-learning episode. On stop, choose a decision: |
| `1` Draw · `2` Point left · `3` Point right · `4` Dismiss | writes `data/imitation/<episode>/` and appends to `data/imitation/index.csv` |
| `X` | discard the stopped episode |

Each episode folder contains:

- `poses.csv`: every sword message.
- `interactions.csv`: per frame, the closest distance between the two blades, where on each blade it is (`s`: 0 = base, 1 = tip), the relative speed and a contact flag (< 3 cm).
- `meta.json`: label, judge, times, number of contacts and minimum distance.

"Left" and "right" refer to each sword's `side` in `swords.json`. The web UI has the same Judge and CSV
controls, which is handy when the judge is on a tablet.

For an SVM: load the CSVs with pandas, compute features per window (speeds, spine angle, blade gap...) and
train `sklearn.svm.SVC` on the `label` column. For imitation learning: each episode is one trajectory with a terminal label.

---

## 6. C++ tracker

```bash
python -m shinai export-model                       # writes cpp/config/model.yaml from swords.json
cmake -S cpp -B cpp/build && cmake --build cpp/build -j
cpp/build/shinai_track --source sbs:2 --size 3200x1200 --print --show
```

- `cpp/include/shinai/tracker.hpp` and `cpp/src/tracker.cpp` hold the same algorithm as the Python code: stereo triangulation, Kabsch, LM in both eyes, planar-ambiguity check, Kalman filter and world frame.
- `cpp/src/main.cpp` has the **`onPoses()` callback**. Edit it to send the poses wherever you need. By default it sends the same JSON over UDP, so the MuJoCo viewer works unchanged.
- It reads `calibration/stereo.yaml` (from `stereo_calibrate.py --yaml`) and `calibration/world.json`.
- It works with OpenCV 4.6 + contrib (Ubuntu 24.04) and with OpenCV ≥ 4.7. On 4.6 it refines corners with a window scaled to each tag's size, because 4.6's fixed 5 px window was measured to be 1.3–1.6 px off on small tags.
- `tests/test_cpp_parity.py` checks C++ against Python and ground truth on a synthetic stereo video.

---

## 7. Docker and Cloudflare

```bash
cp .env.example .env
docker compose up --build tracker                    # Python tracker + web UI on :8080, UDP to the host's :5005
docker compose --profile cpp up --build tracker-cpp  # or the C++ tracker
docker compose --profile tunnel up                   # + Cloudflare tunnel (placeholder: set the token, see cloudflare/README.md)
```

The containers use host networking and `/dev/video2`. Run the MuJoCo viewer on the host, since it needs a display.
Before sharing the tunnel, protect it with Cloudflare Access: the page has recording controls and no login.

---

## 8. Practical limits (measured or derived for this camera: f ≈ 866 px, baseline 59 mm)

- **Range:** ArUco needs about 15 px per tag, so 24 mm base tags work to about **1.4 m** and 17.5 mm tip tags to about **1.0 m**. For full bouts at 2–4 m, print larger tags (range scales with tag size) or use a longer lens.
- **Depth noise:** about 5 mm at 1 m with stereo, versus centimetres from a single eye.
- **Speed:** a shinai tip moves at over 10 m/s, so motion blur loses tags. Use bright light or a short exposure (`v4l2-ctl -d /dev/video2 -c auto_exposure=1 -c exposure_time_absolute=…`). The Kalman filter coasts through short gaps.
- **Frame rate:** about 25 fps (Python) or 22 fps (C++) at 3200×1200 on this PC, limited by detection. Calibrating at a smaller size (for example 2560×720) and tracking at that size trades range for speed.
