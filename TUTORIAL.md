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

## 0. Quick start (Makefile + tmux)

```bash
make setup                 # once: .venv + requirements
make up                    # live: MuJoCo viewer + tracker (+ web UI :8080) + status, in tmux session "shinai"
make up ROS=1              # ... plus the ROS 2 bridge (/shinai/my_sword/*, /shinai/their_sword/*)
make up REPLAY=recordings/<take>/video.avi     # same pipeline on a recorded take
make record-all            # make up + record every feed (raw, combined camera+MuJoCo video, stream) to recordings/session_<time>/
make calibrate             # automatic stereo calibration after changing/moving the camera: just move the rig around
make down                  # stop everything        (make help: all targets)
```
Keep the calibration rig in view for about 2 s when the tracker starts. In tmux: Ctrl-b + arrow keys move between
panes (or click), Ctrl-b d detaches and leaves it running, `make attach` comes back.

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

**Automatic version:** `make calibrate` (`calibration/auto_calibrate.py`) keeps a pair by itself whenever both eyes
see the rig, it is held still, and it is somewhere new: a new 3×3 image cell, near/mid/far distance, or turned.
It shows the coverage grid (red = still needed). After 25 pairs it runs `stereo_refine.py`, checks the result
(baseline 40–80 mm, epipolar < 1 px) and installs it. The previous calibration and `world.json` are kept as `*_before_<time>`.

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

**Recording a whole tracking session:** `make record-all`, or `python -m shinai track ... --record`, writes
`recordings/session_<time>/`:
- `raw.avi`: re-track later with `--source "video:raw.avi,sbs"`;
- `combined.avi`: one video with the annotated stereo view on top, and below it MuJoCo rendered from the camera's own pose and field of view (it should line up with the image, so any axis flip is obvious) plus an orbit view, both with world and sword axes;
- `stream.jsonl`, `frames.csv`, `meta.json`.

Stop it with `make down`, which waits for the files to be finished.

`--raw` records with ffmpeg alone (`video.mkv`, no preview). The recorder needs `ffmpeg` for the
no-re-encode path. Without it, it falls back to OpenCV re-encoding at about 30–40 fps.

If the camera or rig moves, the saved `calibration/world.json` is stale. Add `--relocate` once to find the rig again.

## 4. Run the tracker (Python)

```bash
# leave the calibration rig in view for ~1 s the first time: it defines the world frame
# (origin at the rig's inner corner, z up) and is saved to calibration/world.json
python -m shinai track --source sbs:auto --size 3200x1200 --web 8080 --show --print
```

| option | meaning |
|---|---|
| `--source sbs:auto` | the side-by-side stereo camera, found by its USB id (32e4:2b10), whatever `/dev/videoN` it got (the default). `sbs:2` picks device 2, `sbs:VID:PID` any other USB camera (also `mono:VID:PID`). Also `dual:A,B` (two cameras), `mono:0` (a webcam, needs `--calib` from `calibrate.py`), `video:file.avi,sbs` |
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

### Lens distortion: the "destretcher"

This camera has strong barrel distortion (k1 ≈ −0.35). The tracker always corrects for it in the maths, in every
pose fit and every triangulation. Ways to also straighten the images:

- **View:** `--undistort` (or `make up UNDISTORT=1`) shows and records the straightened camera view, with the poses
  drawn on it. Detection stays on the raw images. `--undistort 1` keeps the whole field of view (black corners);
  the default 0 crops to valid pixels.
- **Videos:** `python -m shinai undistort IN.avi OUT.avi [--compare] [--rectify] [--alpha A]` writes the straightened
  video. `--rectify` aligns the rows of the two eyes and draws guide lines (good matches lie on the same line).
- **Why not detect on the straightened image?** On a real session, raw images decoded 1093 sword tags against 846–906
  straightened (edge tags 129 against 26–36). Resampling blurs small tags and squeezes the edges. `--undistort-detect`
  is there for experiments.
- **Model:** the k1, k2 model fits to 0.76 px at the image edge. `stereo_refine.py --k3` / `auto_calibrate.py --k3`
  adds a third term (0.66 px at the edge, but less stable). It's off by default.

### Pose-source toggles

| source | `make` default | CLI default | flag | Makefile | web UI |
|---|---|---|---|---|---|
| ArUco + Kalman fusion | on | on | `--no-kalman` (raw per-frame poses, velocity by differencing) | `KALMAN=0` | checkbox |
| box contours (undecoded tag outlines) | on | on | `--no-contours` | `CONTOURS=0` | checkbox |
| shaft/blade lines (RANSAC) | **on** | off | `--shaft-lines` | `LINES=0` turns off | checkbox |
| rigid-body filter (section 5b2) | **on** | off | `--rigid` | `RIGID=0` turns off | checkbox |
| ROI re-detection (`docs/ROI_REDETECTION.md`) | **on** | off | `--roi` | `ROI=0` turns off | checkbox |

`make up`, `make record-all`, `make tracker` and `make fpv` default to the best benchmarked combination:
`RIGID=1 ROI=1 LINES=1`, with blur off. `make help` lists every flag with a recommendation. Running
`python -m shinai track` directly keeps the conservative CLI defaults, so pass the flags yourself.

The web checkboxes switch these live, while tracking.

**Shaft lines** (`shinai/lines.py`): around each sword's Kalman-predicted shaft, Canny edges are undistorted and a
RANSAC line fit finds the shaft edge (within 12° of the prediction, which rejects pipes and door frames), plus its
parallel twin, giving the centreline. That image line is the plane through the camera that contains the shaft. It
updates both point filters as a partial "on this plane" measurement (`PointKF.update_plane`), which fixes the blade
**sideways** but not in depth or along the blade. With no cube seen, a rigid-length constraint stops the base and tip
drifting along it. Lines only continue a track for 0.6 s after the last cube pose, and need the Kalman filter.

- **Synthetic test:** tags gone for 1 s while sliding gives 25/30 frames tracked at 11 mm sideways median, against 7/30 without.
- **Real iPhone clip IMG_7602:** used in 207 frames to refine the tip while the base is seen. It didn't extend coverage,
  because during fast blurred swings the shaft is a smear too.

### Contour tracking (on by default, `--no-contours` to turn off)

Far away, a tag's black square outline is still found after its bits are too small to decode. The tracker keeps
those undecoded outlines and matches them to the tags predicted from each cube's previous pose. The match uses
position, size and the best of the 4 corner rotations, then sub-pixel corners. The matched outlines go into the
pose fit with half weight, and a pose from outlines alone has mode `contour` with 20 mm Kalman noise.

- **It continues a track but cannot start one:** it only runs within 0.25 s of the cube last being posed.
- **Synthetic test:** all tags unreadable for 30 frames gives 30/30 tracked at 4.7 mm median error, against 7/30 without contours.
- **Real far take** (sword_2 at ~1.3 m): tracked frames were unchanged (71%), but coasting-only frames fell from 289 to 81, because they were measured from outlines instead.

It doesn't fix motion blur or a lost track. For real range, print bigger tags.
The C++ tracker doesn't do contour tracking yet.

## 5. MuJoCo sword viewer, CSV and judge recording

```bash
python viz/mujoco_viewer.py                 # listens on UDP 5005
python viz/mujoco_viewer.py --demo          # try the UI without a camera (two synthetic swords)
```

**Ghost swords (always on).** When a sword's data disappears, the viewer doesn't hide it. This happens when the
tags are lost or blurred, or when the stream stops because the camera or tracker went offline. Instead, a
translucent pale-blue **ghost** carries on from the last filtered pose and velocity, and the panel shows
`GHOST 1.2s`.

The ghost continues the Kalman filter's predict step, but as one rigid body (`shinai/ghost.py`):
- the hands keep their velocity and the blade keeps its spin, both braked with τ ≈ 0.12 s;
- the length stays fixed;
- one ghost swings at most 90° and moves the hands at most 0.5 m;
- in FPV mode it stays above the floor.

The predicted path is drawn as fading dots. The ghost fades out over 8 s, and the real sword snaps back the moment
data returns. Ghosts are never written to the CSV or judge recordings and never count as blade contacts.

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

## 5b. Raw points and ROS 2 / RViz

**Points:** besides the sword messages, the Python tracker sends one `points` datagram per frame (turn it off
with `--no-points`). It holds every tag corner triangulated from both eyes, every tracked body's tag corners
where its fitted pose puts them, and the camera pose. The MuJoCo viewer draws them as **cyan** (measured)
and **magenta** (fitted) dots plus a white camera frustum. Toggle with the **Points** button or `P`.

**ROS 2 (Jazzy)**: off by default. `make up ROS=1` starts the bridge and adds its port 5006 to the pose stream (plain `make up` sends only to the MuJoCo viewer on 5005). By hand, two ways.

```bash
# A) bridge: works with the Python or the C++ tracker. Send the stream to the viewer AND the bridge:
python -m shinai track --source sbs:auto --udp 127.0.0.1:5005,127.0.0.1:5006
docker compose --profile ros2 up --build ros2-bridge        # or, with ROS installed: python3 -m shinai.ros2_bridge --port 5006
# B) in-process, with a dense stereo point cloud every 3rd frame (needs rclpy in the same Python):
source /opt/ros/jazzy/setup.bash && python3 -m shinai track --source sbs:auto --ros2 --ros2-cloud 3
rviz2 -d ros2/shinai.rviz
```

| topic | type | content |
|---|---|---|
| TF | | `world → camera1`, `world → <sword>` (base cube: z = blade, y = spine), `<sword> → <sword>_tip` |
| `/shinai/markers` | MarkerArray | swords (cubes, shaft, handle, spine stripe), velocity arrows, labels, camera frustum |
| `/shinai/<sword>/pose`, `/shinai/my_sword/pose`, `/shinai/their_sword/pose` | PoseStamped | point 1 + blade orientation |
| `…/tip` | PointStamped | point 2 |
| `…/velocity`, `…/tip_velocity` | TwistStamped, Vector3Stamped | v1, v2 |
| `…/state` | String | the full stream message as JSON, plus its `role` |
| `/shinai/tag_points` | PointCloud2 | tag corners: cyan = triangulated, magenta = fitted |
| `/shinai/cloud` | PointCloud2 | dense stereo cloud (mode B, `--ros2-cloud N`) |

**`my_sword` / `their_sword`**: every sword is published under its name *and* its role. The default is
`my_sword = sword_1` and `their_sword = sword_2`, from `"roles"` in `swords.json`. Swap with `--my-sword sword_2`
(on the bridge, or with `--ros2`). The C++ tracker sends no `points` datagrams yet, so with it the bridge publishes
everything except `/shinai/tag_points`.

## 5b2. Rigid-body filter and measuring the sword (`RIGID=1`, `make measure-sword`)

- **`--rigid`** (`make up RIGID=1`, `make fpv RIGID=1`, `sword_analysis.py --rigid`) swaps the two point Kalman
  filters for **one** filter of the whole sword: position, orientation, velocity and angular velocity.
  - The length is exact, and either cube's full pose (including orientation) updates the whole sword.
  - Gaps are predicted along the arc of a cut rather than a straight line.
  - Messages carry `head.filter` (`rigid`, `points` or `raw`).
- **`make measure-sword`** measures the base-to-tip transform (length, sideways offset, tilt and twist of the tip
  cube) from any take that shows both cubes. It averages the per-frame closures `T_base⁻¹ T_tip` robustly, then
  bundle-adjusts over all tag corners. `WRITE=1` stores the result in `swords.json`.
- sword_2 measured: **810.3 ± 2.4 mm**, with the tip cube **twisted −98°** relative to the base. sword_1 still needs a
  whole-sword take.
- **Switches for benchmarking.** Every message carries `head.flags`, recording which of these were on:

  | switch | CLI | Makefile | web UI |
  |---|---|---|---|
  | Kalman fusion | `--no-kalman` | `KALMAN=0` | yes |
  | box contours | `--no-contours` | `CONTOURS=0` | yes |
  | shaft lines | `--shaft-lines` | `LINES=1` (make default) | yes |
  | rigid filter | `--rigid` | `RIGID=1` (make default) | yes |
  | ROI re-detection | `--roi` | `ROI=1` (make default) | yes |
  | adaptive confidences | `--fixed-noise` (turns them off) | `NOISE=fixed` | yes |
  | motion-blur velocity | `--blur [--exposure-ms 8]` | `BLUR=1 EXPOSURE_MS=8` | yes |

  Motion blur needs the rigid filter. The analysis script takes the same flags:
  `--rigid --blur --fixed-noise --shaft-lines --no-contours --no-kalman`.
- The full math and the results are in [`docs/RIGID_BODY_FILTER.md`](docs/RIGID_BODY_FILTER.md).

## 5c. FPV mode: a mono camera on each fencer (`make fpv`)

The best tracking so far comes from first-person footage. Your own sword is 0.3–1 m from the lens, so the tags are
large, and a moving camera keeps the sword in the picture. In FPV mode each fencer wears a mono camera on the head,
chest or men, and runs a tracker that sends only their own sword to the shared MuJoCo viewer.

```bash
make fpv                                                    # the 3D USB stereo camera, WORN: sbs:auto + stereo.json
make calibrate-fpv CAM=0 OUT=calibration/fpv1.json        # a mono webcam instead: once per camera, film the BASE cube ~25 s
make fpv FPV1=mono:0 CALIB1=calibration/fpv1.json FPV_SIZE=1920x1080   # one fencer, tracks every sword it sees
make fpv FPV1=mono:0 FPV2=mono:4 CALIB2=calibration/fpv2.json        # two fencers, one sword each
make fpv FPV1=video:recordings/iphone_20261128/IMG_7608.MOV \
         CALIB1=calibration/iphone15pro_landscape.json SWORD1=sword_2  # replay a phone clip
make down
```

- **Frames:** the camera moves, so each tracker uses its own upright camera frame (`--world camera`).
  `--place x,y,z,yaw` then puts that frame where the fencer's head is:
  - fencer 1 sits at `(0, 0, FPV_HEIGHT)`, facing +y;
  - fencer 2 sits `FPV_GAP` m away, facing back (yaw 180°).

  This is an approximation. Turning your head moves your sword in the viewer, and nothing measures the real
  distance between the two fencers yet; that would need fixed floor tags in view.
- **One sword per camera:** with two cameras, `--only SWORD` keeps each tracker on its own sword, so the viewer
  doesn't get two conflicting poses. With one camera, every sword it sees is sent.
- **Defaults:**
  - shaft lines are on (`FPV_LINES=1`); they raised coverage on the iPhone first-person clips;
  - web UIs on `WEB` (8080) and `WEB2` (8090);
  - `FPV_SIZE=1920x1080`;
  - `RECORD=1` records each camera's feed.
- **Calibration:** `calibrate-fpv` records `CAL_SECS` seconds from `/dev/video$CAM` and runs
  `calibration/calibrate_from_sword.py`. Hold the base cube 20–60 cm away with 2–3 faces showing, and move it
  into every corner of the picture.

## 5d. Analysing single-camera footage (e.g. iPhone): cuts and guards

```bash
# 1. calibrate the phone with the sword's base cube (see docs/CALIBRATE_WITH_SHINAI.md)
.venv/bin/python calibration/calibrate_from_sword.py clip1.mov clip2.mov --out calibration/myphone.json --sword sword_2
# 2. analyse: track + cuts/guards + plots + overlay video (+ slow-motion footage|MuJoCo side-by-side)
.venv/bin/python analysis/sword_analysis.py clip1.mov --calib calibration/myphone.json --shaft-lines --slowmo 0.25
```

Outputs go to `analysis/out/`:

| file | contents |
|---|---|
| `<clip>_overlay.mp4` | the footage with the sword line, tip trail and a live CUT / GUARD label |
| `<clip>_slowmo_mujoco.mp4` | at ¼× speed: footage, then MuJoCo from the camera's pose (mirrors the footage), then a MuJoCo orbit view |
| `<clip>_timeline.png` | tip speed with cut spans, and blade elevation with guard spans |
| `<clip>_trajectory.png` | the tip path, front and side views: lines are cuts, dots are guards |
| `<clip>_events.json`, `<clip>_frames.csv` | every event and every frame |

**Cuts** are tip-speed bursts above 1.5 m/s that are mostly tracked (≥ 75%, gaps ≤ 3 frames). They're classified by the
tip's path: vertical (men), diagonal (kesa) L/R, horizontal (dō) L/R, rising (kiriage), thrust (tsuki), withdraw (hiki).

**Guards** are still periods of 0.4 s or more, classified by blade elevation: jōdan, hassō, high chūdan (seigan),
chūdan, gedan, side (waki).

All angles are relative to the phone, assumed held upright. At 30 fps, fast cuts motion-blur the tags. Film at
120/240 fps in good light for cuts.

## 5e. SVM training data: Messer guards and cuts (`make capture-svm`, `make capture-svm-fpv`, `make train-svm`)

```bash
make capture-svm            # opponent view: the stereo camera faces you
make capture-svm-fpv        # fpv view: the SAME stereo camera, worn by you (or FPV1=video:clip.mov CALIB1=...)
make train-svm              # one SVM on all captures, both views, with a cross-view check
# options: SVM_REPS=3 SVM_HOLD=3 SVM_GUARDS=langort,ochs_left,... SVM_CUTS=oberhau_right,...
```

**What starts.** Each capture starts the pipeline, records everything to `recordings/svm_guards[_fpv]_<time>/`, and
opens a big prompt window (`capture/svm_guards.py`):
- a red **REC SVM TRAINING CAPTURE** banner;
- the current step in huge letters;
- each step called out loud (`spd-say`);
- the window is **semi-transparent and stays on top** (opacity 0.6; `+` / `-` change it, `--opacity` sets it), so
  the camera video behind it stays visible. This needs X11 with a compositing window manager (Cinnamon, GNOME, KDE).

**The steps: guards only** (the swing check and the cuts are off for now: `--swing-check`, `SVM_CUTS=oberhau_right,...`).
Each guard is prompted in turn, 3 reps each. Langort comes first: its hold sets the reference (below).

| label | guard |
|---|---|
| `langort` | Langort (long point) |
| `vom_tag_right`, `vom_tag_left` | Vom Tag (roof, thumb grip) |
| `alber` | Alber (fool) |
| `pflug_right`, `pflug_left` | Pflug (plow) |
| `ochs_right`, `ochs_left` | Ochs (ox) |

Left / right is the side of *your* body the hilt is on.
- **MOVE INTO THE GUARD.** A prompt only counts once the sword has moved (more than 15°, 12 cm or 0.8 m/s), so the
  previous pose, still held, is never labelled as the new guard.
- **Hold still.** After 1 s still, 3 s of holding are labelled automatically.
- **Built for small tags and dim light.** Only measured frames move or hold the sword. Frames without a detection
  pause the timer, however long (with 1–2 s gaps the hold just takes longer), and gaps up to 1.5 s between still
  detections count as held time. One noisy velocity is not a move: two measured moving frames in a row are. A hold
  needs ≥ 4 detections. After 5 s with no detection at all, the settle starts over (you may have moved unseen).
- **Expected accuracy.** On simulated sessions with your living-room noise (7–15 cm depth jitter along the camera
  ray, 4–8° orientation wobble), the guards still separate at ≥ 0.999. Real fencers vary more than the simulation,
  so expect lower; `make train-svm` reports it.

**Sanity rules only warn** (`rule_ok` column). The label always follows the prompt. The rules check:
- blade elevation per guard;
- hilt on the prompted side, once the reference is set;
- Oberhau ends lower and Unterhau higher;
- a cut from the right moves toward your left.

**FPV vs opponent (`shinai/guard_features.py`).** Every pose is mapped into the **fencer frame** of the sword's owner:
x = the fencer's right, y = toward the opponent, z = up, origin = the session's Langort hilt.

The view is detected per message:

| view | when | forward | left / right |
|---|---|---|---|
| `fpv` | the stream comes from a placed (worn) camera (`@place` in `frame_id`) and the hilt is within 1.3 m of it | the camera's heading | as seen |
| `opponent` | any other camera, including the opponent's FPV camera | from the fencer toward the camera | mirrored |

The same guard then gives the same features from either camera:
- blade and spine direction vectors (no wrapping angles);
- hilt and tip position relative to the Langort hilt;
- speeds and the tip velocity in fencer axes.

Before the Langort hold, the reference falls back to the head (fpv) or the running hilt median (opponent). The
trainer drops those rows unless `--orientation-only`.

**Output.**
- `data/svm/guards_<time>.csv`: stream columns, `label`, `phase`, `prompt`, `rep`, `rule_ok`, `view`, `ref_source`,
  and the `f_*` features.
- `.json`: purpose `svm_training`, holds, velocity check, reference, views, tracker flags.

**Pictures: `make svm-snapshots`** (after `make down`): one still per hold from the session video,
`data/svm/guards_<time>_frames/<guard>_rep<k>.jpg` plus `contact_sheet.jpg` (rows = guards, columns = reps). Each is
captioned with the cube seen, the sanity rule and the pose plausibility.

**Plausibility (`shinai/guard_features.py plausible`).** With the blade pointing at the camera (Langort, Pflug,
Ochs) often only the TIP cube is seen, and the hilt is extrapolated along that one cube's orientation. A small cube
seen by one eye has a two-fold orientation ambiguity: the mirrored solution draws the same 2D line but puts the hilt in
front of you, next to the lens.
- Rule: the hilt may not be more than 35 cm in front of the Langort hilt, nor more than 1.1 m from it.
- The prompt window warns live ("mirrored pose: turn so the hilt cube shows"), and the trainer drops such frames
  (`--keep-implausible` keeps them).
- First real capture (2026-11-29, living room, ~1 m, kneeling): Langort, Vom Tag, Alber and Pflug right were all
  plausible. Ochs right/left and Pflug left were ~60% mirrored.
- Trained by rep (train on two reps, test on the third): 0.75 overall. Vom Tag 1.00, Langort 0.96, Pflug right 0.91,
  Alber 0.68. Ochs 0.00 and Pflug left 0.33: their hilt positions are unreliable.
- For those guards, turn ~30–45° so the hilt cube faces the camera, or capture them first-person
  (`make capture-svm-fpv`, where the hilt cube is close and large). Recapture just them with
  `make capture-svm SVM_GUARDS=langort,ochs_right,ochs_left,pflug_left` (Langort first, for the reference).

**Training: `analysis/train_guard_svm.py`.**
- Features: pose only (blade and spine directions, hilt and tip relative to the Langort hilt). `--velocity` adds the
  speeds for cuts later.
- Model: StandardScaler + RBF SVC (balanced).
- C and gamma are picked by cross-validation grouped by session (one session: grouped by rep).
- Guards only by default. `--with-none` adds a `none` class (moving between guards, ≥ 0.5 m/s), which needs
  `--velocity` to be separable.
- It reports cross-validation by session and the **cross-view** score: train on fpv, test on opponent, and back.
- Writes `data/svm/models/guard_svm.joblib` and `guard_svm_report.json`.

**Synthetic check.** Simulated guard sessions in both views (`tests/synth_guards.py`), pose features only:
- by-session cross-validation 1.00;
- fpv → opponent 1.00;
- opponent → fpv 1.00.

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
