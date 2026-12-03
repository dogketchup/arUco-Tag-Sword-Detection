# arUco-Tag-Sword-Detection

Tracks swords (kendo shinai, Messer trainers) fitted with ArUco tag cubes and streams their pose, filtered by a
Kalman filter, as `(head, p1, p2, v1, v2)` per sword per frame:

- `p1` = the base (hilt) cube, `p2` = the tip cube, `v1` / `v2` = their velocities.
- Consumers: a MuJoCo viewer, a web UI, ROS 2, and recording / SVM training tools.
- Python and C++ trackers.

```
camera (stereo or worn) -> ArUco detection -> cube pose (stereo / single-eye, + contours, + shaft lines, + ROI re-detect)
   -> rigid-body Kalman filter (pose + twist, ghost prediction when lost) -> UDP JSON stream
   -> MuJoCo viewer (5005) | web UI (:8080) | ROS 2 bridge (5006) | SVM guard prompter (5007) | recordings
```

More: [TUTORIAL.md](TUTORIAL.md) (every option in depth) · [white paper](docs/whitepaper/shinai_whitepaper.pdf) (technical report) · [docs/](docs/) (filter, ROI and demo write-ups) ·
the web UI's `/tutorial` page (the math) · [PROMPT_LOG.md](PROMPT_LOG.md) (work log) · [Prompt.txt](Prompt.txt) (spec).

## 1. Setup

```bash
make setup          # .venv + requirements.txt (python 3.10+, OpenCV, numpy, scipy, mujoco, scikit-learn ...)
make test           # the test suite (synthetic stereo scenes; ~3 min)
```

Needs `tmux` and `ffmpeg` (`sudo apt install tmux ffmpeg v4l-utils`). `spd-say` (speech-dispatcher) is optional:
the SVM prompter speaks the guards with it.

**Hardware**
- The default camera is the "3D USB Camera" (USB `32e4:2b10`).
  - It is ONE device streaming both eyes side by side: 3200x1200 = two 1600x1200 eyes.
  - It is found by its USB id (`SOURCE=sbs:auto`), whatever `/dev/videoN` it gets.
  - If it isn't found: check `lsusb | grep 32e4`, try another USB port or cable, or force a device with `SOURCE=sbs:N`.
- Calibration:
  - `calibration/stereo.json` (made by `make calibrate`) must match the capture size. A size mismatch stops the
    tracker with a message saying so. Half-size 120 fps modes are scaled automatically.
  - **The calibration belongs to one camera unit.** Two units of the 3D USB Camera share the USB id 32e4:2b10, and
    a calibration from the other unit (or a knocked camera) makes stereo depth wrong by 1.5-3.5x while each eye
    still looks fine. The tracker checks this on the first ~400 tag corners seen by both eyes and prints
    `WARNING: ... does not fit this camera` when the eyes disagree by more than 3 px.
  - `make check-calib VIDEO=recordings/<take>/raw.avi` scores every calibration on a recording (row offset ~0,
    tag scale ~1.00 when it fits). `make selfcal SELFCAL_TRAIN="recordings/<take>/raw.avi ..."` refines
    `stereo.json` from ordinary footage, using the sword cubes as the target (calibration/selfcal_stereo.py).
  - Calibrations: `stereo.json` = the unit in use since 11-29 (`stereo_v2.json` refined on the 11-29 footage),
    `stereo_unitB_20261127.json` = the unit used on 11-27 16:30-17:15, `sim_stereo.json` = the fixed virtual
    camera of the simulated demo (`--source sim`).
  - The calibration rig is "Target 1" (tags 80–91). Hold it in view ~2 s at start-up to lock the world frame (saved
    as `calibration/world.json`).
- Swords:
  - `shinai/config/swords.json` holds the tag ids and corner positions of every cube, plus the base-to-tip geometry.
  - After editing it, run `python -m shinai export-model`.
  - `make measure-sword` measures the base-to-tip transform from a take that shows both cubes.

## 2. Run the pipeline

| command | what it does |
|---|---|
| `make up` | live: tracker + MuJoCo viewer + web UI (http://localhost:8080) + status pane, in tmux session `shinai` |
| `make up REPLAY=recordings/<take>/raw.avi` | the same pipeline on a recorded take |
| `make record-all` | `make up` + records every feed to `recordings/session_<time>/` (raw.avi, combined.avi, stream.jsonl) |
| `make fpv` | first-person: the camera is WORN by the fencer (default: the same stereo camera) |
| `make fpv FPV2=... CALIB2=...` | two fencers, one worn camera each, into one viewer |
| `make tracker` / `make viewer` | just one part, in this terminal |
| `make webserver` | web UI server alone (tracker + http://localhost:8080, no tmux / MuJoCo viewer / OpenCV window), opens the browser; `OPEN=0`, `WEB=8081`, `REPLAY=<take>`, `OPENCL=1` (GPU marker detection, needs an OpenCL runtime) |
| `make webserver` (camera off / unplugged) | **simulated demo**: a 3-D model of the sword cycles through the SVM guards (Langort, Vom Tag, Alber, Pflug, Ochs), rendered with the calibration and tracked for real; banner + `flags.sim`. `SOURCE=sim` = simulation only, `WEB_SIM=0` disables, `make up SIM_DEMO=1` opts in (never during SVM capture / recording) |
| `make tunnel` / `make tunnel-down` / `make tunnel-logs` | Cloudflare Zero Trust tunnel for the web UI (podman or docker; `CLOUDFLARE_TUNNEL_TOKEN=` in `.env`), see `cloudflare/README.md` |
| `make demo` | MuJoCo viewer with synthetic sparring swords (no camera) |
| `make down` | stop everything (also finalises recordings: always stop with this) |
| `make attach` / `make status` | re-attach to the tmux session / show each pane's last lines |

In tmux, Ctrl-b + arrow keys move between panes, Ctrl-b d detaches (it keeps running), and `make attach` comes back.

**Direct CLI** (all options: `python -m shinai track --help`):

```bash
python -m shinai track --source sbs:auto --size 3200x1200 --rigid --roi --shaft-lines --show --web 8080 --udp 127.0.0.1:5005
python -m shinai track --source "video:recordings/<take>/raw.avi,sbs" --world camera --show     # replay
```

**Sources** (`--source` / `SOURCE=`):
- `sbs:auto`: the stereo camera by USB id. `sbs:N` picks device N; `sbs:VID:PID` picks a camera by USB id.
- `mono:N`: a webcam (needs its own `--calib`).
- `dual:A,B`: two cameras.
- `video:file[,sbs]`: a recording. Capture times come from the `frames.csv` next to it.

**World frame** (`--world`):
- `auto` (default): the upright camera frame until the rig is seen, then the rig frame.
- `camera`: the upright camera frame (x right, y away from the camera, z up).
- `--place x,y,z,yaw` puts a worn camera into a shared arena (`make fpv` does this).

## 3. Filter options (`make up`, `record-all`, `tracker`, `fpv`; `make help` shows the same table)

| flag | default | what it does | recommendation |
|---|---|---|---|
| `KALMAN=1` | on | fuse detections over time (coverage 61 -> 73%, jitter about halved) | keep on |
| `CONTOURS=1` | on | pose from box outlines when tags don't decode | keep on |
| `RIGID=1` | on | one rigid-body filter per sword: exact length, arc-shaped gaps, ghost prediction while lost | keep on |
| `NOISE=adaptive` | on | measurement confidence from distance, reprojection and tag count | keep (`fixed` only for A/B) |
| `ROI=1` | on | re-detect in an upscaled window aimed by the prediction (small / far tags) | keep on |
| `LINES=1` | on | shaft-edge lines constrain the blade direction | on; `LINES=0` for less jitter up close |
| `TEXTURE=0` | off | in frames where no cube decodes, find the cubes by their black/white tag texture near the prediction -> weak single-eye direction updates | `TEXTURE=1` for far or poorly lit swords: +6.5 points coverage, but impossible jumps 0.53 -> 0.72 per 100 frames (`benchmarks/BENCHMARK_95f17403ea-dirty.md`) |
| `BLUR=0` | off | blade velocity from motion-blur width | leave off (currently worse) |
| `ROS=0` | off | ROS 2 bridge (Docker) and the pose stream to UDP 5006 | `ROS=1` when you need ROS |

Turn one off with e.g. `make up ROI=0`. The numbers behind the recommendations: `benchmarks/BENCHMARK_*.md`
(`make bench` re-runs them on every recording).

**Built-in robustness** (always on):
- Single-eye poses of one flat face have a mirror ambiguity.
  - With tags seen by both eyes, stereo decides which way the face tilts.
  - With only the tip cube seen, the pose whose hilt is physically possible wins: not inside the camera, and near
    where the hilt cube was last seen.
- The filter re-anchors when consistent measurements disagree with it. This also works at low frame rates.

## 4. Recording

| command | output |
|---|---|
| `make record NAME=take1` | preview + tag coverage panel; R starts/stops; `recordings/take1_<time>/video.avi` |
| `make record-fast NAME=... DURATION=30` | RAW take for annotating later: no detection, no annotation, the camera's MJPEG frames copied. `RAW_MODE=auto` (default) looks at the tags for 1.5 s first: if the smallest one would still be ≥ 20 px at half size it records 1600x600 @ 120 fps, else (far / opponent tags, or none seen) 3200x1200 @ 60 fps. `RAW_MODE=fast` / `full` force one. Per-frame capture times in `frames.csv` |
| `make record-all` | the full pipeline plus every feed (see above) |

Annotate / track a raw take later with
`python -m shinai track --source "video:recordings/<take>/video.mkv,sbs" --record`.

Sizes and frame rates (3D USB Camera):
- `record-fast` gets 1600x600 at ~119 fps: each eye is 800x600, the full sensor binned by ½. The tracker scales
  `stereo.json` to it automatically, so no recalibration is needed.
- Use it for close, fast cuts of your own sword. Tags have half the pixels, so an opponent's sword at sparring
  distance hardly decodes: record that at 3200x1200 / 60 fps (`make record`).
- The image is also grainier: exposure is ≤ 8 ms, so give it plenty of light.
- USB delivers the 120 fps frames in bursts. After the take, `frames.csv` gets even capture times (`t`; the
  arrival time stays as `t_wall`), and `video.mkv` is copied with even timestamps so it plays smoothly.
- Older takes: `python capture/record.py --retime recordings/<take> ...`.

## 5. SVM guard training data (German Messer guards)

Guards: Langort (long point), Vom Tag right/left (roof), Alber (fool), Pflug right/left (plow), Ochs right/left
(ox). Left / right = the side of YOUR body the hilt is on.

```bash
make capture-svm            # opponent view: the camera faces you, 1-1.5 m away
make capture-svm-fpv        # fpv view: you wear the camera (default: the stereo camera)
#   options: SVM_REPS=3  SVM_HOLD=3  SVM_GUARDS=langort,alber,pflug_left   (Langort first!)
make down                   # stop + finalise the recording
make svm-snapshots          # one picture per hold + contact sheet: check the poses
make train-svm              # train one SVM on every capture (both views), with honest evaluation
make dataset                # zip everything for others (below)
```

**How a capture runs**
- A big, see-through, always-on-top window (also spoken) leads you through **LANGORT** first, then every guard x
  `SVM_REPS`: **MOVE INTO THE GUARD -> HOLD STILL -> RECORDING -> GOOD**.
- After 1 s still, `SVM_HOLD` seconds are labelled automatically.
- If the sword drops out of view, keep holding: missing frames pause the timer, and only measured movement resets it.
- Keys in the window: SPACE skip, R redo, B back, F fullscreen, +/- opacity, Q save.

**Features are viewpoint-independent**
- Every pose is expressed in the fencer's own frame: x = your right, y = toward the opponent, z = up.
- The origin, "level" and edge roll come from the session's Langort hold.
- So first-person and facing-camera captures train one model.
- `make train-svm` reports cross-validation by session (or by rep), and cross-view (train on one view, test on the
  other). Never evaluate with a random split: frames within one hold are nearly identical.

**Outputs**
- `data/svm/guards_<time>.csv` and `.json`: labels, phases, fencer-frame features `f_*`, holds, reference.
- `recordings/svm_guards[_fpv]_<time>/`: the full recording.
- `data/svm/models/guard_svm.joblib` and `guard_svm_report.json`.

**Re-track after tracker updates:** `python analysis/retrack_svm.py data/svm/guards_<time>.csv` re-runs a
capture's recording through the current tracker and keeps its labels (writes `data/svm/retracked/`). Train on those.

### 5b. Sharing the dataset

**Publish your captures** (makes a zip that others can download and train with):

```bash
make dataset                          # one zip:  export/dataset/shinai_guards_<date>.zip       (~1.2 GB today)
make dataset DATASET_SPLIT_MB=95      # pieces:   export/dataset/shinai_guards_<date>.zip.001, .002, ...
                                      #           + shinai_guards_<date>.zip.sha256 (checksums)
# options: DATASET_VIDEO=h264 (default, re-trackable) | raw (camera MJPEG, bit-exact, bigger) | none (labels only)
```

What goes in, per **complete** capture (aborted runs are skipped):
- labels, as captured and re-tracked with the latest tracker;
- one still per hold;
- the stereo video (every frame kept, so it can be re-tracked), a preview video and the tracker output;
- shared: the calibration, the sword model, a README (column schema, conventions, training snippet) and a sha256
  manifest of every file.

Local paths are removed. The videos show the people and rooms filmed, so get everyone's consent first.

**Raw takes** (`record` / `record-fast`, unlabelled, for annotating later) go in their own dataset:

```bash
make dataset-takes TAKES="recordings/raw125_*" DATASET_SPLIT_MB=95   # export/dataset/shinai_takes_<date>.zip.001 ...
```

Each take is packed as `takes/<id>/video.mp4` (x264 crf 16, every frame kept), `frames.csv` and `meta.json`, with
the calibration. `make setup-dataset` unpacks it the same way and prints the command to track a take.

**Send everything with your SSH key** (no token, no web upload):

```bash
make send-data                  # every dataset in export/dataset/ -> GitHub, with your git SSH key
make send-data SEND_BUILD=1     # rebuild both datasets first (guards + every recordings/raw* take), then send
```

- Each dataset goes to its own hidden ref, `refs/datasets/<name>`, on `origin`. It is not a branch:
  `git clone` / `git pull` never download it, so the code repository stays small.
- Pushes are cut into batches under 1.5 GB (GitHub refuses pushes over 2 GB); every part is under 100 MB.
- Re-sending a dataset replaces it. Delete one: `git push origin --delete refs/datasets/<name>`.
- Anyone who can read the repository can fetch the data: `make setup-dataset DATASET=git` (below).

**Or upload to a GitHub release** (`make send-data SEND_VIA=release` with a `GITHUB_TOKEN`, or by hand). A
repository can't hold files over 100 MB, so use a **release**:
1. On the repository page: Releases -> Draft a new release.
2. Tag it, e.g. `dataset-2026-11-29`.
3. Attach either the single `.zip` (release files may be up to 2 GB), or every `.zip.0NN` piece plus the
   `.zip.sha256`.
4. Publish.

With the GitHub CLI:

```bash
gh release create dataset-2026-11-29 export/dataset/shinai_guards_20261129.zip.* --title "Guard dataset 2026-11-29"
```

**Download and set up** (what others run, from a clone of this repository after `make setup`):

```bash
# everything sent with make send-data (SSH or https, whatever your clone uses):
make setup-dataset DATASET=git
make setup-dataset DATASET=git:shinai_takes_20261129       # just one
# the newest dataset in this repo's GitHub releases (skips the download if it is already unpacked):
make setup-dataset
make setup-dataset FORCE=1                     # re-download / replace it;  REPO=owner/repo for another repo
# a specific release (fetches every piece + the checksum file):
make setup-dataset DATASET=https://github.com/<owner>/<repo>/releases/download/dataset-2026-11-29/shinai_guards_20261129.zip.001
# or files you downloaded yourself (the pieces must sit next to each other):
make setup-dataset DATASET=~/Downloads/shinai_guards_20261129.zip.001
make setup-dataset DATASET=~/Downloads/shinai_guards_20261129.zip           # the single-zip version
```

`setup-dataset`:
0. with no `DATASET`, asks the GitHub API for this repository's releases (the `origin` remote, or `REPO=`) and
   takes the newest published one with a `<name>.zip` or `<name>.zip.001` attached (set `GITHUB_TOKEN` for a
   private repo or the API rate limit); if `data/datasets/<name>/` already exists it stops: up to date;
1. downloads every piece (`.001`, `.002`, ... until one is missing) and the `.sha256` file, when given a URL;
2. checks the pieces against the `.sha256` and reads them in place as one archive (no joined copy, so it needs
   only the dataset's size free; when even that is short, each piece is deleted once unpacked:
   `--delete-parts` forces it); a missing or damaged piece stops it;
3. unzips into **`data/datasets/<name>/`** (`DATASET_DEST=other/folder` to change; it refuses to overwrite an
   existing copy - delete it or run `python analysis/setup_dataset.py <zip> --force`);
4. checks every file against the dataset's manifest (size + sha256);
5. points each capture at its unpacked recording and calibration;
6. prints the training command.

Without the make target: `cat shinai_guards_20261129.zip.0* > shinai_guards_20261129.zip`, then
`sha256sum -c shinai_guards_20261129.zip.sha256` (only the `.zip` line must say OK), then `unzip` it.

**What you get:**

```
data/datasets/shinai_guards_20261129/
  README.md, manifest.json            what is inside, columns, checksums
  calibration/stereo.json             the camera calibration used
  model/swords.json                   tag ids / cube geometry of the swords
  captures/<capture id>/
    labels.csv, labels.json           labels + fencer-frame features, as captured
    labels_retracked.csv, .json       the same labels with the newer tracker's poses  <- train on these
    stills/                           one picture per hold + contact_sheet.jpg
    recording/raw.mp4                 side-by-side stereo video (frame k = row frame k)
    recording/preview.mp4             annotated camera + MuJoCo view
    recording/frames.csv, stream.jsonl, meta.json
```

**Use it:**

```bash
make train-svm SVM_CSV="data/datasets/shinai_guards_20261129/captures/*/labels_retracked.csv"   # train + evaluate
make train-svm SVM_CSV="data/svm/guards_*.csv data/datasets/shinai_guards_20261129/captures/*/labels_retracked.csv"  # + your own
python analysis/retrack_svm.py data/datasets/shinai_guards_20261129/captures/<id>/labels.csv     # re-track with your tracker
make svm-snapshots CSV=data/datasets/shinai_guards_20261129/captures/<id>/labels.csv              # stills again
```

Training reports cross-validation by capture and, when both camera views are present, cross-view accuracy (train
first-person, test facing-camera, and back).

## 6. Analysis and demos

| command | what it does |
|---|---|
| `make bench` | every recording x filter configuration -> `benchmarks/BENCHMARK_<commit>.md` (parallel, `BENCH_JOBS`) |
| `make find4export` | score recordings by stable tracking and export the best as previews |
| `python analysis/full_demo.py [--skip-render]` | the full demo video (`export/full_demo/`, write-up in `docs/DEMO_VIDEO.md`) |
| `python analysis/roi_demo.py session <dir>` | ROI re-detection off vs on, side by side |
| `python analysis/sword_analysis.py <clip> --calib ...` | single-camera (e.g. phone) footage: cuts, guards, slow-motion MuJoCo |
| `make measure-sword SWORD=... VIDEO=...` | base-to-tip transform of a sword (`WRITE=1` saves it) |
| `make calibrate` / `make calibrate-fpv` | stereo calibration / self-calibrate a mono camera from the base cube |
| `make fights` | the sparring takes of `shinai_takes_*` → keyframes, interpolated trajectories, an interaction dataset for imitation learning, hit / win-loss labels and MuJoCo videos (section 6b) |
| web UI → **Calibration** tab | the same automatic stereo calibration as `make calibrate`, run on the tracker's own camera (`make webserver` / `make up`): coverage grid + live view, Finish / Cancel, solve, install if sane, and hot-reload into the running tracker |

### 6b. Sparring: keyframes, trajectories, win/loss, MuJoCo

The raw takes in `shinai_takes_20261129` (132904, 133104, 133136, 133155, 133231, 133809) are two people
sparring, filmed by a stereo camera worn by one of them (1600x600 side by side, ~119 fps). `make fights`:

1. `analysis/fight_track.py` runs every take through the native tracker (`make up` filters, the dataset's
   calibration) -> `data/fights/<dataset>/<take>/poses.csv`;
2. `analysis/fight_keyframes.py` builds, per take:
   - `keyframes.csv` - animation keys only where the sword is actually seen (a decoded cube, valid pose,
     plausible length), thinned so linear interpolation between keys stays within 1.5 cm; segments break at
     gaps > 0.1 s;
   - `trajectory.csv` - both swords at 60 Hz: hilt linearly interpolated, blade direction slerped, gaps up to
     0.35 s bridged (flagged `bridge`), longer gaps left empty; velocities, both bodies, blade-blade distance /
     contact, tip-to-body distances, hits, exchange + outcome, and action columns (each sword's displacement to
     the next step) for behaviour cloning;
   - `events.json` - hits, exchanges, score and winner; `review_hits.jpg` - every hit on the footage;
   - `mujoco.mp4` - the footage with the interpolated swords drawn on it | MuJoCo with both swords, both
     fencers, hit flashes and the score;
3. and for the whole set `fight_dataset.csv` (every take's trajectory rows), `keyframes_all.csv`, `summary.json`.

**Who won:** the fencer who is HIT loses (sword_2's fencer hit -> sword_2 lost). A hit = the outer part of a
blade reaching the other person's head or torso at > 1 m/s, as it arrives, without blade contact in the 0.2 s
before (a parry). The wearer's body is known (the camera is on their head); the opponent's is placed behind
their hands when their sword is seen, so hits on the opponent are `low` confidence when it has not been seen for
a while - scores count `high` confidence hits only. These are heuristic labels: check `review_hits.jpg`.

**Limits of this footage:** in the 1600x600 mode the opponent's cubes (1.5-2 m away) are ~10 px tags and are
rarely decoded, so the opponent's sword is mostly seen only when it comes close (thrusts toward the camera).
Record sparring at full resolution (`make record-fast RAW_MODE=full`) for both swords. Coordinates are the
wearer's upright camera frame (it moves with their head).

**Synthetic opponent (`make fights-synth`, `analysis/fight_synth.py`).** Where the opponent's sword is not seen,
it is synthesised from the wearer's sword by rules, for two-tempo exchanges (parry, then riposte):

- an IMPACT on the wearer's blade (velocity fitted over 0.1 s before / after at the full frame rate: the velocity
  across the blade changes by >= 1 m/s - an abrupt stop, or a held guard knocked aside, which is what most
  measured contacts look like) = it met the opponent's blade; the change of velocity says which side the
  opponent's blade came from;
- only if the wearer's pose right after the stop is a COVERING guard (the Messer guard SVM, trained on
  `shinai_guards_20261129`, probability >= 0.5): Ochs right/left = upper right/left opening, Pflug right/left =
  lower right/left, Langort = centre. Vom Tag and Alber (open guards) make no synthetic action; neither does a
  stop that is a measured hit;
- blade moving fast (>= 1 m/s) and mostly forward into the impact = the wearer attacked and the opponent parried, then riposted to an
  opening the guard leaves open (stopping 10 cm short: never a hit); otherwise the opponent attacked the covered
  opening and the wearer parried (the wearer's riposte is in the measured data and raises the confidence);
- between actions the opponent rests in covered guards only (Ochs / Pflug / Langort against the side the wearer's
  tip threatens), anchored at its measured hilt nearest in time (not within 0.5 s of the action), else the take's
  median, else 1.3 m ahead.

**Opponent pose (`make fights-pose`, `analysis/fight_pose.py`).** The opponent's sword tags are tiny, but the
opponent is a large, fully visible person: a YOLOv8n-pose ONNX model (run by OpenCV DNN, no torch; `DOWNLOAD=1`
fetches it into `data/models/`, AGPL-3.0 weights, kept out of git) finds them in both eyes at 20 Hz (the person
with a head - the wearer's own arms have none). Depth: stereo triangulation of the keypoints when it agrees with
the body-length depth (the nearer of shoulder-width and torso-length cues), else the body-length depth; elbows and
wrists without a trusted stereo depth are placed along the arm at real bone lengths. `opponent_pose.csv` feeds the opponent's BODY in
`fight_keyframes.py` (body_source `pose`, ~80 % of the time: most earlier "hits on the opponent" disappear - the
blade was passing in front of a person ~2 m away) and the synthetic opponent's HANDS in `fight_synth.py` (after
the opponent's tag-measured hilt nearby in time). Checked against the tag-measured hilt (174 frames, fixed
calibration): hands 0.36 m off (median); with the dataset's unit-B calibration stereo failed (1 % of samples) and
they were 0.73 m off. Full comparison with the tag tracker: `make bench-opponent` -> `docs/BENCH_OPENCV_VS_YOLO.md`.

**Calibration:** the 11-29 takes were shot with the camera unit `calibration/stereo.json` describes; the dataset
ships the other unit's calibration (`make check-calib`: rows +7.9 px, tag scale 1.70 vs +1.6 px, 0.99), so the
fight targets use `FIGHT_CALIB=calibration/stereo.json`. With it the tracks are much smoother: 73 abrupt stops
instead of 170 (most earlier "stops" were jitter).

Measured opponent poses always win over synthetic ones. Outputs per take: `synth_events.json` (every stop,
accepted or why not), `synth_keyframes.csv`, `trajectory_synth.csv` (same columns; `sword_2_kind` =
`synth_guard / synth_prepare / synth_strike / synth_parry / synth_riposte / synth_recover` where synthetic),
`mujoco_synth.mp4` (magenta = synthetic), `review_synth.jpg`; and `fight_dataset_synth.csv`,
`synth_validation.json` for the set. Detector (6 takes, fixed calibration, tuned on the 16 measured blade
contacts): 9/16 contacts found vs 35 % at random tracked times (the old "fast, then stopped" rule found 2/16, below
chance: most contacts hit a nearly still, held blade). It is weak evidence and fires often (154 impacts, 1.8 per
tracked second); the covered-guard gate keeps 44 actions (most rejections: Vom Tag). 3 actions have the opponent's
sword measured: blades within 10 cm all 3 times, synthetic hilt 0.36 m / blade angle 41 deg off vs 0.52 m / 124 deg
for the idle-guard baseline (n is tiny).
A prior for imitation learning, not a measurement. Filter on `sword_2_kind` to train on measured rows only.

**Opponent sword orientation from vision (`make tools-venv` once, `make fights-stick`, then `make fights-synth`).**
The rule-built opponent sword points wherever the guard rules say; two image cues now turn it toward where the
opponent's sword actually is (`analysis/fight_stick.py`; measured tag poses still always win):
- the HANDS LINE: both hands are on the grip, so the line between the opponent's wrists (YOLO pose, 20 Hz) is the
  handle's image; with the camera centre it spans a plane the sword lies in (no sign, no tilt);
- the STICK (`analysis/fight_stick_detect.py`, offline, 10 Hz, left eye): YOLO-World open-vocabulary boxes for
  "hockey stick / stick / bamboo sword / sword / baseball bat" near the opponent's hands (a zoomed second look
  around the hands when the full frame finds none), MobileSAM prompted with the box and the opponent's body
  keypoints as negatives (3 candidate masks, the most stick-like no thicker than 40 px), a robust line through the
  mask: the plane plus the SIGN (tip = the end away from the hands). A stick along the wearer's own tag-tracked
  blade (projected into the image) is the wearer's sword crossing in front, and is dropped. `review_stick.jpg`
  shows the detections.

The synthetic direction is rotated minimally into the observed plane (`STICK_MODE=plane`: the tilt toward / away
from the camera stays synthetic; `--stick-mode ray` instead puts the tip on its pixel's ray at the sword's length,
which has a near/far ambiguity), smoothed over 0.05 s. Only the left eye: the stereo baseline is 6 cm, ~13 px of
disparity at 2 m, too little for a 3-D angle from two lines. `trajectory_synth.csv` gets `sword_*_dir_source`
(`tags | stick | hands_line | ''`). The torch models run in a separate venv on the big volume
(`/mnt/shared/shinai-data/tools`, ~2 GB; Ultralytics weights AGPL-3.0, MobileSAM Apache-2.0, in `data/models/`).
Results (6 takes; detection ~1.7 s / frame alone on the i7-4790, 1793 frames): a stick in 450 frames (25 %; no
box near the hands 965, mask too thick / not stick-like 378); 54 kept sticks dropped as the wearer's sword. Against
the tag-measured opponent sword: the hands line takes the synthetic direction from 29.4 to 24.5 deg (median, 403
steps) and now sets it on 79 % of the synthetic steps. The stick's image LINE is far sharper than the hands line
(7.6 vs 37.6 deg in 2-D) but its tip end was flipped in 3 of 10 checks (the wearer's sword continuing the line in a
bind), so it gives only the plane, sign-free (`STICK_SIGN`), and only where there is no hands line: in 3-D it did
not beat the hands line (32 vs 24 deg on 74 steps from ~10 detections, all in crossings where the tags are shaky
too). Both cues fix only the angle in the image; the tilt toward / away from the camera, and during actions the
hilt position (placed so the blade meets the contact point), stay rule-built, and that is most of what still looks
off. The oriented box in `review_stick.jpg` is an annotation only.

**Opponent sword filter.** The tag-measured opponent sword comes out of the tracker's rigid-body Kalman filter
(`shinai/tracker.py`, as for the wearer). The vision-filled direction goes through its own filter
(`fight_stick.FILTER = 'kalman'`): a constant-velocity Kalman filter over the unit direction plus a
Rauch-Tung-Striebel smoother (offline, so each step sees past and future and there is no lag). Each step is an
observation weighted by its source (`KF_SIGMA`: tags 0.05, stick 0.25, hands line 0.30, rule only 0.50). The
tag-measured direction anchors it, so the filled-in blade joins the measured one. (MediaPipe smooths its
landmarks with a One-Euro filter, a speed-adaptive low-pass; the Kalman filter does the same job here and also
weighs the cues.) Against the tag-measured opponent sword it is as accurate as the earlier 0.05 s Gaussian
(23.8 deg median, 403 steps; q swept 300-10000). Where the blade passes between measured and filled-in stretches,
the jump drops from 55 to 11.8 deg (median, 34 boundaries).

**Parries: blade crossings with stereo depth (`make fights-parry`, `analysis/fight_parry.py`).** At each opponent
stick detection where the wearer's sword was measured:
1. Project the wearer's blade into the left eye and intersect it with the stick's line.
2. Read the depth of BOTH blades at the crossing stereographically. Rectify both eyes; match points along each
   blade (not within 16 px of the other blade) into the right eye by normalised cross-correlation along the row,
   to sub-pixel; then Z = f B / d, fitted along the blade to the crossing. A blade within 20 deg of horizontal is
   not read: the match along a row is ambiguous there.
3. Check the stereo reading against the wearer's tag depth at the same pixel.
4. Call the crossing a PARRY / bind ('contact') when the two blades are within 10 cm in depth, else 'apart'.

`review_parry.jpg` shows:
- the wearer's blade in orange;
- the stick in magenta, with its oriented box in yellow (annotation only);
- the stereo samples;
- the crossing ring: red = contact, white = apart, grey = unread.

The results are in `opponent_crossings.csv` / `.json` and the pooled `crossings_summary.json`. On 6 takes:
- 450 sticks, 187 kept, 34 crossings, 25 read: 21 contact, 4 apart.
- Stereo on the wearer's blade vs its tags: 2.4 cm median, 3.2 cm p75 (n=33; f = 446 px, 6 cm baseline, blades
  at 0.3-0.9 m).
- 10 of the 21 contacts fall within 0.2 s of an impact from the velocity detector.
- No ground truth for contact; the sheets show binds.

**The wearer's sword from the wearer's own hands (`make fights-hands`).** MediaPipe's hand landmarker
(tools venv, `data/models/hand_landmarker.task`, Apache-2.0) runs on both eyes at 20 Hz (`fight_hands_detect.py`).
`fight_wearer_hands.py` then:
- triangulates a hand ≥ 40 px when it is found on the same rectified rows in the right eye. Without a stereo match
  a hand is kept only if it is ≥ 90 px: on the measured steps, mono hands (depth from size) were 24 cm off the
  handle axis vs 4.6 cm for stereo ones;
- keeps only the hand whose implied hilt is near the ghost's hilt. The gate is 0.35 m plus 1 m/s since the tags
  were lost, and it drops your free hand (Messer is one-handed) and the opponent's;
- fits the grip from the tag-measured steps: the palm sits 9.5 cm behind the hilt point along the handle.

Hold-out on tag-measured stretches (pretend the tags were lost, compare with the measured hilt):

| Time into gap | Kalman ghost (constant velocity) | Hold last pose | Offline bridge | Hands |
|---|---|---|---|---|
| 0.1 s | 2.0 cm | 2.8 cm | 1.0 cm | 5.8 cm |
| 0.2 s | 4.7 cm | 4.6 cm | 2.2 cm | 7.0 cm |
| 0.35 s | 8.9 cm | 6.5 cm | 3.8 cm | 8.6 cm |
| 0.5 s | 12.9 cm | 7.7 cm | 5.8 cm | 9.8 cm |
| 1 s | 26 cm | 13 cm | 7.3 cm | 11.4 cm |

Who takes priority:
- **Live ghost mode (Kalman coasting):** the ghost wins for the first ~0.3 s, then the hands win.
- **Offline bridge:** with both ends of the gap known (≤ 0.35 s), the bridge beats the hands throughout.

So the fusion uses no fixed rule. In the wearer's gaps it combines the hands and the bridge by inverse variance,
using these measured errors at the step's time into the gap. Beyond the bridge the hands are used alone, as kind
`hands` (drawn dashed). The two-hand line as a direction is off (`TWO_HAND`): 66 deg off, because the second hand
is the free one.

Coverage gain is small. Your hands are mostly in view while the sword is too: they appear in only 264 of 8,085
gap steps (3 %). Each take's `events.json` has `wearer_from_hands`, and the hold-out is in
`wearer_hands_assess.json`. The live tracker does not run the hand model yet; doing so would use the same rule
(ghost first, hands after ~0.3 s).

**The wearer's blade without tags (`make fights-wearer-blade`).** In the wearer's gaps the blade is often in
view while its tag cube is cut off or turned away. `fight_wearer_blade.py` finds and places it in four steps:
1. **Prompt:** project the ghost (the last measured pose, as in the tracker's Kalman ROI search) into the left eye.
   It becomes a MobileSAM box, growing 250 px/s with the time since the tags, plus positive points along the blade
   (`fight_wearer_blade_detect.py`, tools venv). The opponent's wrists and detected stick reject the opponent's
   sword.
2. **Depth:** read the depth along the mask's line stereographically (as for the parries) and fit a 3-D line.
3. **Hilt:** take the line's point nearest the ghost's hilt, or the tip minus the blade length when the tip is in
   the image.
4. **Gate:** keep the result only near the ghost (0.35 m + 1 m/s; 30 deg + 60 deg/s).

**Validation** (measured steps prompted with the pose 0.2 / 0.5 / 1 s earlier, as if the tags had been lost then;
n = 12 / 9 / 6):
- hilt 4.3 / 7.7 / 6.1 cm, against 6.1 / 10.1 / 7.9 cm for the ghost;
- direction 3.3 / 11.7 / 8.4 deg, against 4.4 / 9.0 / 11.3 deg.

SAM found the blade at 157 of 563 gap prompts; 42 survive the stereo read and the gate (about 60 min of CPU under
load). The blade is fused with the hands and the bridge by inverse variance (`fill_cue`), as kind `blade`.

**Momentum.** Every filled stretch of the wearer's track (bridge, hands, blade) goes through a constant-velocity
Kalman filter plus RTS smoother over the hilt and direction (`fight_wearer_hands.momentum`, q = 200 m^2/s^3 as the
tracker's point filter). Measured steps are kept.
- **Bridges:** their steps are not observations. The smoother interpolates them from the measured ends WITH their
  velocities, which the hold-out favours over the straight line (gap midpoint at 0.1 / 0.2 / 0.35 s: 0.5 / 1.4 /
  3.2 cm vs 0.8 / 1.9 / 3.5 cm; at 1 s the straight line wins, 7.1 vs 11.6 cm, but bridges stop at 0.35 s).
- **Hand-offs:** the velocity jump where the track switches from tags to a bridge drops from 0.54 to 0.41 m/s.
  Where it switches to hands or blade, it drops from 2.9 to 1.0 m/s.
- **Remaining jump:** the measured stretch itself is straight lines between keyframes.

**Opponent pose overlay (`make fights-pose-overlay`).** Per take:
- `pose_overlay.mp4`: the left eye at the pose rate with the YOLO skeleton (left limbs blue, right orange, the
  magenta hands line, stereo / mono and depth);
- `review_pose.jpg`: a contact sheet.

Both are in the gallery under `/gallery#duel`. The clips start at the first sight of a sword (the set-up before the bout is cut). Known failure: the wearer's own forearm crossing the opponent can
take the opponent's wrist keypoints.

**Discrete guards (`make fights-guards`, `analysis/fight_guards.py`).** The idea: a smaller, discrete policy
(which guard or technique next) could need far less data than the continuous one. Every step of the wearer's sword
is labelled with the guard SVM and a speed gate, then split into guard holds of 0.2 s or more, transitions between
them, and motion primitives per transition. The next-guard policy is scored leave-one-take-out against two
baselines: "stay in the current guard" and "the most common next guard".

Findings on the 6 takes:
- **Guards are passed through, not held.** The tip moves 1.5 m/s (median) even at measured keyframes, against
  0.25 m/s (90th percentile) in a held guard during the captures. A 1 m/s gate leaves only 30 holds; the default
  3 m/s gate (strike speed) gives 87.
- **Holds:** Vom Tag right 34, Vom Tag left 19, Ochs right 16, Langort 9, Pflug 6, Ochs left 3.
- **Transitions:** 36, about 10 per minute.
- **Opponent's guard:** known for only 9 of the 36 transitions.
- **Next guard:** no model beats the baselines yet. Accuracy: stay 0.36, prior 0.25, Markov 0.14, logistic
  regression 0.25.
- **Data needed:** a guard-to-guard table needs a few hundred transitions, about 30-60 min of sparring at this
  rate; conditioning on the opponent's guard needs several times more.

Outputs (in `data/fights/<dataset>/`): `guard_labels.csv`, `guard_segments.csv`, `guard_transitions.csv`,
`guard_policy_eval.json`, `guard_primitives.json`, `review_guard_timeline.jpg`, `review_guard_primitives.jpg`.

### 6e. Play sandbox (game prototype, `/play-sandbox`)

A first piece of a two-tempo sword game for capturing interaction data: a webcam and one ArUco tag held like a
hilt drive an original rounded avatar's shinai in three.js. The page is served by the web UI at **`/play-sandbox`** (`/play` redirects) and is
deliberately not linked from the landing page.

- **Tracking runs in the player's browser.** OpenCV.js 4.10 (`cv.aruco_ArucoDetector`, `solvePnP` IPPE_SQUARE)
  does the tracking; frames never leave the laptop.
  - Cameras are picked from a dropdown, in two modes:
    - **mono:** the intrinsics come from a field-of-view slider, or from **Calibrate depth** (hold the tag at a
      measured distance).
    - **stereo side by side:** both eyes' poses are averaged, using `calibration/stereo.json` via
      `/api/play/calibration`.
  - Filtering: a One-Euro filter on position, and orientation flips (the IPPE ambiguity) are held back.
  - **Set neutral (N)** makes the current pose the avatar's middle guard.
- **Auto-detect (A)** tries every dictionary on the current frame and takes the one with the most tags. Its ids
  (small gaps filled) become the tracked set. With several tags it builds the plate layout from that frame and makes
  the pose the neutral guard.
- **Plates of several tags:** the id field takes `100-106`, `3,5,9` or `any`.
  - Each tag's pose relative to the reference tag (the largest in the first frame) is learned from frames showing
    several tags: a robust mean, each tag locked after 25 consistent views.
  - All visible tags are then solved together: SQPnP, or a refinement from the previous frame's pose, whichever has
    the smaller reprojection error. That removed one-frame 80 deg flips on real footage.
  - Repeated copies of one id cannot be told apart: only the largest copy is used.
  - The status overlay lists the tags in view, and "Use visible tags" adopts them.
- **Opponent (top-right button):** a red, translucent mirror of the avatar 1.8 m away, standing still in the same middle
  guard (the training post is hidden while it is shown). Sessions with it shown are flagged `synthetic_opponent`.
- **Collisions:** the shown sword stops at the post, the opponent's head / torso (slides along) and the opponent's
  shinai.
  - The shinai binds: no sliding off past its tip while the tracked blade is still through it.
  - The motion between frames is checked too, so a fast cut cannot tunnel through a thin shinai.
  - A cyan ghost shows the tracked sword. The held sword lets go 0.5 s after the tracked blade is clear.
- **Events** (an event bus, `S.bus.on(type, fn)`), judged on the shown sword, so a parried cut cannot score:
  - `parry`: blade meets the opponent's blade; yellow spark + vignette;
  - `hit`: the opponent's head / torso or the post at a tracked tip speed > 1 m/s, 0.4 s debounce; green glow +
    vignette.
  - Counted in the HUD and recorded as `frames[].events`.
- **Target:** a training post 1.5 m in front of the avatar. A hit (the blade touching it with the tip faster than
  1 m/s, 0.4 s debounce) flashes green: the post glows and the view gets a green vignette. Hits are counted and
  recorded per frame. Red is kept for the player being hit, once an opponent strikes back.
- **Meyer square:** translucent in front of the avatar's torso; the matching hand-motion square (size / gain) is drawn
  on the webcam view at the neutral depth.
- **Arms:** hands only (default) or full IK arms; the body bobs while tracking is active.
- **View:** orbit (drag; right-drag to pan; wheel to zoom), Reset view, an avatar-opacity slider (translucent by
  default), and an upper body only.
- **Tags without a sword.**
  - **Show tag** opens `/api/play/tag.png?id=&dict=`, any predefined dictionary, to put on a phone or print.
  - **Upload tag photo** sends a photo to `/api/play/tag-detect`, which reads its dictionary and id.
  - Enter the black square's real size in mm.
- **Recording is local first.** **Record (R)** keeps each session in IndexedDB, saved every 5 s, with per-frame
  corners, camera-frame pose, avatar hand / sword / tip and timing.
  - **Upload** sends it (gzip) to `POST /api/play/sessions`, stored in `data/game/sessions/<id>/session.json`
    and `index.csv`, apart from the recordings, judge episodes and SVM captures.
  - Setting `PLAY_UPLOAD_TOKEN` makes uploads require that token.
- **The camera feed is recorded too** (MediaRecorder, webm, 10 or 4 Mbit/s, about 75 MB per minute at high
  quality). It is kept in IndexedDB in 1 s pieces and uploaded after the session in 8 MB requests (under
  Cloudflare's 100 MB request limit) to `POST /api/play/sessions/<id>/video?offset=`. A broken upload resumes
  where the server stopped. The result is `feed.webm` + `video.json` next to `session.json`.
- **`make play-analyse`** (`analysis/play_session.py`, every new session or `SESSION=<id>`) analyses the feed
  offline:
  - re-detects the tag in the footage;
  - aligns it with the browser's frames (0.2 px in the test);
  - fits the webcam's intrinsics from the tag views (Zhang on the tag square; for stereo also R, T);
  - re-solves every pose and compares it with the browser's;
  - writes `analysis/{analysis.json, calib_eye*.json, poses_offline.csv, review.jpg}` with advice such as "set the
    field of view to 65.0 deg".
  - The full camera model (fx, fy, cx, cy) is fitted only when the tag corners cover >= 60 % of the image.
    Otherwise the principal point stays at the centre and only f, k1, k2 are fitted: a plate held mid-frame left
    the principal point swinging by hundreds of pixels between view subsets, while the constrained fit gave a
    65.2 +- 2.2 deg field of view.
  - `--ids` / `--dict` override a session recorded with the wrong tag settings.
  - Tested with the browser's field of view deliberately wrong (75 deg against the true 65 deg):
    - the fit recovered fx 1004.2 px (truth 1004.6, 65.02 deg);
    - it reported the browser's depths 17 % short;
    - the re-solved poses were 1.8 mm from ground truth.
- **`make play-vendor`** caches OpenCV.js on the server; otherwise the page loads it from docs.opencv.org.
- **Browser cameras need https or localhost:** use the Cloudflare tunnel or `http://localhost:8080/play-sandbox`.

**Tested** in headless Chromium, with a synthetic video of a 50 mm tag on a known path as the webcam:
- **Mono, 960 px processing:** 1.9 mm median position error (4.6 mm at the 95th percentile), 0.3° orientation
  error, no flips.
- **Stereo, 640 px per eye** (tag about 25 px across): 5.7 mm and 2.3°, with one eye kept in 8 % of frames
  because the two eyes disagreed.
- **Triangulating the corners instead:** 18 mm and 17°, because the baseline is 6 cm. It is recorded only as a
  check (`p_tri`).
- Record, local save, upload and tag-photo reading also worked.
- Speed: about 45 ms per detection there, on a software GPU on a loaded machine; a laptop browser should be
  several times faster.

### 6f. Recording exchanges (`/play-record-data`)

The same page in a recording mode (not linked): one player records BOTH fencers of an exchange, tempo by tempo.
1. **Tempo 1:** you are A (blue). Match the cyan start pose (hold 0.4 s), then act. The tempo ends when the blade
   rests after moving, or 0.25 s after it reaches the target.
2. **Switch:** the view turns to behind B (red); A's action loops while you match B's start pose.
3. **Tempo 2:** A's action replays in sync while you control B (parry, riposte).
4. **And so on,** alternating, each tempo starting where that fencer's track ended. A ring + arrow mark the fencer
   in focus.

Rules:
- **Collisions:** both blades and bodies collide for the live AND the replayed fencer (binds, swept checks, release
  as in the sandbox).
- **Parries:** a parry of a replayed attack deletes the attacker's keyframes after the contact and freezes their blade
  in the bind until their next tempo. Contact that already exists when a tempo starts is not a new event.
- **Hits:** a hit by the live fencer is provisional, answered in the opponent's tempo. A hit by the replayed fencer
  is final and ends the exchange; another hit within 0.15 s makes a double.
- **E** ends the exchange; **Space** ends a tempo; **P** plays the full keyframe playback (slider, speed).
- **Example:** "Load example: Liechtenauer's Zornhau" builds a scripted exchange with the same engine:
  - A cuts a Zornhau from the right shoulder at the head;
  - B counters with a Zornhau into the bind (A frozen there) and thrusts;
  - A holds, so B's thrust lands.
  - Labels: `A:attack:zornhau / B:parry+riposte:thrust / A:hold`, B wins.
- **No reward values are stored:** labels carry binary flags per fencer (win / loss / double / hit_given / hit_taken /
  hit_given_provisional / parry). The RL side multiplies them by weights it chooses, so the values can change
  without re-recording.

**File** (`shinai-exchange-v1`; IndexedDB, uploaded to `data/game/exchanges/<id>.json` + `index.csv`):
- shown and wanted (tracked) keyframes per fencer;
- tempos with action labels (attack / parry / parry+riposte / hold + the cut: zornhau, oberhau, scheitelhau,
  unterhau, zwerchhau, mittelhau, thrust, from the tip path in the fencer's own frame and how far the blade turns);
- events (blade_contact / parry with removed keyframes, hit final / provisional);
- outcome and binary label flags.

`make play-exchanges` (`analysis/play_exchanges.py`) turns them into `data/game/exchanges_dataset.csv`:
- two perspectives per exchange, in the sparring dataset's frame and columns, so
  `python -m policy.train --data data/game/exchanges_dataset.csv` trains on it;
- per-row labels: tempo, action, cut, the opponent's tempo / action, events, stuck, outcome, and binary flags
  (ev_hit_given / ev_hit_taken / ev_parry per step, win / loss / double on the last step).

It also writes `exchanges_rl.jsonl`: event timelines as binary flags with times. The reward = weights . flags is
chosen in the RL code.

**Synthetic exchanges (`make play-synth`, `analysis/synth_exchanges.py`, tools venv + the web UI on :8080).**
- **Generation:** random combinations of a scripted technique library run through the REAL engine (runScripted in
  headless Chromium), so physics, events and labels are exactly a recording's.
  - Attacks: zornhau, oberhau_left, scheitelhau, unterhau_right, zwerchhau, thrust.
  - Answers: counter_zornhau, high_block, side_block, late_block, none, counter_attack; ripostes: thrust, cut, none.
  - Third tempo: hold, or counter-parry + thrust.
  - Random speed, defence timing, target offsets and hand noise.
- **Storage:** written to `data/game/exchanges_synth/` (meta.synthetic, meta.intent), kept apart from real runs and
  every capture. Training rows go to `data/game/synth/` and the files are browsable under "Synthetic" in
  `/play-back-gallery`.
- **First batch** (300 exchanges, seed 0, 50 s): 46,488 rows. Read it as a test of the scripted library and the
  labeller, not of fencing.
  - Outcomes: A wins 168, double 24, B wins 8, no final hit 100.
  - Parry rate by answer: high block 0.62, plain guard 0.41, counter-Zornhau 0.37, side block 0.29, late block
    0.24, counter-attack 0.13.
  - The attack cut label matched the scripted intent in 80 %: oberhau_left only 11 / 40 (read as scheitelhau /
    zwerchhau / unterhau), zornhau and zwerchhau partly swapped. Ripostes: 35 %.

### 6c. Gallery

`make gallery` (after `make fights` / `fights-synth`) builds `data/gallery/manifest.json` with 5 s preview loops and
posters; the web UI then shows it at **`/gallery`** (linked from the landing page): progress tiles and pipeline
stages, the analysed sparring takes (measured and synthetic-opponent renders, review sheets), the opponent's pose
with the skeleton (`#duel`; every section has an anchor, e.g. `/gallery#fights`, and a chip at the top), tracking demos
(`data/gallery/demos/`, from the Drive folder), guard captures and analysed clips. Only files listed in the
manifest are served (`/media/...`, with range requests). If the web UI is exposed through the Cloudflare tunnel,
the gallery is public too: the videos show people.

`scripts/gdrive_sync.sh` uploads the renders to the Drive folder (`install`, `setup` once, then `push`;
`make gdrive-push`). `scripts/mount_shared.sh` mounts the SSD's `shared` NTFS partition at `/mnt/shared` via
fstab (`sudo ... fstab`) and moves `data/*` onto it (`move-data`).

### 6d. Imitation policy (`policy/`)

A behaviour-cloning policy that fences like the camera wearer, meant to run on a separate GPU box (RTX 3070 Ti +
Intel Arc Pro B60) and answer a live, tracked human.

- **Frame:** `camera_upright` with the policy's head at the origin. In the takes that is the wearer's camera. Live,
  the stereo camera stands on a tripod at head height facing the human, so the tracker's stream (`--world camera`)
  is already in the policy's frame (camera1 and rig frames are converted).
- **Observation** (60 Hz, last W = 8 steps): both swords (hilt, tip, velocities; the opponent's where measured or
  synthesised by `fights-synth`, with a seen flag), the opponent's head / torso, blade-blade distance and contact.
  Live, the opponent's body is placed behind their hands as `fight_keyframes` does for unseen bodies.
- **Action:** the next H = 12 steps (0.2 s) of the policy's hilt and tip, as a residual over constant-velocity
  extrapolation; chunks are executed with temporal ensembling. Safety in the runner: fixed blade length, speed
  limits and a workspace box from the data (`meta.json`).
- **Walkthrough notebook:** `notebooks/policy_training_walkthrough.ipynb` explains training step by step, with
  slider demos.
- **Step-by-step guide:** `docs/POLICY_TRAIN_INFER.md` covers install, device choice, training, moving the bundle,
  benchmarking, dry run, live run and troubleshooting.
- **Choosing the device:** `make policy-devices` lists the GPUs. Training asks which one to use
  (`POLICY_DEVICE=ask`, the default). A GPU that needs the other PyTorch build (CUDA vs XPU) re-runs the command in
  that venv.
- **Training** (`make policy-train`, `POLICY_DEVICE=ask|auto|cuda:0|xpu:0|cpu`): MLP 3x512, left/right mirroring,
  input noise, leave-one-take-out evaluation, then a final model on all 6 takes -> `data/models/policy/`
  (`policy.pt`, `policy.onnx`, `meta.json`, `train_report.json`).
- **Serving** (`make policy-serve`, or `python -m policy.serve`): listens on UDP 5008 for the human's sword
  (tracker `--udp 127.0.0.1:5005,<gpu box>:5008`), sends its own sword as a normal stream message (`sword_2`,
  `source: policy`) to the viewer / web UI. Backends: `torch` (cuda / xpu / cpu), `onnx` (ONNX Runtime) and
  `openvino` (`--device GPU` for the B60). `make policy-replay` is a dry run without a camera (a recorded opponent
  replays); `make policy-bench` times one step.

**Self-play in MuJoCo (`make policy-duel`, `policy/duel.py`).**
- **Setup:** two copies of the policy fence each other. Fencer A stands at the camera origin; fencer B stands
  1.42 m in front (the data's median opponent distance), turned around. Each sees the other's sword and body in its
  own frame.
- **Scoring:** blade contacts and hits, with simplified fight_keyframes rules.
- **Outputs:** a two-view MuJoCo video, a CSV and a JSON, in `data/fights/<dataset>/policy_duel/`. `--udp`
  streams both swords to the live viewer. The gallery shows the videos under `#selfplay`.

What it showed:
- **Temporal ensembling every step (`--replan 0`) runs away.** The policy's own output feeds back as its next
  "own velocity", and the tip runs to the 30 m/s speed cap within about 3 s, even with no opponent.
- **Re-planning every 4 steps is stable,** so it is now the runtime default (`Runner(replan=4)`, `serve --replan`).
- **Stable self-play collapses to rest.** Both fencers settle into the same tip-down rest pose within about 10 s
  and stop: 0 hits in 5 × 30 s. The policy has learned "rest between exchanges" better than "fence".

**On the GPU box:** `make policy-bundle` here, copy `data/models/policy_bundle.tgz` and untar it into
`data/models/` there. Then either:
- **Docker:** `docker compose --profile policy run --rm policy-train` (3070 Ti, NVIDIA container toolkit) and
  `docker compose --profile policy up policy-serve` (B60 through `/dev/dri`; `POLICY_BACKEND=openvino
  POLICY_DEVICE=GPU` for OpenVINO), or `--profile policy-cuda up policy-serve-cuda` to serve on the 3070 Ti.
- **Native:** `scripts/policy_env.sh cuda|xpu` (it prints the GPUs it found), then
  `make policy-serve POLICY_PY=.venv-policy-xpu/bin/python POLICY_DEVICE=xpu:0`.

The B60 needs a recent kernel with the `xe` driver and Intel's compute runtime (see `docker/Dockerfile.policy-xpu`).

**Results (6 takes, ~4,500 windows before mirroring, leave-one-take-out, median error of the predicted pose):**

| horizon | policy hilt / tip | constant velocity | hold still |
|---|---|---|---|
| 17 ms | 0.23 / 0.96 cm | 0.10 / 0.81 cm | 0.62 / 2.48 cm |
| 100 ms | 2.4 / 10.1 cm | 1.6 / 8.2 cm | 3.1 / 10.1 cm |
| 200 ms | 5.9 / 23.3 cm | 4.9 / 22.2 cm | 6.1 / 18.7 cm |

Open loop it does not yet beat constant-velocity extrapolation: about 100 s of the wearer's sword is too little to
learn more than "keep moving the way you are". Closed loop (the policy drives its own sword against a replayed
opponent) it stays in the workspace with human-like speeds (tip median 0.8-1.4 m/s against the human's 0.5-2.1).
Treat it as the starting point for RL and for more recorded bouts (judge episodes, `data/imitation/`), not as a
fencer. Inference: 0.17 ms per step with ONNX Runtime on this machine's CPU, 0.67 ms with torch; the 60 Hz budget is
16.7 ms. Torch and ONNX outputs agree to 1e-7 m. Not yet run on the 3070 Ti or the B60 (no such GPU here):
`make policy-bench` there.

**RL on top of the imitation policy (candidates):**

| method | how it uses the BC policy | needs | fit here |
|---|---|---|---|
| Residual PPO | BC frozen; RL learns a small, bounded correction | MuJoCo env + reward (hit / parry detectors) | first choice: stays human-like, safe to deploy |
| PPO + BC/KL regulariser (DAPG) | fine-tunes the whole policy, penalised for leaving the demos | same env | when the residual is too weak |
| RLPD / SAC with demo buffer | off-policy, 50 % of each batch from the demos | same env, fewer sim steps | most sample-efficient |
| IQL (offline RL) | learns from the logged data only, weighted by return | reward labels on the dataset (hits, outcome) | no sim needed, but labels are few and low-confidence |
| AMP / GAIL | discriminator reward "looks like the demos" + task reward | env + more demos | for style in self-play, later |

The MuJoCo env (both swords, bodies, the hit / parry rules of `fight_keyframes` / `fight_parry` as reward,
recorded or BC opponents) is not built yet.

## 7. Layout

```
shinai/                 tracker (web UI: /, /tutorial, /gallery; /play-sandbox game prototype, not linked): camera, pose, kalman + rigid_kf, tracker, stream, recording, guard_features, web UI
shinai/config/swords.json   sword / tag geometry (edit to match your build)
viz/mujoco_viewer.py    MuJoCo viewer (ghost, uncertainty bubbles, measurements; CSV + judge recording)
capture/                record.py (takes, raw high-fps), svm_guards.py (guard prompter)
analysis/               benchmarks, SVM training / re-tracking / snapshots / dataset packaging, demos
calibration/            stereo calibration, rig pose check, sword measurement
cpp/                    C++ tracker (keep in sync with shinai/pose.py + kalman.py; tests/test_cpp_parity.py)
tests/                  synthetic stereo tests, SVM capture simulations, C++/Python parity
docs/                   RIGID_BODY_FILTER.md, ROI_REDETECTION.md, DEMO_VIDEO.md, POLICY_TRAIN_INFER.md, RL_ON_IMITATION.md
policy/                 imitation policy: features, model, train, runtime (closed loop), serve (UDP; cuda / xpu / OpenVINO)
docker/, docker-compose.yaml   containers (tracker, C++, ROS 2 bridge, policy on CUDA / Intel XPU)
```

## 8. Troubleshooting

| symptom | fix |
|---|---|
| `no camera with USB id 32e4:2b10` | replug (another port or cable); `lsusb` must list it; or `SOURCE=sbs:N` |
| `camera image is WxH ... calibrated at ...` | capture at the calibrated size (`SIZE=3200x1200`) or recalibrate at that size |
| sword seen in only ~30% of frames, poses jumpy | cubes too small or too dark: stand 1–1.5 m from the camera, add light |
| blade drawn pointing back at you / hilt in front of you | the mirror ambiguity: fixed in the tracker; re-track old captures with `analysis/retrack_svm.py` |
| SVM prompter "MOVE INTO THE GUARD" never advances | the sword must move (>15 deg, 12 cm or 0.8 m/s) after each prompt |
| worn camera: guard angles drift | it moves with your head: wear it on the chest, or keep your gaze fixed |
| `joined archive does not match ... .sha256` | a dataset piece is missing or damaged: download that piece again (all `.zip.0NN` in one folder) |
| `data/datasets/<name> exists` | delete it, use `DATASET_DEST=...`, or `python analysis/setup_dataset.py <zip> --force` |
