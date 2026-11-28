# arUco-Tag-Sword-Detection

Stereo ArUco tracking of tagged kendo shinai → Kalman-filtered stream of sword poses `(head, p1, p2, v1, v2)`
→ MuJoCo viewer, web UI (camera + three.js), CSV/judge recording for SVM and imitation learning. Python and C++.

## Quick start

```bash
make setup                 # once: .venv + requirements
make up                    # live: MuJoCo viewer + tracker (+ web UI :8080) + status, in tmux session "shinai"
make up ROS=1              # ... plus the ROS 2 bridge (/shinai/my_sword/*, /shinai/their_sword/*)
make up REPLAY=recordings/<take>/video.avi     # same pipeline on a recorded take
make record-all            # make up + record every feed (raw, combined camera+MuJoCo video, stream)
make calibrate             # automatic stereo calibration (after changing/moving the camera)
make down                  # stop everything        (make help: all targets)
```
Keep the calibration rig in view for about 2 s when the tracker starts. In tmux: Ctrl-b + arrow keys move between
panes (or click), Ctrl-b d detaches and leaves it running, `make attach` comes back.

- **How to run:** [TUTORIAL.md](TUTORIAL.md)
- **The math:** `/tutorial` page of the web UI (`shinai/web/static/tutorial.html`)
- **Spec:** [Prompt.txt](Prompt.txt) · work log: [PROMPT_LOG.md](PROMPT_LOG.md)

```
shinai/                 Python tracker (model, camera, pose, kalman, tracker, stream, recording, web UI)
shinai/config/swords.json   sword/tag geometry  ← edit to match your build
viz/mujoco_viewer.py    MuJoCo viewer with CSV + judge recording buttons
cpp/                    C++ tracker (include/shinai/tracker.hpp, src/tracker.cpp, src/main.cpp callback)
calibration/            stereo calibration, rig pose check, SBS capture tool
tests/                  synthetic stereo tests + C++/Python parity
docker/, docker-compose.yaml, cloudflare/   containers and a placeholder Cloudflare tunnel
ArucoPrintModels/       3D-printable tag plates and MeshCalibrate calibration scripts
```
