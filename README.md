# arUco-Tag-Sword-Detection

Stereo ArUco tracking of tagged kendo shinai → Kalman-filtered stream of sword poses `(head, p1, p2, v1, v2)`
→ MuJoCo viewer, web UI (camera + three.js), CSV/judge recording for SVM and imitation learning. Python and C++.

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
