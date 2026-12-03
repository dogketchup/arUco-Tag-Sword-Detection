# Imitation policy: training and inference

This guide covers training the imitation policy and running it against a live, tracked human. Its target is the GPU
machine with an **NVIDIA RTX 3070 Ti** and an **Intel Arc Pro B60**. Any Linux machine works for a CPU dry run.

- **What the policy is:** README section 6d.
- **What to build on it:** `docs/RL_ON_IMITATION.md`.
- **Code:** `policy/`.

**Walkthrough notebook:** `notebooks/policy_training_walkthrough.ipynb` explains every training step with movable
demos. It covers the data, observation, action chunk, augmentation, model, training loop, evaluation and closed loop,
and ends by saving a bundle and benchmarking it. Open it in Jupyter Lab from the repo and run all cells; it needs
`ipywidgets`, `matplotlib` and `pandas` as well.

## 1. What runs where

```
camera machine                                    GPU machine (3070 Ti + B60)
  python -m shinai track ... --udp  ------------>   policy.serve  (UDP 5008 in)
        |                    viewer:5005,gpu:5008          |
        v                                                  v  the policy's sword as "sword_2"
  MuJoCo viewer / web UI  <-----------------------------  (UDP 5005 out)
```

Training and serving can run on the same machine or on different ones. The trained model is a folder,
`data/models/policy/`, packed as `data/models/policy_bundle.tgz` (5 MB).

**Which GPU for what:**
- **Training:** the 3070 Ti, through CUDA (the most mature path). The model is small, so training takes minutes on any
  of the three devices.
- **Live inference:** the B60 (PyTorch XPU or OpenVINO). That keeps the 3070 Ti free for the tracker's YOLO models or
  for RL.
- **Choosing:** `make policy-bench` on each device decides. The 60 Hz budget is 16.7 ms per step; this machine's CPU
  already needs only 0.2–1.6 ms.

## 2. Install on the GPU machine

One PyTorch build drives either NVIDIA (CUDA wheels) or Intel (XPU wheels), never both, so there are two
environments. Pick one of the two set-ups below.

### Native (venvs)

```bash
git clone <this repo> && cd arUco-Tag-Sword-Detection && git checkout sparring-analysis
scripts/policy_env.sh cuda      # -> .venv-policy-cuda  (torch cu126 wheels, onnxruntime)
scripts/policy_env.sh xpu       # -> .venv-policy-xpu   (torch xpu wheels, onnxruntime, OpenVINO)
```

Each run of `scripts/policy_env.sh` ends by printing the GPUs it can see.

**NVIDIA prerequisite:** a recent NVIDIA driver (`nvidia-smi` works).

**Intel B60 prerequisites (Ubuntu 24.04 or newer):**
- **Kernel driver:** a kernel with the `xe` driver for Battlemage, 6.12 or newer; HWE kernels are fine.
- **Compute runtime:**
  ```bash
  sudo add-apt-repository -y ppa:kobuk-team/intel-graphics
  sudo apt install -y libze-intel-gpu1 libze1 intel-opencl-icd clinfo
  sudo usermod -aG render,video $USER      # log out and back in
  clinfo -l                                # must list the B60
  ```

### Docker

**Prerequisites:**
- **NVIDIA:** the NVIDIA Container Toolkit.
- **Intel:** only the host kernel driver. The image brings the compute runtime and the card is passed in as
  `/dev/dri`. If the `render` group has a different id on the host, set `RENDER_GID` in `.env` (`getent group render`).

| Service | Device | Command |
|---|---|---|
| `policy-train` | 3070 Ti (CUDA) | `docker compose --profile policy run --rm policy-train` |
| `policy-train-xpu` | B60 (XPU) | `docker compose --profile policy run --rm policy-train-xpu` |
| `policy-serve` | B60 (PyTorch XPU; OpenVINO: `POLICY_BACKEND=openvino POLICY_DEVICE=GPU`) | `docker compose --profile policy up policy-serve` |
| `policy-serve-cuda` | 3070 Ti | `docker compose --profile policy-cuda up policy-serve-cuda` |

`CUDA_GPU` selects the NVIDIA card's index. `POLICY_SEND` is where the viewer listens (default `127.0.0.1:5005`).

## 3. Choosing the device

```bash
make policy-devices POLICY_PY=.venv-policy-cuda/bin/python
```

This lists the system GPUs (from `nvidia-smi` and `lspci`), what PyTorch, ONNX Runtime and OpenVINO can drive, and
the CPU.

Training and serving take `--device`:

| Value | What happens |
|---|---|
| `ask` (default for training) | Lists every GPU and the CPU and asks. A GPU the current PyTorch build can't drive (e.g. the B60 from the CUDA venv) is listed too; picking it re-runs the same command in `.venv-policy-xpu` (or `-cuda`), or says to create that venv first. Without a terminal (Docker without `-it`, a pipe, cron) it picks automatically. |
| `auto` | No question: CUDA, then XPU, then CPU. |
| `cuda:0`, `xpu:0`, `cpu` | That device (PyTorch backend). |
| `GPU`, `GPU.0`, `GPU.1`, `CPU` | OpenVINO backend devices (`--backend openvino`). |

The environment variable `POLICY_DEVICE` answers in advance, e.g. `POLICY_DEVICE=xpu:0 make policy-train`.

Example prompt on the GPU machine, run from the CUDA venv (illustrative; the exact labels come from `nvidia-smi` and
`lspci`):

```
Devices for training (torch):
  [1] cuda:0   NVIDIA GeForce RTX 3070 Ti, 7.8 GB (CUDA 12.6)
  [2] xpu:0    Intel Corporation Battlemage G21 [Arc Pro B60]  (other PyTorch build: runs in .venv-policy-xpu)
  [3] cpu      CPU, 16 threads
Pick a device [1-3, Enter = 1]:
```

## 4. Training

**Data:** `data/fights/shinai_takes_20261129/fight_dataset_synth.csv`, made by `make fights` and `make fights-synth`
on the analysis machine. Copy `data/fights/shinai_takes_20261129/` over, or train on the analysis machine and copy
only the bundle (section 5).

```bash
make policy-train POLICY_PY=.venv-policy-cuda/bin/python       # prompts for the device
# same thing directly:
.venv-policy-cuda/bin/python -m policy.train --cv --device ask --out data/models/policy
```

| Option | Default | Meaning |
|---|---|---|
| `--data` | `fight_dataset_synth.csv` of the 11-29 takes | dataset CSV |
| `--cv` | off (`make` turns it on) | leave-one-take-out evaluation before the final model (7 trainings instead of 1) |
| `--epochs` / `--batch` / `--lr` | 80 / 256 / 1e-3 | optimiser settings |
| `--no-synth-opponent` | off | only the opponent's measured sword in the observation |
| `--out` | `data/models/policy` | bundle folder |

**Output:**

| File | Contents |
|---|---|
| `policy.pt` | weights, with the input/output normalisation built in |
| `policy.onnx` | the same model for ONNX Runtime / OpenVINO |
| `meta.json` | window, blade length, workspace box, speed limits, guard pose, the cross-validation numbers |
| `train_report.json` | per held-out take: open-loop errors against the constant-velocity and hold baselines, and closed-loop speeds |

**Reading the report:** compare `cv_mean.policy` against `cv_mean.const_velocity`. With the current 6 takes the policy
does not yet beat constant velocity (README 6d). More recorded bouts are what moves it, not more epochs.

**Timing:** about 7 minutes on this machine's 8-thread CPU with `--cv`. Expect well under a minute on either GPU.

## 5. Moving the model between machines

```bash
make policy-bundle                                   # -> data/models/policy_bundle.tgz
scp data/models/policy_bundle.tgz gpu-box:arUco-Tag-Sword-Detection/data/models/
ssh gpu-box 'cd arUco-Tag-Sword-Detection/data/models && tar xzf policy_bundle.tgz'
```

## 6. Inference

### Benchmark first

```bash
make policy-bench POLICY_PY=.venv-policy-xpu/bin/python POLICY_DEVICE=xpu:0
make policy-bench POLICY_PY=.venv-policy-xpu/bin/python BACKEND=openvino POLICY_DEVICE=GPU
make policy-bench POLICY_PY=.venv-policy-cuda/bin/python POLICY_DEVICE=cuda:0
make policy-bench POLICY_PY=.venv-policy-cuda/bin/python BACKEND=onnx POLICY_DEVICE=CPUExecutionProvider
```

Each prints `ms_per_step`. One step is batch 1 of a small MLP, so the CPU (ONNX Runtime, 0.17 ms here) can beat a GPU
on launch overhead. Use the fastest one whose p99 latency in the live run stays under the 16.7 ms budget.

### Dry run without a camera

```bash
make policy-replay POLICY_PY=.venv-policy-xpu/bin/python POLICY_DEVICE=xpu:0
python viz/mujoco_viewer.py          # on the machine named in UDP (default this one, port 5005)
```

A recorded opponent (`TRAJ=<trajectory_synth.csv>`, default take 133809) replays as `sword_1`. The policy answers as
`sword_2`.

### Live

1. **Camera:** put the stereo camera on a tripod at head height, facing the human. The policy was trained with the
   camera at the fencer's head, so the camera stands where the policy fencer's head would be.
2. **Tracker** (camera machine): send to the viewer and to the GPU machine. Use `--world camera` so the stream is in
   the policy's frame. Camera-raw and calibration-rig frames are converted too, but the policy's head is still the
   camera.
   ```bash
   python -m shinai track --source sbs:auto --size 3200x1200 --world camera --udp 127.0.0.1:5005,<gpu-box>:5008
   ```
3. **Policy** (GPU machine):
   ```bash
   make policy-serve POLICY_PY=.venv-policy-xpu/bin/python POLICY_DEVICE=xpu:0 UDP=<viewer-host>:5005
   # or: python -m policy.serve --bundle data/models/policy --backend openvino --device GPU --send <viewer-host>:5005
   ```

**Serve options:**

| Option | Default | Meaning |
|---|---|---|
| `--human` | first sword that isn't `--name` | the human's sword name |
| `--name` | `sword_2` | the name the policy's sword is sent under |
| `--ens` | 0.1 | temporal-ensembling decay; larger reacts faster, smaller is smoother |
| `--seconds` | 0 (run until Ctrl-C) | stop after this long |

Every 5 s it prints whether the human was seen and the inference p50/p99 in ms. The human's sword counts as unseen
after 0.25 s without a valid message. The policy then keeps fencing on its own state.

**Safety (`policy/runtime.py`):**
- **Fixed blade length:** 0.88 m.
- **Speed caps:** hilt and tip speeds are capped at 1.2 × the 99.5th percentile of the human's.
- **Workspace box:** taken from the data, plus 10 cm.

This is a simulated sword. Nothing physical is driven. Add your own limits before any robot is connected.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `xpu: False` / the B60 is missing from `policy-devices` | `clinfo -l` must list it. If not: the kernel `xe` driver, the compute runtime packages, and `render` group membership (log in again). |
| `cuda:0 needs PyTorch built for cuda` | run `scripts/policy_env.sh cuda`. The prompt then switches venvs on its own. |
| OpenVINO lists only `CPU` | same runtime packages as XPU. In Docker, pass `/dev/dri` and the render group. |
| The policy never moves toward the human | the tracker isn't sending to port 5008, or `--human` names the wrong sword. The serve log says `human unseen`. |
| The swords are in different places in the viewer | the tracker's frame changed after the start (`--world auto` locking onto a rig). Use `--world camera`. |
| p99 latency spikes | a busy GPU or CPU. Try `--backend onnx` on CPU, or the other GPU. |
