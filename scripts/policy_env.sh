#!/usr/bin/env bash
# Native (no Docker) venv for the imitation policy on the GPU box.
#   scripts/policy_env.sh cuda    RTX 3070 Ti   -> .venv-policy-cuda  (torch cu126 wheels)
#   scripts/policy_env.sh xpu     Arc Pro B60   -> .venv-policy-xpu   (torch xpu wheels + OpenVINO)
#   scripts/policy_env.sh cpu                   -> .venv-policy-cpu
# XPU host prerequisites (Ubuntu 24.04+): kernel `xe` driver for Battlemage, then the compute runtime:
#   sudo add-apt-repository -y ppa:kobuk-team/intel-graphics && sudo apt install -y libze-intel-gpu1 libze1 intel-opencl-icd clinfo
#   sudo usermod -aG render,video $USER      (log out / in);  `clinfo -l` should list the B60
set -euo pipefail
kind=${1:-cuda}
cd "$(dirname "$0")/.."
venv=.venv-policy-$kind
case $kind in
  cuda) idx=https://download.pytorch.org/whl/cu126; extra="onnxruntime" ;;
  xpu)  idx=https://download.pytorch.org/whl/xpu;   extra="onnxruntime openvino" ;;
  cpu)  idx=https://download.pytorch.org/whl/cpu;   extra="onnxruntime" ;;
  *) echo "usage: $0 cuda|xpu|cpu"; exit 1 ;;
esac
uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" torch --index-url "$idx"
uv pip install --python "$venv/bin/python" "numpy>=1.24" onnx $extra
"$venv/bin/python" - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda:', torch.cuda.is_available() and [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
x = getattr(torch, 'xpu', None)
print('xpu :', bool(x and x.is_available()) and [x.get_device_name(i) for i in range(x.device_count())])
try:
    import openvino as ov
    print('openvino:', ov.Core().available_devices)
except ImportError:
    pass
PY
echo "next: $venv/bin/python -m policy.serve --bench 2000 --device ${kind/cuda/cuda:0}"
