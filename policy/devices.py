#!/usr/bin/env python3
"""Find the GPUs this machine can use for the policy and let the user pick one.

    python -m policy.devices            list them (system GPUs, torch CUDA / XPU, ONNX Runtime, OpenVINO, CPU)

One PyTorch install drives EITHER NVIDIA (CUDA wheels) OR Intel (XPU wheels). The prompt therefore also lists the
system's GPUs (nvidia-smi, lspci) that the running PyTorch cannot drive; picking one re-runs the same command in the
matching venv (.venv-policy-cuda / .venv-policy-xpu from scripts/policy_env.sh), or says how to create it.

Training and serving take `--device ask`: with more than one choice on an interactive terminal it prints the list and
asks; without a terminal (Docker without -it, a pipe, cron) it picks automatically, the same order as `auto`:
CUDA, then XPU (Intel Arc / Pro B60), then CPU. The environment variable POLICY_DEVICE answers the question in advance.
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV = {'cuda': '.venv-policy-cuda', 'xpu': '.venv-policy-xpu'}


def torch_devices():
    """[(spec, label)] for torch: cuda:N, xpu:N, cpu."""
    out = []
    try:
        import torch
    except ImportError:
        return out
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append((f'cuda:{i}', f'NVIDIA {p.name}, {p.total_memory / 2**30:.1f} GB (CUDA {torch.version.cuda})'))
    xpu = getattr(torch, 'xpu', None)
    if xpu is not None and xpu.is_available():
        for i in range(xpu.device_count()):
            p = xpu.get_device_properties(i)
            mem = getattr(p, 'total_memory', 0)
            out.append((f'xpu:{i}', f'Intel {p.name}' + (f', {mem / 2**30:.1f} GB' if mem else '') + ' (XPU)'))
    out.append(('cpu', f'CPU, {os.cpu_count()} threads'))
    return out


def system_gpus():
    """[(family, name)] from the OS, whatever PyTorch is installed: ('cuda', 'NVIDIA GeForce RTX 3070 Ti'),
    ('xpu', 'Intel ... Battlemage ...')."""
    out = []
    if shutil.which('nvidia-smi'):
        try:
            r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=10)
            out += [('cuda', ln.strip()) for ln in r.stdout.splitlines() if ln.strip()]
        except (OSError, subprocess.TimeoutExpired):
            pass
    if shutil.which('lspci'):
        try:
            r = subprocess.run(['lspci'], capture_output=True, text=True, timeout=10)
            for ln in r.stdout.splitlines():
                if re.search(r'VGA|3D|Display', ln) and 'Intel' in ln:
                    out.append(('xpu', ln.split(': ', 1)[-1].strip()))
                elif re.search(r'VGA|3D|Display', ln) and 'NVIDIA' in ln and not any(f == 'cuda' for f, _ in out):
                    out.append(('cuda', ln.split(': ', 1)[-1].strip()))
        except (OSError, subprocess.TimeoutExpired):
            pass
    return out


def foreign_gpus():
    """System GPUs of a family the running PyTorch cannot drive -> [(spec, label)] e.g. ('xpu:0', '... (needs ...)')."""
    have = {s.split(':')[0] for s, _ in torch_devices()}
    out, n = [], {}
    for fam, name in system_gpus():
        if fam in have:
            continue
        i = n.get(fam, 0)
        n[fam] = i + 1
        out.append((f'{fam}:{i}', f'{name}  (other PyTorch build: runs in {VENV[fam]})'))
    return out


def usable(spec):
    return spec in [s for s, _ in torch_devices()]


def reexec(spec):
    """Re-run this command in the venv whose PyTorch drives `spec`'s family, with --device spec. Never returns."""
    fam = spec.split(':')[0]
    py = os.path.join(ROOT, VENV.get(fam, ''), 'bin', 'python')
    if fam not in VENV or not os.path.exists(py):
        raise SystemExit(f'{spec} needs PyTorch built for {fam}: run  scripts/policy_env.sh {fam}  first, then use '
                         f'{VENV.get(fam, "?")}/bin/python')
    argv = [a for a in sys.argv[1:]]
    if '--device' in argv:
        argv[argv.index('--device') + 1] = spec
    else:
        argv += ['--device', spec]
    mod = sys.modules['__main__'].__spec__.name if getattr(sys.modules['__main__'], '__spec__', None) else None
    cmd = [py, '-m', mod] + argv if mod else [py, sys.argv[0]] + argv
    print(f'{spec}: switching to {VENV[fam]}  ->  ' + ' '.join(cmd[1:]), flush=True)
    os.execv(py, cmd)


def openvino_devices():
    """[(spec, label)] for the OpenVINO backend: GPU, GPU.0, GPU.1, CPU, NPU."""
    try:
        import openvino as ov
    except ImportError:
        return []
    core = ov.Core()
    return [(d, core.get_property(d, 'FULL_DEVICE_NAME')) for d in core.available_devices]


def onnx_devices():
    try:
        import onnxruntime as ort
    except ImportError:
        return []
    return [(p, 'ONNX Runtime provider') for p in ort.get_available_providers()]


def choices(backend='torch'):
    return {'torch': torch_devices, 'openvino': openvino_devices, 'onnx': onnx_devices}[backend]()


def ask(backend='torch', purpose='training', inp=input, out=print):
    """Prompt for one device (number or spec). Returns its spec, e.g. 'cuda:0', 'xpu:0', 'GPU.1'."""
    opts = choices(backend)
    if backend == 'torch':
        opts = opts[:-1] + foreign_gpus() + opts[-1:]        # CPU stays last
    if not opts:
        raise SystemExit(f'no {backend} devices found (is {backend} installed?)')
    env = os.environ.get('POLICY_DEVICE', '')
    if env and env not in ('ask', 'auto'):
        return env
    interactive = sys.stdin is not None and sys.stdin.isatty()
    if len(opts) == 1 or not interactive:
        return opts[0][0] if backend != 'torch' else choices('torch')[0][0]
    out(f'Devices for {purpose} ({backend}):')
    for i, (spec, label) in enumerate(opts, 1):
        out(f'  [{i}] {spec:8s} {label}')
    while True:
        a = inp(f'Pick a device [1-{len(opts)}, Enter = 1]: ').strip()
        if not a:
            return opts[0][0]
        if a.isdigit() and 1 <= int(a) <= len(opts):
            return opts[int(a) - 1][0]
        if a in [s for s, _ in opts]:
            return a
        out(f'  "{a}" is not one of the choices')


def resolve(spec, backend='torch', purpose='training'):
    """'ask' -> the prompt; 'auto' -> first choice; anything else as given."""
    if spec == 'ask':
        return ask(backend, purpose)
    if spec == 'auto' and backend == 'torch':
        return choices('torch')[0][0]
    return spec


def main():
    print('system GPUs:' + ('' if system_gpus() else ' none found (nvidia-smi / lspci)'))
    for fam, name in system_gpus():
        print(f'  {fam:5s} {name}')
    for backend in ('torch', 'onnx', 'openvino'):
        opts = choices(backend)
        print(f'{backend}:' + ('' if opts else ' not installed / nothing found'))
        for spec, label in opts:
            print(f'  {spec:28s} {label}')


if __name__ == '__main__':
    main()
