"""Closed-loop execution of the policy (numpy) + inference backends.

Backends (all take obs [1, W, OBS_DIM] float32 -> offsets [1, H, 6]):
    torch     policy.pt on cuda / xpu / cpu (PyTorch)
    onnx      policy.onnx with ONNX Runtime (CUDAExecutionProvider / OpenVINOExecutionProvider / CPU)
    openvino  policy.onnx compiled by OpenVINO for 'GPU' (Intel Arc / B60), 'GPU.1', 'CPU'
"""
import json
import os
import time

import numpy as np

from .features import OBS_DIM, RATE, BodyFromHands, step_features


class TorchBackend:
    def __init__(self, bundle, device='auto'):
        import torch

        from .model import device_name, load, pick_device
        self.torch = torch
        self.dev = pick_device(device, 'inference')
        self.model, _ = load(os.path.join(bundle, 'policy.pt'), self.dev)
        self.name = f'torch {self.dev} ({device_name(self.dev)})'

    def __call__(self, obs):
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(obs).to(self.dev)).float().cpu().numpy()


class OnnxBackend:
    def __init__(self, bundle, providers=None):
        import onnxruntime as ort
        avail = ort.get_available_providers()
        want = providers or ['CUDAExecutionProvider', 'OpenVINOExecutionProvider', 'CPUExecutionProvider']
        self.sess = ort.InferenceSession(os.path.join(bundle, 'policy.onnx'),
                                         providers=[p for p in want if p in avail])
        self.name = 'onnxruntime ' + ','.join(self.sess.get_providers())

    def __call__(self, obs):
        return self.sess.run(None, {'obs': obs})[0]


class OpenVinoBackend:
    def __init__(self, bundle, device='GPU'):
        import openvino as ov
        core = ov.Core()
        self.model = core.compile_model(os.path.join(bundle, 'policy.onnx'), device)
        self.name = f'openvino {device} ({core.get_property(device, "FULL_DEVICE_NAME")})'

    def __call__(self, obs):
        return self.model(obs)[0]


def make_backend(bundle, backend='torch', device='auto'):
    if device == 'ask' and backend != 'torch':
        from .devices import ask
        device = ask(backend, 'inference')
    if backend == 'torch':
        return TorchBackend(bundle, device)
    if backend == 'onnx':
        prov = None if device == 'auto' else [p.strip() for p in device.split(',')]
        return OnnxBackend(bundle, prov)
    if backend == 'openvino':
        return OpenVinoBackend(bundle, 'GPU' if device == 'auto' else device)
    raise ValueError(backend)


REPLAN = 4    # steps of each chunk executed before predicting again (0 = temporal ensembling every step)


class Runner:
    """Feeds the policy its own previous output as its sword state (closed loop), the other sword and body as
    observed, and executes the predicted chunks. Two modes:
      replan > 0 (default 4): execute the first `replan` steps of a chunk, then predict a new one.
      replan = 0: predict every step and average the overlapping chunks (temporal ensembling, older predictions
                  weighted exp(-ens_k * age)).
    Ensembling with ens_k = 0.1 is UNSTABLE in closed loop: the policy's own output becomes its next "own velocity"
    input, the model extrapolates it, and the tip runs to the speed cap within ~3 s, even with no opponent
    (policy/duel.py). Re-planning every 4-8 steps is stable (tip median 0.3-0.5 m/s in self-play). Safety in every
    mode: fixed blade length, speed limits and a workspace box from the training data (meta.json)."""

    def __init__(self, infer, meta, ens_k=0.1, replan=REPLAN):
        self.infer, self.meta, self.ens_k, self.replan = infer, meta, ens_k, replan
        self.w, self.h = meta['w'], meta['h']
        self.blade = meta['blade_len']
        self.lo, self.hi = np.array(meta['bounds_lo']), np.array(meta['bounds_hi'])
        self.vmax = np.array([meta['max_speed_hilt'], meta['max_speed_tip']])
        self.body_rule = BodyFromHands()
        self.reset()

    def reset(self, pose=None):
        p = np.array(pose if pose is not None else self.meta['guard'], float)
        self.p, self.v = p.copy(), np.zeros(6)
        self.hist = []
        self.chunks = []          # (step made, absolute positions [H, 6])
        self.k = 0
        self.lat = []

    def own(self):
        return {'p1': self.p[:3], 'p2': self.p[3:], 'v1': self.v[:3], 'v2': self.v[3:]}

    def step(self, other, body=None):
        """other: dict p1, p2, v1, v2 (the human's sword in the policy frame) or None; body: dict head, torso or
        None (placed from the hands). Returns the policy's new sword state (dict)."""
        body = body or self.body_rule(other)
        f = step_features(self.own(), other, body)
        self.hist = (self.hist + [f])[-self.w:]
        obs = np.stack([self.hist[0]] * (self.w - len(self.hist)) + self.hist)[None].astype(np.float32)
        if self.replan and self.chunks and self.k - self.chunks[-1][0] < self.replan:
            k0, plan = self.chunks[-1]                   # keep executing the current chunk
            nxt = plan[self.k - k0].copy()
        else:
            t0 = time.perf_counter()
            off = np.asarray(self.infer(obs))[0]
            self.lat.append(time.perf_counter() - t0)
            self.chunks.append((self.k, self.p + off))
            self.chunks = [c for c in self.chunks if self.k - c[0] < self.h]
            if self.replan:
                nxt = self.chunks[-1][1][0].copy()
            else:
                # chunk made at step k0 predicts k0+1 .. k0+h, so index k-k0 is step k+1; oldest first, exp(-ens_k*i)
                preds = np.array([abs_[self.k - k0] for k0, abs_ in self.chunks])
                wts = np.exp(-self.ens_k * np.arange(len(preds)))
                nxt = (preds * wts[:, None]).sum(0) / wts.sum()
        nxt = self._safe(nxt)
        self.v = (nxt - self.p) * RATE
        self.p = nxt
        self.k += 1
        return self.own()

    def _safe(self, nxt):
        dt = 1.0 / RATE
        for j, sl in enumerate((slice(0, 3), slice(3, 6))):
            d = nxt[sl] - self.p[sl]
            n = np.linalg.norm(d)
            if n > self.vmax[j] * dt:
                nxt[sl] = self.p[sl] + d / n * self.vmax[j] * dt
        nxt = np.clip(nxt, self.lo, self.hi)
        d = nxt[3:] - nxt[:3]
        nxt[3:] = nxt[:3] + d / (np.linalg.norm(d) + 1e-9) * self.blade
        return nxt


def load_meta(bundle):
    return json.load(open(os.path.join(bundle, 'meta.json')))
