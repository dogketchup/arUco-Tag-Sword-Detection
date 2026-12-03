#!/usr/bin/env python3
"""Run the imitation policy live: a virtual fencer answering the tracked human, over the tracker's UDP stream.

    python -m policy.serve --bundle data/models/policy [--backend torch|onnx|openvino] [--device auto|cuda|xpu|GPU]
                           [--listen 5008] [--send 127.0.0.1:5005] [--human sword_1] [--name sword_2]

Set-up: the stereo camera stands where the policy fencer's head would be (tripod at head height, facing the
human), the frame the policy was trained in (camera_upright, head at the origin). The tracker streams the human's
sword to this server as well as the viewer:
    python -m shinai track ... --udp 127.0.0.1:5005,127.0.0.1:5008
Every 1/60 s the server reads the latest message of the human's sword (--human; default: the first sword that is not
--name), steps the policy and sends the policy's sword as a normal stream message named --name (stream.py format,
head.source = "policy"), so the MuJoCo viewer / web UI / ROS bridge on --send draw it next to the human's.
Frames: messages in camera_upright are used as they are; camera1 (OpenCV) and a rig world frame (T_world_cam1 from the
points datagram) are converted into the policy frame and the output is converted back into the stream's frame.

--replay <trajectory.csv>: no camera; the opponent of a recorded take replays instead (sends both swords), for a
dry run on the deployment machine. --bench N: time N inferences on the chosen backend and exit.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy.features import OBS_DIM, RATE  # noqa: E402
from policy.runtime import Runner, load_meta, make_backend  # noqa: E402
from shinai.stream import UdpReceiver, UdpSender, parse_destinations  # noqa: E402

T_UPRIGHT_CAM = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
STALE_S = 0.25


class FrameMap:
    """stream frame <-> policy frame (camera_upright)."""

    def __init__(self):
        self.T_world_cam1 = None

    def T_pol_stream(self, frame_id):
        if frame_id in ('', 'camera_upright', None):
            return np.eye(4)
        if frame_id == 'camera1':
            return T_UPRIGHT_CAM
        if self.T_world_cam1 is None:
            return None
        return T_UPRIGHT_CAM @ np.linalg.inv(self.T_world_cam1)

    @staticmethod
    def apply(T, msg_or_state, keys=('p1', 'p2'), vkeys=('v1', 'v2')):
        out = {}
        for k in keys:
            out[k] = T[:3, :3] @ np.asarray(msg_or_state[k], float) + T[:3, 3]
        for k in vkeys:
            out[k] = T[:3, :3] @ np.asarray(msg_or_state[k], float)
        return out


def spine_for(p1, p2):
    d = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-9)
    s = np.cross(d, [1.0, 0, 0])
    if np.linalg.norm(s) < 1e-3:
        s = np.cross(d, [0, 0, 1.0])
    return s / np.linalg.norm(s)


def message(name, state, frame_id, k, t):
    sp = spine_for(state['p1'], state['p2'])
    return {'head': {'t': t, 'frame': k, 'sword': name, 'side': 'policy', 'valid': True, 'source': 'policy',
                     'base_seen': False, 'tip_seen': False, 'n_tags': 0, 'rms_px': 0.0,
                     'spine': [round(float(x), 5) for x in sp], 'frame_id': frame_id},
            **{key: [round(float(x), 5) for x in state[key]] for key in ('p1', 'p2', 'v1', 'v2')}}


def replay_source(path, take=None):
    """trajectory.csv (one take) -> list of (opponent sword dict or None) per 60 Hz step."""
    rows = list(csv.DictReader(open(path)))
    if take:
        rows = [r for r in rows if take in r.get('take', take)]
    op = 'sword_2' if rows[0].get('sword_1_holder', 'wearer') == 'wearer' else 'sword_1'
    out = []
    for r in rows:
        try:
            out.append({k: np.array([float(r[f'{op}_{k}_{a}']) for a in 'xyz']) for k in ('p1', 'p2', 'v1', 'v2')})
        except ValueError:
            out.append(None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bundle', default='data/models/policy')
    ap.add_argument('--backend', default='torch', choices=['torch', 'onnx', 'openvino'])
    ap.add_argument('--device', default='auto',
                    help='ask (prompt) | torch: auto|cuda:0|xpu:0|cpu; onnx: provider list; openvino: GPU|GPU.0|GPU.1|CPU')
    ap.add_argument('--listen', type=int, default=5008)
    ap.add_argument('--send', default='127.0.0.1:5005')
    ap.add_argument('--human', default=None, help='sword name of the human (default: first sword not --name)')
    ap.add_argument('--name', default='sword_2', help='sword name the policy publishes as')
    ap.add_argument('--replan', type=int, default=4, help='steps of each chunk executed before predicting again (0 = ensembling)')
    ap.add_argument('--ens', type=float, default=0.1, help='temporal ensembling decay per step (only with --replan 0; unstable)')
    ap.add_argument('--replay', default=None, help='trajectory.csv of a take: replay its opponent instead of UDP')
    ap.add_argument('--seconds', type=float, default=0, help='stop after this long (0 = run until Ctrl-C)')
    ap.add_argument('--bench', type=int, default=0)
    a = ap.parse_args()

    meta = load_meta(a.bundle)
    infer = make_backend(a.bundle, a.backend, a.device)
    print(f'policy {a.bundle}: {infer.name}; W={meta["w"]} H={meta["h"]}, blade {meta["blade_len"]:.3f} m')
    if a.bench:
        x = np.random.default_rng(0).normal(size=(1, meta['w'], OBS_DIM)).astype(np.float32)
        for _ in range(20):
            infer(x)
        t0 = time.perf_counter()
        for _ in range(a.bench):
            infer(x)
        dt = (time.perf_counter() - t0) / a.bench
        print(json.dumps({'backend': infer.name, 'ms_per_step': round(dt * 1000, 3), 'budget_ms': round(1000 / RATE, 1)}))
        return

    runner = Runner(infer, meta, ens_k=a.ens, replan=a.replan)
    send = UdpSender(destinations=parse_destinations(a.send))
    fm = FrameMap()
    rx = None if a.replay else UdpReceiver(port=a.listen)
    rep = replay_source(a.replay) if a.replay else None
    if rx:
        print(f'listening on UDP {a.listen} for the human sword; sending "{a.name}" to {a.send}')
    latest, latest_t, frame_id = None, 0.0, 'camera_upright'
    k, t_next, t_start = 0, time.perf_counter(), time.time()
    try:
        while True:
            other = None
            if rx:
                for m in rx.poll():
                    if m.get('type') == 'points':
                        if m.get('T_world_cam1') is not None:
                            fm.T_world_cam1 = np.array(m['T_world_cam1'], float)
                        continue
                    h = m.get('head', {})
                    if h.get('sword') == a.name or h.get('source') == 'policy':
                        continue
                    if a.human and h.get('sword') != a.human:
                        continue
                    if h.get('valid'):
                        latest, latest_t, frame_id = m, time.time(), h.get('frame_id', 'camera_upright')
                T = fm.T_pol_stream(frame_id)
                if latest is not None and time.time() - latest_t < STALE_S and T is not None:
                    other = FrameMap.apply(T, latest)
            else:
                if k >= len(rep):
                    break
                other = rep[k]
                T = np.eye(4)
            state = runner.step(other)
            Tb = np.linalg.inv(T) if T is not None else np.eye(4)
            now = time.time()
            send([message(a.name, FrameMap.apply(Tb, state), frame_id, k, now)])
            if rep is not None and other is not None:
                send([message(a.human or ('sword_1' if a.name != 'sword_1' else 'sword_2'), other, frame_id, k, now)])
            k += 1
            if k % int(RATE * 5) == 0:
                lat = np.array(runner.lat[-300:]) * 1000
                print(f'{k / RATE:6.1f} s  human {"seen" if other is not None else "unseen"}  '
                      f'infer p50 {np.median(lat):.2f} ms p99 {np.percentile(lat, 99):.2f} ms')
            if a.seconds and time.time() - t_start > a.seconds:
                break
            t_next += 1.0 / RATE
            time.sleep(max(0.0, t_next - time.perf_counter()))
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
