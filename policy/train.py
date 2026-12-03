#!/usr/bin/env python3
"""Train the imitation (behaviour-cloning) policy on the sparring dataset and write a deployable bundle.

    python -m policy.train [--data data/fights/shinai_takes_20261129/fight_dataset_synth.csv]
                           [--out data/models/policy] [--device ask|auto|cuda:0|xpu:0|cpu] [--cv] [--no-synth-opponent]

What is imitated: the camera WEARER's sword (hilt + tip), the only fencer seen for most of each take. Observation:
the last W steps of both swords, the opponent's body and the blade-blade distance (policy/features.py). Action: the
next H steps of the wearer's hilt / tip as offsets from the current pose (an action chunk, executed with temporal
ensembling). Left/right mirroring doubles the data; Gaussian noise on the inputs (DART-style) teaches recovery
from the policy's own drift in closed loop.

--cv: leave-one-take-out first. For each held-out take: open-loop error per horizon against constant-velocity and
hold baselines, and a closed-loop rollout (the policy drives its own sword, the recorded opponent replays) compared
with the human's speeds. Then the final model is trained on every take.

Bundle (--out): policy.pt (weights + normalisation), policy.onnx (if the onnx package is present), meta.json
(window, blade length, workspace, speed limits, guard pose, metrics), train_report.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy.features import H, OBS_DIM, RATE, W, load_takes, make_samples, mirror, windows  # noqa: E402
from policy.model import Policy, device_name, pick_device, save  # noqa: E402

DATA = 'data/fights/shinai_takes_20261129/fight_dataset_synth.csv'
NOISE_POS, NOISE_VEL = 0.01, 0.10     # m, m/s input noise (positions / velocities)
HORIZONS = (1, 6, 12)                 # steps reported (16 ms, 0.1 s, 0.2 s)


def build(takes, names, augment=True):
    O, A = [], []
    for n in names:
        idx = windows(takes[n])
        if len(idx):
            o, a = make_samples(takes[n], idx)
            O.append(o)
            A.append(a)
    O, A = np.concatenate(O), np.concatenate(A)
    if augment:
        mo, ma = mirror(O, A)
        O, A = np.concatenate([O, mo]), np.concatenate([A, ma])
    return O, A


def noise_mask():
    """Per-feature noise std: positions / velocities of both swords; nothing on flags or the body."""
    s = np.zeros(OBS_DIM, np.float32)
    for base in (0, 12):
        s[base:base + 6] = NOISE_POS
        s[base + 6:base + 12] = NOISE_VEL
    return torch.from_numpy(s)


def train(O, A, dev, epochs=80, batch=256, lr=1e-3, seed=0, log=print):
    torch.manual_seed(seed)
    m = Policy().to(dev)
    o, a = torch.from_numpy(O).to(dev), torch.from_numpy(A).to(dev)
    m.set_norm(o, a)
    sd = noise_mask().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * max(1, len(o) // batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    m.train()
    k = 0
    for ep in range(epochs):
        perm = torch.randperm(len(o), device=dev)
        tot = 0.0
        for j in range(0, len(o) - batch + 1, batch):
            b = perm[j:j + batch]
            x = o[b] + torch.randn_like(o[b]) * sd
            y = (a[b] - m.baseline(x) - m.act_mean) / m.act_std   # residual over the (noisy) constant-velocity guess
            loss = torch.nn.functional.smooth_l1_loss(m.forward_norm(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if k < steps - 1:
                sch.step()
            k += 1
            tot += loss.item()
        if ep % 20 == 0 or ep == epochs - 1:
            log(f'  epoch {ep:3d}  loss {tot / max(1, len(o) // batch):.4f}')
    return m.eval()


def open_loop(m, O, A, dev):
    with torch.inference_mode():
        P = torch.cat([m(torch.from_numpy(O[i:i + 4096]).to(dev)).cpu() for i in range(0, len(O), 4096)]).numpy()
    res = {}
    v = O[:, -1, 6:12]                        # current hilt / tip velocity
    for k in HORIZONS:
        cv = np.concatenate([v[:, :3], v[:, 3:]], 1) * k / RATE
        for name, pred in (('policy', P[:, k - 1]), ('const_velocity', cv), ('hold', np.zeros_like(cv))):
            e = pred - A[:, k - 1]
            res.setdefault(name, {})[f'{k}'] = {'hilt_cm': round(float(np.median(np.linalg.norm(e[:, :3], axis=1))) * 100, 2),
                                                'tip_cm': round(float(np.median(np.linalg.norm(e[:, 3:], axis=1))) * 100, 2)}
    return res


def closed_loop(m, take, meta, dev, seconds=4.0):
    """The policy drives its own sword from the human's pose at the start of each long own-visible stretch; the
    recorded opponent replays. Compared: speeds, and the distance to the human's own trajectory after 0.5 / 1 s
    (a different but plausible action is not an error, so this is a sanity check, not a score)."""
    from policy.runtime import Runner

    def infer(x):
        with torch.inference_mode():
            return m(torch.from_numpy(x).to(dev)).cpu().numpy()
    r = Runner(infer, meta)
    ok, P, obs = take['own_ok'], take['p'], take['obs']
    n = int(seconds * RATE)
    sp_pol, sp_hum, d05, d10, h05, h10 = [], [], [], [], [], []
    i = 0
    while i < len(ok) - n:
        if not ok[i:i + n].all():
            i += 1
            continue
        r.reset(P[i])
        for j in range(i, i + n):
            f = obs[j]
            other = None if f[24] < 0.5 else {'p1': f[12:15], 'p2': f[15:18], 'v1': f[18:21], 'v2': f[21:24]}
            body = {'head': f[25:28], 'torso': f[28:30]}
            q = r.step(other, body)
            sp_pol.append(np.linalg.norm(q['v2']))
            sp_hum.append(np.linalg.norm(obs[j + 1, 9:12]))
            if j - i + 1 == int(0.5 * RATE):
                d05.append(np.linalg.norm(q['p2'] - P[j + 1, 3:]))
                h05.append(np.linalg.norm(P[i, 3:] - P[j + 1, 3:]))
            if j - i + 1 == int(1.0 * RATE):
                d10.append(np.linalg.norm(q['p2'] - P[j + 1, 3:]))
                h10.append(np.linalg.norm(P[i, 3:] - P[j + 1, 3:]))
        i += n
    if not sp_pol:
        return None
    pct = lambda x, q: round(float(np.percentile(x, q)), 2)  # noqa: E731
    return {'rollouts': len(d10), 'tip_speed_policy_p50_p95': [pct(sp_pol, 50), pct(sp_pol, 95)],
            'tip_speed_human_p50_p95': [pct(sp_hum, 50), pct(sp_hum, 95)],
            'tip_from_human_cm_0.5s_1s': [round(float(np.median(d05)) * 100, 1), round(float(np.median(d10)) * 100, 1)],
            'hold_from_human_cm_0.5s_1s': [round(float(np.median(h05)) * 100, 1), round(float(np.median(h10)) * 100, 1)]}


def make_meta(takes, names):
    P = np.concatenate([takes[n]['p'][takes[n]['own_ok']] for n in names])
    V = np.concatenate([takes[n]['obs'][takes[n]['own_ok']][:, 6:12] for n in names])
    lo, hi = np.percentile(P, 0.5, 0), np.percentile(P, 99.5, 0)
    # mirrored data is trained on, so the workspace is symmetric in x
    for j in (0, 3):
        a = max(abs(lo[j]), abs(hi[j]))
        lo[j], hi[j] = -a, a
    return {'w': W, 'h': H, 'obs_dim': OBS_DIM, 'rate_hz': RATE,
            'frame': 'camera_upright with the policy head at the origin (x right, y forward, z up, metres)',
            'blade_len': float(np.median(np.linalg.norm(P[:, 3:] - P[:, :3], axis=1))),
            'bounds_lo': (lo - 0.10).tolist(), 'bounds_hi': (hi + 0.10).tolist(),
            'max_speed_hilt': float(np.percentile(np.linalg.norm(V[:, :3], axis=1), 99.5) * 1.2),
            'max_speed_tip': float(np.percentile(np.linalg.norm(V[:, 3:], axis=1), 99.5) * 1.2),
            'guard': np.median(P, 0).tolist()}


def export_onnx(m, path):
    try:
        import onnx  # noqa: F401
    except ImportError:
        return 'skipped (pip install onnx)'
    mc = m.to('cpu').eval()
    x = torch.zeros(1, W, OBS_DIM)
    kw = dict(input_names=['obs'], output_names=['offsets'], dynamic_axes={'obs': {0: 'batch'}, 'offsets': {0: 'batch'}},
              opset_version=17)
    try:
        torch.onnx.export(mc, (x,), path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(mc, (x,), path, **kw)
    return 'ok'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--out', default='data/models/policy')
    ap.add_argument('--device', default=os.environ.get('POLICY_DEVICE', 'ask'),
                    help='ask (list the GPUs and prompt; automatic without a terminal) | auto | cuda:0 | xpu:0 | cpu')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--cv', action='store_true', help='leave-one-take-out evaluation before the final model')
    ap.add_argument('--no-synth-opponent', action='store_true',
                    help="only the opponent's measured sword in the observation (fight_dataset.csv has no synthetic one)")
    a = ap.parse_args()
    dev = pick_device(a.device)
    print(f'device: {dev} ({device_name(dev)}), torch {torch.__version__}')
    takes = load_takes(a.data, synth_opponent=not a.no_synth_opponent)
    names = sorted(takes)
    print(f'{len(names)} takes; samples (before mirroring): ' +
          ', '.join(f'{n[-6:]} {len(windows(takes[n]))}' for n in names))
    report = {'data': os.path.relpath(os.path.abspath(a.data), ROOT), 'device': str(dev), 'device_name': device_name(dev),
              'torch': torch.__version__, 'synth_opponent': not a.no_synth_opponent, 'epochs': a.epochs}
    t0 = time.time()
    if a.cv:
        cv = {}
        for n in names:
            rest = [x for x in names if x != n]
            if not len(windows(takes[n])):
                continue
            print(f'hold out {n}')
            m = train(*build(takes, rest), dev, a.epochs, a.batch, a.lr)
            O, A = build(takes, [n], augment=False)
            cv[n] = {'samples': len(O), 'open_loop': open_loop(m, O, A, dev),
                     'closed_loop': closed_loop(m, takes[n], make_meta(takes, rest), dev)}
            print('  ' + json.dumps(cv[n]['open_loop']['policy']) + '  cv ' + json.dumps(cv[n]['open_loop']['const_velocity']))
        report['cv'] = cv
        agg = {}
        for name in ('policy', 'const_velocity', 'hold'):
            for k in HORIZONS:
                ws = [c['samples'] for c in cv.values()]
                for part in ('hilt_cm', 'tip_cm'):
                    vals = [c['open_loop'][name][str(k)][part] for c in cv.values()]
                    agg.setdefault(name, {}).setdefault(str(k), {})[part] = round(float(np.average(vals, weights=ws)), 2)
        report['cv_mean'] = agg
        print('leave-one-take-out (sample-weighted median errors):')
        for name, d in agg.items():
            print(f'  {name:15s} ' + '  '.join(f'{int(k) / RATE * 1000:.0f} ms: hilt {v["hilt_cm"]} tip {v["tip_cm"]} cm'
                                              for k, v in d.items()))
    print('final model on all takes')
    m = train(*build(takes, names), dev, a.epochs, a.batch, a.lr)
    meta = make_meta(takes, names)
    meta.update({'trained_on': names, 'data': report['data'], 'synth_opponent': report['synth_opponent'],
                 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'cv_mean': report.get('cv_mean')})
    os.makedirs(a.out, exist_ok=True)
    save(m, os.path.join(a.out, 'policy.pt'), {'meta': meta})
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    report['onnx'] = export_onnx(m, os.path.join(a.out, 'policy.onnx'))
    report['seconds'] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(a.out, 'train_report.json'), 'w'), indent=1)
    print(f'bundle -> {a.out}  (onnx: {report["onnx"]}, {report["seconds"]} s)')


if __name__ == '__main__':
    main()
