#!/usr/bin/env python3
"""One imitation policy per player (fencer A, fencer B) from recorded exchanges, and a test of whether the two agents
together reconstruct a recorded bout (prompt 267).

    python analysis/play_policies.py [--exchanges data/game/exchanges] [--exclude yp7jfc] [--holdout ID ...]
                                     [--out data/game/policies] [--epochs 25] [--device cpu|cuda:0]
    .venv/bin/python analysis/play_policies.py --remote jupyter     # on the 3070 Ti through its Jupyter server

Data: analysis/play_exchanges.py rows (both perspectives, 60 Hz on the exchange clock, each fencer's own head frame),
split by `self`: A rows train the A policy, B rows the B policy (policy/train.py's model, features and training).

Per held-out bout (leave-one-bout-out: both policies trained on every OTHER bout):
- open loop: the next 16 / 100 / 200 ms of the player's hilt / tip, against constant-velocity and hold guesses;
- replay: each agent drives its own sword from the recorded start pose for the whole bout, the recorded opponent
  replays (does the agent do what its player did, given the same stimulus?);
- duel: BOTH agents drive their swords from the recorded start poses and only see each other (do the two agents
  reconstruct the bout?);
- per tempo of each player: the recorded tip path and displacement against the agent's in the same time window
  (moved = the agent's path >= 40 % of the player's; same direction = displacement within 60 deg);
- blade contacts and hits scored the same way (policy/duel.py rules) on the recorded bout and on each run.
Baseline for every distance: holding the start pose.

Outputs (--out): report.json, recon_<bout>.png (tip forward / height over time: recorded, replay, duel, per
fencer), A/ and B/ bundles trained on every bout (policy.pt + meta.json, loadable by policy.serve / policy.duel).
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy.duel import CONTACT_M, HIT_MARGIN, MIN_HIT_SPEED, PARRY_WINDOW, strike, BODY  # noqa: E402
from policy.features import RATE, closest, load_takes, windows  # noqa: E402
try:                      # torch only for training / rollouts here; --remote jupyter runs without it
    import torch
    from policy.model import save  # noqa: E402
    from policy.runtime import Runner  # noqa: E402
    from policy.train import build, make_meta, open_loop, train  # noqa: E402
except ImportError:
    torch = None

D_HEADS = 1.55            # the avatars' head distance in the record page (meta.fencers.B.origin z)


def other_frame(p, D=D_HEADS):
    """A point in one fencer's head frame -> the other's (180 deg about z, heads D apart)."""
    p = np.asarray(p, float)
    return np.array([-p[0], D - p[1], p[2]])


def other_vec(v):
    v = np.asarray(v, float)
    return np.array([-v[0], -v[1], v[2]])


def sw_other(s):
    return {'p1': other_frame(s['p1']), 'p2': other_frame(s['p2']), 'v1': other_vec(s['v1']), 'v2': other_vec(s['v2'])}


def make_infer(m):
    def infer(x):
        with torch.inference_mode():
            return m(torch.from_numpy(x)).numpy()
    return infer


def rollout(tk, mA, mB, metaA, metaB, mode):
    """mode 'replay': each agent vs the recorded opponent; 'duel': both agents only see each other.
    -> {'A': [T, 6], 'B': [T, 6]} hilt + tip per step in each fencer's own frame."""
    T = min(len(tk['A']['p']), len(tk['B']['p']))
    rA, rB = Runner(make_infer(mA), metaA), Runner(make_infer(mB), metaB)
    rA.reset(tk['A']['p'][0]); rB.reset(tk['B']['p'][0])
    out = {'A': np.zeros((T, 6)), 'B': np.zeros((T, 6))}
    for j in range(T):
        fa, fb = tk['A']['obs'][j], tk['B']['obs'][j]
        if mode == 'replay':
            oa = {'p1': fa[12:15], 'p2': fa[15:18], 'v1': fa[18:21], 'v2': fa[21:24]}
            ob = {'p1': fb[12:15], 'p2': fb[15:18], 'v1': fb[18:21], 'v2': fb[21:24]}
        else:
            oa, ob = sw_other(rB.own()), sw_other(rA.own())
        sa = rA.step(oa, {'head': fa[25:28], 'torso': fa[28:30]})
        sb = rB.step(ob, {'head': fb[25:28], 'torso': fb[28:30]})
        out['A'][j] = np.r_[sa['p1'], sa['p2']]
        out['B'][j] = np.r_[sb['p1'], sb['p2']]
    return out


def bodies(head_A, head_B):
    rel = {k: v - BODY['head'] for k, v in BODY.items()}
    return {'A': {k: head_A + v for k, v in rel.items()},
            'B': {k: head_B + np.array([-v[0], -v[1], v[2]]) for k, v in rel.items()}}


def hit_check(s, t, dist, head_A, head_B, state):
    """One step of the policy/duel.py rules. s: both swords (p1, p2, v1, v2) in A's frame; state: last contact / hit
    times (updated). -> hits [{striker, part, speed_mps, point}]."""
    if dist < CONTACT_M:
        state['last_contact'] = t
    body, hits = bodies(head_A, head_B), []
    for me, other in (('A', 'B'), ('B', 'A')):
        gap, part, u = strike(s[me], body[other])
        if gap > HIT_MARGIN or t - state['last_hit'][me] < 1.0 or t - state['last_contact'] <= PARRY_WINDOW:
            continue
        v = s[me]['v1'] + (s[me]['v2'] - s[me]['v1']) * u
        if np.linalg.norm(v) < MIN_HIT_SPEED:
            continue
        state['last_hit'][me] = t
        p = s[me]['p1'] + (s[me]['p2'] - s[me]['p1']) * u
        hits.append({'striker': me, 'part': part, 'speed_mps': round(float(np.linalg.norm(v)), 2), 'point': p})
    return hits


def score(PA, PB, head_A, head_B):
    """Contacts and hits with the policy/duel.py rules; A's frame is the world, B is mapped into it. head_X: that
    fencer's head in A's frame (the avatars' heads from the dataset); torso placed below it as in policy/duel.py."""
    events, prev, state, was = [], None, {'last_contact': -1e9, 'last_hit': {'A': -1e9, 'B': -1e9}}, -1e9
    for j in range(len(PA)):
        t = j / RATE
        s = {'A': {'p1': PA[j, :3], 'p2': PA[j, 3:]}, 'B': {'p1': other_frame(PB[j, :3]), 'p2': other_frame(PB[j, 3:])}}
        for n in s:
            s[n]['v1'] = (s[n]['p1'] - prev[n]['p1']) * RATE if prev else np.zeros(3)
            s[n]['v2'] = (s[n]['p2'] - prev[n]['p2']) * RATE if prev else np.zeros(3)
        prev = s
        dist = closest(s['A']['p1'], s['A']['p2'], s['B']['p1'], s['B']['p2'])
        if dist < CONTACT_M and t - was > 0.3:
            events.append({'t': round(t, 2), 'type': 'contact'})
        if dist < CONTACT_M:
            was = t
        for h in hit_check(s, t, dist, head_A, head_B, state):
            events.append({'t': round(t, 2), 'type': 'hit', 'by': h['striker'], 'part': h['part']})
    return events


def tempo_windows(rows_self):
    """Contiguous runs of the same self tempo (the rows' `tempo` column) with the action: [(i0, i1, label)]."""
    out, cur = [], None
    for i, r in enumerate(rows_self):
        k = r['tempo']
        if k in ('', None):
            cur = None
            continue
        lab = r['self_action'] + (':' + r['self_cut'] if r.get('self_cut') else '')
        if cur and cur[2] == k:
            cur[1] = i
        else:
            cur = [i, i, k, lab]
            out.append(cur)
    return [(a, b, lab) for a, b, k, lab in out if b - a >= 6]


def per_tempo(P_rec, P_run, wins):
    res = []
    for a, b, lab in wins:
        rec, run = P_rec[a:b + 1, 3:], P_run[a:b + 1, 3:]
        path_rec = float(np.linalg.norm(np.diff(rec, axis=0), axis=1).sum())
        path_run = float(np.linalg.norm(np.diff(run, axis=0), axis=1).sum())
        d_rec, d_run = rec[-1] - rec[0], run[-1] - run[0]
        ang = None
        if np.linalg.norm(d_rec) > 0.05 and np.linalg.norm(d_run) > 0.02:
            ang = float(np.degrees(np.arccos(np.clip(d_rec @ d_run / np.linalg.norm(d_rec) / np.linalg.norm(d_run), -1, 1))))
        res.append({'t': [round(a / RATE, 2), round(b / RATE, 2)], 'action': lab, 'path_rec_m': round(path_rec, 2),
                    'path_agent_m': round(path_run, 2), 'moved': path_run >= 0.4 * path_rec if path_rec > 0.1 else None,
                    'dir_diff_deg': None if ang is None else round(ang, 0),
                    'same_dir': None if ang is None else ang < 60,
                    'end_err_cm': round(float(np.linalg.norm(run[-1] - rec[-1])) * 100, 1)})
    return res


def dist_stats(P_rec, P_run):
    e = np.linalg.norm(P_run[:, 3:] - P_rec[:, 3:], axis=1)
    h = np.linalg.norm(P_rec[:, 3:] - P_rec[0, 3:], axis=1)          # holding the start pose
    at = lambda x, s: round(float(x[min(len(x) - 1, int(s * RATE))]) * 100, 1)  # noqa: E731
    return {'tip_cm_median': round(float(np.median(e)) * 100, 1), 'hold_cm_median': round(float(np.median(h)) * 100, 1),
            'tip_cm_at_0.5_1_2s': [at(e, 0.5), at(e, 1), at(e, 2)], 'hold_cm_at_0.5_1_2s': [at(h, 0.5), at(h, 1), at(h, 2)]}


def plot(bout, rec, runs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 6.5), sharex=True)
    t = np.arange(len(rec['A'])) / RATE
    sty = {'recorded': dict(color='k', lw=2), 'replay': dict(color='#2a9d8f', lw=1.3), 'duel': dict(color='#e76f51', lw=1.3)}
    for c, who in enumerate(('A', 'B')):
        for r, (k, nm) in enumerate(((4, 'tip forward (m)'), (5, 'tip height (m)'))):
            a = ax[r, c]
            a.plot(t, rec[who][:len(t), k], label='recorded', **sty['recorded'])
            for mode, P in runs.items():
                a.plot(t, P[who][:len(t), k], label=f'agent {mode}', **sty[mode])
            a.set_ylabel(nm)
            if r == 0:
                a.set_title(f'fencer {who} ({"blue" if who == "A" else "red"})')
            a.grid(alpha=0.3)
    ax[1, 0].set_xlabel('exchange time (s)'); ax[1, 1].set_xlabel('exchange time (s)')
    ax[0, 0].legend(loc='upper right', fontsize=8)
    fig.suptitle(f'{bout}: recorded vs imitation agents (held out: trained on the other bouts)')
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run_remote(a, rows, keys):
    """--remote jupyter: upload the filtered dataset + this script + policy/, run on cuda:0, download --out."""
    from policy.jupyter_remote import JUPYTER_ROOT, Jupyter
    ds = os.path.join(a.out, 'exchanges_filtered.csv')
    with open(ds, 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    j = Jupyter()
    rd = a.remote_dir.strip('/')
    files = [(os.path.join(ROOT, 'analysis', 'play_policies.py'), 'analysis/play_policies.py'), (ds, 'exchanges_filtered.csv')]
    files += [(p, 'policy/' + os.path.basename(p)) for p in sorted(glob.glob(os.path.join(ROOT, 'policy', '*.py')))]
    for loc, rem in files:
        j.upload(loc, f'{rd}/{rem}')
    print(f'uploaded {len(files)} files ({os.path.getsize(ds) / 1e6:.1f} MB dataset) -> Jupyter:{rd}', flush=True)
    args = ['analysis/play_policies.py', '--dataset', 'exchanges_filtered.csv', '--device', 'cuda:0', '--out', 'out',
            '--epochs', str(a.epochs), '--exclude', *a.exclude] + (['--holdout', *a.holdout] if a.holdout else [])
    code = f"""
import os, subprocess, sys, shutil
os.chdir({os.path.join(JUPYTER_ROOT, rd)!r})
shutil.rmtree('out', ignore_errors=True)
p = subprocess.Popen([sys.executable, '-u', *{args!r}], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                     env=dict(os.environ, MPLBACKEND='Agg'))
for line in p.stdout:
    if 'Warning' not in line and 'warn(' not in line:
        print(line, end='', flush=True)
print('remote exit', p.wait())
"""
    if not j.run(code, timeout=6 * 3600):
        raise SystemExit('remote run failed')
    n = j.download_tree(f'{rd}/out', a.out)
    print(f'downloaded {n} files -> {a.out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exchanges', default=os.path.join(ROOT, 'data', 'game', 'exchanges'))
    ap.add_argument('--exclude', nargs='*', default=['yp7jfc'], help='bout id suffixes left out (broken recordings)')
    ap.add_argument('--holdout', nargs='*', default=None, help='bouts to reconstruct (default: the newest 4)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'game', 'policies'))
    ap.add_argument('--epochs', type=int, default=25,
                    help='25 x ~270 batches ~ the 80 epochs x ~80 batches the sparring policy trains with')
    ap.add_argument('--device', default='cpu', help='cpu | cuda:0 (training; rollouts run on the CPU)')
    ap.add_argument('--dataset', help='an exchanges_dataset.csv to use as is (else built from --exchanges)')
    ap.add_argument('--remote', choices=['jupyter'], help='run on the GPU box through its Jupyter server '
                    '(JUPYTER_URL / JUPYTER_PASSWORD in .env): the dataset is built here, uploaded with the code, '
                    'trained there on cuda:0, and the results are downloaded into --out')
    ap.add_argument('--remote-dir', default='shinai_remote/play_policies', help='work dir under the Jupyter root')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.dataset:
        src = a.dataset
    else:
        subprocess.run([sys.executable, os.path.join(ROOT, 'analysis', 'play_exchanges.py'), '--exchanges', a.exchanges,
                        '--out', a.out, '--no-examples'], check=True)
        src = os.path.join(a.out, 'exchanges_dataset.csv')
    rows = [r for r in csv.DictReader(open(src)) if not any(r['exchange'].endswith(x) for x in a.exclude)]
    keys = list(rows[0].keys())
    if a.remote:
        return run_remote(a, rows, keys)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    for who in ('A', 'B'):
        with open(os.path.join(a.out, f'player_{who}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(r for r in rows if r['self'] == who)
    takes = {who: load_takes(os.path.join(a.out, f'player_{who}.csv'), synth_opponent=False) for who in ('A', 'B')}
    bouts = sorted({r['exchange'] for r in rows})
    rows_by = {(b, who): [r for r in rows if r['exchange'] == b and r['self'] == who] for b in bouts for who in ('A', 'B')}
    hold = a.holdout or bouts[-4:]
    secs = {b: round(len(rows_by[(b, 'A')]) / RATE, 1) for b in bouts}
    report = {'bouts': bouts, 'seconds_per_bout': secs, 'excluded': a.exclude, 'holdout': hold,
              'samples': {who: {b: len(windows(takes[who][f'{b}_{who}'])) for b in bouts} for who in ('A', 'B')}, 'per_bout': {}}
    print(f'{len(bouts)} bouts, {sum(secs.values()):.0f} s per player; held out in turn: {hold}')
    for b in hold:
        print(f'== hold out {b}')
        models, metas, ol = {}, {}, {}
        for who in ('A', 'B'):
            rest = [f'{x}_{who}' for x in bouts if x != b]
            t0 = time.time()
            models[who] = train(*build(takes[who], rest), a.device, a.epochs, log=lambda *_: None)
            print(f'  trained {who} in {time.time() - t0:.0f} s', flush=True)
            metas[who] = make_meta(takes[who], rest)
            O, A_ = build(takes[who], [f'{b}_{who}'], augment=False)
            ol[who] = open_loop(models[who], O, A_, a.device) if len(O) else None
            models[who] = models[who].to('cpu')           # step-by-step rollouts: no gain from the GPU
        tk = {who: takes[who][f'{b}_{who}'] for who in ('A', 'B')}
        rec = {who: tk[who]['p'] for who in ('A', 'B')}
        runs = {mode: rollout(tk, models['A'], models['B'], metas['A'], metas['B'], mode) for mode in ('replay', 'duel')}
        T = len(runs['duel']['A'])
        hB = tk['A']['obs'][0][25:28].astype(float)                   # B's head seen from A
        hA = other_frame(tk['B']['obs'][0][25:28])                    # A's head: B sees it, mapped back to A's frame
        R = {'open_loop': ol, 'recorded_events': score(rec['A'][:T], rec['B'][:T], hA, hB)}
        for mode, P in runs.items():
            R[mode] = {'events': score(P['A'], P['B'], hA, hB)}
            for who in ('A', 'B'):
                R[mode][who] = {'distance': dist_stats(rec[who][:T], P[who]),
                                'tempos': per_tempo(rec[who][:T], P[who], tempo_windows(rows_by[(b, who)][:T]))}
        report['per_bout'][b] = R
        np.savez_compressed(os.path.join(a.out, f'traj_{b}.npz'), rec_A=rec['A'][:T], rec_B=rec['B'][:T],
                            replay_A=runs['replay']['A'], replay_B=runs['replay']['B'], duel_A=runs['duel']['A'],
                            duel_B=runs['duel']['B'], head_A=hA, head_B=hB)
        plot(b, rec, runs, os.path.join(a.out, f'recon_{b}.png'))
        for mode in ('replay', 'duel'):
            for who in ('A', 'B'):
                d, tp = R[mode][who]['distance'], R[mode][who]['tempos']
                mv = [x['moved'] for x in tp if x['moved'] is not None]
                sd = [x['same_dir'] for x in tp if x['same_dir'] is not None]
                print(f'  {mode:6s} {who}: tip off {d["tip_cm_median"]} cm median (hold {d["hold_cm_median"]}); '
                      f'tempos moved {sum(mv)}/{len(mv)}, same direction {sum(sd)}/{len(sd)}')
            print(f'  {mode:6s} events: {[(e["type"], e.get("by", "")) for e in R[mode]["events"]]}')
        print(f'  recorded events: {[(e["type"], e.get("by", "")) for e in R["recorded_events"]]}')
    # final bundles on every bout
    for who in ('A', 'B'):
        names = [f'{x}_{who}' for x in bouts]
        m = train(*build(takes[who], names), a.device, a.epochs, log=lambda *_: None).to('cpu')
        meta = make_meta(takes[who], names)
        meta.update({'trained_on': names, 'player': who, 'data': 'recorded exchanges (/play-record-data)'})
        d = os.path.join(a.out, who); os.makedirs(d, exist_ok=True)
        save(m, os.path.join(d, 'policy.pt'), {'meta': meta})
        json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1)
    json.dump(report, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    print('->', a.out)


if __name__ == '__main__':
    main()
