#!/usr/bin/env python3
"""The exchange engine's cut classifier (static/play_record.js classifyCut), mirrored in Python, and its tuning.

    python analysis/cut_classifier.py [--exchanges data/game/exchanges_synth]     tune CUT_PARAMS on synthetic data

The browser labels every tempo with a cut. This mirror reproduces that logic step by step (the stroke = the stretch
between the speed minima around the fastest moment, the blade's turn, the cut's angle in the frontal plane) so the
thresholds can be tuned offline against the INTENDED attack / riposte stored in synthetic exchanges
(analysis/synth_exchanges.py). The best parameters are printed, to be copied into CUT_PARAMS in play_record.js.
"""
import argparse
import glob
import itertools
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HANDLE, BLADE = 0.27, 0.83
TIP_LOCAL = np.array([0.0, HANDLE - 0.05 + BLADE, 0.0])
DEFAULT = {'THRUST_TURN': 25, 'THRUST_FWD': 0.6, 'VERT': 25, 'HORIZ': 25, 'ZORN_X': 0.0, 'ZORN_Y': 1.5,
           'MIN_SPEED': 1.0, 'MIN_LEN': 0.15, 'ALIGN': 0.9}


def qrot(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def own(who, D, v, is_dir=False):
    """World (A's frame) -> the fencer's own frame (x right, y up, -z toward the opponent)."""
    v = np.asarray(v, float)
    if who == 'A':
        return v
    return np.array([-v[0], v[1], -v[2] if is_dir else -(v[2] + D)])


def features(track, who, D, t0, t1):
    """The strike (as play_record.js classifyCut picks it) and its features; None if there is none."""
    pts = []
    for k in track:
        if not (t0 <= k['t'] <= t1):
            continue
        q = k.get('tq') or k['q']
        hand = np.asarray(k.get('th') or k['hand'], float)
        d = qrot(q, np.array([0.0, 1.0, 0.0]))
        pts.append((k['t'], own(who, D, hand + qrot(q, TIP_LOCAL)), own(who, D, d, True)))
    if len(pts) < 5:
        return None
    raw = [0.0] + [np.linalg.norm(pts[i][1] - pts[i - 1][1]) / max(1e-3, pts[i][0] - pts[i - 1][0]) for i in range(1, len(pts))]
    vf0 = [0.0] + [(pts[i - 1][1][2] - pts[i][1][2]) / max(1e-3, pts[i][0] - pts[i - 1][0]) for i in range(1, len(pts))]
    vf = [float(np.mean(vf0[max(0, i - 2):min(len(vf0), i + 3)])) for i in range(len(vf0))]
    top = 0
    for i in range(1, len(vf)):
        if vf[i] > vf[top]:
            top = i
    if vf[top] <= 0:
        return None
    ip = top                                        # the LAST forward peak at >= half the fastest (as the JS)
    for i in range(len(vf) - 2, top, -1):
        if vf[i] >= 0.5 * vf[top] and vf[i] >= vf[i - 1] and vf[i] > vf[i + 1]:
            ip = i
            break
    i0 = ip
    while i0 > 0 and vf[i0 - 1] > 0.05 * vf[ip]:
        i0 -= 1
    i1 = ip
    while i1 < len(vf) - 1 and vf[i1 + 1] > 0.05 * vf[ip]:
        i1 += 1
    a, b = pts[max(0, i0 - 1)], pts[i1]
    best = max(raw[max(1, i0):i1 + 1] or [0.0])
    vt = pts[ip][1] - pts[max(0, ip - 1)][1]
    align = abs(float(np.dot(vt / np.linalg.norm(vt), pts[ip][2]))) if np.linalg.norm(vt) > 1e-6 else 0.0
    d = b[1] - a[1]
    n = float(np.linalg.norm(d))
    turn = math.degrees(math.acos(np.clip(np.dot(a[2], b[2]) / (np.linalg.norm(a[2]) * np.linalg.norm(b[2])), -1, 1)))
    fwd, down, side = -d[2], -d[1], d[0]
    return {'align': align, 'turn': turn, 'theta': math.degrees(math.atan2(down, abs(side))), 'fwd': fwd, 'side': side,
            'lat': math.hypot(side, down), 'n': n, 'speed': best, 'start': a[1], 'end': b[1]}


def decide(f, P=DEFAULT):
    if f is None or f['n'] < P['MIN_LEN'] or f['speed'] < P['MIN_SPEED']:
        return 'none'
    if f['align'] > P['ALIGN'] or (f['turn'] < P['THRUST_TURN'] and f['fwd'] > P['THRUST_FWD'] * f['n']) or f['lat'] < 0.1:
        return 'thrust'
    th = f['theta']
    if th > 90 - P['VERT']:
        return 'scheitelhau'
    if abs(th) < P['HORIZ']:
        return 'zwerchhau' if f['end'][1] > 1.45 or f['start'][1] > 1.45 else 'mittelhau'
    if th < 0:
        return 'unterhau_right' if f['side'] < 0 else 'unterhau_left'
    if f['side'] < 0:
        return 'zornhau' if f['start'][0] > P['ZORN_X'] and f['start'][1] > P['ZORN_Y'] else 'oberhau_right'
    return 'oberhau_left'


def classify(track, who, D, t0, t1, P=DEFAULT):
    f = features(track, who, D, t0, t1)
    return decide(f, P), f


def tempo_cases(x):
    """(intended, track, who, D, t0, t1) for the attack (tempo 1) and, after a parry, the riposte (tempo 2)."""
    D = abs(x['meta']['fencers']['B']['origin'][2])
    it = x['meta'].get('intent') or {}
    out = []
    t1 = x['tempos'][0]
    out.append(('attack', it.get('attack'), x['tracks']['A'], 'A', D, t1['t_start'], t1['t_end']))
    if len(x['tempos']) > 1 and it.get('riposte') not in (None, 'none'):
        t2 = x['tempos'][1]
        par = [e for e in x['events'] if e['type'] == 'blade_contact' and e.get('parry') and e.get('defender') == 'B']
        if par:
            out.append(('riposte', it['riposte'], x['tracks']['B'], 'B', D, par[0]['t'] + 0.25, t2['t_end']))   # PARRY_SETTLE
    return out


def agrees(kind, want, got):
    if kind == 'riposte':
        return (want == 'thrust' and got == 'thrust') or (want == 'cut' and got not in ('thrust', 'none'))
    return got == want or (want == 'zornhau' and got == 'oberhau_right')


def score(cases, P):
    ok = {'attack': [0, 0], 'riposte': [0, 0]}
    for kind, want, f in cases:
        ok[kind][0] += agrees(kind, want, decide(f, P))
        ok[kind][1] += 1
    return {k: v[0] / max(v[1], 1) for k, v in ok.items()}, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exchanges', default=os.path.join(ROOT, 'data', 'game', 'exchanges_synth'))
    a = ap.parse_args()
    xs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.exchanges, '*.json'))) if not f.endswith('report.json')]
    cases = [(kind, want, features(tr, who, D, t0, t1)) for x in xs if x['meta'].get('intent')
             for kind, want, tr, who, D, t0, t1 in tempo_cases(x)]          # features once; thresholds are cheap
    base, _ = score(cases, DEFAULT)
    print(f'{len(cases)} cases; default params: attack {base["attack"]:.3f}, riposte {base["riposte"]:.3f}')
    grid = {'THRUST_TURN': [15, 25, 35], 'THRUST_FWD': [0.5, 0.6, 0.7], 'VERT': [20, 25, 30],
            'HORIZ': [15, 20, 25, 30], 'ZORN_Y': [1.4, 1.5], 'ALIGN': [0.8, 0.85, 0.9, 0.95]}
    best = (-1, None)
    for vals in itertools.product(*grid.values()):
        P = {**DEFAULT, **dict(zip(grid, vals))}
        r, _ = score(cases, P)
        s = 0.7 * r['attack'] + 0.3 * r['riposte']
        if s > best[0]:
            best = (s, P, r)
    print('best:', json.dumps({k: best[1][k] for k in grid}), f"attack {best[2]['attack']:.3f}, riposte {best[2]['riposte']:.3f}")
    # the remaining confusion with the best parameters
    conf = {}
    for kind, want, f in cases:
        got = decide(f, best[1])
        if kind == 'attack':
            conf[(want, got)] = conf.get((want, got), 0) + 1
    print('attack confusion:', {f'{w} -> {g}': n for (w, g), n in sorted(conf.items())})


if __name__ == '__main__':
    main()
