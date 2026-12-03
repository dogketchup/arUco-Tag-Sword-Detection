#!/usr/bin/env python3
"""Sparring takes -> discrete guard sequences -> a next-guard policy and a library of motion primitives.

    python analysis/fight_guards.py data/fights/shinai_takes_20261129 [--gate 1.0]

Why: the continuous imitation policy (policy/) needs hours of data to beat "keep moving". A DISCRETE policy
(which guard / technique next) is a far smaller problem. This measures how far the current 3.7 min get it.

1. LABEL every step of the wearer's sword with the Messer guard SVM (analysis/fight_synth.guard_svm, the same
   features as the guard captures), plus a SPEED GATE: tip speed (smoothed over SMOOTH s) above --gate m/s =
   `moving` (the SVM only knows held guards and labels mid-swing poses as guards); SVM confidence below MIN_CONF =
   `uncertain`; wearer not known = gap.
   SPEED GATE: held guards in the captures move the tip <= 0.25 m/s (p90), but in sparring the tip moves 1.5 m/s
   (median, measured keyframes): guards are passed through, not held. A 1 m/s gate leaves 30 holds / 10 transitions in
   the 6 takes; the default 3 m/s (strike speed: only cuts count as moving) keeps 87 holds / 36 transitions.
   `--sweep` prints gates 0.6 to 5 m/s.
2. SEGMENT: runs of one guard lasting >= MIN_HOLD = a HOLD; shorter runs count as moving.
3. TRANSITIONS: consecutive holds no more than LINK_GAP apart, the wearer known for >= 80 % of the gap.
   Each: from, to, duration, peak tip speed (`cut` if >= CUT_TIP, else `shift`), how long the from-guard was held,
   and the context at its end: opponent distance (their head's y), whether their sword is measured, and their guard
   (the same SVM in the opponent's fencer frame, measured swords only; else `unknown`).
4. NEXT-GUARD POLICY, scored leave-one-take-out (top-1 accuracy, log-loss):
   - `stay`: the next guard = the current one;
   - `prior`: the most common next guard;
   - `markov`: P(next | current), add-alpha smoothed;
   - `logreg`: logistic regression on the current guard + context.
   Plus a learning curve (markov, trained on 1..5 takes).
5. PRIMITIVES: for every from -> to pair seen >= MIN_EXAMPLES times, the hilt / tip path time-normalised to N_PRIM
   points, mean and spread, duration, peak speed (guard_primitives.json). The low level of a hierarchical policy.

Outputs (data/fights/<dataset>/): guard_labels.csv (per step), guard_segments.csv, guard_transitions.csv,
guard_policy_eval.json, guard_primitives.json, review_guard_timeline.jpg, review_guard_primitives.jpg.
"""
import argparse
import collections
import csv
import itertools
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))

RATE = 60.0
GATE = 3.0            # m/s smoothed tip speed above which the sword is moving (= strike speed; see SPEED GATE below)
SMOOTH = 0.10         # s
MIN_CONF = 0.6
MIN_HOLD = 0.20       # s
LINK_GAP = 1.0        # s
CUT_TIP = 3.0         # m/s peak tip speed in a transition -> cut
MIN_EXAMPLES = 3
N_PRIM = 30
ALPHA = 0.5           # markov smoothing
SELF_KINDS = ('key', 'interp', 'bridge', 'hands', 'blade')
OPP_MEASURED = ('key', 'interp', 'bridge')
GAP, MOVING, UNCERTAIN = '', 'moving', 'uncertain'

COLORS = {'langort': (40, 160, 40), 'alber': (120, 120, 120), 'vom_tag_left': (200, 90, 30), 'vom_tag_right': (255, 150, 60),
          'ochs_left': (40, 40, 200), 'ochs_right': (90, 90, 255), 'pflug_left': (150, 30, 150),
          'pflug_right': (220, 100, 220), MOVING: (0, 215, 255), UNCERTAIN: (190, 190, 190), GAP: (255, 255, 255)}


# ------------------------------------------------------------------------------------------------ loading
def _v(r, pre, k):
    try:
        return np.array([float(r[f'{pre}_{k}_{a}']) for a in 'xyz'])
    except (ValueError, KeyError):
        return None


def load(csv_path):
    """fight_dataset.csv -> {take: dict of per-step arrays (wearer p1, p2, spine, known; opponent ...)}."""
    rows = collections.defaultdict(list)
    for r in csv.DictReader(open(csv_path)):
        rows[r['take']].append(r)
    out = {}
    for take, R in rows.items():
        R.sort(key=lambda r: float(r['t']))
        me = 'sword_1' if R[0]['sword_1_holder'] == 'wearer' else 'sword_2'
        op = 'sword_2' if me == 'sword_1' else 'sword_1'
        T = len(R)
        d = {'t': np.array([float(r['t']) for r in R]), 'known': np.zeros(T, bool), 'opp_meas': np.zeros(T, bool)}
        for k in ('p1', 'p2', 'spine', 'o1', 'o2', 'ospine'):
            d[k] = np.full((T, 3), np.nan)
        d['opp_y'] = np.full(T, np.nan)
        for i, r in enumerate(R):
            if r[f'{me}_kind'] in SELF_KINDS:
                p1, p2, sp = _v(r, me, 'p1'), _v(r, me, 'p2'), _v(r, me, 'spine')
                if p1 is not None and p2 is not None:
                    d['known'][i] = True
                    d['p1'][i], d['p2'][i] = p1, p2
                    d['spine'][i] = sp if sp is not None else [0, 0, 1.0]
            if r[f'{op}_kind'] in OPP_MEASURED:
                o1, o2, osp = _v(r, op, 'p1'), _v(r, op, 'p2'), _v(r, op, 'spine')
                if o1 is not None and o2 is not None:
                    d['opp_meas'][i] = True
                    d['o1'][i], d['o2'][i] = o1, o2
                    d['ospine'][i] = osp if osp is not None else [0, 0, 1.0]
            try:
                d['opp_y'][i] = float(r['opponent_head_y'])
            except (ValueError, KeyError):
                pass
        out[take] = d
    return out


# ------------------------------------------------------------------------------------------------ labelling
def tip_speed(d):
    """Smoothed tip speed (m/s) per step; nan where unknown."""
    T = len(d['t'])
    v = np.full(T, np.nan)
    for i in range(1, T):
        if d['known'][i] and d['known'][i - 1]:
            dt = d['t'][i] - d['t'][i - 1]
            if 0 < dt < 0.05:
                v[i] = np.linalg.norm(d['p2'][i] - d['p2'][i - 1]) / dt
    if T > 1 and np.isnan(v[0]):
        v[0] = v[1]
    k = max(1, int(round(SMOOTH * RATE)))
    out = np.full(T, np.nan)
    for i in range(T):
        w = v[max(0, i - k // 2):i + k // 2 + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = w.mean()
    return out


def svm_proba(svm, frame_features, P1, P2, S):
    X = np.array([[f[k] for k in svm['features']] for f in (frame_features(a, b, s) for a, b, s in zip(P1, P2, S))])
    return svm['model'].predict_proba(X) if len(X) else np.zeros((0, len(svm['labels'])))


def label_take(d, svm, gate=GATE):
    """-> labels (list of str per step), confidence, smoothed speed."""
    import fight_synth as fs
    wf = fs.WearerFrame(None, None)
    T = len(d['t'])
    lab, conf = [GAP] * T, np.zeros(T)
    sp = tip_speed(d)
    idx = np.flatnonzero(d['known'])
    if len(idx):
        pr = svm_proba(svm, wf.features, d['p1'][idx], d['p2'][idx], d['spine'][idx])
        for j, i in enumerate(idx):
            k = int(np.argmax(pr[j]))
            conf[i] = pr[j, k]
            if np.isfinite(sp[i]) and sp[i] > gate:
                lab[i] = MOVING
            elif pr[j, k] < MIN_CONF:
                lab[i] = UNCERTAIN
            else:
                lab[i] = str(svm['labels'][k])
    return lab, conf, sp


def opponent_guards(d, svm):
    """The opponent's guard where their sword is measured (SVM in their own fencer frame), else 'unknown'."""
    from shinai.guard_features import FencerFrame
    ff = FencerFrame(view='opponent')
    T = len(d['t'])
    out = ['unknown'] * T
    for i in np.flatnonzero(d['opp_meas']):
        m = {'p1': d['o1'][i], 'p2': d['o2'][i], 'v1': np.zeros(3), 'v2': np.zeros(3),
             'head': {'spine': d['ospine'][i], 'frame_id': None, 'valid': 1, 'base_seen': True}}
        ff.observe(m)
        f = ff.features(m)[2]
        p = svm['model'].predict_proba(np.array([[f[k] for k in svm['features']]]))[0]
        k = int(np.argmax(p))
        if p[k] >= MIN_CONF:
            out[i] = str(svm['labels'][k])
    return out


def segments(lab, min_hold=MIN_HOLD):
    """Runs of one guard lasting >= min_hold -> [(guard, i0, i1)] (i1 exclusive)."""
    n = int(round(min_hold * RATE))
    out, i = [], 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        if lab[i] not in (GAP, MOVING, UNCERTAIN) and j - i >= n:
            out.append((lab[i], i, j))
        i = j
    return out


def transitions(take, d, lab, sp, segs, opp_g):
    out = []
    for a, b in zip(segs, segs[1:]):
        gap = b[1] - a[2]
        if gap > LINK_GAP * RATE:
            continue
        span = slice(a[2] - 1, b[1] + 1)
        known = d['known'][a[2]:b[1]]
        if gap > 0 and known.mean() < 0.8:
            continue
        s = sp[span]
        peak = float(np.nanmax(s)) if np.isfinite(s).any() else 0.0
        i_end = a[2] - 1
        lookback = range(max(a[1], i_end - int(0.5 * RATE)), i_end + 1)
        og = [opp_g[i] for i in lookback if opp_g[i] != 'unknown']
        out.append({'take': take, 'from': a[0], 'to': b[0], 't_start': round(float(d['t'][a[2] - 1]), 3),
                    'duration_s': round((b[1] - a[2] + 1) / RATE, 3), 'peak_tip_mps': round(peak, 2),
                    'kind': 'cut' if peak >= CUT_TIP else 'shift', 'hold_s': round((a[2] - a[1]) / RATE, 3),
                    'opp_dist_m': round(float(np.nanmedian(d['opp_y'][a[1]:a[2]])), 2)
                    if np.isfinite(d['opp_y'][a[1]:a[2]]).any() else '',
                    'opp_measured': int(d['opp_meas'][a[1]:a[2]].any()),
                    'opp_guard': collections.Counter(og).most_common(1)[0][0] if og else 'unknown',
                    'i0': a[2] - 1, 'i1': b[1]})
    return out


# ------------------------------------------------------------------------------------------------ policies
class Markov:
    def __init__(self, labels, alpha=ALPHA):
        self.labels, self.alpha = list(labels), alpha

    def fit(self, T):
        L = len(self.labels)
        self.C = np.zeros((L, L))
        for t in T:
            self.C[self.labels.index(t['from']), self.labels.index(t['to'])] += 1
        prior = self.C.sum(0) + self.alpha
        self.prior = prior / prior.sum()
        return self

    def proba(self, t):
        row = self.C[self.labels.index(t['from'])]
        p = row + self.alpha * self.prior * len(self.labels)
        return p / p.sum()


class Prior(Markov):
    def proba(self, t):
        return self.prior


class Stay:
    def __init__(self, labels, eps=0.05):
        self.labels, self.eps = list(labels), eps

    def fit(self, T):
        return self

    def proba(self, t):
        p = np.full(len(self.labels), self.eps / (len(self.labels) - 1))
        p[self.labels.index(t['from'])] = 1 - self.eps
        return p


class LogReg:
    """Logistic regression on one-hot(current guard) + one-hot(opponent guard) + hold time + opponent distance."""

    def __init__(self, labels, C=0.5):
        self.labels, self.C = list(labels), C

    def x(self, t):
        L = self.labels
        f = np.zeros(2 * len(L) + 3)
        f[L.index(t['from'])] = 1
        if t['opp_guard'] in L:
            f[len(L) + L.index(t['opp_guard'])] = 1
        f[2 * len(L)] = min(t['hold_s'], 3.0)
        f[2 * len(L) + 1] = float(t['opp_dist_m']) if t['opp_dist_m'] != '' else 1.6
        f[2 * len(L) + 2] = t['opp_measured']
        return f

    def fit(self, T):
        from sklearn.linear_model import LogisticRegression
        y = [self.labels.index(t['to']) for t in T]
        self.fallback = Prior(self.labels).fit(T)
        if len(set(y)) < 2:
            self.m = None
            return self
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit(np.array([self.x(t) for t in T]), y)
        return self

    def proba(self, t):
        if self.m is None:
            return self.fallback.proba(t)
        p = np.full(len(self.labels), 1e-3)
        p[self.m.classes_] += self.m.predict_proba(self.x(t)[None])[0]
        return p / p.sum()


MODELS = {'stay': Stay, 'prior': Prior, 'markov': Markov, 'logreg': LogReg}


def score(model, test):
    acc = np.mean([int(np.argmax(model.proba(t))) == model.labels.index(t['to']) for t in test])
    ll = -np.mean([np.log(max(model.proba(t)[model.labels.index(t['to'])], 1e-6)) for t in test])
    return float(acc), float(ll)


def evaluate(trans, labels):
    takes = sorted({t['take'] for t in trans})
    res = {k: {'acc': [], 'logloss': [], 'n': []} for k in MODELS}
    for held in takes:
        tr = [t for t in trans if t['take'] != held]
        te = [t for t in trans if t['take'] == held]
        if not te or not tr:
            continue
        for name, cls in MODELS.items():
            a, ll = score(cls(labels).fit(tr), te)
            res[name]['acc'].append(a)
            res[name]['logloss'].append(ll)
            res[name]['n'].append(len(te))
    out = {}
    for name, r in res.items():
        w = np.array(r['n'], float)
        out[name] = {'accuracy': round(float(np.average(r['acc'], weights=w)), 3),
                     'logloss': round(float(np.average(r['logloss'], weights=w)), 3), 'test_transitions': int(w.sum())}
    out['uniform_logloss'] = round(float(np.log(len(labels))), 3)
    return out


def learning_curve(trans, labels, reps=5, seed=0):
    rng = random.Random(seed)
    takes = sorted({t['take'] for t in trans})
    out = []
    for k in range(1, len(takes)):
        accs, lls, ws, ntr = [], [], [], []
        for held in takes:
            te = [t for t in trans if t['take'] == held]
            rest = [x for x in takes if x != held]
            subs = list(itertools.combinations(rest, k))
            rng.shuffle(subs)
            for sub in subs[:reps]:
                tr = [t for t in trans if t['take'] in sub]
                if not tr or not te:
                    continue
                a, ll = score(Markov(labels).fit(tr), te)
                a0, ll0 = score(Prior(labels).fit(tr), te)
                accs.append(a - a0)
                lls.append(ll0 - ll)
                ws.append(len(te))
                ntr.append(len(tr))
        if ws:
            out.append({'train_takes': k, 'train_transitions': round(float(np.mean(ntr)), 1),
                        'markov_minus_prior_accuracy': round(float(np.average(accs, weights=ws)), 3),
                        'prior_minus_markov_logloss': round(float(np.average(lls, weights=ws)), 3)})
    return out


# ------------------------------------------------------------------------------------------------ primitives
def primitives(trans, data, min_examples=MIN_EXAMPLES, n=N_PRIM):
    groups = collections.defaultdict(list)
    for t in trans:
        groups[(t['from'], t['to'])].append(t)
    out = []
    for (a, b), T in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(T) < min_examples:
            continue
        paths = []
        for t in T:
            d = data[t['take']]
            ii = np.arange(t['i0'], t['i1'] + 1)
            ok = d['known'][ii]
            if ok.sum() < 2:
                continue
            s = np.linspace(0, 1, len(ii))
            P = np.concatenate([d['p1'][ii], d['p2'][ii]], 1)
            q = np.linspace(0, 1, n)
            paths.append(np.stack([np.interp(q, s[ok], P[ok, c]) for c in range(6)], 1))
        if len(paths) < min_examples:
            continue
        A = np.array(paths)
        out.append({'from': a, 'to': b, 'examples': len(paths),
                    'cuts': sum(t['kind'] == 'cut' for t in T),
                    'duration_s_median': round(float(np.median([t['duration_s'] for t in T])), 3),
                    'peak_tip_mps_median': round(float(np.median([t['peak_tip_mps'] for t in T])), 2),
                    'mean_hilt_tip': np.round(A.mean(0), 4).tolist(),
                    'spread_m': round(float(np.median(np.linalg.norm(A[:, :, 3:] - A.mean(0)[None, :, 3:], axis=2))), 3)})
    return out


# ------------------------------------------------------------------------------------------------ review images
def timeline_image(per_take, width=1600):
    rowh, pad, top = 34, 8, 40
    names = sorted(per_take)
    leg = list(COLORS)
    H = top + len(names) * (rowh + pad) + 70
    img = np.full((H, width, 3), 255, np.uint8)
    tmax = max(len(per_take[n]['lab']) for n in names) / RATE
    x0, x1 = 120, width - 20
    cv2.putText(img, 'wearer guard per step (SVM + speed gate); black ticks = transitions between holds', (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for r, n in enumerate(names):
        y = top + r * (rowh + pad)
        lab = per_take[n]['lab']
        for i, l in enumerate(lab):
            xa = int(x0 + (x1 - x0) * i / RATE / tmax)
            xb = int(x0 + (x1 - x0) * (i + 1) / RATE / tmax) + 1
            cv2.rectangle(img, (xa, y), (xb, y + rowh), COLORS.get(l, (0, 0, 0)), -1)
        for t in per_take[n]['trans']:
            xt = int(x0 + (x1 - x0) * t['i0'] / RATE / tmax)
            cv2.line(img, (xt, y - 3), (xt, y + rowh + 3), (0, 0, 0), 1)
        cv2.rectangle(img, (x0, y), (x1, y + rowh), (80, 80, 80), 1)
        cv2.putText(img, n[-6:], (10, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for s in range(0, int(tmax) + 1, 10):
        xs = int(x0 + (x1 - x0) * s / tmax)
        cv2.putText(img, f'{s}s', (xs - 8, H - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
    xl = 10
    for l in leg:
        name = l or 'not seen'
        cv2.rectangle(img, (xl, H - 34), (xl + 18, H - 16), COLORS[l], -1)
        cv2.rectangle(img, (xl, H - 34), (xl + 18, H - 16), (80, 80, 80), 1)
        cv2.putText(img, name, (xl + 22, H - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        xl += 30 + 9 * len(name)
    return img


def primitives_image(prims, data_trans, data, cell=300, cols=4):
    if not prims:
        return np.full((100, 600, 3), 255, np.uint8)
    rows = (len(prims) + cols - 1) // cols
    img = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    # side view: y forward (-0.2 .. 1.8 m) -> x pixels, z up (-1.0 .. 1.2 m) -> y pixels
    def px(y, z, c0, r0):
        return (int(c0 + 20 + (y + 0.2) / 2.0 * (cell - 40)), int(r0 + 40 + (1.2 - z) / 2.2 * (cell - 60)))
    for k, p in enumerate(prims):
        r0, c0 = (k // cols) * cell, (k % cols) * cell
        cv2.rectangle(img, (c0, r0), (c0 + cell - 1, r0 + cell - 1), (200, 200, 200), 1)
        ex = [t for t in data_trans if (t['from'], t['to']) == (p['from'], p['to'])]
        for t in ex:
            d = data[t['take']]
            ii = [i for i in range(t['i0'], t['i1'] + 1) if d['known'][i]]
            pts = [px(d['p2'][i, 1], d['p2'][i, 2], c0, r0) for i in ii]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts)], False, (210, 210, 210), 1, cv2.LINE_AA)
        M = np.array(p['mean_hilt_tip'])
        tip = [px(M[i, 4], M[i, 5], c0, r0) for i in range(len(M))]
        hil = [px(M[i, 1], M[i, 2], c0, r0) for i in range(len(M))]
        cv2.polylines(img, [np.array(tip)], False, (200, 80, 0), 2, cv2.LINE_AA)
        cv2.polylines(img, [np.array(hil)], False, (0, 120, 0), 2, cv2.LINE_AA)
        for i, c in ((0, (0, 0, 0)), (-1, (0, 0, 220))):
            cv2.line(img, hil[i], tip[i], c, 2, cv2.LINE_AA)
        cv2.circle(img, px(0, 0, c0, r0), 5, (0, 0, 0), -1)
        cv2.putText(img, f"{p['from']} -> {p['to']}", (c0 + 6, r0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"n={p['examples']} cuts={p['cuts']} {p['duration_s_median']}s {p['peak_tip_mps_median']}m/s",
                    (c0 + 6, r0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------------------------------------ main
def run(fight_dir, gate=GATE, write=True):
    import fight_synth as fs
    svm = fs.guard_svm()
    labels = [str(x) for x in svm['labels']]
    data = load(os.path.join(fight_dir, 'fight_dataset.csv'))
    per_take, all_trans, all_segs = {}, [], []
    for take in sorted(data):
        d = data[take]
        lab, conf, sp = label_take(d, svm, gate)
        og = opponent_guards(d, svm)
        segs = segments(lab)
        tr = transitions(take, d, lab, sp, segs, og)
        per_take[take] = {'lab': lab, 'conf': conf, 'sp': sp, 'segs': segs, 'trans': tr, 'opp': og}
        all_trans += tr
        all_segs += [(take, *s) for s in segs]
    known = sum(int(d['known'].sum()) for d in data.values())
    lab_all = [l for p in per_take.values() for l in p['lab'] if l != GAP]
    minutes = sum(len(d['t']) for d in data.values()) / RATE / 60
    summary = {
        'gate_mps': gate, 'minutes': round(minutes, 2), 'wearer_known_steps': known,
        'label_share': {k: round(v / len(lab_all), 3) for k, v in collections.Counter(lab_all).most_common()},
        'holds': len(all_segs), 'holds_by_guard': dict(collections.Counter(s[1] for s in all_segs).most_common()),
        'transitions': len(all_trans), 'transitions_per_min': round(len(all_trans) / minutes, 1),
        'distinct_pairs': len({(t['from'], t['to']) for t in all_trans}),
        'cuts': sum(t['kind'] == 'cut' for t in all_trans),
        'same_guard_returns': sum(t['from'] == t['to'] for t in all_trans),
        'opp_guard_known': sum(t['opp_guard'] != 'unknown' for t in all_trans),
        'top_pairs': [[a, b, n] for (a, b), n in collections.Counter((t['from'], t['to']) for t in all_trans).most_common(10)],
    }
    ev = evaluate(all_trans, labels)
    lc = learning_curve(all_trans, labels)
    prims = primitives(all_trans, data)
    if write:
        with open(os.path.join(fight_dir, 'guard_labels.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['take', 't', 'label', 'svm_conf', 'tip_speed_mps', 'opp_guard'])
            for take, p in per_take.items():
                for i, l in enumerate(p['lab']):
                    w.writerow([take, round(float(data[take]['t'][i]), 4), l, round(float(p['conf'][i]), 3),
                                '' if not np.isfinite(p['sp'][i]) else round(float(p['sp'][i]), 3), p['opp'][i]])
        with open(os.path.join(fight_dir, 'guard_segments.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['take', 'guard', 't0', 't1', 'seconds'])
            for take, g, i0, i1 in all_segs:
                t = data[take]['t']
                w.writerow([take, g, round(float(t[i0]), 3), round(float(t[i1 - 1]), 3), round((i1 - i0) / RATE, 3)])
        if all_trans:
            with open(os.path.join(fight_dir, 'guard_transitions.csv'), 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(all_trans[0]))
                w.writeheader()
                w.writerows(all_trans)
        json.dump({'summary': summary, 'next_guard_loto': ev, 'learning_curve_markov': lc,
                   'settings': {'gate_mps': gate, 'smooth_s': SMOOTH, 'min_conf': MIN_CONF, 'min_hold_s': MIN_HOLD,
                                'link_gap_s': LINK_GAP, 'cut_tip_mps': CUT_TIP, 'markov_alpha': ALPHA}},
                  open(os.path.join(fight_dir, 'guard_policy_eval.json'), 'w'), indent=1)
        json.dump({'labels': labels, 'n_points': N_PRIM, 'frame': 'wearer camera_upright (m)', 'primitives': prims},
                  open(os.path.join(fight_dir, 'guard_primitives.json'), 'w'))
        cv2.imwrite(os.path.join(fight_dir, 'review_guard_timeline.jpg'), timeline_image(per_take))
        cv2.imwrite(os.path.join(fight_dir, 'review_guard_primitives.jpg'), primitives_image(prims, all_trans, data))
    return summary, ev, lc, prims


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fight_dir')
    ap.add_argument('--gate', type=float, default=GATE, help='m/s smoothed tip speed above which = moving')
    ap.add_argument('--sweep', action='store_true', help='also report the main numbers for gates 0.6 / 1.0 / 1.5 m/s')
    a = ap.parse_args()
    s, ev, lc, prims = run(a.fight_dir, a.gate)
    print(json.dumps(s, indent=1))
    print('next guard, leave-one-take-out:')
    for k in MODELS:
        print(f"  {k:7s} accuracy {ev[k]['accuracy']:.3f}  log-loss {ev[k]['logloss']:.3f}  (n={ev[k]['test_transitions']})")
    print(f"  uniform log-loss {ev['uniform_logloss']}")
    print('learning curve (markov vs prior):')
    for r in lc:
        print('  ', r)
    print(f'primitives: {len(prims)} pairs with >= {MIN_EXAMPLES} examples: ' +
          ', '.join(f"{p['from']}->{p['to']} ({p['examples']})" for p in prims))
    if a.sweep:
        for g in (0.6, 1.0, 1.5, 2.0, 3.0, 5.0):
            s2, ev2, _, p2 = run(a.fight_dir, g, write=False)
            print(f"gate {g}: holds {s2['holds']}, transitions {s2['transitions']}, pairs {s2['distinct_pairs']}, "
                  f"markov acc {ev2['markov']['accuracy']} vs prior {ev2['prior']['accuracy']} vs stay {ev2['stay']['accuracy']}, "
                  f"primitives {len(p2)}")


if __name__ == '__main__':
    main()
