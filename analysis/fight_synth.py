#!/usr/bin/env python3
"""Synthetic opponent sword for sparring takes where the opponent's sword is rarely seen (pass 3; after
analysis/fight_track.py and analysis/fight_keyframes.py).

    python analysis/fight_synth.py data/fights/shinai_takes_20261129 [--takes 133136] [--no-render]

The idea: the takes are TWO-TEMPO exchanges (parry, then riposte as a separate action). When the wearer's sword
STOPS abruptly, it most likely met the opponent's blade, and the direction it was stopped from says where the
opponent's blade came from. The opponent's sword is then synthesised by RULES, and only where the rules apply:

1. IMPACT (wearer's sword, measured frames at the full ~119 fps): a straight-line fit of the blade point at
   S_WEARER over the WIN s before and after each frame; an impact = the velocity ACROSS the blade changes by
   >= DV_MIN m/s (one per NMS s, strongest first). That covers both an abrupt stop of a moving blade and a held
   guard that is knocked sideways (most measured contacts: the wearer's blade was nearly still, 0.3-1 m/s, when
   it was met). The impulse direction n = that change of velocity: the opponent's blade came from the -n side
   and pushed along +n. Tuned on the 16 measured blade contacts of the 11-29 takes (fixed calibration): recall
   9/16 vs 35 % at random tracked times (the old stop rule, >= 1.5 m/s then <= 40 %, found 2/16, below chance);
   synth_validation.json reports both every run.
2. COVERED GUARD (the gate): the wearer's pose right after the stop (GUARD_WIN) is classified by the Messer guard
   SVM (trained on the guards dataset, shinai/guard_features.py fencer frame, with probabilities). Only a stop that
   ends in a COVERING guard with probability >= GUARD_P makes a synthetic action; that guard says which opening was
   covered, i.e. where the opponent's strike was aimed:
       ochs_right / ochs_left   -> upper right / upper left        pflug_right / pflug_left -> lower right / left
       langort                  -> centre (thrust line)            vom_tag_*, alber         -> no action (open guards)
   Stops that are a measured hit of the wearer (fight_keyframes) are not parries and are skipped too.
3. TEMPO (who attacked): the wearer's blade moving FAST (>= ATTACK_V) and mostly FORWARD into the impact
   (forward share >= FWD_ATTACK) =
   the wearer attacked and the opponent PARRIED (mode wearer_attack): the opponent's blade moves in to block, then
   RIPOSTES (tempo 2) to an opening the wearer's guard does not cover, stopping RIPOSTE_SHORT before it (never
   counted as a hit). Otherwise the opponent ATTACKED into the covered opening and the wearer parried
   (opp_attack): the opponent's blade swings in from the -n side (min-jerk-like, T_IN s, THETA_IN rad about the
   hands), meets the wearer's blade at the contact point, rebounds and recovers. The wearer's own riposte (tempo 2)
   is in the measured data: a forward move >= RIPOSTE_V within RIPOSTE_WIN after the stop raises the confidence.
4. GUARDS BETWEEN ACTIONS: the opponent only ever rests in COVERED guards (sim.GUARD_POSE poses in the opponent's
   own fencer frame): Ochs / Pflug on the side the wearer's tip threatens (high / low), else Langort; at most one
   change per GUARD_HOLD s, around the opponent's anchor (below).

Geometry: the upright camera frame of the other files (taken as level; see WearerFrame). The opponent is anchored
at its measured hilt nearest in time (within ANCHOR_WIN), else the take's median measured hilt, else OPP_DIST ahead
at OPP_HAND_Z. Where the opponent's sword WAS measured (key / interp / bridge), the measurement is used; the rest
is synthetic: sword_2_kind = synth_guard | synth_prepare | synth_strike | synth_parry | synth_riposte |
synth_recover. Hits, exchanges and scores are those of the measured data (synthetic swords never score).

Output per take: synth_events.json (every stop: accepted or why not, guard, mode, confidence, validation),
synth_keyframes.csv (the synthetic key poses), trajectory_synth.csv / events_synth.json (the interaction dataset
with the synthetic opponent, same columns), mujoco_synth.mp4 (magenta = synthetic), review_synth.jpg (each action
on the footage). Dataset: fight_dataset_synth.csv, summary_synth.json, synth_validation.json.

VALIDATION (synth_validation.json): at the stops where the opponent's sword WAS measured, the synthetic pose is
compared with the measurement (hilt distance, blade angle) against a baseline (the synthetic idle guard), and
recall = measured blade contacts that the detector found.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_keyframes as fk  # noqa: E402
import fight_pose as fp  # noqa: E402
import fight_stick as fst  # noqa: E402

# ---- impact detection
S_WEARER = 0.5          # where on the wearer's blade the stop is measured / the contact is placed
S_OPP = 0.65            # where on the opponent's blade the contact is
WIN = 0.10              # s: velocity fit window before / after
GAP = 0.012             # s left out around the frame itself
MIN_FIT = 5             # measured frames per fit
DV_MIN = 1.0            # m/s: change of the velocity across the blade = an impact (stop or knocked guard)
STOP_RATIO = 0.4        # speed after / before <= this (and >= ATTACK_V before) = labelled a 'stop', else 'deflection'
NMS = 0.3               # s between stops
# ---- rules
COVERED = {'ochs_right': 'upper_right', 'ochs_left': 'upper_left', 'pflug_right': 'lower_right',
           'pflug_left': 'lower_left', 'langort': 'centre'}
GUARD_P = 0.5           # SVM probability of the covering guard
GUARD_WIN = (0.03, 0.25)  # s after the stop: the pose that is classified
FWD_ATTACK = 0.6        # forward share of the wearer's velocity into the stop -> the wearer attacked ...
ATTACK_V = 1.0          # m/s ... if it was moving at least this fast (a knocked held guard is never an attack)
RIPOSTE_WIN = (0.08, 0.8)
RIPOSTE_V = 1.2         # m/s forward (wearer's tip) = the wearer's riposte
HIT_NEAR = 0.15         # s: a stop this close to a measured wearer hit is the hit, not a parry
# ---- synthetic motion
T_IN = 0.35             # s, opponent strike from the windup to the contact
THETA_IN = 1.2          # rad, windup angle about the hands
T_PARRY = 0.15          # s, opponent's parry move into the block
THETA_PARRY = 0.45
REBOUND = (0.08, 0.25)  # s after the contact, rad back
T_RIPOSTE = 0.30        # s, opponent's riposte (wearer_attack)
RIPOSTE_SHORT = 0.10    # m before the target
T_RECOVER = 0.55        # s back to a guard
GUARD_HOLD = 0.6        # s between guard changes
GUARD_STEP = 0.5        # s between idle guard keys
OPP_DIST = 1.3          # m, horizontal: wearer's head -> opponent's hilt (default, no measurement)
OPP_HAND_Z = -0.35      # m below the wearer's eyes (default)
ANCHOR_WIN = 1.5        # s: a measured opponent hilt this close in time anchors an action ...
ANCHOR_EXCL = 0.5       # s: ... but not one this close (kept out, so the validation is honest)
POSE_SMOOTH = 0.3       # s, rolling median of the observed hands
POSE_GAP = 0.15         # s: an observed-hands sample this close in time is used
BLADE_GAP = 0.03        # m between the blade axes at contact
STICK_MODE = 'plane'    # vision fusion (fight_stick.py): 'plane' (keep the synthetic tilt) | 'ray' (tip on its pixel ray)
OPENINGS = {'upper_right': (0.15, 0.05, -0.15), 'upper_left': (-0.15, 0.05, -0.15),   # level frame, head = 0
            'lower_right': (0.18, 0.05, -0.55), 'lower_left': (-0.18, 0.05, -0.55), 'centre': (0.0, 0.10, -0.30)}
RIPOSTE_TO = {'upper_right': 'upper_left', 'upper_left': 'upper_right', 'lower_right': 'upper_right',
              'lower_left': 'upper_left', 'centre': 'upper_right'}
GUARDS_DS = os.path.join(ROOT, 'data', 'datasets', 'shinai_guards_20261129')


# ---------------------------------------------------------------------------------------------------- helpers
def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def rot(axis, th, v):
    """Rodrigues: v rotated by th about the unit axis."""
    a = unit(axis)
    return v * math.cos(th) + np.cross(a, v) * math.sin(th) + a * (a @ v) * (1 - math.cos(th))


def perp(v, d):
    """v without its component along the unit d."""
    return v - d * (v @ d)


def fit_velocity(t, P):
    """Least-squares slope of P(t) (k x 3)."""
    tc = t - t.mean()
    return (tc[:, None] * (P - P.mean(0))).sum(0) / max((tc * tc).sum(), 1e-12)


# ---------------------------------------------------------------------------------------------------- guard SVM
def guard_svm(guards_ds=GUARDS_DS, cache=None):
    """The Messer guard SVM with probabilities (same features and settings as analysis/train_guard_svm.py)."""
    import joblib
    cache = cache or os.path.join(ROOT, 'data', 'fights', 'guard_svm_proba.joblib')
    if os.path.exists(cache):
        return joblib.load(cache)
    import train_guard_svm as tg
    csvs = sorted(glob.glob(os.path.join(guards_ds, 'captures', '*', 'labels_retracked.csv'))) or \
        sorted(glob.glob(os.path.join(guards_ds, 'captures', '*', 'labels.csv')))
    if not csvs:
        sys.exit(f'no guard captures in {guards_ds} (make setup-dataset DATASET=shinai_guards_20261129)')
    _, X, y, feats = tg.load(csvs, False, False)
    from sklearn.calibration import CalibratedClassifierCV
    mdl = CalibratedClassifierCV(tg.model(1.0, 0.05), ensemble=False, cv=5)   # SVM + calibrated probabilities
    mdl.fit(X, y)
    out = {'model': mdl, 'features': feats, 'labels': list(mdl.classes_), 'csvs': [os.path.relpath(c, ROOT) for c in csvs]}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    joblib.dump(out, cache)
    return out


class WearerFrame:
    """The wearer's fencer frame for the guard SVM: guard_features.FencerFrame (fpv) WITHOUT a Langort hold = the
    camera's upright frame (x right, y forward, z up) with the origin at the head + DEFAULT_FPV_OFFSET, which is
    what the guard capture does for a worn camera before its Langort hold.
    (Taking the take's dominant rest pose as a Langort reference was tried and is wrong here: the wearer mostly
    rests in a raised guard, so it 'levelled' the camera by 54 deg and turned it 43 deg away from the opponent.)
    R (camera-upright -> level) stays the identity; level() / cam() keep the synthetic geometry swappable."""

    def __init__(self, s, seen):
        from shinai.guard_features import DEFAULT_FPV_OFFSET, FencerFrame
        self.ff = FencerFrame(view='fpv')
        self.R = np.eye(3)
        self.ref_hilt_level = np.asarray(DEFAULT_FPV_OFFSET, float)

    def level(self, v):
        return np.asarray(v, float) @ self.R.T          # camera-upright -> level (works on (3,) and (n, 3))

    def cam(self, v):
        return np.asarray(v, float) @ self.R

    def features(self, p1, p2, spine):
        m = {'p1': p1, 'p2': p2, 'v1': np.zeros(3), 'v2': np.zeros(3),
             'head': {'spine': spine, 'frame_id': None, 'valid': 1}}
        return self.ff.features(m)[2]


def opponent_anchor(o, seen_o, t, wf, default):
    """The opponent's Langort-hilt stand-in at time t (level frame, horizontal x, y + height z): the measured hilt
    nearest in time (within ANCHOR_WIN s, but not closer than ANCHOR_EXCL s: the action itself must not be anchored
    on the measurement it is validated against), else the take's median measured hilt, else the default."""
    if seen_o.sum() >= 1:
        H = wf.level(o['p1'][seen_o])
        dt = np.abs(o['t'][seen_o] - t)
        dt = np.where(dt < ANCHOR_EXCL, np.inf, dt)
        j = int(np.argmin(dt))
        if dt[j] <= ANCHOR_WIN:
            return H[j], 'measured_near'
        if seen_o.sum() >= 10:
            return np.median(H, 0), 'measured_median'
    return default, 'default'


# ---------------------------------------------------------------------------------------------------- detection
def find_stops(s, seen):
    """Impacts on the wearer's blade point at S_WEARER (an abrupt stop or a sideways knock): list of dicts
    (frame index k, t, v_pre, v_post, dv = |change of velocity across the blade|, kind 'stop' | 'deflection')."""
    t = s['t']
    P = s['p1'] + (s['p2'] - s['p1']) * S_WEARER
    idx = np.flatnonzero(seen)
    ts = t[idx]
    cands = []
    for j, k in enumerate(idx):
        tk = t[k]
        lo, hi = np.searchsorted(ts, tk - WIN), np.searchsorted(ts, tk + WIN, side='right')
        win = idx[lo:hi]
        if len(win) < 2 * MIN_FIT or np.max(np.diff(t[win]), initial=0) > fk.SEG_GAP:
            continue
        pre = win[(t[win] >= tk - WIN) & (t[win] <= tk - GAP)]
        post = win[(t[win] >= tk + GAP) & (t[win] <= tk + WIN)]
        if len(pre) < MIN_FIT or len(post) < MIN_FIT:
            continue
        vp, va = fit_velocity(t[pre], P[pre]), fit_velocity(t[post], P[post])
        sp, sa = np.linalg.norm(vp), np.linalg.norm(va)
        dv = float(np.linalg.norm(perp(va - vp, unit(s['p2'][k] - s['p1'][k]))))
        if dv >= DV_MIN:
            kind = 'stop' if sp >= ATTACK_V and sa <= STOP_RATIO * sp else 'deflection'
            cands.append({'k': int(k), 't': float(tk), 'v_pre': vp, 'v_post': va, 'dv': dv, 'kind': kind, 'score': dv})
    out = []
    for c in sorted(cands, key=lambda c: -c['score']):               # one per NMS s, strongest first
        if all(abs(c['t'] - o['t']) > NMS for o in out):
            out.append(c)
    return sorted(out, key=lambda c: c['t'])


def classify_after(c, s, seen, wf, svm):
    """Mean SVM probabilities of the wearer's measured poses GUARD_WIN after the stop -> (guard, p, n frames)."""
    t = s['t']
    sel = np.flatnonzero(seen & (t >= c['t'] + GUARD_WIN[0]) & (t <= c['t'] + GUARD_WIN[1]))
    if not len(sel):
        return None, 0.0, 0
    X = []
    for k in sel:
        f = wf.features(s['p1'][k], s['p2'][k], s['spine'][k])
        X.append([f[n] for n in svm['features']])
    pr = svm['model'].predict_proba(np.array(X)).mean(0)
    j = int(np.argmax(pr))
    return svm['labels'][j], float(pr[j]), len(sel)


# ---------------------------------------------------------------------------------------------------- synthetic poses
class Opponent:
    """Synthetic opponent geometry in the LEVEL frame (head of the wearer = origin, x right, y forward, z up)."""

    def __init__(self, L, handle_half, anchor=None, hands=None):
        """anchor: the opponent's Langort-hilt stand-in; hands: the person's OBSERVED hands (fight_pose.py), which
        then hold the sword in every guard and at the contact."""
        from shinai.sim import GUARD_POSE
        self.GP = GUARD_POSE
        self.L, self.hh = L, handle_half
        self.hands = None if hands is None else np.asarray(hands, float)
        if anchor is None and hands is not None:
            anchor = hands
        a = np.array([0.0, OPP_DIST, OPP_HAND_Z]) if anchor is None else np.asarray(anchor, float)
        self.anchor = a.copy()                                          # opponent's Langort hilt
        self.fwd = unit([-a[0], -a[1], 0.0])                            # toward the wearer
        self.up = np.array([0, 0, 1.0])
        self.right = np.cross(self.fwd, self.up)

    def to_level(self, v):
        return self.right * v[0] + self.fwd * v[1] + self.up * v[2]

    def guard(self, g):
        h, d = self.GP[g]
        hands = self.hands if self.hands is not None else self.anchor + self.to_level(h)
        d = unit(self.to_level(d))
        return self.pose(hands, d, None, g)

    def pose(self, hands, d, spine, guard=''):
        d = unit(d)
        if spine is None:
            spine = perp(self.up, d)
            spine = unit(spine) if np.linalg.norm(spine) > 0.2 else unit(perp(self.fwd, d))
        return {'hands': np.asarray(hands, float), 'dir': d, 'spine': unit(perp(np.asarray(spine, float), d)),
                'guard': guard}

    def threat_guard(self, tip_level):
        """The covering guard against the wearer's tip: Ochs (high) / Pflug (low) on its side, else Langort."""
        if tip_level is None or not np.isfinite(tip_level).all():
            return None
        r = tip_level - self.anchor
        x, z = r @ self.right, r[2]
        side = 'right' if x > 0 else 'left'
        if z > 0.35:
            return f'ochs_{side}'
        if z < -0.15:
            return f'pflug_{side}'
        return 'langort'

    def contact_pose(self, c, n):
        """The opponent's blade through the contact c (level), on the -n side of the wearer's blade."""
        co = c - n * BLADE_GAP
        if self.hands is not None:                                     # observed hands: keep them if they reach
            e = unit(co - self.hands)
            s_on = (np.linalg.norm(co - self.hands) - self.hh) / self.L
            if 0.1 <= s_on <= 1.0:
                return self.pose(self.hands, e, -n), co
        e = unit(co - self.anchor)
        hands = co - e * (self.hh + S_OPP * self.L)
        return self.pose(hands, e, -n), co

    def swung(self, p, u, th, back=0.0):
        """Pose p rotated by th about its hands, the blade moved back toward -u (where it came from)."""
        a = np.cross(perp(u, p['dir']), p['dir'])
        if np.linalg.norm(a) < 1e-6:
            return dict(p)
        d = rot(a, th, p['dir'])
        sp = rot(a, th, p['spine'])
        return self.pose(p['hands'] - self.fwd * back, d, sp, p.get('guard', ''))

    def reaching(self, hands0, target, short):
        """A riposte: the blade from about hands0 to stop `short` before the target."""
        e = unit(target - hands0)
        tip = target - e * short
        hands = tip - e * (self.hh + self.L)
        return self.pose(hands, e, None)


def theta_in(tau):
    """Windup angle fraction: 1 at the start, 0 at the contact, still moving at the contact."""
    return 1 - 2 * tau ** 2 + tau ** 3


def interpolate_keys(keys, ts, hh, L):
    """Synthetic keys (sorted by t) -> per-step p1, p2, dir, spine, kind (the kind of the key being moved to)."""
    n = len(ts)
    out = {'p1': np.full((n, 3), np.nan), 'p2': np.full((n, 3), np.nan), 'dir': np.full((n, 3), np.nan),
           'spine': np.full((n, 3), np.nan), 'kind': np.array(['none'] * n, dtype=object), 'gap': np.full(n, np.nan)}
    if len(keys) < 2:
        return out
    kt = np.array([k['t'] for k in keys])
    H = np.array([k['hands'] for k in keys])
    Dk = np.array([k['dir'] for k in keys])
    SP = np.array([k['spine'] for k in keys])
    j = np.clip(np.searchsorted(kt, ts, side='right') - 1, 0, len(kt) - 2)
    ok = (ts >= kt[0]) & (ts <= kt[-1])
    u = np.clip((ts - kt[j]) / np.maximum(kt[j + 1] - kt[j], 1e-9), 0, 1)[:, None]
    hands = H[j] + (H[j + 1] - H[j]) * u
    d = fk.slerp(Dk[j], Dk[j + 1], u)
    sp = SP[j] + (SP[j + 1] - SP[j]) * u
    sp = fk.unit(sp - d * np.sum(sp * d, 1, keepdims=True))
    p1 = hands + d * hh
    for k_, v in (('p1', p1), ('p2', p1 + d * L), ('dir', d), ('spine', sp)):
        out[k_][ok] = v[ok]
    kinds = np.array([k['kind'] for k in keys], dtype=object)
    out['kind'][ok] = kinds[j + 1][ok]
    out['gap'][ok] = 0.0
    return out


# ---------------------------------------------------------------------------------------------------- per take
class Synth:
    """The callable for fight_keyframes.process_take(synth=...)."""

    def __init__(self, svm, gate=True, hand_scale=None, use_pose=True, vision=True, stick_mode=None):
        self.svm = svm
        self.gate = gate
        self.hand_scale = hand_scale or {}
        self.use_pose = use_pose
        self.vision = vision
        self.stick_mode = stick_mode or STICK_MODE
        self.vision_errs = {}
        self.results = {}

    def __call__(self, ctx):
        take_dir, swords, ts, t0 = ctx['take_dir'], ctx['swords'], ctx['ts'], ctx['t0']
        wearer, opp, ip, model = ctx['wearer'], ctx['opp'], ctx['ip'], ctx['model']
        s = swords[wearer]
        seen, _ = fk.seen_mask(s)
        wf = WearerFrame(s, seen)
        L_o = ctx['med_len'][opp] if np.isfinite(ctx['med_len'][opp]) else float(np.linalg.norm(model[opp].tip_in_base))
        hh = model[opp].base_cube / 2 + model[opp].handle / 2
        o = swords[opp]
        seen_o, _ = fk.seen_mask(o)
        default = np.array([0.0, OPP_DIST, OPP_HAND_Z])
        base, base_src = opponent_anchor(o, seen_o, np.inf, wf, default)   # the take's median (or default)
        O = Opponent(L_o, hh, base)
        nT = len(ts)
        # the opponent's observed hands (YOLO pose, analysis/fight_pose.py), smoothed over POSE_SMOOTH s
        pose = fp.load_pose(take_dir) if self.use_pose else None
        scale = self.hand_scale.get(os.path.basename(take_dir), 1.0)
        if pose is not None and np.isfinite(pose['hands'][:, 0]).any():
            Hs, hasH = fk.rolling_median(pose['hands'], pose['t'], POSE_SMOOTH)
        else:
            pose = None

        def hands_at(t, near=False):
            """Observed hands (level frame) at t, or None; near=True: the close-exchange depth correction."""
            if pose is None:
                return None
            j = int(np.argmin(np.abs(pose['t'] - t)))
            if abs(pose['t'][j] - t) > POSE_GAP or not hasH[j] or not np.isfinite(Hs[j, 0]):
                return None
            return wf.level(Hs[j] * (scale if near else 1.0))
        idx_of = lambda t: int(np.clip(round((t - t0) * fk.RATE), 0, nT - 1))   # noqa: E731

        # ---- 1-3: stops -> gated, classified actions
        stops = find_stops(s, seen)
        w_hits = [h['t'] for h in ctx['hits'] if h['striker'] == wearer]
        tip_v = np.gradient(np.nan_to_num(ip[wearer]['p2']), ts, axis=0)
        w_ok = np.isin(ip[wearer]['kind'], ['key', 'interp'])
        events = []
        for c in stops:
            k = c['k']
            ev = {'t': round(c['t'] - t0, 4), 'i': idx_of(c['t']), 'speed_before': round(float(np.linalg.norm(c['v_pre'])), 2),
                  'speed_after': round(float(np.linalg.norm(c['v_post'])), 2),
                  'dv_across': round(c['dv'], 2), 'kind': c['kind']}
            d_w = wf.level(unit(s['p2'][k] - s['p1'][k]))
            cpt = wf.level(s['p1'][k] + (s['p2'][k] - s['p1'][k]) * S_WEARER)
            vpre, vpost = wf.level(c['v_pre']), wf.level(c['v_post'])
            dv = perp(vpost - vpre, d_w)
            n = unit(dv) if np.linalg.norm(dv) > 0.3 else -unit(perp(vpre, d_w))
            fwd_to_opp = unit(perp(O.anchor - cpt, np.array([0, 0, 1.0])))
            fwd_share = float(unit(vpre) @ fwd_to_opp)
            guard, p, nf = classify_after(c, s, seen, wf, self.svm)
            ev.update(guard=guard, guard_p=round(p, 3), guard_frames=nf, forward_share=round(fwd_share, 2),
                      n_level=[round(float(x), 3) for x in n])
            if any(abs(c['t'] - th) <= HIT_NEAR for th in w_hits):
                ev.update(accepted=False, reason='a measured hit by the wearer (not a parry)')
            elif guard is None:
                ev.update(accepted=False, reason='the pose after the stop was not seen')
            elif self.gate and guard not in COVERED:
                ev.update(accepted=False, reason=f'{guard} is not a covering guard')
            elif self.gate and p < GUARD_P:
                ev.update(accepted=False, reason=f'guard unsure ({guard} p={p:.2f} < {GUARD_P})')
            else:
                mode = 'wearer_attack' if fwd_share >= FWD_ATTACK and np.linalg.norm(c['v_pre']) >= ATTACK_V else 'opp_attack'
                i0 = idx_of(c['t'])
                lo, hi = idx_of(c['t'] + RIPOSTE_WIN[0]), idx_of(c['t'] + RIPOSTE_WIN[1])
                fwd_cam = wf.cam(fwd_to_opp)
                rip = [i for i in range(lo, hi + 1) if w_ok[i] and tip_v[i] @ fwd_cam >= RIPOSTE_V]
                ev.update(accepted=True, mode=mode, opening=COVERED.get(guard, 'centre'),
                          wearer_riposte_t=round(float(ts[rip[0]] - t0), 3) if rip else None, i=i0)
                ev['confidence'] = 'high' if (mode == 'opp_attack' and rip) else 'medium' if rip or mode == 'wearer_attack' else 'low'
                ev['_geo'] = (cpt, n, d_w)
            events.append(ev)
        acc = [e for e in events if e['accepted']]
        for a_, b_ in zip(acc, acc[1:]):                       # a wearer_attack followed by the wearer's parry
            if a_['mode'] == 'wearer_attack' and b_['mode'] == 'opp_attack' and b_['t'] - a_['t'] <= 1.0:
                a_['confidence'] = 'high'                       # = the opponent's riposte was parried (two tempi)

        # ---- 4: key poses (level frame): actions, then covered idle guards in between
        keys = []
        spans = []
        for e in acc:
            cpt, n, d_w = e['_geo']
            tc = ts[e['i']]
            # anchor priority: the opponent's sword measured nearby in time (tags) > observed hands (pose,
            # close-exchange depth correction) > the take's median measured hilt > default
            anc, e['anchor'] = opponent_anchor(o, seen_o, tc, wf, base)
            hp = hands_at(tc, near=True)
            if e['anchor'] != 'measured_near' and hp is not None:
                e['anchor'] = 'pose'
                Oe = Opponent(L_o, hh, hands=hp)
            else:
                Oe = Opponent(L_o, hh, anc)
            target = np.array(OPENINGS[e['opening']])
            cp, co = Oe.contact_pose(cpt, n)
            u = unit(0.5 * n + 0.5 * unit(target - co))                # incoming direction at the contact
            ev_keys = []
            if e['mode'] == 'opp_attack':
                for tau in (0.0, 0.45, 0.75, 0.92):
                    p = Oe.swung(cp, u, THETA_IN * theta_in(tau), back=0.15 * (1 - tau))
                    ev_keys.append((tc - T_IN * (1 - tau), p, 'synth_prepare' if tau == 0 else 'synth_strike'))
                ev_keys.append((tc, cp, 'synth_strike'))
                ev_keys.append((tc + REBOUND[0], Oe.swung(cp, u, REBOUND[1]), 'synth_strike'))
                end = tc + REBOUND[0] + T_RECOVER
            else:
                ev_keys.append((tc - T_PARRY, Oe.swung(cp, u, THETA_PARRY), 'synth_prepare'))
                ev_keys.append((tc, cp, 'synth_parry'))
                rt = np.array(OPENINGS[RIPOSTE_TO[e['opening']]])
                ev_keys.append((tc + T_RIPOSTE, Oe.reaching(cp['hands'], rt, RIPOSTE_SHORT), 'synth_riposte'))
                end = tc + T_RIPOSTE + T_RECOVER
            start = ev_keys[0][0]
            if spans and start < spans[-1][1]:                         # overlaps the previous action: cut it short
                if start < spans[-1][2] + 0.05:                        # ... unless it starts before that contact
                    e.update(accepted=False, reason='overlaps the previous action')
                    continue
                keys = [k for k in keys if k['t'] < start - 0.03]
            for t_, p, kind in ev_keys:
                keys.append({**p, 't': float(t_), 'kind': kind, 'event': len(spans)})
            e['action'] = len(spans)
            spans.append((start, end, tc))
        acc = [e for e in acc if e['accepted']]

        tip_level = wf.level(ip[wearer]['p2'])
        guard_keys, cur, last_change = [], None, -1e9
        free = []                                                     # idle intervals between actions
        t_prev = ts[0]
        for (a_, b_, _) in spans + [(ts[-1] + 1.0, None, None)]:
            if a_ - t_prev > 0.1:
                free.append((t_prev, min(a_, ts[-1])))
            t_prev = max(t_prev, b_ if b_ is not None else t_prev)
        for (fa, fb) in free:
            t_ = fa
            while t_ <= fb + 1e-9:
                hp = hands_at(t_)
                Og = Opponent(L_o, hh, hands=hp) if hp is not None else O
                g = Og.threat_guard(tip_level[idx_of(t_)])
                if cur is None:
                    cur = g or 'langort'
                elif g and g != cur and t_ - last_change >= GUARD_HOLD:
                    cur, last_change = g, t_
                kind = 'synth_recover' if (t_ == fa and fa > ts[0] + 1e-6) else 'synth_guard'
                guard_keys.append({**Og.guard(cur), 't': float(t_), 'kind': kind, 'event': None})
                t_ = t_ + GUARD_STEP if t_ + GUARD_STEP <= fb or t_ >= fb else fb
        keys = sorted(keys + guard_keys, key=lambda k: k['t'])
        # keys in the upright camera frame
        cam_keys = [{**k, 'hands': wf.cam(k['hands']), 'dir': wf.cam(k['dir']), 'spine': wf.cam(k['spine'])} for k in keys]
        syn = interpolate_keys(cam_keys, ts, hh, L_o)
        guard_only = interpolate_keys([{**k, 'hands': wf.cam(k['hands']), 'dir': wf.cam(k['dir']),
                                        'spine': wf.cam(k['spine'])} for k in sorted(guard_keys, key=lambda k: k['t'])],
                                      ts, hh, L_o)

        # ---- vision: the opponent's hands line and stick (fight_stick.py) correct the synthetic ORIENTATION
        real = ip[opp]
        vision, dir_src = None, np.array([''] * len(ts), dtype=object)
        vis = fst.load(take_dir, ctx.get('video'), ctx.get('cal_path')) if self.vision else None
        if vis is not None:
            raw_dir = syn['dir'].copy()
            syn, dir_src, cand, vinfo = fst.fuse(syn, ts, vis, hh, L_o, real['kind'] != 'none', ip[wearer],
                                                  mode=self.stick_mode, rate=fk.RATE, real_dir=real['dir'])
            errs = fst.validate(vis, ts, raw_dir, cand, real, np.isin(real['kind'], ['key', 'interp']))
            for k in ('filtered', 'gauss'):
                errs[f'boundary_jump_{k}'] = vinfo.pop(f'boundary_jump_deg_{k}', [])
            vision = {**vinfo, 'vs_measured': fst.summarize(errs), '_errs': errs}

        # ---- merge: measured where the opponent's sword was seen
        merged = {k: v.copy() for k, v in syn.items()}
        merged['dir_source'] = dir_src
        use_real = real['kind'] != 'none'
        for k in ('p1', 'p2', 'dir', 'spine', 'kind', 'gap'):
            merged[k][use_real] = real[k][use_real]
        merged['dir_source'][use_real] = 'tags'

        # ---- validation against the measured opponent sword
        val = self.validate(ctx, events, acc, syn, guard_only, idx_of, t0)

        # ---- files
        for e in events:
            e.pop('_geo', None)
        summ = {'stops': len(events), 'accepted': len(acc),
                'by_mode': {m: sum(e.get('mode') == m for e in acc) for m in ('opp_attack', 'wearer_attack')},
                'by_confidence': {c: sum(e.get('confidence') == c for e in acc) for c in ('high', 'medium', 'low')},
                'rejected': _count(e['reason'].split(' (')[0] if 'guard unsure' in e.get('reason', '') else
                                   e['reason'].split(' is not')[0] + ' (open guard)' if 'is not a covering' in e.get('reason', '')
                                   else e['reason'] for e in events if not e['accepted']),
                'guards_at_stops': _count(e['guard'] for e in events if e['guard']),
                'opponent_anchor': {'take': base_src, 'xyz': [round(float(v), 3) for v in base]},
                'pose': {'hands_fraction': round(float(np.mean([hands_at(t) is not None for t in ts[::6]])), 3)
                         if pose is not None else 0.0, 'near_scale': round(float(scale), 3),
                         'actions_anchored_on_pose': sum(e.get('anchor') == 'pose' for e in acc)},
                'synthetic_fraction': round(float(np.mean([str(k).startswith('synth') for k in merged['kind']])), 3),
                'measured_fraction': round(float(np.mean(use_real)), 3), 'validation': val,
                'vision': None if vision is None else {k: v for k, v in vision.items() if k != '_errs'}}
        json.dump({'take': os.path.basename(take_dir), 'summary': summ, 'events': events,
                   'params': {k: globals()[k] for k in ('S_WEARER', 'S_OPP', 'WIN', 'DV_MIN', 'STOP_RATIO', 'GUARD_P',
                                                         'FWD_ATTACK', 'ATTACK_V', 'STICK_MODE', 'RIPOSTE_V', 'T_IN', 'THETA_IN', 'OPP_DIST')}
                   | {'COVERED': COVERED}},
                  open(os.path.join(take_dir, 'synth_events.json'), 'w'), indent=1, default=_json)
        with open(os.path.join(take_dir, 'synth_keyframes.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['take', 'key', 't', 'kind', 'action', 'guard', 'hands_x', 'hands_y', 'hands_z', 'p1_x', 'p1_y',
                        'p1_z', 'p2_x', 'p2_y', 'p2_z', 'spine_x', 'spine_y', 'spine_z'])
            for j, k in enumerate(cam_keys):
                p1 = k['hands'] + k['dir'] * hh
                w.writerow([os.path.basename(take_dir), j, round(k['t'] - t0, 4), k['kind'],
                            '' if k['event'] is None else k['event'], k.get('guard', '')] +
                           [round(float(v), 4) for v in (*k['hands'], *p1, *(p1 + k['dir'] * L_o), *k['spine'])])
        review = [{'i': e['i'], 'lines': [f"t={e['t']:.2f}s {e['mode']} -> {e['opening']}",
                                          f"{e['guard']} p={e['guard_p']:.2f}  {e['confidence']}"
                                          + (f"  riposte {e['wearer_riposte_t'] - e['t']:.2f}s" if e['wearer_riposte_t'] else '')]}
                  for e in acc]
        self.results[os.path.basename(take_dir)] = summ
        if vision is not None:
            self.vision_errs[os.path.basename(take_dir)] = vision['_errs']
        return merged, {'summary': summ, 'review': review}

    def validate(self, ctx, events, acc, syn, guard_only, idx_of, t0):
        """Synthetic vs measured opponent sword at the stops where it was measured; detector recall vs measured
        blade contacts."""
        ip, opp, ts = ctx['ip'], ctx['opp'], ctx['ts']
        real = ip[opp]
        rk = np.isin(real['kind'], ['key', 'interp'])
        cmp_ = []
        for e in acc:
            i = e['i']
            near = [j for j in range(max(0, i - 3), min(len(ts), i + 4)) if rk[j]]
            if not near:
                continue
            j = min(near, key=lambda j: abs(j - i))
            row = {'t': e['t'], 'mode': e['mode'], 'confidence': e['confidence'],
                   'real_blade_dist_m': None if np.isnan(ctx['blade']['dist'][j]) else round(float(ctx['blade']['dist'][j]), 3)}
            for name, q in (('synthetic', syn), ('guard_baseline', guard_only)):
                if q['kind'][j] == 'none':
                    continue
                row[name] = {'hilt_err_m': round(float(np.linalg.norm(q['p1'][j] - real['p1'][j])), 3),
                             'tip_err_m': round(float(np.linalg.norm(q['p2'][j] - real['p2'][j])), 3),
                             'angle_err_deg': round(math.degrees(math.acos(np.clip(q['dir'][j] @ real['dir'][j], -1, 1))), 1)}
            cmp_.append(row)
        c = ctx['blade']['contact']
        ci = np.flatnonzero(c)
        groups = [i for n, i in enumerate(ci) if n == 0 or ts[i] - ts[ci[n - 1]] > 0.3]
        found_any = sum(any(abs(ts[i] - t0 - e['t']) <= 0.12 for e in events) for i in groups)
        found_acc = sum(any(abs(ts[i] - t0 - e['t']) <= 0.12 for e in acc) for i in groups)
        # chance level: the same +-0.12 s test at every tracked wearer frame >= 0.3 s away from a measured contact
        s = ctx['swords'][ctx['wearer']]
        seen, _ = fk.seen_mask(s)
        tw = s['t'][seen] - t0
        tw = tw[[all(abs(x - (ts[i] - t0)) > 0.3 for i in groups) for x in tw]]
        et = np.array([e['t'] for e in events])
        hit = (np.abs(tw[:, None] - et[None]) <= 0.12).any(1) if len(et) and len(tw) else np.zeros(len(tw), bool)
        return {'compared': cmp_, 'measured_contacts': len(groups), 'contacts_with_a_stop': int(found_any),
                'contacts_with_an_action': int(found_acc), 'chance_frames': int(len(tw)), 'chance_hits': int(hit.sum()),
                'tracked_s': round(float(seen.sum()) / 119.0, 1)}                          # camera frames ~119 fps


def _count(it):
    out = {}
    for x in it:
        out[x] = out.get(x, 0) + 1
    return out


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def pooled_validation(results):
    rows = [r for s in results.values() for r in s['validation']['compared']]
    out = {'stops_compared': len(rows)}
    for name in ('synthetic', 'guard_baseline'):
        xs = [r[name] for r in rows if name in r]
        if xs:
            out[name] = {k: round(float(np.median([x[k] for x in xs])), 3) for k in xs[0]} | {'n': len(xs)}
    near = [r['real_blade_dist_m'] for r in rows if r['real_blade_dist_m'] is not None]
    out['measured_blades_within_10cm_at_actions'] = f'{sum(d < 0.10 for d in near)}/{len(near)}'
    for k in ('measured_contacts', 'contacts_with_a_stop', 'contacts_with_an_action'):
        out[k] = sum(s['validation'][k] for s in results.values())
    n = sum(s['validation'].get('chance_frames', 0) for s in results.values())
    if n and out['measured_contacts']:
        out['contact_recall'] = round(out['contacts_with_a_stop'] / out['measured_contacts'], 3)
        out['chance_recall'] = round(sum(s['validation']['chance_hits'] for s in results.values()) / n, 3)
    out['stops'] = sum(s['stops'] for s in results.values())
    ts_ = sum(s['validation'].get('tracked_s', 0) for s in results.values())
    if ts_:
        out['stops_per_tracked_s'] = round(out['stops'] / ts_, 2)
    out['accepted'] = sum(s['accepted'] for s in results.values())
    return out


def hand_pairs(take_dir):
    """(observed hands, tag-measured opponent hilt) at the same time (<= 30 ms), camera frame."""
    P = fp.load_pose(take_dir)
    if P is None or not os.path.exists(os.path.join(take_dir, 'poses.csv')):
        return np.zeros((0, 3)), np.zeros((0, 3))
    sw = fk.load_take(take_dir)
    names = sorted(sw)
    if len(names) < 2:
        return np.zeros((0, 3)), np.zeros((0, 3))
    d1 = {n: np.median(np.linalg.norm(sw[n]['p1'][fk.seen_mask(sw[n])[0]], axis=1)) if fk.seen_mask(sw[n])[0].any()
          else np.inf for n in names}
    o = sw[max(names, key=lambda n: d1[n] if np.isfinite(d1[n]) else 1e9)]       # the opponent = farther hilt
    m, _ = fk.seen_mask(o)
    H, R = [], []
    for t, h in zip(P['t'], P['hands']):
        if not np.isfinite(h[0]):
            continue
        j = np.flatnonzero(m & (np.abs(o['t'] - t) < 0.03))
        if len(j):
            H.append(h)
            R.append(o['p1'][j[0]])
    return np.array(H).reshape(-1, 3), np.array(R).reshape(-1, 3)


def hand_scales(take_dirs):
    """Per take: the range scale of the observed hands fitted on the OTHER takes' (hands, tag hilt) pairs
    (leave-one-take-out), + the cross-validated errors."""
    pairs = {os.path.basename(d): hand_pairs(d) for d in take_dirs}
    ratio = {k: np.linalg.norm(R, axis=1) / np.linalg.norm(H, axis=1) for k, (H, R) in pairs.items() if len(H)}
    out, rep_ = {}, {'pairs': {k: int(len(v)) for k, v in ratio.items()}}
    e0, e1 = [], []
    for k in pairs:
        others = [ratio[o] for o in ratio if o != k]
        out[k] = float(np.median(np.concatenate(others))) if others else 1.0
        H, R = pairs[k]
        if len(H):
            e0 += list(np.linalg.norm(H - R, axis=1))
            e1 += list(np.linalg.norm(H * out[k] - R, axis=1))
    rep_['scale_per_take'] = {k: round(v, 3) for k, v in out.items()}
    if e0:
        rep_['hands_vs_tag_hilt_m'] = {'raw_median': round(float(np.median(e0)), 3),
                                       'scaled_median_loto': round(float(np.median(e1)), 3),
                                       'scaled_p75_loto': round(float(np.percentile(e1, 75)), 3), 'n': len(e0)}
    return out, rep_


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fights', help='data/fights/<dataset> (tracked by analysis/fight_track.py)')
    ap.add_argument('--dataset', help='the raw-take dataset (default: data/datasets/<same name>)')
    ap.add_argument('--guards', default=GUARDS_DS, help='the guards dataset the guard SVM is trained on')
    ap.add_argument('--takes', help='comma list of take ids (or suffixes)')
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--no-gate', action='store_true', help='synthesise at every stop (ignore the covered-guard rule)')
    ap.add_argument('--no-pose', action='store_true', help="ignore opponent_pose.csv (the opponent's observed hands)")
    ap.add_argument('--no-vision', action='store_true', help='no orientation from the hands line / stick (fight_stick.py)')
    ap.add_argument('--stick-mode', choices=('plane', 'ray'), help=f'vision fusion mode (default {STICK_MODE})')
    ap.add_argument('--calib', help="stereo calibration (default: the dataset's calibration/stereo.json; for the 11-29 takes use calibration/stereo.json - the dataset ships the other camera unit's)")
    a = ap.parse_args()
    fights = os.path.abspath(a.fights)
    ds = os.path.abspath(a.dataset or os.path.join(ROOT, 'data', 'datasets', os.path.basename(fights)))
    scales, pose_rep = hand_scales(fk.take_dirs(fights, a.takes)) if not a.no_pose else ({}, {})
    syn = Synth(guard_svm(a.guards), gate=not a.no_gate, hand_scale=scales, use_pose=not a.no_pose,
                vision=not a.no_vision, stick_mode=a.stick_mode)
    fk.run(fights, ds, a.takes, render=not a.no_render, synth=syn, suffix='_synth', summary_keys=('synthetic_fraction',),
           calib=a.calib)
    val = pooled_validation(syn.results)
    if syn.vision_errs:
        pooled = {}
        for errs in syn.vision_errs.values():
            for k, v in errs.items():
                pooled.setdefault(k, []).extend(v)
        val['vision_vs_measured'] = fst.summarize(pooled)
        val['vision_steps'] = {k: sum((r.get('vision') or {}).get(k, 0) for r in syn.results.values())
                               for k in ('steps_stick', 'steps_hands_line', 'steps_synthetic',
                                         'stick_rejected_as_wearer_sword')}
    val['pose_hands'] = pose_rep
    val['per_take'] = {k: {kk: v[kk] for kk in ('stops', 'accepted', 'by_mode', 'by_confidence', 'rejected',
                                               'guards_at_stops', 'opponent_anchor', 'synthetic_fraction',
                                               'measured_fraction', 'vision')} for k, v in syn.results.items()}
    json.dump(val, open(os.path.join(fights, 'synth_validation.json'), 'w'), indent=1, default=_json)
    print(json.dumps({k: v for k, v in val.items() if k != 'per_take'}, indent=1, default=_json))


if __name__ == '__main__':
    main()
