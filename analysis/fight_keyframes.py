#!/usr/bin/env python3
"""Two-sword sparring takes -> animation keyframes, interpolated trajectories, an interaction dataset for imitation
learning, hit / win-loss labels and a MuJoCo rendering (pass 2; pass 1 = analysis/fight_track.py).

    python analysis/fight_keyframes.py data/fights/shinai_takes_20261129 [--takes 133136] [--no-render]

Per take (data/fights/<dataset>/<take>/, from poses.csv):

1. KEYFRAMES (keyframes.csv) - only where the sword can actually be seen: frames with a decoded cube (`measured`),
   a valid pose and a plausible blade length (+-8 cm of the sword's median). Consecutive seen frames form a
   SEGMENT (a new one starts after a gap > SEG_GAP). Inside a segment, the poses are thinned like animation
   keys: Ramer-Douglas-Peucker on (hilt, tip) against time keeps a frame only where linear interpolation
   between its neighbours would miss by more than KEY_TOL (1.5 cm); the first and last seen frame of every
   segment are always keys (kind start / end).
2. INTERPOLATION (resampled at RATE = 60 Hz): between two keys the hilt is interpolated linearly, the blade
   direction by slerp (constant-speed rotation) with linearly interpolated length, and the spine (edge) by
   normalised lerp. Across a gap between segments it is bridged the same way only if the gap is <= BRIDGE
   (0.35 s), flagged `bridge`; longer gaps = not visible (empty).
3. BODIES: the camera is worn by one fencer (the WEARER, head at the origin of the upright camera frame); the
   other is the OPPONENT, placed from the YOLO pose where analysis/fight_pose.py saw the person (head, shoulders,
   hips; body_source 'pose'), else as follows. Who holds which sword = the sword whose hilt is
   nearer the camera. Each person = a head sphere + a torso capsule; the opponent's is placed 0.35 m behind
   their hands (along the camera->hands direction, smoothed over 2 s) at the wearer's own height.
4. HITS / WIN-LOSS: a hit = the striker's blade (its outer 65 %) reaches the other person's head or torso
   (within HIT_MARGIN of the surface) at > MIN_HIT_SPEED, with no blade-blade contact in the 0.2 s before
   (a parry). One hit per striker per 1 s. `confidence` high = the striker's blade was keyed / interpolated (not
   bridged) and the target body is the wearer or the opponent placed from their hands seen within 1 s; low =
   the opponent's body was only held / defaulted (their sword not seen). Scores count high-confidence hits only
   (score_incl_low_confidence counts all). The person HIT loses (sword_2's fencer hit -> sword_2 lost, sword_1
   won the exchange); hits by both within 0.15 s = aiuchi (draw). Heuristic labels: review_hits.jpg shows
   each one on the footage.
5. INTERACTION DATASET (trajectory.csv, 60 Hz, one row per time step): for both swords the pose (hilt, tip,
   unit direction, spine), velocities, visibility kind (key / interp / bridge / none), the two bodies, the
   blade-blade closest distance + contact, each tip's distance to the other's body, the hit event, exchange id
   and outcome, and ACTION columns = each sword's hilt/tip displacement to the next step (behaviour cloning:
   obs = both swords + bodies at t, action = own displacement t -> t+dt).
6. RENDER (mujoco.mp4): the camera footage with the keyframed / interpolated swords drawn on it | MuJoCo
   (both swords from the keyframes + interpolation, both bodies, hit flashes, tip trail of keys, score).

All coordinates: the WEARER's upright camera frame (metres; x right, y forward/away, z up - it moves with the
wearer's head). Dataset-level files: data/fights/<dataset>/{keyframes_all.csv, fight_dataset.csv, summary.json}.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from shinai.recording import segment_closest  # noqa: E402

RATE = 60.0                 # Hz, interpolated timeline
SEG_GAP = 0.10              # s without a seen frame -> a new segment
KEY_TOL = 0.015             # m, keyframe thinning tolerance
BRIDGE = 0.35               # s, longest gap bridged by interpolation
WEARER_HANDS = True         # fill the wearer's gaps from the wearer's own hands (fight_wearer_hands.py), if detected
LEN_TOL = 0.08              # m, blade length plausibility
HIT_MARGIN = 0.03           # m from the body surface
MIN_HIT_SPEED = 1.0         # m/s of the blade at the closest point
PARRY_WINDOW = 0.20         # s of blade contact before -> not a hit
CONTACT_M = 0.04            # m, blade-blade contact
HIT_DEBOUNCE = 1.0          # s per striker
AIUCHI = 0.15               # s, simultaneous hits
HEAD_R, TORSO_R = 0.11, 0.17
WEARER = {'head': np.array([0.0, -0.10, 0.0]), 'torso_top': np.array([0.0, -0.12, -0.25]),
          'torso_bot': np.array([0.0, -0.12, -0.75])}
OPP_BEHIND_HANDS = 0.35


# ---------------------------------------------------------------------------------------------------- loading
def load_take(take_dir):
    rows = list(csv.DictReader(open(os.path.join(take_dir, 'poses.csv'))))
    swords = {}
    for name in sorted({r['sword'] for r in rows}):
        rs = [r for r in rows if r['sword'] == name]
        f = lambda k: np.array([float(r[k]) for r in rs])                        # noqa: E731
        v3 = lambda k: np.stack([f(k + '_x'), f(k + '_y'), f(k + '_z')], 1)     # noqa: E731
        t = np.array([float(r['cap_t']) if r['cap_t'] else np.nan for r in rs])
        if np.isnan(t).any():                                                    # no capture times: frame / fps
            t = f('frame') / 119.0
        swords[name] = {'frame': f('frame').astype(int), 't': t, 'valid': f('valid') > 0,
                        'measured': f('measured') > 0, 'source': [r['source'] for r in rs], 'n_tags': f('n_tags'),
                        'p1': v3('p1'), 'p2': v3('p2'), 'spine': v3('spine'), 'side': rs[0]['side']}
    return swords


# ---------------------------------------------------------------------------------------------------- keyframes
def rdp_keep(t, X, tol):
    """Indices kept by Ramer-Douglas-Peucker on X(t) (time as the parameter: error = vs linear interpolation)."""
    keep = np.zeros(len(t), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(t) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        u = ((t[a + 1:b] - t[a]) / max(t[b] - t[a], 1e-9))[:, None]
        lin = X[a] + (X[b] - X[a]) * u
        err = np.linalg.norm((X[a + 1:b] - lin).reshape(b - a - 1, -1, 3), axis=2).max(1)
        i = int(np.argmax(err))
        if err[i] > tol:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.flatnonzero(keep)


def seen_mask(s):
    """Frames where the sword was actually seen: a decoded cube, a valid pose and a plausible blade length.
    Returns (mask, median blade length)."""
    L = np.linalg.norm(s['p2'] - s['p1'], axis=1)
    seen = s['measured'] & s['valid'] & np.array([q not in ('ghost', 'lost') for q in s['source']])
    med = np.median(L[seen]) if seen.any() else np.nan
    seen &= np.abs(L - med) < LEN_TOL
    return seen, med


def keyframes(s):
    seen, med = seen_mask(s)
    idx = np.flatnonzero(seen)
    keys, seg = [], 0
    if len(idx) == 0:
        return keys, med
    breaks = np.flatnonzero(np.diff(s['t'][idx]) > SEG_GAP) + 1
    for part in np.split(idx, breaks):
        if len(part) < 2:                                       # a single seen frame: too little to key from
            continue
        X = np.concatenate([s['p1'][part], s['p2'][part]], 1)
        kept = part[rdp_keep(s['t'][part], X, KEY_TOL)]
        for j, i in enumerate(kept):
            kind = 'start' if j == 0 else ('end' if j == len(kept) - 1 else 'key')
            keys.append({'i': int(i), 'segment': seg, 'kind': kind})
        seg += 1
    return keys, med


# ---------------------------------------------------------------------------------------------------- interpolation
def slerp(a, b, u):
    d = np.clip(np.sum(a * b, 1), -1, 1)
    om = np.arccos(d)[:, None]
    so = np.sin(om)
    small = so[:, 0] < 1e-6
    out = np.where(small[:, None], a + (b - a) * u, (np.sin((1 - u) * om) * a + np.sin(u * om) * b) / np.where(small[:, None], 1, so))
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def interpolate(s, keys, ts):
    """Interpolated pose of one sword at times ts. Returns dict of arrays + kind per sample."""
    n = len(ts)
    out = {'p1': np.full((n, 3), np.nan), 'p2': np.full((n, 3), np.nan), 'dir': np.full((n, 3), np.nan),
           'spine': np.full((n, 3), np.nan), 'kind': np.array(['none'] * n, dtype=object),
           'gap': np.full(n, np.nan)}
    if len(keys) < 2:
        return out
    ki = np.array([k['i'] for k in keys])
    kseg = np.array([k['segment'] for k in keys])
    kt = s['t'][ki]
    P1, P2 = s['p1'][ki], s['p2'][ki]
    D = unit(P2 - P1)
    Lk = np.linalg.norm(P2 - P1, axis=1)
    SP = unit(s['spine'][ki] - D * np.sum(s['spine'][ki] * D, 1, keepdims=True))
    j = np.searchsorted(kt, ts, side='right') - 1
    ok = (j >= 0) & (j < len(kt) - 1)
    j = np.clip(j, 0, len(kt) - 2)
    gap = kt[j + 1] - kt[j]
    same = kseg[j] == kseg[j + 1]
    ok &= same | (gap <= BRIDGE)
    u = np.clip((ts - kt[j]) / np.maximum(gap, 1e-9), 0, 1)[:, None]
    p1 = P1[j] + (P1[j + 1] - P1[j]) * u
    d = slerp(D[j], D[j + 1], u)
    L = Lk[j] + (Lk[j + 1] - Lk[j]) * u[:, 0]
    sp = SP[j] + (SP[j + 1] - SP[j]) * u
    sp = unit(sp - d * np.sum(sp * d, 1, keepdims=True))
    p2 = p1 + d * L[:, None]
    half = 0.5 / RATE
    near_key = (np.abs(ts - kt[j]) <= half) | (np.abs(ts - kt[j + 1]) <= half)
    kind = np.where(same, np.where(near_key, 'key', 'interp'), 'bridge').astype(object)
    for k_, v in (('p1', p1), ('p2', p2), ('dir', d), ('spine', sp)):
        out[k_][ok] = v[ok]
    out['kind'][ok] = kind[ok]
    out['gap'][ok] = gap[ok]
    return out


# ---------------------------------------------------------------------------------------------------- bodies, hits
def seg_point_dist(a, b, p):
    ab = b - a
    u = np.clip(np.sum((p - a) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-12), 0, 1)
    return np.linalg.norm(a + ab * u[..., None] - p, axis=-1)


def blade_body_dist(p1, p2, body, s0=0.35):
    """Min distance (to the surface) from the blade's outer part to a body (head sphere, torso capsule), + where."""
    a = p1 + (p2 - p1) * s0
    best = (np.inf, None, None)
    for t in np.linspace(0, 1, 9):                       # sample the outer blade
        q = a + (p2 - a) * t
        dh = np.linalg.norm(q - body['head']) - HEAD_R
        dt_ = seg_point_dist(body['torso_top'], body['torso_bot'], q) - TORSO_R
        for d, part in ((dh, 'head'), (dt_, 'torso')):
            if d < best[0]:
                best = (float(d), part, s0 + (1 - s0) * t)
    return best


def rolling_median(x, t, win):
    out = np.full_like(x, np.nan)
    ok = ~np.isnan(x[:, 0])
    tt, xx = t[ok], x[ok]
    if not len(tt):
        return out, np.zeros(len(t), bool)
    lo = np.searchsorted(tt, t - win / 2)
    hi = np.searchsorted(tt, t + win / 2)
    has = hi > lo
    for i in range(len(t)):
        if hi[i] > lo[i]:
            out[i] = np.median(xx[lo[i]:hi[i]], 0)
    # hold the nearest estimate where none is in the window
    last = None
    for i in range(len(t)):
        if np.isnan(out[i, 0]):
            if last is not None:
                out[i] = last
        else:
            last = out[i]
    first = next((o for o in out if not np.isnan(o[0])), None)
    for i in range(len(t)):
        if np.isnan(out[i, 0]):
            out[i] = first
        else:
            break
    return out, has


def pose_body(pose, ts, smooth=0.3, gap=0.15):
    """The opponent's body per time step from analysis/fight_pose.py (YOLO keypoints): head, shoulder and hip
    midpoints (rolling median over `smooth` s), or None where no person was seen within `gap` s."""
    out = [None] * len(ts)
    if pose is None:
        return out
    parts = {}
    for k in ('head', 'shoulders', 'hips'):
        parts[k], _ = rolling_median(pose['shoulders' if k == 'head' and not np.isfinite(pose['head'][:, 0]).any()
                                          else k], pose['t'], smooth)
    seen = np.isfinite(pose['shoulders'][:, 0])
    pt = pose['t'][seen]
    if not len(pt):
        return out
    for i, t in enumerate(ts):
        j = int(np.searchsorted(pt, t))
        near = [x for x in (j - 1, j) if 0 <= x < len(pt)]
        jj = min(near, key=lambda x: abs(pt[x] - t))
        if abs(pt[jj] - t) > gap:
            continue
        k = np.flatnonzero(seen)[jj]
        sh, hp, hd = parts['shoulders'][k], parts['hips'][k], parts['head'][k]
        if not np.isfinite(sh[0]):
            continue
        top = sh.copy()
        bot = hp if np.isfinite(hp[0]) else sh - [0, 0, 0.5]
        head = hd if np.isfinite(hd[0]) else sh + [0, 0, 0.25]
        out[i] = {'head': head, 'torso_top': top, 'torso_bot': bot, 'source': 'pose'}
    return out


def opponent_bodies(ip_opp, ts, handle_half, pose=None):
    """The opponent's head + torso per step: from the YOLO pose where a person was seen (source 'pose'), else
    behind the sword's hands (source 'hands' / 'held' / 'default')."""
    from_pose = pose_body(pose, ts)
    hands = ip_opp['p1'] - ip_opp['dir'] * handle_half
    hor = hands.copy()
    hor[:, 2] = 0
    away = unit(hor)
    chest_xy = hands + away * OPP_BEHIND_HANDS
    c, has = rolling_median(chest_xy, ts, 2.0)
    bodies = []
    for i in range(len(ts)):
        if from_pose[i] is not None:
            bodies.append(from_pose[i])
            continue
        known = not np.isnan(c[i, 0])
        x, y = (c[i, 0], c[i, 1]) if known else (0.0, 1.6)
        bodies.append({'head': np.array([x, y, 0.0]), 'torso_top': np.array([x, y, -0.25]),
                       'torso_bot': np.array([x, y, -0.75]),
                       'source': 'hands' if has[i] else ('held' if known else 'default')})
    return bodies


def detect_hits(ts, ip, roles, bodies, blade):
    """bodies[person_role][i]; ip[sword]; roles: sword -> 'wearer' | 'opponent'. Returns hit events."""
    names = sorted(ip)
    by_role = {roles[n]: n for n in names}
    hits, last = [], {n: -1e9 for n in names}
    vel = {n: np.gradient(np.nan_to_num(ip[n]['p2']), ts, axis=0) for n in names}
    vel1 = {n: np.gradient(np.nan_to_num(ip[n]['p1']), ts, axis=0) for n in names}
    contact_t = ts[blade['contact']]
    inside = {n: False for n in names}
    for i, t in enumerate(ts):
        for n in names:
            other = by_role['opponent' if roles[n] == 'wearer' else 'wearer']
            if ip[n]['kind'][i] == 'none':
                inside[n] = False
                continue
            d, part, s = blade_body_dist(ip[n]['p1'][i], ip[n]['p2'][i], bodies[roles[other]][i])
            entered = d <= HIT_MARGIN and not inside[n]          # only the moment the blade ARRIVES counts
            inside[n] = d <= HIT_MARGIN
            if not entered or t - last[n] < HIT_DEBOUNCE:
                continue
            v = vel1[n][i] * (1 - s) + vel[n][i] * s
            speed = float(np.linalg.norm(v))
            if speed < MIN_HIT_SPEED:
                continue
            k = np.searchsorted(contact_t, t)
            parried = k > 0 and t - contact_t[k - 1] <= PARRY_WINDOW
            if parried:
                continue
            last[n] = t
            body_src = bodies[roles[other]][i].get('source', 'wearer')
            conf = 'high' if ip[n]['kind'][i] in ('key', 'interp') and body_src in ('wearer', 'hands', 'pose') else 'low'
            hits.append({'t': round(float(t), 4), 'i': i, 'striker': n, 'hit_sword': other, 'loser': other,
                         'winner': n, 'part': part, 'blade_s': round(s, 2), 'speed_mps': round(speed, 2),
                         'distance_m': round(d, 3), 'striker_kind': ip[n]['kind'][i], 'body_source': body_src,
                         'confidence': conf})
    # aiuchi: both hit within AIUCHI s
    for h in hits:
        for g in hits:
            if g is not h and g['striker'] != h['striker'] and abs(g['t'] - h['t']) <= AIUCHI:
                h['aiuchi'] = True
    return hits


def compute_blade(ip, names, nT):
    """Blade-blade closest distance, where on each blade, and contact, per time step (both swords present)."""
    blade = {'dist': np.full(nT, np.nan), 's_a': np.full(nT, np.nan), 's_b': np.full(nT, np.nan),
             'contact': np.zeros(nT, bool)}
    if len(names) == 2:
        a, b = names
        for i in range(nT):
            if ip[a]['kind'][i] != 'none' and ip[b]['kind'][i] != 'none':
                d, s_, u_, _, _ = segment_closest(ip[a]['p1'][i], ip[a]['p2'][i], ip[b]['p1'][i], ip[b]['p2'][i])
                blade['dist'][i], blade['s_a'][i], blade['s_b'][i] = d, s_, u_
                blade['contact'][i] = d < CONTACT_M
    return blade


# ---------------------------------------------------------------------------------------------------- per take
def process_take(take_dir, render=True, video=None, cal_path=None, synth=None, suffix=''):
    """synth: optional callable(ctx) -> (opponent interpolation dict, extra dict) that replaces the opponent sword
    (analysis/fight_synth.py). Hits / exchanges / scores always come from the MEASURED swords; the replaced sword
    only changes the pose, blade-distance and action columns. suffix: output names (trajectory<suffix>.csv, ...)."""
    from shinai.model import Model
    swords = load_take(take_dir)
    names = sorted(swords)
    model = {s.name: s for s in Model().swords}
    keys, med_len = {}, {}
    for n in names:
        keys[n], med_len[n] = keyframes(swords[n])
    t0 = min(swords[n]['t'][0] for n in names)
    t1 = max(swords[n]['t'][-1] for n in names)
    ts = np.arange(t0, t1, 1 / RATE)
    ip = {n: interpolate(swords[n], keys[n], ts) for n in names}

    # roles: the wearer's hilt is nearer the camera
    dist = {}
    for n in names:
        ki = [k['i'] for k in keys[n]]
        dist[n] = float(np.median(np.linalg.norm(swords[n]['p1'][ki], axis=1))) if ki else np.inf
    wearer = min(names, key=lambda n: dist[n])
    roles = {n: 'wearer' if n == wearer else 'opponent' for n in names}
    opp = next(n for n in names if n != wearer) if len(names) > 1 else None

    # the wearer's gaps: the wearer's own HANDS (fight_wearer_hands.py) and BLADE seen in stereo
    # (fight_wearer_blade.py), each weighted against the bridge / each other by its measured hold-out error; then
    # MOMENTUM: a constant-velocity Kalman + RTS smoother over the wearer's hilt so the velocity carries across
    # the hand-offs. kinds 'hands' / 'blade'
    wh_info = wb_info = mo_info = None
    if WEARER_HANDS and video and cal_path:
        import fight_wearer_hands as fwh
        import fight_wearer_blade as fwb
        fights_dir = os.path.dirname(os.path.normpath(take_dir))
        wa = fwh.load_assess(fights_dir)
        iw = ip[wearer]
        meas_w = np.isin(iw['kind'], ['key', 'interp'])
        tau_w = fwh.tau_to_measured(meas_w)
        sig = np.full(len(ts), np.inf)
        cue = np.zeros(len(ts), bool)                    # steps with an observation of the wearer's own (hands / blade)
        if wa is not None:
            br = iw['kind'] == 'bridge'
            sig[br] = [fwh._sig(wa['table'], 'bridge', t) for t in tau_w[br]]
        if wa is not None and os.path.exists(os.path.join(take_dir, 'wearer_hands.csv')):
            import cv2
            vcap = cv2.VideoCapture(video)
            eye_w = int(vcap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
            vcap.release()
            steps = fwh.per_step(fwh.load(take_dir, cal_path, eye_w), ts)
            iw, hsrc, wh_info = fwh.fill(iw, ts, steps, wa['grip'], wa['table'], BRIDGE)
            s_h = fwh._sig(wa['table'], 'hands_gated', 1.0)
            sig[hsrc == 'hands'] = s_h
            cue |= hsrc != ''
            hb = hsrc == 'bridge+hands'
            sig[hb] = 1 / np.sqrt(1 / s_h ** 2 + 1 / sig[hb] ** 2)
            wh_info['fraction'] = round(wh_info['steps_hands'] / max(len(ts), 1), 3)
        Pb, Db = fwb.per_step(fights_dir, os.path.basename(os.path.normpath(take_dir)), len(ts))
        if np.isfinite(Pb).any():
            iw, n_new, n_fused, sig = fwh.fill_cue(iw, ts, Pb, Db, fwb.sigma_fn(fights_dir), 'blade', sig)
            cue |= np.isfinite(Pb).all(1) & ~meas_w
            wb_info = {'steps_new': n_new, 'steps_fused': n_fused, 'fraction': round(n_new / max(len(ts), 1), 3)}
        iw, mo_info = fwh.momentum(iw, ts, sig, cue)
        ip = dict(ip)
        ip[wearer] = iw
    bodies = {'wearer': [WEARER] * len(ts)}
    if opp:
        import fight_pose
        bodies['opponent'] = opponent_bodies(ip[opp], ts, model[opp].base_cube / 2 + model[opp].handle / 2,
                                             pose=fight_pose.load_pose(take_dir))

    # blade-blade interaction
    nT = len(ts)
    blade = compute_blade(ip, names, nT)
    hits = detect_hits(ts, ip, roles, bodies, blade) if opp else []
    extra = {}
    if synth is not None and opp:
        ctx = {'take_dir': take_dir, 'swords': swords, 'keys': keys, 'med_len': med_len, 'ts': ts, 't0': t0,
               'ip': ip, 'roles': roles, 'wearer': wearer, 'opp': opp, 'bodies': bodies, 'blade': blade,
               'hits': hits, 'model': model, 'video': video, 'cal_path': cal_path}
        ip_opp, extra = synth(ctx)
        ip = dict(ip)
        ip[opp] = ip_opp
        blade = compute_blade(ip, names, nT)

    # exchanges: split at each hit (+ 0.5 s follow-through); outcome = the hit's winner
    ex_id = np.zeros(nT, int)
    ex_out = np.array([''] * nT, dtype=object)
    bounds = [0] + [min(h['i'] + int(0.5 * RATE), nT) for h in hits] + [nT]
    exchanges = []
    for e, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        ex_id[lo:hi] = e
        h = hits[e] if e < len(hits) else None
        res = (('draw (aiuchi)' if h.get('aiuchi') else f"{h['winner']} won") +
               ('' if h['confidence'] == 'high' else ' (low confidence)')) if h else 'no hit'
        ex_out[lo:hi] = res
        exchanges.append({'exchange': e, 't_start': round(float(ts[lo]) if lo < nT else float(ts[-1]), 3),
                          't_end': round(float(ts[hi - 1]) if hi > 0 else 0.0, 3), 'outcome': res,
                          'winner': h['winner'] if h and not h.get('aiuchi') else None,
                          'loser': h['loser'] if h and not h.get('aiuchi') else None})
    score = {n: sum(1 for h in hits if h['winner'] == n and not h.get('aiuchi') and h['confidence'] == 'high')
             for n in names}
    score_all = {n: sum(1 for h in hits if h['winner'] == n and not h.get('aiuchi')) for n in names}
    hi_hits = [h for h in hits if h['confidence'] == 'high']
    take_winner = (max(score, key=score.get) if len(set(score.values())) > 1 else 'draw') if hi_hits else \
        ('no confident hits' if hits else 'no hits')

    take = os.path.basename(take_dir)
    # ---- keyframes.csv (measured swords only; the synthetic pass writes its own synth_keyframes.csv)
    with open(os.devnull if suffix else os.path.join(take_dir, 'keyframes.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['take', 'sword', 'holder', 'key', 'segment', 'kind', 'frame', 't',
                    'p1_x', 'p1_y', 'p1_z', 'p2_x', 'p2_y', 'p2_z', 'spine_x', 'spine_y', 'spine_z',
                    'source', 'n_tags', 'interp', 'blade_len_m'])
        for n in names:
            s = swords[n]
            for j, k in enumerate(keys[n]):
                i = k['i']
                nxt = keys[n][j + 1] if j + 1 < len(keys[n]) else None
                interp = 'linear' if nxt and nxt['segment'] == k['segment'] else \
                    ('bridge' if nxt and s['t'][nxt['i']] - s['t'][i] <= BRIDGE else 'hold_out')
                w.writerow([take, n, roles[n], j, k['segment'], k['kind'], int(s['frame'][i]),
                            round(float(s['t'][i] - t0), 5)] + [round(float(v), 5) for v in s['p1'][i]] +
                           [round(float(v), 5) for v in s['p2'][i]] + [round(float(v), 4) for v in s['spine'][i]] +
                           [s['source'][i], int(s['n_tags'][i]), interp,
                            round(float(np.linalg.norm(s['p2'][i] - s['p1'][i])), 4)])

    # ---- trajectory.csv (interaction dataset rows)
    hit_at = {h['i']: h for h in hits}
    cols = ['take', 't', 'exchange', 'outcome']
    for n in names:
        cols += [f'{n}_{c}' for c in ('holder', 'kind', 'p1_x', 'p1_y', 'p1_z', 'p2_x', 'p2_y', 'p2_z', 'dir_x', 'dir_y',
                                      'dir_z', 'spine_x', 'spine_y', 'spine_z', 'v1_x', 'v1_y', 'v1_z', 'v2_x', 'v2_y',
                                      'v2_z', 'tip_to_other_body_m', 'act_dp1_x', 'act_dp1_y', 'act_dp1_z',
                                      'act_dp2_x', 'act_dp2_y', 'act_dp2_z')]
    for r in ('wearer', 'opponent'):
        cols += [f'{r}_head_x', f'{r}_head_y', f'{r}_head_z', f'{r}_torso_x', f'{r}_torso_y', f'{r}_body_source']
    cols += ['blade_dist_m', 'blade_s_' + names[0], 'blade_s_' + (names[1] if len(names) > 1 else ''), 'contact',
             'hit_striker', 'hit_sword', 'hit_part', 'hit_speed_mps', 'hit_confidence']
    src_names = names if synth is not None else []                 # fight_synth.py: where the direction came from
    cols += [f'{n}_dir_source' for n in src_names]
    vel = {n: (np.gradient(ip[n]['p1'], ts, axis=0), np.gradient(ip[n]['p2'], ts, axis=0)) for n in names}
    rows_out = []
    for i in range(nT):
        row = [take, round(float(ts[i] - t0), 4), int(ex_id[i]), ex_out[i]]
        for n in names:
            q = ip[n]
            vis = q['kind'][i] != 'none'
            other = next((m for m in names if m != n), None)
            tip_body = ''
            if vis and other:
                b = bodies[roles[other]][i]
                tip_body = round(min(np.linalg.norm(q['p2'][i] - b['head']) - HEAD_R,
                                     seg_point_dist(b['torso_top'], b['torso_bot'], q['p2'][i]) - TORSO_R), 4)
            act = ['' if not vis or i + 1 >= nT or q['kind'][i + 1] == 'none' else
                   round(float(q[p][i + 1][c] - q[p][i][c]), 5) for p in ('p1', 'p2') for c in range(3)]
            fmt = lambda v, d=5: '' if not vis or np.isnan(v) else round(float(v), d)   # noqa: E731
            row += [roles[n], q['kind'][i]] + [fmt(v) for v in q['p1'][i]] + [fmt(v) for v in q['p2'][i]] + \
                   [fmt(v, 4) for v in q['dir'][i]] + [fmt(v, 4) for v in q['spine'][i]] + \
                   [fmt(v, 3) for v in vel[n][0][i]] + [fmt(v, 3) for v in vel[n][1][i]] + [tip_body] + act
        for r in ('wearer', 'opponent'):
            b = bodies.get(r, bodies['wearer'])[i]
            row += [round(float(v), 3) for v in b['head']] + [round(float(b['torso_top'][0]), 3),
                                                              round(float(b['torso_top'][1]), 3),
                                                              b.get('source', 'wearer')]
        bd = blade['dist'][i]
        h = hit_at.get(i)
        row += ['' if np.isnan(bd) else round(float(bd), 4),
                '' if np.isnan(blade['s_a'][i]) else round(float(blade['s_a'][i]), 3),
                '' if np.isnan(blade['s_b'][i]) else round(float(blade['s_b'][i]), 3), int(blade['contact'][i]),
                h['striker'] if h else '', h['hit_sword'] if h else '', h['part'] if h else '',
                h['speed_mps'] if h else '', h['confidence'] if h else '']
        row += [ip[n]['dir_source'][i] if 'dir_source' in ip[n] else ('tags' if ip[n]['kind'][i] != 'none' else '')
                for n in src_names]
        rows_out.append(row)
    with open(os.path.join(take_dir, f'trajectory{suffix}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows_out)

    vis_frac = {n: round(float(np.mean(ip[n]['kind'] != 'none')), 3) for n in names}
    synth_frac = {n: round(float(np.mean([str(k).startswith('synth') for k in ip[n]['kind']])), 3) for n in names}
    key_frac = {n: round(float(np.mean(np.isin(ip[n]['kind'], ['key', 'interp']))), 3) for n in names}
    seen_frames = {n: int((swords[n]['measured'] & swords[n]['valid']).sum()) for n in names}
    ev = {'take': take, 'duration_s': round(float(t1 - t0), 2), 'rate_hz': RATE, 'roles': roles,
          'hilt_distance_m': {n: round(v, 3) for n, v in dist.items()}, 'blade_len_m': {n: round(float(v), 3) for n, v in med_len.items()},
          'seen_frames': seen_frames, 'frames': {n: len(swords[n]['t']) for n in names},
          'keyframes': {n: len(keys[n]) for n in names},
          'segments': {n: (keys[n][-1]['segment'] + 1 if keys[n] else 0) for n in names},
          'visible_fraction': vis_frac, 'visible_without_bridge': key_frac,
          'contact_steps': int(blade['contact'].sum()), 'hits': hits, 'exchanges': exchanges, 'score': score,
          'score_incl_low_confidence': score_all,
          'opponent_body_from_hands': round(float(np.mean([b.get('source') == 'hands' for b in bodies.get('opponent', [])])), 3)
          if opp else 0.0,
          'opponent_body_from_pose': round(float(np.mean([b.get('source') == 'pose' for b in bodies.get('opponent', [])])), 3)
          if opp else 0.0,
          'winner': take_winner,
          'wearer_from_hands': wh_info, 'wearer_from_blade': wb_info, 'wearer_momentum': mo_info,
          **({'synthetic_fraction': synth_frac, 'synthetic': extra.get('summary', {})} if suffix else {}),
          'params': {'SEG_GAP': SEG_GAP, 'KEY_TOL': KEY_TOL, 'BRIDGE': BRIDGE, 'HIT_MARGIN': HIT_MARGIN,
                     'MIN_HIT_SPEED': MIN_HIT_SPEED, 'PARRY_WINDOW': PARRY_WINDOW, 'CONTACT_M': CONTACT_M}}
    json.dump(ev, open(os.path.join(take_dir, f'events{suffix}.json'), 'w'), indent=1)
    if render and video:
        render_take(take_dir, video, cal_path, ts, t0, ip, roles, bodies, hits, keys, swords, model, blade, score,
                    suffix=suffix, review_items=extra.get('review'))
    return ev, cols, rows_out


# ---------------------------------------------------------------------------------------------------- render
SWORD_RGBA = {'sword_1': (0.95, 0.62, 0.05, 1.0), 'sword_2': (0.20, 0.50, 0.95, 1.0)}
SWORD_BGR = {n: tuple(int(255 * c) for c in v[2::-1]) for n, v in SWORD_RGBA.items()}
SYNTH_RGBA = (0.85, 0.25, 0.85, 0.75)        # synthetic opponent sword (analysis/fight_synth.py)
SYNTH_BGR = tuple(int(255 * c) for c in SYNTH_RGBA[2::-1])


def fight_mjcf(names, model, lens):
    bodies = []
    for n in names:
        s = model[n]
        c = ' '.join(f'{v:g}' for v in SWORD_RGBA.get(n, (0.8, 0.8, 0.8, 1)))
        L, a, b = lens[n], s.base_cube / 2, s.tip_cube / 2
        bodies.append(f'''
    <body name="{n}" mocap="true" pos="0 0 -9">
      <geom name="{n}_base" type="box" size="{a} {a} {a}" rgba="0.08 0.08 0.08 1"/>
      <geom name="{n}_band" type="box" size="{a * 1.03} {a * 1.03} 0.007" rgba="{c}"/>
      <geom name="{n}_handle" type="cylinder" size="0.017 {s.handle / 2}" pos="0 0 {-a - s.handle / 2}" rgba="0.93 0.93 0.9 1"/>
      <geom name="{n}_blade" type="capsule" fromto="0 0 {a} 0 0 {L - b}" size="0.014" rgba="{c}"/>
      <geom name="{n}_tip" type="box" size="{b} {b} {b}" pos="0 0 {L}" rgba="0.08 0.08 0.08 1"/>
    </body>''')
    people = []
    for r, rgba in (('wearer', '0.55 0.6 0.66 0.55'), ('opponent', '0.75 0.66 0.58 0.55')):
        people.append(f'''
    <body name="{r}" mocap="true" pos="0 0 -9">
      <geom name="{r}_head" type="sphere" size="{HEAD_R}" rgba="{rgba}"/>
      <geom name="{r}_torso" type="capsule" fromto="0 -0.02 -0.25 0 -0.02 -0.75" size="{TORSO_R}" rgba="{rgba}"/>
    </body>''')
    return f'''
<mujoco model="shinai_fight">
  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/>
    <quality shadowsize="0"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.24 0.25 0.27" rgb2="0.19 0.2 0.22" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="10 10" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0.5 0.5 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="4 4 0.05" pos="0 0.9 -1.55" material="grid"/>
    {''.join(people)}
    {''.join(bodies)}
    <body name="hit" mocap="true" pos="0 0 -9"><geom name="hit" type="sphere" size="0.07" rgba="1 0.1 0.1 0.7"/></body>
  </worldbody>
</mujoco>'''


def ffmpeg_exe():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    try:
        return subprocess.check_output(['uvx', '--from', 'imageio-ffmpeg', 'python', '-c',
                                        'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],
                                       text=True, stderr=subprocess.DEVNULL).strip().splitlines()[-1]
    except (OSError, subprocess.CalledProcessError):
        return None


def render_take(take_dir, video, cal_path, ts, t0, ip, roles, bodies, hits, keys, swords, model, blade, score,
                out_fps=30, panel_h=540, suffix='', review_items=None):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import cv2
    import mujoco
    from shinai.camera import Calibration
    from shinai.tracker import T_UPRIGHT_CAM
    sys.path.insert(0, os.path.join(ROOT, 'viz'))
    from mujoco_viewer import frame_from

    names = sorted(ip)
    lens = {}
    for n in names:                                        # a sword never seen: the model's base->tip length
        Ls = np.linalg.norm(ip[n]['p2'] - ip[n]['p1'], axis=1)
        lens[n] = float(np.nanmedian(Ls)) if np.isfinite(Ls).any() else float(np.linalg.norm(model[n].tip_in_base))
    m = mujoco.MjModel.from_xml_string(fight_mjcf(names, model, lens))
    d = mujoco.MjData(m)
    mw = int(round(panel_h * 4 / 3))
    r = mujoco.Renderer(m, panel_h, mw)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0, 0.85, -0.35]
    cam.distance, cam.azimuth, cam.elevation = 3.3, 0.0, -14.0
    mid = {n: m.body(n).mocapid[0] for n in names + ['wearer', 'opponent', 'hit']}
    gid = {n: m.geom(f'{n}_blade').id for n in names}
    base_rgba = {n: m.geom_rgba[gid[n]].copy() for n in names}

    cap = cv2.VideoCapture(video)
    # the opponent's YOLO pose skeleton on the footage (analysis/fight_pose.py), nearest pose frame within 0.06 s
    pose_rows, pose_t = [], np.zeros(0)
    pc = os.path.join(take_dir, 'opponent_pose.csv')
    if os.path.exists(pc):
        import fight_pose
        pose_rows = [r for r in csv.DictReader(open(pc)) if r['mode'] != 'none']
        pose_t = np.array([float(r['t']) for r in pose_rows])
    cal = Calibration(cal_path)
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    if eye_w and eye_w != cal.size[0][0]:                 # e.g. a 1600x600 @120 fps take = the sensor binned 0.5
        cal = cal.scaled(eye_w / cal.size[0][0])
    K, D = cal.K[0], cal.D[0]
    Ti = np.linalg.inv(T_UPRIGHT_CAM)
    vid_t = swords[names[0]]['t']                     # frame k -> capture time (all swords share frames)
    vid_f = swords[names[0]]['frame']
    ch = panel_h
    cw = int(round(ch * 800 / 600))
    tmp = os.path.join(take_dir, f'mujoco{suffix}_tmp.avi')
    out = os.path.join(take_dir, f'mujoco{suffix}.mp4')
    W = cw + mw
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), out_fps, (W, panel_h + 60))
    step = int(round(RATE / out_fps))
    cur_f, img = -1, None
    flash_until, flash_txt = -1.0, ''
    running = {n: 0 for n in names}
    hit_i = {h['i']: h for h in hits}
    key_t = {n: swords[n]['t'][[k['i'] for k in keys[n]]] for n in names}
    key_tip = {n: swords[n]['p2'][[k['i'] for k in keys[n]]] for n in names}
    for i in range(0, len(ts), step):
        t = ts[i]
        for j in range(max(0, i - step + 1), i + 1):         # hits inside this output frame's window
            if j in hit_i:
                h = hit_i[j]
                if not h.get('aiuchi'):
                    running[h['winner']] += 1
                flash_until = t + 0.8
                flash_txt = (f"AIUCHI ({h['striker']} hit too)" if h.get('aiuchi') else
                             f"HIT: {h['striker']} hits the {h['part']} of {h['hit_sword']}'s fencer -> {h['hit_sword']} LOST")
                d.mocap_pos[mid['hit']] = ip[h['striker']]['p1'][j] + (ip[h['striker']]['p2'][j] - ip[h['striker']]['p1'][j]) * h['blade_s']
        if t > flash_until:
            d.mocap_pos[mid['hit']] = [0, 0, -9]
        for n in names:
            q = ip[n]
            if q['kind'][i] == 'none':
                d.mocap_pos[mid[n]] = [0, 0, -9]
                continue
            quat, _ = frame_from(q['p1'][i], q['p2'][i], q['spine'][i])
            d.mocap_pos[mid[n]] = q['p1'][i]
            d.mocap_quat[mid[n]] = quat
            rgba = base_rgba[n].copy()
            if q['kind'][i] == 'bridge':
                rgba[3] = 0.35
            elif q['kind'][i] in ('hands', 'blade'):
                rgba[3] = 0.6
            elif str(q['kind'][i]).startswith('synth'):
                rgba = np.array(SYNTH_RGBA, np.float32)
            m.geom_rgba[gid[n]] = rgba
        for role in ('wearer', 'opponent'):
            if role in bodies:
                b = bodies[role][i]
                d.mocap_pos[mid[role]] = b['head']
        mujoco.mj_forward(m, d)
        r.update_scene(d, cam)
        for n in names:                                        # keyframe tip trail (last 0.4 s)
            sel = (key_t[n] <= t) & (key_t[n] > t - 0.4)
            for p in key_tip[n][sel]:
                if r.scene.ngeom >= r.scene.maxgeom:
                    break
                g = r.scene.geoms[r.scene.ngeom]
                rgba = np.array(SWORD_RGBA[n], np.float32)
                rgba[3] = 0.8
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.012, 0, 0]), p, np.eye(3).ravel(), rgba)
                r.scene.ngeom += 1
        sim = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)

        # camera footage (left eye) with the keyframed / interpolated swords drawn
        k = int(np.searchsorted(vid_t, t))
        k = min(k, len(vid_f) - 1)
        target = int(vid_f[k])
        while cur_f < target:
            ok, fr = cap.read()
            if not ok:
                break
            cur_f += 1
            img = fr
        if img is None:
            img = np.zeros((600, 1600, 3), np.uint8)
        left = img[:, :img.shape[1] // 2].copy()
        if len(pose_t):
            jp = int(np.argmin(np.abs(pose_t - vid_t[k])))
            if abs(pose_t[jp] - vid_t[k]) <= 0.06:
                fight_pose.draw_skeleton(left, pose_rows[jp], label=False)
        for n in names:
            q = ip[n]
            if q['kind'][i] == 'none':
                continue
            pc = (Ti[:3, :3] @ np.array([q['p1'][i], q['p2'][i]]).T).T + Ti[:3, 3]
            if np.all(pc[:, 2] > 0.05):
                px = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
                if np.all(np.abs(px) < 5000):
                    a_, b_ = px.astype(int)
                    synth = str(q['kind'][i]).startswith('synth')
                    col = SYNTH_BGR if synth else SWORD_BGR[n]
                    if q['kind'][i] in ('bridge', 'hands', 'blade') or synth:
                        for u in np.linspace(0, 1, 11)[::2]:
                            pa, pb = a_ + (b_ - a_) * u, a_ + (b_ - a_) * min(u + 0.1, 1)
                            cv2.line(left, tuple(pa.astype(int)), tuple(pb.astype(int)), col, 3)
                    else:
                        cv2.line(left, tuple(a_), tuple(b_), col, 4 if q['kind'][i] == 'key' else 2)
                    cv2.circle(left, tuple(b_), 7, col, -1)
        left = cv2.resize(left, (cw, ch), interpolation=cv2.INTER_AREA)
        frame = np.hstack([left, sim])
        bar = np.full((60, W, 3), 24, np.uint8)
        cv2.putText(bar, f'{os.path.basename(take_dir)}  t={t - t0:6.2f}s', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (230, 230, 230), 1, cv2.LINE_AA)
        x = 12
        for n in names:
            txt = f"{n} ({roles[n]}): {ip[n]['kind'][i]}  score {running[n]}"
            cv2.putText(bar, txt, (x, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, SWORD_BGR[n], 1, cv2.LINE_AA)
            x += 360
        cv2.putText(bar, 'solid = keyframe/interp, dashed/faint = bridged gap' + (', magenta = SYNTHETIC' if suffix else ''),
                    (W - (600 if suffix else 430), 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
        if not np.isnan(blade['dist'][i]) and blade['contact'][i]:
            cv2.putText(frame, 'BLADE CONTACT', (cw + 12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 255), 2, cv2.LINE_AA)
        if t <= flash_until:
            cv2.rectangle(frame, (0, 0), (W - 1, panel_h - 1), (40, 40, 230), 6)
            cv2.putText(frame, flash_txt, (14, panel_h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 255), 2, cv2.LINE_AA)
        vw.write(np.vstack([frame, bar]))
    vw.release()
    cap.release()
    r.close()
    exe = ffmpeg_exe()
    if exe:
        subprocess.run([exe, '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '27', '-preset', 'veryfast',
                        '-pix_fmt', 'yuv420p', out], check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, out[:-4] + '.avi')
    # review sheet: the hits, or the given items (synthetic contacts)
    if review_items is None:
        review_items = [{'i': h['i'], 'lines': [f"t={h['t'] - t0:.2f}s {h['striker']} -> {h['hit_sword']} {h['part']}",
                                                f"{h['speed_mps']} m/s  ({h['striker_kind']})" +
                                                ('  AIUCHI' if h.get('aiuchi') else '')]} for h in hits]
    review(take_dir, video, review_items, swords, ip, names, K, D, Ti, out_name=f'review_{"synth" if suffix else "hits"}.jpg')


def review(take_dir, video, items, swords, ip, names, K, D, Ti, out_name='review_hits.jpg'):
    """A contact sheet: the left-eye frame at each item's time step i with both swords drawn, + its text lines."""
    import cv2
    if not items:
        return
    cap = cv2.VideoCapture(video)
    vid_t, vid_f = swords[names[0]]['t'], swords[names[0]]['frame']
    t0 = min(swords[n]['t'][0] for n in names)
    ts = np.arange(t0, max(swords[n]['t'][-1] for n in names), 1 / RATE)
    tiles = []
    for h in items[:24]:
        t = ts[h['i']]
        k = min(int(np.searchsorted(vid_t, t)), len(vid_f) - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(vid_f[k]))
        ok, img = cap.read()
        if not ok:
            continue
        left = img[:, :img.shape[1] // 2].copy()
        for n in names:
            q = ip[n]
            if q['kind'][h['i']] == 'none':
                continue
            pc = (Ti[:3, :3] @ np.array([q['p1'][h['i']], q['p2'][h['i']]]).T).T + Ti[:3, 3]
            if np.all(pc[:, 2] > 0.05):
                px = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
                if np.all(np.abs(px) < 5000):
                    px = px.astype(int)
                    synth = str(q['kind'][h['i']]).startswith('synth')
                    cv2.line(left, tuple(px[0]), tuple(px[1]), SYNTH_BGR if synth else SWORD_BGR[n], 2 if synth else 4)
        for j, line in enumerate(h['lines']):
            cv2.putText(left, line, (10, 30 + 30 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.75 if j == 0 else 0.6,
                        (40, 40, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(left, (400, 300)))
    cap.release()
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(os.path.join(take_dir, out_name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fights', help='data/fights/<dataset> (from analysis/fight_track.py)')
    ap.add_argument('--dataset', help='the raw-take dataset (default: data/datasets/<same name>)')
    ap.add_argument('--takes', help='comma list of take ids (or suffixes)')
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--calib', help="stereo calibration (default: the dataset's calibration/stereo.json; for the 11-29 takes use calibration/stereo.json - the dataset ships the other camera unit's)")
    a = ap.parse_args()
    fights = os.path.abspath(a.fights)
    ds = os.path.abspath(a.dataset or os.path.join(ROOT, 'data', 'datasets', os.path.basename(fights)))
    run(fights, ds, a.takes, render=not a.no_render, calib=a.calib)


def take_dirs(fights, takes=None):
    out = sorted(d for d in glob.glob(os.path.join(fights, '*')) if os.path.exists(os.path.join(d, 'poses.csv')))
    if takes:
        out = [d for d in out if any(os.path.basename(d).endswith(x) for x in takes.split(','))]
    return out


def run(fights, ds, takes=None, render=True, synth=None, suffix='', summary_keys=(), calib=None):
    """Every tracked take of data/fights/<dataset> -> per-take files + fight_dataset<suffix>.csv,
    summary<suffix>.json (and keyframes_all.csv for the measured pass)."""
    takes = take_dirs(fights, takes)
    if not takes:
        sys.exit('no tracked takes (run analysis/fight_track.py first)')
    all_rows, cols0, summary = [], None, []
    for d in takes:
        name = os.path.basename(d)
        video = os.path.join(ds, 'takes', name, 'video.mp4')
        ev, cols, rows = process_take(d, render=render, video=video if os.path.exists(video) else None,
                                      cal_path=os.path.abspath(calib) if calib else
                                      os.path.join(ds, 'calibration', 'stereo.json'), synth=synth,
                                      suffix=suffix)
        if cols0 is None:
            cols0 = cols
        if cols == cols0:
            all_rows += rows
        summary.append({k: ev[k] for k in ('take', 'duration_s', 'roles', 'keyframes', 'visible_fraction',
                                          'visible_without_bridge', 'opponent_body_from_hands',
                                          'opponent_body_from_pose', 'contact_steps',
                                          'score', 'score_incl_low_confidence', 'winner') + tuple(summary_keys)
                        if k in ev} | {'hits': len(ev['hits'])})
        print(f"{name}: {ev['duration_s']} s, keys {ev['keyframes']}, visible {ev['visible_fraction']}, "
              f"hits {len(ev['hits'])} score {ev['score']} -> {ev['winner']}", flush=True)
    with open(os.path.join(fights, f'fight_dataset{suffix}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols0)
        w.writerows(all_rows)
    if not suffix:
        with open(os.path.join(fights, 'keyframes_all.csv'), 'w', newline='') as fh:
            first = True
            for d in takes:
                for j, line in enumerate(open(os.path.join(d, 'keyframes.csv'))):
                    if j == 0 and not first:
                        continue
                    fh.write(line)
                first = False
    out = {'takes': summary, 'rate_hz': RATE, 'frame': 'wearer upright camera frame (m): x right, y forward, z up'}
    json.dump(out, open(os.path.join(fights, f'summary{suffix}.json'), 'w'), indent=1)
    print(f'wrote {os.path.relpath(fights, ROOT)}/fight_dataset{suffix}.csv ({len(all_rows)} rows), summary{suffix}.json'
          + ('' if suffix else ', keyframes_all.csv'))
    return out


if __name__ == '__main__':
    main()
