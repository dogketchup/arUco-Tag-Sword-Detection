#!/usr/bin/env python3
"""The WEARER's sword from the wearer's own HANDS where its tags are not seen (main venv; the detections come from
analysis/fight_hands_detect.py, MediaPipe hand landmarker, both eyes, 20 Hz).

1. HANDS IN 3-D (load): a left-eye hand at least MIN_SIZE_PX big (wrist -> middle-finger knuckle) is matched to a
   right-eye hand on the same rectified rows (landmarks 0, 5, 9, 17: median |dv| <= MAX_DV, positive disparity,
   similar size) and triangulated (stereo; the hands are 0.3-0.8 m from the camera: 30-90 px of disparity), else
   placed on its ray at the depth its size gives (mono: HAND_M / size). The GRIP point = the palm centre (mean of
   the wrist and the index / middle / little knuckles). Hands farther than WEARER_MAX_Z are the opponent's.
2. GRIP MODEL (fit_grip): where the tags measured the sword and a hand was seen, the palm's position along the
   handle axis relative to the hilt point p1 (s = (palm - p1) . dir) and its distance from the axis: the hilt is
   then p1 = palm - s_med * dir. With two hands the line through both palms is the handle's DIRECTION.
3. HOLD-OUT vs the GHOST (assess): on stretches the tags DID measure, pretend they were lost: the ghost (what the
   tracker's Kalman filter does while coasting: constant velocity from the last 0.1 s; and the offline bridge:
   linear between both ends of a gap of 2 tau, at its middle) vs the hands, both against the measured hilt, by
   time tau into the gap. -> the error curves sigma_ghost(tau), sigma_bridge(tau) and sigma_hands.
4. FUSION (fill): in the wearer's gaps, where a hand was seen, the hands' hilt and the ghost / bridge (where there
   is one) are combined by inverse variance with those MEASURED errors (sigma at the step's tau); beyond the bridge
   (> BRIDGE s) the hands alone. So the priority is not a rule: the ghost wins right after losing the tags, the
   hands once the ghost has drifted more than the hands' error. Direction: the two-hand line (sign from the
   nearest measured direction), else the bridge's slerp, else the nearest measured direction held (dir_source).
   Filled steps get kind 'hands' (the hands carry more weight) or stay 'bridge'.
"""
import csv
import math
import os

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fight_stick as fst  # noqa: E402

MIN_SIZE_PX = 40.0      # wrist -> middle MCP in the left eye (the opponent's hands are ~20-26 px at 1.5-2.5 m)
MONO_MIN_PX = 90.0      # a hand without a right-eye match is used only this big: on the measured steps, mono hands
                        # (depth from size) were 24 cm off the handle axis (median) vs 4.6 cm for stereo ones
GATE_M = 0.35           # m: the hand's hilt must be this near the ghost's (last measured) hilt: picks the sword hand
                        # (Messer is one-handed: the free hand is often in view too) and drops the opponent's ...
GATE_GROW = 1.0         # m/s: ... + this much per second since the tags were last seen (the ghost's uncertainty grows)
MAX_DV = 15.0           # px, rectified rows
HAND_M = 0.095          # m, wrist -> middle MCP (adult), for the mono depth
WEARER_MAX_Z = 1.0      # m: a hand farther than this from the camera is not the wearer's
GAP_OBS = 0.03          # s: a hand observation this near a 60 Hz step is used at that step
INTERP_OBS = 0.12       # s: between two observations this close, the hands' hilt is interpolated
TWO_HAND_MIN = 0.06     # m between the palms for the two-hand direction
TWO_HAND = False        # use it? Off: 66 deg off the measured blade (median) - Messer is one-handed, the second hand
                        # in view is the free one
PALM = (0, 5, 9, 17)
TAUS = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.0)
RATE = 60.0


def _hand_rows(path):
    by = {}
    for r in csv.DictReader(open(path)):
        P = np.array([[float(r[f'lm{k}_u']), float(r[f'lm{k}_v'])] for k in range(21)])
        by.setdefault(int(r['frame']), {'t': float(r['t']), 0: [], 1: []})[int(r['eye'])].append(
            {'uv': P, 'size': float(np.linalg.norm(P[0] - P[9])), 'handed': r['handed'], 'score': float(r['score'])})
    return by


def load(take_out, cal_path, eye_w):
    """-> {'t': (m,), 'hands': [list of {palm (3, upright), mode, size, uv}] per observation frame} or None."""
    import fight_parry
    p = os.path.join(take_out, 'wearer_hands.csv')
    if not os.path.exists(p):
        return None
    cam = fst.Camera(cal_path, eye_w)
    st = fight_parry.Stereo(cal_path, eye_w)
    import cv2
    T, H = [], []
    for f, d in sorted(_hand_rows(p).items()):
        hands = []
        rights = [(h, st.rect(1, h['uv'][list(PALM)])) for h in d[1]]
        for h in d[0]:
            if h['size'] < MIN_SIZE_PX:
                continue
            ql = st.rect(0, h['uv'][list(PALM)])
            best = None
            for hr, qr in rights:
                dv = float(np.median(np.abs(qr[:, 1] - ql[:, 1])))
                disp = float(np.median(ql[:, 0] - qr[:, 0]))
                if dv <= MAX_DV and disp > 0 and 0.6 <= hr['size'] / h['size'] <= 1.6 and (best is None or dv < best[0]):
                    best = (dv, qr)
            if best is not None:
                X = cv2.triangulatePoints(st.cal.P1, st.cal.P2, ql.T.astype(float), best[1].T.astype(float))
                Xr = (X[:3] / X[3]).T                                         # rectified camera-1 frame
                camx = Xr @ st.cal.R1                                         # R1^T applied row-wise
                mode = 'stereo'
            elif h['size'] >= MONO_MIN_PX:
                ray = cam.rays(h['uv'][list(PALM)])                           # upright frame
                rc = ray @ cam.R                                              # camera frame directions
                z = st.f * HAND_M / h['size']
                camx = rc / rc[:, 2:3] * z
                mode = 'mono'
            else:
                continue
            palm_cam = camx.mean(0)
            if not (0.1 < palm_cam[2] < WEARER_MAX_Z):
                continue
            hands.append({'palm': cam.R @ palm_cam + cam.c, 'mode': mode, 'size': h['size'],
                          'uv': h['uv'][list(PALM)].mean(0)})
        if hands:
            T.append(d['t'])
            H.append(hands)
    return {'t': np.array(T), 'hands': H}


def per_step(obs, ts):
    """Observations -> per 60 Hz step: palms (k, 3) list or None, the nearest observation within GAP_OBS."""
    out = [None] * len(ts)
    if obs is None or not len(obs['t']):
        return out
    j = fst.nearest(obs['t'], ts, GAP_OBS)
    for i in np.flatnonzero(j >= 0):
        out[i] = obs['hands'][j[i]]
    return out


def grip_s(hands, p1, d):
    """Along-axis position (s) and off-axis distance of each palm relative to the hilt p1 along d."""
    out = []
    for h in hands:
        w = h['palm'] - p1
        s = float(w @ d)
        out.append((s, float(np.linalg.norm(w - s * d)), h))
    return out


def fit_grip(ip, ts, steps):
    """Where the sword was measured (key / interp) and hands were seen: the palm nearest the axis -> s, off-axis."""
    S, OFF, ANG = [], [], []
    meas = np.isin(ip['kind'], ['key', 'interp'])
    for i in np.flatnonzero(meas):
        if steps[i] is None or not np.isfinite(ip['p1'][i]).all():
            continue
        g = min(grip_s(steps[i], ip['p1'][i], ip['dir'][i]), key=lambda x: x[1])
        S.append(g[0])
        OFF.append(g[1])
        d2 = two_hand_dir(steps[i], ip['dir'][i], force=True)
        if d2 is not None:
            ANG.append(fst.angle_deg(d2, ip['dir'][i]))
    if len(S) < 5:
        return None
    S, OFF = np.array(S), np.array(OFF)
    on = OFF <= np.percentile(OFF, 75)
    return {'s_med': float(np.median(S[on])), 'n': int(len(S)), 'off_axis_med_m': round(float(np.median(OFF)), 3),
            'two_hand_dir_err_deg': (round(float(np.median(ANG)), 1) if ANG else None), 'two_hand_n': len(ANG)}


def two_hand_dir(hands, ref, force=False):
    if len(hands) < 2 or not (TWO_HAND or force):
        return None
    a, b = sorted(hands, key=lambda h: -h['size'])[:2]
    v = b['palm'] - a['palm']
    if np.linalg.norm(v) < TWO_HAND_MIN:
        return None
    v = fst.unit(v)
    return v if ref is None or not np.isfinite(ref).all() or v @ ref >= 0 else -v


def hands_hilt(hands, d, grip, ref=None, tau=0.0):
    """The hilt from a palm and a direction: the palm whose hilt is nearest ref (the ghost's hilt; None if all are
    farther than GATE_M), else the largest (nearest the camera)."""
    est = [h['palm'] - grip['s_med'] * d for h in hands]
    if ref is None or not np.isfinite(ref).all():
        return est[int(np.argmax([h['size'] for h in hands]))]
    dist = [np.linalg.norm(e - ref) for e in est]
    k = int(np.argmin(dist))
    return est[k] if dist[k] <= GATE_M + GATE_GROW * tau else None


def _vel(P, i, n=6):
    a = max(0, i - n)
    if i - a < 2 or not np.isfinite(P[a:i + 1]).all():
        return None
    t = np.arange(a, i + 1) / RATE
    return np.polyfit(t, P[a:i + 1], 1)[0]


def assess(ip, ts, steps, grip):
    """Hold-out on measured stretches: error of the ghost (constant velocity / hold), the offline bridge and the
    hands' hilt vs the measured hilt, by time tau into a pretended gap."""
    meas = np.isin(ip['kind'], ['key', 'interp']) & np.isfinite(ip['p1']).all(1)
    P, D = ip['p1'], ip['dir']
    res = {k: {tau: [] for tau in TAUS} for k in ('ghost_cv', 'ghost_hold', 'bridge', 'hands', 'hands_gated')}
    for tau in TAUS:
        k = int(round(tau * RATE))
        for b in np.flatnonzero(meas):
            a = b - k
            if a < 0 or not meas[a:b + 1].all():
                continue
            v = _vel(P, a)
            if v is not None:
                res['ghost_cv'][tau].append(float(np.linalg.norm(P[a] + v * tau - P[b])))
            res['ghost_hold'][tau].append(float(np.linalg.norm(P[a] - P[b])))
            c = b + k
            if c < len(P) and meas[b:c + 1].all():
                res['bridge'][tau].append(float(np.linalg.norm(0.5 * (P[a] + P[c]) - P[b])))
            if steps[b] is not None:
                h = hands_hilt(steps[b], D[a], grip, ref=P[a], tau=tau)
                res['hands_gated'][tau].append(np.nan if h is None else float(np.linalg.norm(h - P[b])))
                res['hands'][tau].append(float(np.linalg.norm(hands_hilt(steps[b], D[a], grip) - P[b])))
    return res


def sigma_table(res):
    """-> {method: {tau: (n, median)}} and the per-tau RMS-like scale used as sigma (median * 1.25)."""
    out = {}
    for m, d in res.items():
        out[m] = {}
        for tau, v in d.items():
            v = np.asarray(v, float)
            ok = v[np.isfinite(v)]
            out[m][tau] = (int(len(ok)), round(float(np.median(ok)), 3) if len(ok) else None)
            if m == 'hands_gated':
                out[m][tau] += (round(float(len(ok) / max(len(v), 1)), 2),)          # the fraction the gate kept
    return out


def _sig(table, method, tau):
    pts = [(t, v[1]) for t, v in sorted(table[method].items()) if v[1] is not None and v[0] >= 10]
    if not pts:
        return np.inf
    t, s = zip(*pts)
    return float(np.interp(tau, t, s)) * 1.25


def fill(ip, ts, steps, grip, table, bridge_s):
    """Fuse the hands into the wearer's gaps (see the module doc). -> (new ip, per-step source, counts)."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ip.items()}
    n = len(ts)
    meas = np.isin(ip['kind'], ['key', 'interp']) & np.isfinite(ip['p1']).all(1)
    src = np.array([''] * n, dtype=object)
    mi = np.flatnonzero(meas)
    if not len(mi) or grip is None:
        return out, src, {'steps_hands': 0, 'steps_fused_with_bridge': 0}
    # the hands' hilt per step: observed, or interpolated between observations <= INTERP_OBS apart
    obs_i = [i for i in range(n) if steps[i] is not None and not meas[i]]
    HP = np.full((n, 3), np.nan)
    HD = np.full((n, 3), np.nan)
    for i in obs_i:
        prv = mi[mi < i]
        nxt = mi[mi > i]
        cand = ([prv[-1]] if len(prv) else []) + ([nxt[0]] if len(nxt) else [])
        near = min(cand, key=lambda j: abs(j - i))
        dref = ip['dir'][i] if np.isfinite(ip['dir'][i]).all() else ip['dir'][near]
        d2 = two_hand_dir(steps[i], dref)
        HD[i] = d2 if d2 is not None else dref
        ref = ip['p1'][i] if np.isfinite(ip['p1'][i]).all() else ip['p1'][near]
        h = hands_hilt(steps[i], HD[i], grip, ref=ref, tau=abs(i - near) / RATE)
        if h is None:
            HD[i] = np.nan
            continue
        HP[i] = h
    oi = np.flatnonzero(np.isfinite(HP).all(1))
    for a, b in zip(oi[:-1], oi[1:]):
        if 1 < b - a <= INTERP_OBS * RATE and not meas[a:b].any():
            u = (np.arange(a + 1, b) - a) / (b - a)
            HP[a + 1:b] = HP[a] + (HP[b] - HP[a]) * u[:, None]
            HD[a + 1:b] = fst.unit(HD[a] + (HD[b] - HD[a]) * u[:, None])
    s_h = _sig(table, 'hands_gated', 1.0)
    n_hands = n_fused = 0
    for i in np.flatnonzero(np.isfinite(HP).all(1)):
        prv = mi[mi < i]
        nxt = mi[mi > i]
        tau_p = (i - prv[-1]) / RATE if len(prv) else np.inf
        tau_n = (nxt[0] - i) / RATE if len(nxt) else np.inf
        L = (np.linalg.norm(ip['p2'][i] - ip['p1'][i]) if np.isfinite(ip['p2'][i]).all() else
             float(np.nanmedian(np.linalg.norm(ip['p2'][mi] - ip['p1'][mi], axis=1))))
        if ip['kind'][i] == 'bridge' and np.isfinite(ip['p1'][i]).all():
            s_g = _sig(table, 'bridge', min(tau_p, tau_n))
            w = (1 / s_h ** 2) / (1 / s_h ** 2 + 1 / s_g ** 2)
            p1 = w * HP[i] + (1 - w) * ip['p1'][i]
            d = fst.unit(w * HD[i] + (1 - w) * ip['dir'][i])
            n_fused += 1
            if w <= 0.5:
                out['p1'][i], out['dir'][i] = p1, d
                out['p2'][i] = p1 + d * L
                src[i] = 'bridge+hands'
                continue
        else:
            p1, d = HP[i], HD[i]
        out['p1'][i], out['dir'][i], out['p2'][i] = p1, d, p1 + d * L
        sp = ip['spine'][i] if np.isfinite(ip['spine'][i]).all() else ip['spine'][min(
            [j for j in (prv[-1] if len(prv) else None, nxt[0] if len(nxt) else None) if j is not None],
            key=lambda j: abs(j - i))]
        out['spine'][i] = fst.unit(sp - d * (sp @ d))
        out['kind'][i] = 'hands'
        src[i] = 'hands'
        n_hands += 1
    return out, src, {'steps_hands': n_hands, 'steps_fused_with_bridge': n_fused,
                      'sigma_hands_m': round(s_h / 1.25, 3)}


def take_inputs(take_out, video, cal_path):
    """The wearer's measured interpolation + the hands per step for one take (as fight_keyframes builds them)."""
    import json
    import fight_keyframes as fk
    import cv2
    swords = fk.load_take(take_out)
    names = sorted(swords)
    keys = {n: fk.keyframes(swords[n])[0] for n in names}
    t0 = min(swords[n]['t'][0] for n in names)
    ts = np.arange(t0, max(swords[n]['t'][-1] for n in names), 1 / RATE)
    ev = json.load(open(os.path.join(take_out, 'events.json')))
    wearer = next((n for n, r in ev.get('roles', {}).items() if r == 'wearer'), 'sword_1')
    ip = fk.interpolate(swords[wearer], keys[wearer], ts)
    cap = cv2.VideoCapture(video)
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    cap.release()
    return ip, ts, per_step(load(take_out, cal_path, eye_w), ts)


def main():
    """Pool the grip model and the hold-out (ghost vs hands) over the takes -> <fights>/wearer_hands_assess.json,
    which fight_keyframes.py reads to fuse the hands in."""
    import argparse
    import glob
    import json
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('fights')
    ap.add_argument('--dataset')
    ap.add_argument('--calib', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    'calibration', 'stereo.json'))
    a = ap.parse_args()
    fights = os.path.abspath(a.fights)
    ds = os.path.abspath(a.dataset) if a.dataset else fights.replace(os.sep + 'fights' + os.sep, os.sep + 'datasets' + os.sep)
    per = []
    for td in sorted(glob.glob(os.path.join(fights, '*', 'wearer_hands.csv'))):
        to = os.path.dirname(td)
        per.append((os.path.basename(to), *take_inputs(to, os.path.join(ds, 'takes', os.path.basename(to), 'video.mp4'), a.calib)))
    # grip: pooled over the takes
    S = []
    grips = {}
    for name, ip, ts, steps in per:
        g = fit_grip(ip, ts, steps)
        grips[name] = g
    ok = [g for g in grips.values() if g]
    if not ok:
        raise SystemExit('no measured steps with hands: nothing to fit')
    grip = {'s_med': float(np.average([g['s_med'] for g in ok], weights=[g['n'] for g in ok])),
            'n': sum(g['n'] for g in ok),
            'off_axis_med_m': round(float(np.average([g['off_axis_med_m'] for g in ok], weights=[g['n'] for g in ok])), 3)}
    pooled = {}
    for name, ip, ts, steps in per:
        for m, d in assess(ip, ts, steps, grip).items():
            for tau, v in d.items():
                pooled.setdefault(m, {}).setdefault(tau, []).extend(v)
    table = sigma_table(pooled)
    cover = {}
    for name, ip, ts, steps in per:
        meas = np.isin(ip['kind'], ['key', 'interp'])
        gap = ~meas
        cover[name] = {'steps': len(ts), 'measured': int(meas.sum()),
                       'gap_steps_with_hands': int(sum(1 for i in np.flatnonzero(gap) if steps[i] is not None))}
    ang = [(g['two_hand_dir_err_deg'], g['two_hand_n']) for g in ok if g.get('two_hand_dir_err_deg') is not None]
    out = {'grip': grip, 'grip_per_take': grips,
           'two_hand_dir_err_deg_median_of_takes': round(float(np.median([x for x, _ in ang])), 1) if ang else None,
           'holdout_hilt_err_m': {m: {str(t): v for t, v in d.items()} for m, d in table.items()},
           'coverage': cover, 'params': {'MIN_SIZE_PX': MIN_SIZE_PX, 'WEARER_MAX_Z': WEARER_MAX_Z, 'HAND_M': HAND_M}}
    json.dump(out, open(os.path.join(fights, 'wearer_hands_assess.json'), 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('grip', 'two_hand_dir_err_deg_median_of_takes', 'holdout_hilt_err_m')}, indent=1))
    print(json.dumps(cover))


def load_assess(fights):
    import json
    p = os.path.join(fights, 'wearer_hands_assess.json')
    if not os.path.exists(p):
        return None
    a = json.load(open(p))
    a['table'] = {m: {float(t): tuple(v) for t, v in d.items()} for m, d in a['holdout_hilt_err_m'].items()}
    return a


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()


# ---------------------------------------------------------------------------------------------------- general fusion
def tau_to_measured(meas):
    """Per step: s to the nearest measured step (before or after)."""
    n = len(meas)
    idx = np.flatnonzero(meas)
    if not len(idx):
        return np.full(n, np.inf)
    j = np.clip(np.searchsorted(idx, np.arange(n)), 1, len(idx) - 1) if len(idx) > 1 else np.zeros(n, int)
    d = np.abs(idx[j] - np.arange(n))
    if len(idx) > 1:
        d = np.minimum(d, np.abs(idx[j - 1] - np.arange(n)))
    return d / RATE


def fill_cue(ip, ts, P, Dd, sig_p, kind_name, sig_now):
    """A further cue (P, Dd: per-step hilt / direction, nan = none; sig_p(tau) its hilt sigma) into the wearer's
    non-measured steps: inverse variance with what is there (sig_now: per-step sigma of the current estimate, inf =
    nothing); the cue's kind where it carries more weight. -> (ip, n_new, n_fused)."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ip.items()}
    meas = np.isin(ip['kind'], ['key', 'interp']) & np.isfinite(ip['p1']).all(1)
    tau = tau_to_measured(meas)
    mi = np.flatnonzero(meas)
    Lb = float(np.nanmedian(np.linalg.norm(ip['p2'][mi] - ip['p1'][mi], axis=1))) if len(mi) else 1.0
    n_new = n_fused = 0
    sig_out = sig_now.copy()
    for i in np.flatnonzero(np.isfinite(P).all(1) & ~meas):
        s_c = sig_p(tau[i])
        have = np.isfinite(ip['p1'][i]).all() and np.isfinite(sig_now[i])
        if have:
            w = (1 / s_c ** 2) / (1 / s_c ** 2 + 1 / sig_now[i] ** 2)
            p1 = w * P[i] + (1 - w) * ip['p1'][i]
            d = fst.unit(w * Dd[i] + (1 - w) * ip['dir'][i])
            n_fused += 1
            sig_out[i] = 1 / math.sqrt(1 / s_c ** 2 + 1 / sig_now[i] ** 2)
        else:
            p1, d, w = P[i], Dd[i], 1.0
            n_new += 1
            sig_out[i] = s_c
        out['p1'][i], out['dir'][i], out['p2'][i] = p1, d, p1 + d * Lb
        sp = ip['spine'][i] if np.isfinite(ip['spine'][i]).all() else ip['spine'][mi[np.argmin(np.abs(mi - i))]]
        out['spine'][i] = fst.unit(sp - d * (sp @ d))
        if w > 0.5:
            out['kind'][i] = kind_name
    return out, n_new, n_fused, sig_out


MOMENTUM_Q = 200.0      # m^2/s^3, as the tracker's point filter (shinai/kalman.PointKF)
MEAS_SIGMA = 0.004      # m: the tag-measured (key / interp) hilt, as an anchor


def momentum(ip, ts, sig, cue=None):
    """MOMENTUM through the filled stretches: a constant-velocity Kalman filter + RTS smoother over the wearer's
    hilt (and direction) on each run of finite steps, every step an observation with its sigma (tags: MEAS_SIGMA,
    filled: what fill / fill_cue gave), so the velocity carries across the hand-offs instead of jumping.
    Steps of a plain BRIDGE (no cue: cue False) are NOT observations: the smoother interpolates them from the
    measured ends with their velocities (on hold-out gaps of 0.2 / 0.7 s: 0.5 / 3.2 cm vs 0.8 / 3.5 cm for the
    straight line at the gap's middle). Measured steps are kept. -> (ip, info with the velocity jumps at the
    hand-offs before / after, and within measured stretches for scale)."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ip.items()}
    meas = np.isin(ip['kind'], ['key', 'interp']) & np.isfinite(ip['p1']).all(1)
    ok = np.isfinite(ip['p1']).all(1) & np.isfinite(ip['dir']).all(1)
    s = np.where(meas, MEAS_SIGMA, sig)
    s = np.where(np.isfinite(s), s, 0.1)
    obs = meas | (cue if cue is not None else np.zeros(len(ts), bool)) | ~np.isin(ip['kind'], ['bridge'])
    Zp = np.where(obs[:, None], ip['p1'], np.nan)
    Zd = np.where(obs[:, None], ip['dir'], np.nan)
    dt = 1 / RATE
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    P, D = ip['p1'].copy(), ip['dir'].copy()
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 3 or meas[a:b].all():
            continue
        Pk = fst.kalman_smooth(Zp[a:b], s[a:b], dt, q=MOMENTUM_Q)
        Dk = fst.unit(fst.kalman_smooth(Zd[a:b], np.minimum(s[a:b] * 3, 1.0), dt))
        good = np.isfinite(Pk).all(1) & np.isfinite(Dk).all(1)
        P[a:b][good], D[a:b][good] = Pk[good], Dk[good]
    fix = ok & ~meas
    mi = np.flatnonzero(meas)
    Lb = float(np.nanmedian(np.linalg.norm(ip['p2'][mi] - ip['p1'][mi], axis=1))) if len(mi) else 1.0
    out['p1'][fix], out['dir'][fix] = P[fix], D[fix]
    out['p2'][fix] = P[fix] + D[fix] * Lb

    def jumps(X, kinds):
        v = np.gradient(X, dt, axis=0)
        b = np.flatnonzero(np.diff(meas.astype(int)) != 0)
        out = []
        for i in b:
            if not (ok[i] and ok[i + 1] and 1 <= i < len(X) - 2):
                continue
            other = ip['kind'][i + 1] if meas[i] else ip['kind'][i]
            if other in kinds:
                out.append(float(np.linalg.norm(v[i + 1] - v[i - 1])))
        return [x for x in out if np.isfinite(x)]
    Xb, Xa = np.where(ok[:, None], ip['p1'], np.nan), np.where(ok[:, None], out['p1'], np.nan)
    med = lambda x: round(float(np.median(x)), 2) if x else None                    # noqa: E731
    v = np.gradient(Xb, dt, axis=0)
    inner = [float(np.linalg.norm(v[i + 1] - v[i - 1])) for i in np.flatnonzero(meas[:-2] & meas[1:-1] & meas[2:]) + 1]
    info = {'dv_within_measured_mps': med([x for x in inner if np.isfinite(x)])}
    for name, kinds in (('bridge', ('bridge',)), ('cues', ('hands', 'blade'))):
        jb, ja = jumps(Xb, kinds), jumps(Xa, kinds)
        info[f'handoffs_{name}'] = len(ja)
        info[f'dv_handoff_{name}_before_mps'] = med(jb)
        info[f'dv_handoff_{name}_after_mps'] = med(ja)
    return out, {**info,
                 'steps_smoothed': int(fix.sum())}
