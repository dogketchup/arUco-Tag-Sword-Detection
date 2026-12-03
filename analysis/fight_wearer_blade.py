#!/usr/bin/env python3
"""The WEARER's sword where its tags were lost, from the blade itself: the GHOST (the last measured pose, as the
tracker's Kalman ROI search) says where to look, MobileSAM segments the blade there, and its depth is read
STEREOGRAPHICALLY (analysis/fight_parry.Stereo) (main venv; SAM runs in the tools venv:
analysis/fight_wearer_blade_detect.py). `make fights-wearer-blade`.

1. PROMPTS (prompts): at gap steps (wearer not measured, within MAX_TAU s of the last measurement, --rate Hz) the
   ghost = the last measured pose (hold: the better ghost beyond ~0.35 s, wearer_hands_assess.json), projected into
   the left eye -> SAM box (the in-image part of the projected blade, + MARGIN0 + MARGIN_GROW px/s) and positive
   points along it. VALIDATION steps: measured steps (--val-rate Hz) prompted with the pose VAL_TAUS s earlier, as
   if the tags had been lost then -> errors against the tags at the same time into a gap as the real gaps.
   -> wearer_blade_prompts.csv.
2. SAM (fight_wearer_blade_detect.py) -> wearer_blade.csv: the mask's line (tip / butt as the ghost orients it).
3. STEREO (read): points along the line matched into the right eye along the rectified rows (fight_parry) -> 3-D
   points -> a 3-D line (SVD); the direction = the line, signed like the ghost; the hilt p1 = the line's point
   nearest the ghost's hilt, or (if the mask's tip end is inside the image) the tip on the line minus the blade
   length. -> per detection p1, dir, and on validation steps the error vs the tags.
4. assess: pooled errors by tau (blade vs ghost hold) -> wearer_blade_assess.json; fight_keyframes.py fuses the
   blade where it beats what is there (inverse variance, like the hands).
"""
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
import fight_stick as fst  # noqa: E402

MAX_TAU = 1.5           # s since the last measurement: farther, the ghost says too little about where to look
MARGIN0, MARGIN_GROW = 40.0, 250.0   # px, + px/s: the SAM box around the projected ghost blade
VAL_TAUS = (0.2, 0.5, 1.0)
N_POS = 3
RATE = 60.0
PROMPT_FIELDS = ['frame', 't', 'measured', 'tau', 'box_x1', 'box_y1', 'box_x2', 'box_y2'] + \
                [f'pos{k}_{c}' for k in range(N_POS) for c in 'uv'] + ['ghost_tip_u', 'ghost_tip_v', 'ghost_butt_u',
                                                                      'ghost_butt_v']
SAMPLE_STEP = 6
GATE_M, GATE_GROW = 0.35, 1.0          # m, m/s: the blade's hilt must be this near the ghost's
GATE_DEG, GATE_DEG_GROW = 30.0, 60.0   # deg, deg/s: and its direction
MIN_PTS = 4


def clip_segment(a, b, W, H):
    """The part of the 2-D segment a-b inside the image (Liang-Barsky) or None."""
    import cv2
    ok, p, q = cv2.clipLine((0, 0, W, H), tuple(int(round(x)) for x in a), tuple(int(round(x)) for x in b))
    return (np.array(p, float), np.array(q, float)) if ok else None


def _traj(take_out, wearer):
    rows = list(csv.DictReader(open(os.path.join(take_out, 'trajectory.csv'))))
    g = lambda r, k: float(r[k]) if r[k] not in ('', None) else np.nan      # noqa: E731
    P1 = np.array([[g(r, f'{wearer}_p1_{a}') for a in 'xyz'] for r in rows])
    P2 = np.array([[g(r, f'{wearer}_p2_{a}') for a in 'xyz'] for r in rows])
    kind = np.array([r[f'{wearer}_kind'] for r in rows])
    return P1, P2, kind


def _wearer(take_out):
    ev = json.load(open(os.path.join(take_out, 'events.json')))
    return next((n for n, r in ev.get('roles', {}).items() if r == 'wearer'), 'sword_1')


def _frames(take_out):
    import fight_parry
    t0 = fight_parry.take_t0(take_out)
    cap = [(float(r['cap_t']), int(r['frame'])) for r in csv.DictReader(open(os.path.join(take_out, 'poses.csv')))
           if r['sword'] == 'sword_1' and r['cap_t']]
    return t0, np.array([c for c, _ in cap]), np.array([f for _, f in cap])


def prompts(take_out, video, cal_path, rate=10.0, val_rate=2.0):
    import cv2
    wearer = _wearer(take_out)
    P1, P2, kind = _traj(take_out, wearer)
    meas = np.isin(kind, ['key', 'interp']) & np.isfinite(P1).all(1)
    t0, ct, fr = _frames(take_out)
    cap = cv2.VideoCapture(video)
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cam = fst.Camera(cal_path, eye_w)
    mi = np.flatnonzero(meas)
    rows, last = [], {True: -1e9, False: -1e9}
    vk = 0
    for i in range(len(kind)):
        t = i / RATE
        m = bool(meas[i])
        if t - last[m] < 1.0 / (val_rate if m else rate):
            continue
        if m:
            tau = VAL_TAUS[vk % len(VAL_TAUS)]
            g = i - int(round(tau * RATE))
            if g < 0 or not meas[g]:
                continue
        else:
            prv = mi[mi < i]
            if not len(prv) or i > mi[-1] or kind[i] == 'bridge':      # inside the bout; not bridged already
                continue
            g = prv[-1]
            tau = (i - g) / RATE
            if tau > MAX_TAU:
                continue
        uv = cam.project([P1[g], P2[g]])
        if not np.isfinite(uv).all():
            continue
        seg = clip_segment(uv[0], uv[1], eye_w - 1, H - 1)
        if seg is None or np.linalg.norm(seg[1] - seg[0]) < 20:
            continue
        last[m] = t
        if m:
            vk += 1
        a, b = seg
        mg = MARGIN0 + MARGIN_GROW * tau
        box = [max(0, min(a[0], b[0]) - mg), max(0, min(a[1], b[1]) - mg), min(eye_w - 1, max(a[0], b[0]) + mg),
               min(H - 1, max(a[1], b[1]) + mg)]
        pos = [a + (b - a) * u for u in np.linspace(0.2, 0.8, N_POS)]
        k = int(np.argmin(np.abs(ct - (t + t0))))
        rows.append([int(fr[k]), f'{ct[k]:.6f}', int(m), round(tau, 3)] + [round(x, 1) for x in box] +
                    [round(float(x), 1) for p in pos for x in p] + [round(float(x), 1) for x in (*uv[1], *uv[0])])
    with open(os.path.join(take_out, 'wearer_blade_prompts.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(PROMPT_FIELDS)
        w.writerows(rows)
    return {'take': os.path.basename(take_out), 'prompts_gap': sum(1 for r in rows if not r[2]),
            'prompts_val': sum(1 for r in rows if r[2])}


def line3d(st, cam, L, R, tip, butt):
    """Stereo along the 2-D blade line -> (3-D points (upright), samples) along tip-butt."""
    import fight_parry
    d = fst.unit(tip - butt)
    n = np.linalg.norm(tip - butt)
    pts = [butt + d * s for s in np.arange(0, n + 1e-6, SAMPLE_STEP)]
    if len(pts) < MIN_PTS:
        return None
    rl = st.rect(0, np.array(pts))
    dr = st.rect(0, np.array([butt, tip]))
    if math.degrees(math.atan2(abs(dr[1, 1] - dr[0, 1]), abs(dr[1, 0] - dr[0, 0]) + 1e-9)) < fight_parry.MIN_ROW_DEG:
        return None
    X = []
    for p, q in zip(pts, rl):
        z = st.z(st.match(L, R, q[0], q[1]))
        if np.isfinite(z) and 0.1 < z < 3.0:
            ray = cam.rays([p])[0]
            rc = ray @ cam.R                                   # camera-1 direction
            camx = st.cal.R1.T @ (rc / (st.cal.R1 @ rc)[2] * z)   # the point at rectified depth z on the ray
            X.append(cam.R @ camx + cam.c)
    if len(X) < MIN_PTS:
        return None
    X = np.array(X)
    med = np.median(X, 0)
    keep = np.linalg.norm(X - med, axis=1) < 3 * np.median(np.linalg.norm(X - med, axis=1)) + 0.05
    X = X[keep]
    if len(X) < MIN_PTS:
        return None
    c = X.mean(0)
    _, _, Vt = np.linalg.svd(X - c)
    return c, fst.unit(Vt[0]), X


def read_take(take_out, video, cal_path):
    """wearer_blade.csv -> 3-D hilt + direction per detection (+ the errors vs the tags on validation steps)."""
    import cv2
    import fight_parry
    det = os.path.join(take_out, 'wearer_blade.csv')
    if not os.path.exists(det):
        return []
    wearer = _wearer(take_out)
    P1, P2, kind = _traj(take_out, wearer)
    meas = np.isin(kind, ['key', 'interp']) & np.isfinite(P1).all(1)
    Lb = float(np.nanmedian(np.linalg.norm(P2[meas] - P1[meas], axis=1)))
    t0, _, _ = _frames(take_out)
    cap = cv2.VideoCapture(video)
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam = fst.Camera(cal_path, eye_w)
    st = fight_parry.Stereo(cal_path, eye_w)
    out = []
    for r in csv.DictReader(open(det)):
        if r['found'] != '1':
            continue
        i = int(round((float(r['t']) - t0) * RATE))
        tau = float(r['tau'])
        g = i - int(round(tau * RATE))
        if not (0 <= g < len(P1)) or not np.isfinite(P1[g]).all():
            continue
        tip = np.array([float(r['tip_u']), float(r['tip_v'])])
        butt = np.array([float(r['butt_u']), float(r['butt_v'])])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r['frame']))
        ok, img = cap.read()
        if not ok:
            continue
        Lr, Rr = st.images(img, eye_w)
        res = line3d(st, cam, Lr, Rr, tip, butt)
        if res is None:
            continue
        c, d, X = res
        gd = fst.unit(P2[g] - P1[g])
        if d @ gd < 0:
            d = -d
        # hilt: the line's point nearest the ghost hilt; or from the tip if the mask's tip end is inside the image
        p1 = c + d * float((P1[g] - c) @ d)
        how = 'ghost_hilt_on_line'
        if 15 < tip[0] < eye_w - 15 and 15 < tip[1] < H - 15:
            r_ = cam.rays([tip])[0]
            M = np.stack([d, -r_], 1)                                  # c + d s  ~  cam.c + r t
            if abs(float(d @ r_)) < 0.999:
                s_l = float(np.linalg.lstsq(M, cam.c - c, rcond=None)[0][0])
                p1 = c + d * s_l - d * Lb
                how = 'tip_minus_length'
        gate = GATE_M + GATE_GROW * tau                                  # as the hands: near the ghost
        if np.linalg.norm(p1 - P1[g]) > gate or fst.angle_deg(d, gd) > GATE_DEG + GATE_DEG_GROW * tau:
            continue
        row = {'frame': int(r['frame']), 'i': i, 'measured': int(r['measured']), 'tau': tau, 'p1': p1, 'dir': d,
               'n_pts': len(X), 'how': how}
        if meas[i] if 0 <= i < len(meas) else False:
            row['err_p1'] = float(np.linalg.norm(p1 - P1[i]))
            row['err_dir_deg'] = fst.angle_deg(d, fst.unit(P2[i] - P1[i]))
            row['err_ghost_p1'] = float(np.linalg.norm(P1[g] - P1[i]))
            row['err_ghost_dir_deg'] = fst.angle_deg(gd, fst.unit(P2[i] - P1[i]))
        out.append(row)
    cap.release()
    return out


def summarize(rows):
    out = {}
    for tau in VAL_TAUS:
        v = [r for r in rows if r['measured'] and abs(r['tau'] - tau) < 1e-6 and 'err_p1' in r]
        f = lambda k: round(float(np.median([r[k] for r in v])), 3) if v else None     # noqa: E731
        out[str(tau)] = {'n': len(v), 'blade_p1_m': f('err_p1'), 'ghost_p1_m': f('err_ghost_p1'),
                         'blade_dir_deg': f('err_dir_deg'), 'ghost_dir_deg': f('err_ghost_dir_deg')}
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('fights')
    ap.add_argument('--dataset')
    ap.add_argument('--takes')
    ap.add_argument('--calib', default=os.path.join(ROOT, 'calibration', 'stereo.json'))
    ap.add_argument('--prompts', action='store_true', help='step 1: write wearer_blade_prompts.csv')
    a = ap.parse_args()
    fights = os.path.abspath(a.fights)
    ds = os.path.abspath(a.dataset) if a.dataset else os.path.join(ROOT, 'data', 'datasets', os.path.basename(fights))
    allrows = []
    for to in sorted(glob.glob(os.path.join(fights, '*', 'trajectory.csv'))):
        to = os.path.dirname(to)
        take = os.path.basename(to)
        if a.takes and not any(take.endswith(k) for k in a.takes.split(',')):
            continue
        video = os.path.join(ds, 'takes', take, 'video.mp4')
        if a.prompts:
            print(json.dumps(prompts(to, video, a.calib)), flush=True)
            continue
        rows = read_take(to, video, a.calib)
        for r in rows:
            r['take'] = take
        allrows += rows
        print(take, len(rows), json.dumps(summarize(rows)), flush=True)
    if a.prompts:
        return
    with open(os.path.join(fights, 'wearer_blade_3d.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['take', 'frame', 'i', 'measured', 'tau', 'p1_x', 'p1_y', 'p1_z', 'dir_x', 'dir_y', 'dir_z', 'n_pts',
                    'how', 'err_p1', 'err_dir_deg', 'err_ghost_p1', 'err_ghost_dir_deg'])
        for r in allrows:
            w.writerow([r['take'], r['frame'], r['i'], r['measured'], r['tau'], *np.round(r['p1'], 4),
                        *np.round(r['dir'], 4), r['n_pts'], r['how']] +
                       [round(r[k], 4) if k in r else '' for k in ('err_p1', 'err_dir_deg', 'err_ghost_p1',
                                                                    'err_ghost_dir_deg')])
    s = {'by_tau': summarize(allrows), 'gap_detections': sum(1 for r in allrows if not r['measured']),
         'by_how': {h: summarize([r for r in allrows if r['how'] == h]) for h in ('ghost_hilt_on_line', 'tip_minus_length')}}
    json.dump(s, open(os.path.join(fights, 'wearer_blade_assess.json'), 'w'), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()


INTERP_DET = 0.12       # s: between two blade detections this close, the hilt / direction are interpolated


def per_step(fights, take, n):
    """wearer_blade_3d.csv (gap detections of this take) -> per-step hilt and direction (nan = none)."""
    P, D = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    p = os.path.join(fights, 'wearer_blade_3d.csv')
    if not os.path.exists(p):
        return P, D
    for r in csv.DictReader(open(p)):
        if r['take'] != take or r['measured'] == '1':
            continue
        i = int(r['i'])
        if 0 <= i < n:
            P[i] = [float(r[f'p1_{a}']) for a in 'xyz']
            D[i] = [float(r[f'dir_{a}']) for a in 'xyz']
    idx = np.flatnonzero(np.isfinite(P).all(1))
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= INTERP_DET * RATE:
            u = ((np.arange(a + 1, b) - a) / (b - a))[:, None]
            P[a + 1:b] = P[a] + (P[b] - P[a]) * u
            D[a + 1:b] = fst.unit(D[a] + (D[b] - D[a]) * u)
    return P, D


def sigma_fn(fights):
    """The blade's hilt sigma by tau from wearer_blade_assess.json (median * 1.25; inf if not assessed)."""
    p = os.path.join(fights, 'wearer_blade_assess.json')
    if not os.path.exists(p):
        return lambda tau: np.inf
    bt = json.load(open(p))['by_tau']
    pts = sorted((float(t), v['blade_p1_m']) for t, v in bt.items() if v.get('blade_p1_m') is not None and v['n'] >= 5)
    if not pts:
        return lambda tau: np.inf
    t, s = zip(*pts)
    return lambda tau: float(np.interp(tau, t, s)) * 1.25
