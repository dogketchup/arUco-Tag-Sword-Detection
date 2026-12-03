#!/usr/bin/env python3
"""The WEARER's own shinai where its tags were NOT read (offline, TOOLS venv: YOLO-World + MobileSAM, as
analysis/fight_stick_detect.py; `make fights-wearer-blade`). 2-D, left eye; analysis/fight_wearer_blade.py reads its
depth stereographically and fuses it into the wearer's sword.

    <tools venv>/bin/python analysis/fight_wearer_blade_detect.py data/datasets/shinai_takes_20261129 [--takes ...]

Frames: the 60 Hz steps of trajectory.csv where the wearer's sword was not measured (kind not key / interp), at
--rate Hz, between the first and the last sight of a sword (the bout), + measured steps at --val-rate Hz (to check
the result against the tags). Per frame:
1. YOLO-World boxes (CLASSES of the stick detector) that reach the FRAME EDGE (EDGE_PX: the wearer's sword is held
   near the camera and enters from the border) and are big enough (MIN_BOX_AREA); the largest first;
2. MobileSAM with that box (the opponent's body keypoints as negative points), 3 candidate masks -> the most
   elongated one that touches the frame edge, MIN_ELONG long for its thickness, no thicker than MAX_THICK;
3. a robust line -> the BUTT = the end at the frame edge, the TIP = the other end.
Output data/fights/<dataset>/<take>/wearer_blade.csv (+ .json, review_wearer_blade.jpg).
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_stick_detect as fsd  # noqa: E402

OUT = os.path.join(ROOT, 'data', 'fights')
EDGE_PX = 10
MIN_BOX_AREA = 3000
MIN_ELONG = 3.0
MAX_THICK = 160.0
OPP_HAND_PX = 40.0      # a line passing this near the opponent's wrists is the opponent's sword
OPP_STICK_DEG, OPP_STICK_PX = 10.0, 30.0   # ... or lying along the opponent's detected stick (opponent_stick.csv)
N_BOXES = 2             # edge boxes tried (largest first)
FIELDS = ['frame', 't', 'measured', 'tau', 'found', 'cls', 'conf', 'tip_u', 'tip_v', 'butt_u', 'butt_v', 'length_px',
          'thick_px', 'area_px', 'reason']


def frames_to_run(out_dir, rate, val_rate):
    """-> [(frame, capture t, measured)] from trajectory.csv + poses.csv."""
    cap_t = []
    for r in csv.DictReader(open(os.path.join(out_dir, 'poses.csv'))):
        if r['sword'] == 'sword_1' and r['cap_t']:
            cap_t.append((float(r['cap_t']), int(r['frame'])))
    ct = np.array([c for c, _ in cap_t])
    fr = np.array([f for _, f in cap_t])
    seen = [float(r['cap_t']) for r in csv.DictReader(open(os.path.join(out_dir, 'poses.csv')))
            if r['valid'] == '1' and r['measured'] == '1' and r['cap_t']]
    t_first, t_last = min(seen), max(seen)
    ev = json.load(open(os.path.join(out_dir, 'events.json')))
    wearer = next((n for n, r in ev.get('roles', {}).items() if r == 'wearer'), 'sword_1')
    t0 = ct.min()
    out, last = [], {True: -1e9, False: -1e9}
    for r in csv.DictReader(open(os.path.join(out_dir, 'trajectory.csv'))):
        t = float(r['t']) + t0
        if not (t_first <= t <= t_last):
            continue
        meas = r[f'{wearer}_kind'] in ('key', 'interp')
        if t - last[meas] < 1.0 / (val_rate if meas else rate):
            continue
        last[meas] = t
        k = int(np.argmin(np.abs(ct - t)))
        out.append((int(fr[k]), float(ct[k]), meas))
    return out


def touches_edge(mask):
    return bool(mask[:EDGE_PX].any() or mask[-EDGE_PX:].any() or mask[:, :EDGE_PX].any() or mask[:, -EDGE_PX:].any())


def edge_line(mask):
    """Robust line through the mask; butt = the end nearer the image border."""
    import cv2
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    P = np.stack([xs, ys], 1).astype(np.float32)
    if len(P) > 6000:
        P = P[np.random.default_rng(0).choice(len(P), 6000, replace=False)]
    dx, dy, cx, cy = cv2.fitLine(P, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    d, c = np.array([dx, dy], float), np.array([cx, cy], float)
    s = (P - c) @ d
    perp = (P - c) @ np.array([-d[1], d[0]])
    a, b = c + d * np.percentile(s, 1), c + d * np.percentile(s, 99)
    H, W = mask.shape
    border = lambda p: min(p[0], p[1], W - 1 - p[0], H - 1 - p[1])          # noqa: E731
    butt, tip = (a, b) if border(a) <= border(b) else (b, a)
    length = float(np.linalg.norm(tip - butt))
    thick = float(2.0 * np.percentile(np.abs(perp), 90))
    return tip, butt, length, max(thick, 1.0), int(mask.sum())


def seg_dist(p, a, b):
    ab = b - a
    u = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return float(np.linalg.norm(a + u * ab - p))


def opponents(tip, butt, wrists, sticks):
    """Why this line is the OPPONENT's sword ('' = it is not)."""
    for w in wrists:
        if seg_dist(w, butt, tip) < OPP_HAND_PX:
            return "through the opponent's hands"
    d = (tip - butt) / max(np.linalg.norm(tip - butt), 1e-9)
    for st, sb in sticks:
        ds = (st - sb) / max(np.linalg.norm(st - sb), 1e-9)
        ang = np.degrees(np.arccos(min(1.0, abs(float(d @ ds)))))
        mid = 0.5 * (st + sb)
        if ang < OPP_STICK_DEG and abs(float((mid - butt) @ np.array([-d[1], d[0]]))) < OPP_STICK_PX:
            return "along the opponent's stick"
    return ''


def detect_take(take_dir, out_dir, review_n=12):
    """SAM at the GHOST's prompts (wearer_blade_prompts.csv, analysis/fight_wearer_blade.py --prompts)."""
    import cv2
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    from ultralytics.models.sam import Predictor as SAMPredictor
    sam = SAMPredictor(overrides=dict(model=fsd.SAM_W, imgsz=1024, verbose=False, save=False))
    pose = {}
    pp = os.path.join(out_dir, 'opponent_pose.csv')
    if os.path.exists(pp):
        pose = {int(r['frame']): r for r in csv.DictReader(open(pp)) if r['mode'] != 'none'}
    pf = np.array(sorted(pose))
    sticks = {}
    sp_ = os.path.join(out_dir, 'opponent_stick.csv')
    if os.path.exists(sp_):
        for r in csv.DictReader(open(sp_)):
            if r['found'] == '1':
                sticks[int(r['frame'])] = (np.array([float(r['tip_u']), float(r['tip_v'])]),
                                           np.array([float(r['butt_u']), float(r['butt_v'])]))
    sf = np.array(sorted(sticks))
    prompts = list(csv.DictReader(open(os.path.join(out_dir, 'wearer_blade_prompts.csv'))))
    cap = cv2.VideoCapture(os.path.join(take_dir, 'video.mp4'))
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    stats = {'prompts_gap': 0, 'prompts_measured': 0, 'found_gap': 0, 'found_measured': 0}
    review, rows, t0 = [], [], time.time()
    for pr in prompts:
        f, meas = int(pr['frame']), pr['measured'] == '1'
        stats['prompts_measured' if meas else 'prompts_gap'] += 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        L = np.ascontiguousarray(img[:, :eye_w])
        base = [f, pr['t'], int(meas), pr['tau']]
        box = [float(pr[k]) for k in ('box_x1', 'box_y1', 'box_x2', 'box_y2')]
        pos = [[float(pr[f'pos{k}_u']), float(pr[f'pos{k}_v'])] for k in range(3)]
        gtip = np.array([float(pr['ghost_tip_u']), float(pr['ghost_tip_v'])])
        gbutt = np.array([float(pr['ghost_butt_u']), float(pr['ghost_butt_v'])])
        neg, wr = [], []
        if len(pf):
            j = pf[np.argmin(np.abs(pf - f))]
            if abs(j - f) <= 6:
                neg = fsd.negatives_of(pose[j]).tolist()
                wr = list(fsd.wrists_of(pose[j]))
        near_sticks = [sticks[j] for j in sf[np.abs(sf - f) <= 12]] if len(sf) else []
        sam.set_image(L)
        sr = sam(bboxes=[box], points=[pos + neg], labels=[[1] * len(pos) + [0] * len(neg)], multimask_output=True)[0]
        sam.reset_image()
        best, why = None, 'no mask'
        if sr.masks is not None:
            for m in sr.masks.data.cpu().numpy() > 0.5:
                el = edge_line(m)
                if el is None:
                    continue
                tip, butt = el[0], el[1]
                if np.linalg.norm(tip - gtip) + np.linalg.norm(butt - gbutt) > \
                        np.linalg.norm(butt - gtip) + np.linalg.norm(tip - gbutt):
                    tip, butt = butt, tip                           # orient like the ghost
                opp = opponents(tip, butt, wr, near_sticks)
                if opp:
                    why = opp
                elif el[3] > MAX_THICK:
                    why = f'mask too thick ({el[3]:.0f} px)'
                elif el[2] / el[3] < MIN_ELONG:
                    why = f'mask not blade-like ({el[2] / el[3]:.1f})'
                elif best is None or el[2] / el[3] > best[0][2] / best[0][3]:
                    best = ((tip, butt, *el[2:]), m)
        if best is None:
            rows.append(base + [0, '', ''] + [''] * 7 + [why])
            continue
        (tip, butt, length, thick, area_px), mask = best
        stats['found_measured' if meas else 'found_gap'] += 1
        rows.append(base + [1, 'ghost prompt', ''] + [round(float(x), 1) for x in (*tip, *butt)] +
                    [round(length, 1), round(thick, 1), area_px, ''])
        if not meas and len(review) < 300:
            review.append((f, L, box, mask, tip, butt, np.array(pos), f"tau {pr['tau']}s", 0.0, thick))
    cap.release()
    with open(os.path.join(out_dir, 'wearer_blade.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        w.writerows(rows)
    if review:
        fsd.write_review(review, review_n, os.path.join(out_dir, 'review_wearer_blade.jpg'))
    info = {'take': os.path.basename(take_dir), **stats, 'seconds': round(time.time() - t0, 1)}
    json.dump(info, open(os.path.join(out_dir, 'wearer_blade.json'), 'w'), indent=1)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--takes')
    ap.add_argument('--rate', type=float, default=10.0, help='Hz on the gap steps')
    ap.add_argument('--val-rate', type=float, default=2.0, help='Hz on the measured steps (validation)')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    ds = os.path.abspath(a.dataset)
    jobs = []
    for td in sorted(glob.glob(os.path.join(ds, 'takes', '*'))):
        if a.takes and not any(os.path.basename(td).endswith(x) for x in a.takes.split(',')):
            continue
        od = os.path.join(OUT, os.path.basename(ds), os.path.basename(td))
        if not os.path.exists(os.path.join(od, 'wearer_blade_prompts.csv')):
            continue
        if os.path.exists(os.path.join(od, 'wearer_blade.csv')) and not a.force:
            print('done already:', os.path.basename(td))
            continue
        jobs.append((td, od))
    with ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for info in ex.map(detect_take, *zip(*jobs)) if jobs else []:
            print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
