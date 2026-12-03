#!/usr/bin/env python3
"""PARRY annotation on the opponent-stick detections: where the opponent's shinai (analysis/fight_stick_detect.py:
YOLO-World + MobileSAM line, left eye) CROSSES the wearer's tag-tracked blade in the image, and how far apart the two
blades are there in depth, read STEREOGRAPHICALLY from the two eyes (offline, main venv: OpenCV only).

    python analysis/fight_parry.py data/fights/shinai_takes_20261129 --dataset data/datasets/shinai_takes_20261129 \
        [--takes 133104] [--calib calibration/stereo.json]

Per stick detection (the same rejections as the fusion: a stick along the wearer's blade or touching the bottom
edge is the wearer's own) at a step where the wearer's sword was measured (key / interp):
1. CROSSING: the wearer's blade (hilt -> tip, trajectory.csv) projected into the left eye; the 2-D intersection of
   the two segments (the stick's extended by EXTEND of its length), the lines at least MIN_CROSS_DEG apart;
2. STEREO DEPTH: both eyes rectified (the calibration's R1/P1, R2/P2, scaled to the video); points along EACH blade
   within SAMPLE_PX of the crossing (not within CLEAR_PX of the other blade, whose pixels would mix in) are matched
   into the right eye by normalised cross-correlation of a PATCH x PATCH patch along the same row (+-DV_PX for the
   residual row error), sub-pixel; Z = f B / disparity; a robust straight-line fit of Z along the blade gives Z AT
   the crossing. A blade within MIN_ROW_DEG of horizontal in the rectified image is not read (the match along a
   row is ambiguous for a line along the row). The 6 cm baseline gives ~20-60 px of disparity at 0.5-2 m: ~1 px
   = 2-7 cm.
3. The wearer's blade depth at the crossing from its TAGS (the point of the blade on the crossing pixel's ray)
   checks the stereo reading (stereo_vs_tags_m);
4. GAP = opponent stereo depth - wearer depth (tags) at the crossing: |gap| <= CONTACT_M -> 'contact' = a PARRY /
   bind (the blades touch where they cross), else 'apart' (they only cross in the image); 'unread' when the
   opponent's stick could not be read. The impact detector's nearest event (synth_events.json, within IMPACT_DT s)
   is attached.
Output (in the take's fights dir): opponent_crossings.csv, opponent_crossings.json, review_parry.jpg (a contact
sheet: wearer's blade orange, opponent's stick magenta with its ORIENTED box yellow - annotation only - the stereo
samples as dots, the crossing ring red = contact / white = apart / grey = unread, and the depths).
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
import fight_stick as fst  # noqa: E402

EXTEND = 0.15           # the stick segment is extended by this fraction of its length at both ends
MIN_CROSS_DEG = 15.0    # the two lines must cross at least this steeply
SAMPLE_PX = 90          # stereo samples along each blade within this many px of the crossing
STEP_PX = 6
CLEAR_PX = 16           # ... but not within this many px of the other blade
PATCH = 15              # px, NCC patch (odd)
DV_PX = 3               # px of residual row error searched
D_MIN, D_MAX = 3, 200   # px disparity
MIN_NCC = 0.7
MIN_UNIQUE = 0.02       # best NCC - second best (away from the peak)
MIN_TEX = 6.0           # grey-level std of the patch
MIN_ROW_DEG = 20.0      # a blade this close to horizontal (rectified) is not read
MIN_SAMPLES = 3
CONTACT_M = 0.10        # |gap| at the crossing for 'contact'
IMPACT_DT = 0.2         # s
RATE = 60.0             # trajectory.csv rate

FIELDS = ['frame', 't', 't_rel', 'u', 'v', 'cross_deg', 'wearer_z_tags', 'wearer_z_stereo', 'wearer_n', 'opp_z_stereo',
          'opp_n', 'gap_m', 'label', 'impact_kind', 'impact_dt', 'stick_tip_u', 'stick_tip_v', 'stick_butt_u',
          'stick_butt_v', 'thick_px', 'wearer_u1', 'wearer_v1', 'wearer_u2', 'wearer_v2']


def seg_intersection(a1, a2, b1, b2, extend=0.0):
    """2-D intersection of segment a (extended by `extend` of its length at both ends) and segment b -> (point,
    s along a in [0, 1], s along b) or None."""
    a1, a2, b1, b2 = (np.asarray(x, float) for x in (a1, a2, b1, b2))
    da, db = a2 - a1, b2 - b1
    den = da[0] * db[1] - da[1] * db[0]
    if abs(den) < 1e-9:
        return None
    w = b1 - a1
    sa = (w[0] * db[1] - w[1] * db[0]) / den
    sb = (w[0] * da[1] - w[1] * da[0]) / den
    if not (-extend <= sa <= 1 + extend and 0 <= sb <= 1):
        return None
    return a1 + sa * da, sa, sb


def point_line_dist(p, a, b):
    d = fst.unit(np.asarray(b, float) - a)
    w = np.asarray(p, float) - a
    return abs(w[0] * d[1] - w[1] * d[0])


class Stereo:
    """Rectified stereo for the video's eye size: pixels -> rectified pixels, NCC matching along rows, depth."""

    def __init__(self, cal_path, eye_w):
        import cv2
        from shinai.camera import Calibration
        cal = Calibration(cal_path)
        if eye_w and eye_w != cal.size[0][0]:
            cal = cal.scaled(eye_w / cal.size[0][0])
        self.cal = cal
        self.maps = cal.rectify_maps()
        self.f = float(cal.P1[0, 0])
        self.B = abs(float(cal.P2[0, 3]) / float(cal.P2[0, 0]))
        self.cv2 = cv2

    def rect(self, eye, uv):
        c = self.cal
        K, D = c.K[eye], c.D[eye]
        R, P = (c.R1, c.P1) if eye == 0 else (c.R2, c.P2)
        return self.cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, D, R=R, P=P).reshape(-1, 2)

    def images(self, frame_bgr, eye_w):
        cv2 = self.cv2
        L = cv2.remap(cv2.cvtColor(frame_bgr[:, :eye_w], cv2.COLOR_BGR2GRAY), *self.maps[0], cv2.INTER_LINEAR)
        R = cv2.remap(cv2.cvtColor(frame_bgr[:, eye_w:2 * eye_w], cv2.COLOR_BGR2GRAY), *self.maps[1], cv2.INTER_LINEAR)
        return L, R

    def match(self, L, R, x, y):
        """Disparity of the left-rectified pixel (x, y) by NCC along the row in the right image, or nan."""
        cv2 = self.cv2
        h = PATCH // 2
        xi, yi = int(round(x)), int(round(y))
        H, W = L.shape
        if not (h + DV_PX <= yi < H - h - DV_PX and h <= xi < W - h):
            return np.nan
        tpl = L[yi - h:yi + h + 1, xi - h:xi + h + 1].astype(np.float32)
        if tpl.std() < MIN_TEX:
            return np.nan
        x0, x1 = max(0, xi - D_MAX - h), xi - D_MIN + h + 1
        if x1 - x0 < PATCH + 2:
            return np.nan
        strip = R[yi - h - DV_PX:yi + h + DV_PX + 1, x0:x1].astype(np.float32)
        res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
        r, c = np.unravel_index(int(np.argmax(res)), res.shape)
        best = float(res[r, c])
        if best < MIN_NCC:
            return np.nan
        rest = res.copy()
        rest[:, max(0, c - 3):c + 4] = -1
        if rest.size and best - float(rest.max()) < MIN_UNIQUE:
            return np.nan
        dc = 0.0
        if 0 < c < res.shape[1] - 1:                                   # sub-pixel (parabola along the row)
            a, b_, cc = res[r, c - 1], res[r, c], res[r, c + 1]
            den = a - 2 * b_ + cc
            dc = 0.5 * (a - cc) / den if abs(den) > 1e-9 else 0.0
        xr = x0 + c + dc + h
        return xi - xr + (x - xi)

    def z(self, disp):
        return self.f * self.B / disp if disp and disp > 0 else np.nan


def read_blade(st, L, R, p0, d, other_a, other_b):
    """Stereo depth along a blade (left-eye pixels: the crossing p0, direction d) at the crossing: samples within
    SAMPLE_PX, not within CLEAR_PX of the other blade; robust line fit of Z along the blade -> (Z at p0, n, samples)."""
    ss, pts = [], []
    for s in np.arange(-SAMPLE_PX, SAMPLE_PX + 1, STEP_PX):
        p = p0 + s * d
        if point_line_dist(p, other_a, other_b) < CLEAR_PX:
            continue
        ss.append(s)
        pts.append(p)
    if not pts:
        return np.nan, 0, []
    rl = st.rect(0, np.array(pts))
    dr = st.rect(0, np.array([p0, p0 + 40 * d]))
    row_deg = math.degrees(math.atan2(abs(dr[1, 1] - dr[0, 1]), abs(dr[1, 0] - dr[0, 0]) + 1e-9))
    if row_deg < MIN_ROW_DEG:
        return np.nan, 0, []
    S, Z, used = [], [], []
    for s, p, q in zip(ss, pts, rl):
        z = st.z(st.match(L, R, q[0], q[1]))
        if np.isfinite(z) and 0.2 < z < 6.0:
            S.append(s)
            Z.append(z)
            used.append(p)
    if len(Z) < MIN_SAMPLES:
        return np.nan, len(Z), used
    S, Z = np.array(S, float), np.array(Z)
    med = np.median(Z)
    mad = 1.4826 * np.median(np.abs(Z - med)) + 0.01
    keep = np.abs(Z - med) <= 2.5 * mad
    if keep.sum() < MIN_SAMPLES:
        return float(med), int(len(Z)), used
    if np.ptp(S[keep]) > 20:
        a, b = np.polyfit(S[keep], Z[keep], 1)
        z0 = float(b)
        if not (Z[keep].min() - 0.15 <= z0 <= Z[keep].max() + 0.15):
            z0 = float(np.median(Z[keep]))
    else:
        z0 = float(np.median(Z[keep]))
    return z0, int(keep.sum()), [u for u, k in zip(used, keep) if k]


def wearer_at(cam, st, p1, p2, uv):
    """The point of the wearer's blade (3-D, upright frame) on the pixel uv's ray -> its rectified depth."""
    r = cam.rays([uv])[0]
    d = fst.unit(p2 - p1)
    w0 = cam.c - p1
    a, b, c, dd, e = 1.0, float(r @ d), 1.0, float(r @ w0), float(d @ w0)
    den = a * c - b * b
    if den < 1e-9:
        return np.nan
    t = (b * e - c * dd) / den                                       # along the ray
    s = (a * e - b * dd) / den                                       # along the blade
    s = float(np.clip(s, 0, np.linalg.norm(p2 - p1)))
    X = p1 + s * d
    camx = (X - cam.c) @ cam.R                                       # camera-1 coordinates
    return float((st.cal.R1 @ camx)[2])


def load_traj(take_out, wearer):
    rows = list(csv.DictReader(open(os.path.join(take_out, 'trajectory.csv'))))
    g = lambda r, k: float(r[k]) if r[k] not in ('', None) else np.nan      # noqa: E731
    P1 = np.array([[g(r, f'{wearer}_p1_{a}') for a in 'xyz'] for r in rows])
    P2 = np.array([[g(r, f'{wearer}_p2_{a}') for a in 'xyz'] for r in rows])
    kind = np.array([r[f'{wearer}_kind'] for r in rows])
    return P1, P2, kind


def take_t0(take_out):
    """The trajectory's time zero: the first capture time of any sword in poses.csv (as fight_keyframes.py)."""
    first = {}
    for r in csv.DictReader(open(os.path.join(take_out, 'poses.csv'))):
        if r['sword'] not in first:
            first[r['sword']] = float(r['cap_t']) if r['cap_t'] else int(r['frame']) / 119.0
    return min(first.values())


def crossings_take(take_out, video, cal_path, review_n=12):
    import cv2
    stick_csv = os.path.join(take_out, 'opponent_stick.csv')
    ev = json.load(open(os.path.join(take_out, 'events.json')))
    if not os.path.exists(stick_csv) or not os.path.exists(video):
        return None
    wearer = next((n for n, r in ev.get('roles', {}).items() if r == 'wearer'), 'sword_1')
    P1, P2, kind = load_traj(take_out, wearer)
    t0 = take_t0(take_out)
    impacts = [e for e in json.load(open(os.path.join(take_out, 'synth_events.json'))).get('events', [])] \
        if os.path.exists(os.path.join(take_out, 'synth_events.json')) else []
    cap = cv2.VideoCapture(video)
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    cam = fst.Camera(cal_path, eye_w)
    st = Stereo(cal_path, eye_w)
    stats = {'sticks': 0, 'kept': 0, 'wearer_measured': 0, 'crossings': 0}
    out, review = [], []
    for r in csv.DictReader(open(stick_csv)):
        if r['found'] != '1':
            continue
        stats['sticks'] += 1
        tip = np.array([float(r['tip_u']), float(r['tip_v'])])
        butt = np.array([float(r['butt_u']), float(r['butt_v'])])
        t = float(r['t'])
        i = int(round((t - t0) * RATE))
        if not (0 <= i < len(kind)) or kind[i] not in ('key', 'interp'):
            continue
        stats['wearer_measured'] += 1
        if max(tip[1], butt[1]) >= cam.h - fst.BOTTOM_PX or fst.wearer_crossing(cam, tip, butt, P1[i], P2[i]):
            continue
        stats['kept'] += 1
        w = cam.project([P1[i], P2[i]])
        if not np.isfinite(w).all():
            continue
        x = seg_intersection(butt, tip, w[0], w[1], EXTEND)
        if x is None:
            continue
        p0 = x[0]
        ang = fst.line_angle_deg(tip - butt, w[1] - w[0])
        if ang < MIN_CROSS_DEG:
            continue
        stats['crossings'] += 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r['frame']))
        ok, img = cap.read()
        if not ok:
            continue
        L, R = st.images(img, eye_w)
        z_opp, n_opp, s_opp = read_blade(st, L, R, p0, fst.unit(tip - butt), w[0], w[1])
        z_w, n_w, s_w = read_blade(st, L, R, p0, fst.unit(w[1] - w[0]), butt, tip)
        z_tags = wearer_at(cam, st, P1[i], P2[i], p0)
        gap = z_opp - z_tags if np.isfinite(z_opp) and np.isfinite(z_tags) else np.nan
        label = 'unread' if not np.isfinite(gap) else ('contact' if abs(gap) <= CONTACT_M else 'apart')
        t_rel = t - t0
        near = min(impacts, key=lambda e: abs(e['t'] - t_rel), default=None)
        imp = near if near is not None and abs(near['t'] - t_rel) <= IMPACT_DT else None
        row = {'frame': int(r['frame']), 't': round(t, 4), 't_rel': round(t_rel, 3), 'u': round(float(p0[0]), 1),
               'v': round(float(p0[1]), 1), 'cross_deg': round(ang, 1), 'wearer_z_tags': _r(z_tags),
               'wearer_z_stereo': _r(z_w), 'wearer_n': n_w, 'opp_z_stereo': _r(z_opp), 'opp_n': n_opp, 'gap_m': _r(gap),
               'label': label, 'impact_kind': imp.get('kind', '') if imp else '',
               'impact_dt': round(imp['t'] - t_rel, 3) if imp else '', 'stick_tip_u': tip[0], 'stick_tip_v': tip[1],
               'stick_butt_u': butt[0], 'stick_butt_v': butt[1], 'thick_px': float(r['thick_px'] or 12),
               'wearer_u1': round(float(w[0, 0]), 1), 'wearer_v1': round(float(w[0, 1]), 1),
               'wearer_u2': round(float(w[1, 0]), 1), 'wearer_v2': round(float(w[1, 1]), 1)}
        out.append(row)
        review.append((row, np.ascontiguousarray(img[:, :eye_w]), s_opp, s_w))
    cap.release()
    with open(os.path.join(take_out, 'opponent_crossings.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, FIELDS)
        wr.writeheader()
        wr.writerows(out)
    sv = [abs(o['wearer_z_stereo'] - o['wearer_z_tags']) for o in out
          if o['wearer_z_stereo'] != '' and o['wearer_z_tags'] != '']
    info = {'take': os.path.basename(take_out.rstrip('/')), **stats,
            'read': sum(o['label'] != 'unread' for o in out),
            'contact': sum(o['label'] == 'contact' for o in out), 'apart': sum(o['label'] == 'apart' for o in out),
            'with_impact': sum(bool(o['impact_kind']) for o in out),
            'contact_with_impact': sum(o['label'] == 'contact' and bool(o['impact_kind']) for o in out),
            'stereo_vs_tags_m': {'n': len(sv), 'median': round(float(np.median(sv)), 3) if sv else None,
                                 'p75': round(float(np.percentile(sv, 75)), 3) if sv else None},
            '_abs_err': sv, 'baseline_m': round(st.B, 4), 'f_px': round(st.f, 1)}
    json.dump({k: v for k, v in info.items() if not k.startswith('_')},
              open(os.path.join(take_out, 'opponent_crossings.json'), 'w'), indent=1)
    if review:
        write_review(review, review_n, os.path.join(take_out, 'review_parry.jpg'))
    return info


def _r(x, n=3):
    return round(float(x), n) if x is not None and np.isfinite(x) else ''


def write_review(review, n, path):
    import cv2
    from fight_stick_detect import obb_corners
    order = {'contact': 0, 'apart': 1, 'unread': 2}
    review = sorted(review, key=lambda x: (order[x[0]['label']], not x[0]['impact_kind'], x[0]['t']))[:n]
    review.sort(key=lambda x: x[0]['t'])
    tiles = []
    for row, im, s_opp, s_w in review:
        im = im.copy()
        w1, w2 = (int(row['wearer_u1']), int(row['wearer_v1'])), (int(row['wearer_u2']), int(row['wearer_v2']))
        cv2.line(im, w1, w2, (0, 140, 255), 3, cv2.LINE_AA)
        tip = (row['stick_tip_u'], row['stick_tip_v'])
        butt = (row['stick_butt_u'], row['stick_butt_v'])
        cv2.polylines(im, [obb_corners(tip, butt, row['thick_px']).round().astype(np.int32)], True, (0, 220, 255), 1,
                      cv2.LINE_AA)
        cv2.line(im, tuple(int(v) for v in butt), tuple(int(v) for v in tip), (255, 0, 255), 2, cv2.LINE_AA)
        for p in s_opp:
            cv2.circle(im, (int(p[0]), int(p[1])), 3, (255, 0, 255), -1)
        for p in s_w:
            cv2.circle(im, (int(p[0]), int(p[1])), 3, (0, 140, 255), -1)
        col = {'contact': (0, 0, 255), 'apart': (255, 255, 255), 'unread': (150, 150, 150)}[row['label']]
        c = (int(row['u']), int(row['v']))
        cv2.circle(im, c, 16, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.circle(im, c, 16, col, 3, cv2.LINE_AA)
        f = lambda x: f'{x:.2f} m' if x != '' else '-'                     # noqa: E731
        head = ('crossing: opponent depth not read' if row['label'] == 'unread' else
                f"PARRY: blades touch (gap {100 * row['gap_m']:+.0f} cm)" if row['label'] == 'contact' else
                f"crossing only: {100 * row['gap_m']:+.0f} cm apart in depth")
        lines = [head, f"wearer blade {f(row['wearer_z_tags'])} tags | {f(row['wearer_z_stereo'])} stereo",
                 f"opponent stick {f(row['opp_z_stereo'])} stereo  ({row['opp_n']} pts)",
                 f"t={row['t_rel']:.2f}s  cross {row['cross_deg']:.0f} deg" +
                 (f"  impact: {row['impact_kind']} {row['impact_dt']:+.2f}s" if row['impact_kind'] else '')]
        for k, txt in enumerate(lines):
            y = 26 + 26 * k
            cv2.putText(im, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(im, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col if k == 0 else (255, 255, 255), 2,
                        cv2.LINE_AA)
        tiles.append(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fights', help='data/fights/<dataset>')
    ap.add_argument('--dataset', help='data/datasets/<dataset> (the videos; default: data/datasets/<same name>)')
    ap.add_argument('--takes')
    ap.add_argument('--calib', default=os.path.join(ROOT, 'calibration', 'stereo.json'))
    a = ap.parse_args()
    fights = os.path.abspath(a.fights)
    ds = os.path.abspath(a.dataset) if a.dataset else os.path.join(ROOT, 'data', 'datasets', os.path.basename(fights))
    pooled, errs = {}, []
    for td in sorted(glob.glob(os.path.join(fights, '*', ''))):
        take = os.path.basename(os.path.dirname(td))
        if a.takes and not any(take.endswith(k) for k in a.takes.split(',')):
            continue
        info = crossings_take(td, os.path.join(ds, 'takes', take, 'video.mp4'), a.calib)
        if not info:
            continue
        errs += info.pop('_abs_err')
        print(json.dumps(info), flush=True)
        for k, v in info.items():
            if isinstance(v, int):
                pooled[k] = pooled.get(k, 0) + v
    pooled['stereo_vs_tags_m'] = {'n': len(errs), 'median': round(float(np.median(errs)), 3) if errs else None,
                                  'p75': round(float(np.percentile(errs, 75)), 3) if errs else None}
    json.dump(pooled, open(os.path.join(fights, 'crossings_summary.json'), 'w'), indent=1)
    print('pooled:', json.dumps(pooled))


if __name__ == '__main__':
    main()
