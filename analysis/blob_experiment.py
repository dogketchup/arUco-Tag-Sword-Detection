#!/usr/bin/env python3
"""Experiment: the cubes as mocap-style BLOB markers, under the existing room light (no new markers).

    python analysis/blob_experiment.py recordings/svm_guards_20261129_011821 [--frames 1500] [--crops 12]

ArUco needs ~2 px per code cell to DECODE a tag; a bright blob only needs to be FOUND. Each cube's white plates
form a bright, roughly cube-sized region even when its codes are unreadable. Per frame and cube:
  1. predict the cube centre with a copy of the rigid filter (measurement up to --max-age s old);
  2. in each eye, search a window around the projection (3 sigma + the cube) for a bright blob of the expected
     size: Otsu threshold inside the window, a closing that fills the black code cells, connected components,
     area within 0.25-4x the projected cube, nearest the prediction;
  3. both eyes: triangulate the two centroids (undistorted, with the stereo calibration).
Evaluation:
  - frames where the cube DID decode: blob centroid vs the decoded cube centre (2-D px, 3-D mm) -> how precise a
    blob measurement would be;
  - frames where it did NOT decode: how often a blob is found (one eye / both) inside the prediction's 3-sigma
    gate, and the error vs the next decoded position within --truth-window s -> how much coverage it could add.
Writes export/blob_experiment/<session>/summary.json and example crops (prediction = blue, blob = green,
truth = red when decoded).
"""
import argparse
import copy
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from shinai.camera import Calibration, Source  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402

CUBE_M = {'base': 0.060, 'tip': 0.043}            # visible size of the cube's tag block (swords.json extents)


def predict(tr, track, t, max_age):
    """Predicted cube centres (camera 1) + 3x3 covariance, from a COPY of the rigid filter."""
    rk = track.rkf
    if not rk.ok or rk.t_meas is None or t - rk.t_meas > max_age:
        return {}
    rk = copy.deepcopy(rk)
    rk.predict(t)
    st = rk.state(t)
    if st is None:
        return {}
    p1, _, p2, _, _ = st
    Wi = np.linalg.inv(tr.world.T)
    cam = lambda P: Wi[:3, :3] @ P + Wi[:3, 3]                    # noqa: E731
    rot = lambda C: Wi[:3, :3] @ C @ Wi[:3, :3].T                # noqa: E731
    a = rk.R @ rk.T_tip[:3, 3]
    J = np.zeros((3, 12))
    J[:, 0:3] = np.eye(3)
    J[:, 3:6] = -np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return {'base': (cam(np.asarray(p1)), rot(rk.P[0:3, 0:3])), 'tip': (cam(np.asarray(p2)), rot(J @ rk.P @ J.T))}


def to_eye(cal, X, eye):
    return X if eye == 0 else cal.T21[:3, :3] @ X + cal.T21[:3, 3]


def project(cal, X, eye):
    Xe = to_eye(cal, X, eye)
    if Xe[2] < 0.1:
        return None
    return cv2.projectPoints(Xe.reshape(1, 3), np.zeros(3), np.zeros(3), cal.K[eye], cal.D[eye])[0].reshape(2)


def img_sigma(cal, X, C, eye):
    Xe = to_eye(cal, X, eye)
    Re = np.eye(3) if eye == 0 else cal.T21[:3, :3]
    K = cal.K[eye]
    x, y, z = Xe
    J = np.array([[K[0, 0] / z, 0, -K[0, 0] * x / z ** 2], [0, K[1, 1] / z, -K[1, 1] * y / z ** 2]])
    S = J @ (Re @ C @ Re.T) @ J.T
    return S


def find_blob(gray, uv, S, size_px, max_half=300, loose=False):
    """Bright cube-sized blob near uv inside the 3-sigma ellipse (+ the cube). -> (centroid, area) or None."""
    # The filter's image sigma is ~17x its real error here (205 px vs a 12 px median prediction error), so a
    # 3-sigma window spans the room; search a radius matched to the measured prediction error instead.
    radius = max(1.5 * size_px, 50.0)
    half = int(min(max_half, radius + size_px))
    x0, y0 = int(uv[0]) - half, int(uv[1]) - half
    h, w = gray.shape
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + 2 * half), min(h, y0 + 2 * half)
    if xb - xa < 8 or yb - ya < 8:
        return None
    win = gray[ya:yb, xa:xb]
    _, bw = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(3, int(size_px / 4) | 1)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    thr, _ = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw)
    exp_area = size_px ** 2
    Si = np.linalg.inv(S + np.eye(2) * (size_px / 2) ** 2)
    best = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if not (0.25 if loose else 0.5) * exp_area <= area <= (4 if loose else 2) * exp_area:
            continue
        bwid, bhei = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if max(bwid, bhei) > 3 * min(bwid, bhei) + 2:                 # not a long streak (the blade, a lamp edge)
            continue
        if not loose:                               # cube-like: a white block WITH dark code cells, brighter than around
            bx, by = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            inner = win[by:by + bhei, bx:bx + bwid][lab[by:by + bhei, bx:bx + bwid] == i]
            dark = float(np.mean(inner < thr))
            ring = cv2.dilate((lab == i).astype(np.uint8), np.ones((k, k), np.uint8)) - (lab == i).astype(np.uint8)
            around = win[ring > 0]
            if not 0.15 <= dark <= 0.6 or not len(around) or np.mean(inner[inner >= thr]) < np.mean(around) + 25:
                continue
        c = cents[i] + [xa, ya]
        d2 = float(np.linalg.norm(c - uv))
        if d2 > radius:
            continue
        if best is None or d2 < best[2]:
            best = (c, area, d2)
    return best


def find_texture(gray, sat, uv, size_px, max_half=300, max_sat=70):
    """Black-and-white CHECKER texture near uv: tags are achromatic AND full of strong corners (code cells meet in two
    directions); walls / ceilings are achromatic but smooth, clothes and furniture are textured but weaker or coloured.
    Score = density of strong min-eigenvalue corners on low-saturation pixels, over a cube-sized box; the peak
    within the search radius is the candidate. -> (centre, score, distance) or None."""
    radius = max(1.5 * size_px, 50.0)
    half = int(min(max_half, radius + size_px))
    x0, y0 = int(uv[0]) - half, int(uv[1]) - half
    h, w = gray.shape
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + 2 * half), min(h, y0 + 2 * half)
    if xb - xa < 12 or yb - ya < 12:
        return None
    win = gray[ya:yb, xa:xb].astype(np.float32)
    ev = cv2.cornerMinEigenVal(win, blockSize=3, ksize=3)
    strong = (ev > max(0.02 * 255 ** 2 / 100, np.percentile(ev, 99) * 0.25)) & (sat[ya:yb, xa:xb] < max_sat)
    k = max(5, int(size_px) | 1)
    dens = cv2.boxFilter(strong.astype(np.float32), -1, (k, k))
    lo, hi = np.percentile(dens, 50), dens.max()
    if hi < 0.06:                                                    # < 6% of a cube-sized box are tag corners
        return None
    yy, xx = np.unravel_index(np.argmax(dens), dens.shape)
    c = np.array([xx + xa, yy + ya], float)
    d = float(np.linalg.norm(c - uv))
    if d > radius or hi < 3 * max(lo, 1e-3):
        return None
    return (c, float(hi), d)


def triangulate(cal, u1, u2):
    p1 = cv2.undistortPoints(u1.reshape(1, 1, 2), cal.K[0], cal.D[0]).reshape(2)
    p2 = cv2.undistortPoints(u2.reshape(1, 1, 2), cal.K[1], cal.D[1]).reshape(2)
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([cal.T21[:3, :3], cal.T21[:3, 3:4]])
    X = cv2.triangulatePoints(P1, P2, p1.reshape(2, 1), p2.reshape(2, 1))
    return (X[:3] / X[3]).reshape(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session', help='a recording folder with raw.avi (+ frames.csv, meta.json)')
    ap.add_argument('--frames', type=int, default=0, help='stop after this many frames (0 = all)')
    ap.add_argument('--max-age', type=float, default=2.0, help='s since the last measurement to still predict')
    ap.add_argument('--truth-window', type=float, default=0.35, help='s to the next decode, for undecoded frames')
    ap.add_argument('--crops', type=int, default=12)
    ap.add_argument('--detector', choices=['blob', 'texture'], default='texture',
                    help='blob: bright cube-sized region; texture: achromatic black/white corner density')
    a = ap.parse_args()
    sess = a.session.rstrip('/')
    meta = json.load(open(os.path.join(sess, 'meta.json')))
    calp = meta.get('calibration') or os.path.join(ROOT, 'calibration', 'stereo.json')
    cal = Calibration(calp if os.path.isabs(calp) else os.path.join(ROOT, calp))
    if not cal.stereo:
        sys.exit('needs a stereo recording')
    model = Model()
    tr = Tracker(model, cal, world='camera', rigid=True, roi=True, shaft_lines=True)
    raw = next(p for p in (os.path.join(sess, 'raw.avi'), os.path.join(sess, 'raw.mp4')) if os.path.exists(p))
    src = Source(f'video:{raw},sbs')
    out = os.path.join(ROOT, 'export', 'blob_experiment', f'{os.path.basename(sess)}_{a.detector}')
    os.makedirs(out, exist_ok=True)
    dec_err2, dec_err3, und, crops = [], [], [], 0
    stats = {'decoded': 0, 'decoded_blob_both': 0, 'undecoded_predicted': 0, 'undecoded_blob_one': 0,
             'undecoded_blob_both': 0}
    truth = {}                                                       # (sword, cube) -> [(t, X)]
    k = 0
    while True:
        r = src.read()
        if r is None or (a.frames and k >= a.frames):
            break
        f1, f2, t = r
        preds = {track.sword.name: predict(tr, track, t, a.max_age) for track in tr.tracks}
        tr.process(f1, f2, t)
        g = [cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)]
        sats = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[:, :, 1] for f in (f1, f2)] if a.detector == 'texture' else None
        for track in tr.tracks:
            sw = track.sword.name
            for cube in ('base', 'tip'):
                dec_T = track.prev_base if cube == 'base' else track.prev_tip
                dec = (track.t_base if cube == 'base' else track.t_tip) == t
                Xt = dec_T[:3, 3] if dec else None
                if dec:
                    truth.setdefault((sw, cube), []).append((t, Xt))
                if cube not in preds[sw]:
                    continue
                Xp, C = preds[sw][cube]
                found = []
                for eye in (0, 1):
                    uv = project(cal, Xp, eye)
                    if uv is None:
                        found.append(None)
                        continue
                    S = img_sigma(cal, Xp, C, eye)
                    size_px = cal.K[eye][0, 0] * CUBE_M[cube] / max(to_eye(cal, Xp, eye)[2], 0.1)
                    found.append(find_texture(g[eye], sats[eye], uv, size_px) if a.detector == 'texture'
                                 else find_blob(g[eye], uv, S, size_px))
                both = found[0] is not None and found[1] is not None
                Xb = triangulate(cal, found[0][0], found[1][0]) if both else None
                if dec:
                    stats['decoded'] += 1
                    for eye in (0, 1):
                        if found[eye] is not None:
                            ut = project(cal, Xt, eye)
                            if ut is not None:
                                dec_err2.append(float(np.linalg.norm(found[eye][0] - ut)))
                    if both:
                        stats['decoded_blob_both'] += 1
                        dec_err3.append(float(np.linalg.norm(Xb - Xt)) * 1000)
                else:
                    stats['undecoded_predicted'] += 1
                    stats['undecoded_blob_one'] += int(any(f is not None for f in found))
                    stats['undecoded_blob_both'] += int(both)
                    if both:
                        und.append((sw, cube, t, Xb))
                    if found[0] is not None and crops < a.crops and k % 7 == 0:
                        uv = project(cal, Xp, 0)
                        c = found[0][0]
                        s = int(min(240, max(80, 4 * cal.K[0][0, 0] * CUBE_M[cube] / max(Xp[2], 0.1))))
                        x0, y0 = int(c[0]) - s // 2, int(c[1]) - s // 2
                        vis = f1.copy()
                        cv2.circle(vis, tuple(int(v) for v in uv), 6, (255, 120, 0), 2)
                        cv2.circle(vis, tuple(int(v) for v in c), 6, (0, 230, 0), 2)
                        crop = vis[max(0, y0):y0 + s, max(0, x0):x0 + s]
                        if crop.size:
                            crop = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_NEAREST)
                            cv2.imwrite(os.path.join(out, f'undecoded_{sw}_{cube}_f{k}.jpg'), crop)
                            crops += 1
        k += 1
        if k % 300 == 0:
            print(f'frame {k}', flush=True)
    # undecoded blobs vs the next decode within truth_window
    nxt = []
    for sw, cube, t, Xb in und:
        ts = [(tt, X) for tt, X in truth.get((sw, cube), []) if 0 < tt - t <= a.truth_window]
        if ts:
            nxt.append(float(np.linalg.norm(Xb - ts[0][1])) * 1000)
    q = lambda v: None if not v else {'n': len(v), 'median': round(float(np.median(v)), 1),     # noqa: E731
                                      'p90': round(float(np.percentile(v, 90)), 1)}
    res = {'session': os.path.basename(sess), 'detector': a.detector, 'frames': k, 'counts': stats,
           'decoded_blob_error_px': q(dec_err2), 'decoded_blob_error_3d_mm': q(dec_err3),
           'undecoded_blob_vs_next_decode_mm': q(nxt),
           'note': 'undecoded error includes the motion until the next decode (<= truth_window s)'}
    json.dump(res, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))
    print(f'crops: {os.path.relpath(out, ROOT)}')


if __name__ == '__main__':
    main()
