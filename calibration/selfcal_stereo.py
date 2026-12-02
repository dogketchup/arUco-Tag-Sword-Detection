#!/usr/bin/env python3
"""Stereo calibration from ordinary footage: the swords' tag cubes (known, measured geometry) are the target.

    python calibration/selfcal_stereo.py --init calibration/stereo_v2.json \
        --train recordings/svm_guards_fpv_*/raw.avi ... --val recordings/session_20261129_002526/raw.avi
    python calibration/selfcal_stereo.py --check calibration/stereo.json calibration/stereo_v2.json \
        --val recordings/<take>/raw.avi            # only score calibrations on footage (which one fits?)
    make check-calib VIDEO=recordings/<take>/raw.avi

Why: a stereo calibration is only valid for the camera unit it was made on and only while the optics stay put.
Two units of the 3D USB Camera share one USB id (32e4:2b10), and a calibration from the other unit gives tags
triangulated 1.5-3.5x their real size (measured 2026-11-29). Footage with tags seen by both eyes already
contains everything needed to check - and refine - the calibration.

Fit (bundle adjustment, scipy least_squares, Huber loss 1.5 px): every frame where a body (sword cube or
calibration rig) has a tag in BOTH eyes is one observation with its own 6-dof pose; shared unknowns are
camera 2's pose relative to camera 1 and (--model full) both eyes' principal point and k1, k2. Focal lengths stay
as in --init (small cubes cannot separate focal length from distance). Residuals: reprojection of every
detected tag corner in both eyes. Observations still > --outlier px rms after the first pass are dropped.

Scores per video (the same numbers for every candidate calibration):
  rows  median rectified row offset between the eyes for the same corner (px; ~0 when R, T are right)
  scale triangulated tag side / true side (1.00 = stereo depth is right)
  z     PnP depth / stereo depth of each tag (1.00 = the two agree)
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.camera import Calibration  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.pose import estimate, make_detector, triangulate  # noqa: E402


def frames(path, step, limit):
    cap = cv2.VideoCapture(path)
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        n += 1
        if n % step == 0:
            yield n, f
        if limit and n >= limit:
            break
    cap.release()


def collect(videos, cal, step, per_video):
    """[(body, {id: 4x2} left, {id: 4x2} right, T_init)] for frames with a tag shared by both eyes."""
    model = Model()
    det = make_detector(model.dictionary)
    bodies = list(model.bodies())
    obs = []
    for v in videos:
        got = []
        for n, f in frames(v, step, 0):
            w = f.shape[1] // 2
            d1, d2 = det(f[:, :w]), det(f[:, w:])
            for b in bodies:
                o1 = {i: c for i, c in d1.items() if i in b.ids}
                o2 = {i: c for i, c in d2.items() if i in b.ids}
                if not (set(o1) & set(o2)):
                    continue
                pr = estimate(b, d1, d2, cal)
                if pr is None:
                    continue
                got.append((b, o1, o2, pr.T))
        if per_video and len(got) > per_video:                 # spread over the whole video
            got = [got[int(k)] for k in np.linspace(0, len(got) - 1, per_video)]
        print(f'  {os.path.relpath(v, ROOT)}: {len(got)} observations', flush=True)
        obs += got
    return obs


def tag_side(body, i):
    c = body.corners[i]
    return float(np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1)))


def score(cal, videos, step):
    """Per video: rectified row offset, triangulated/true tag size, PnP/stereo depth (shared tags)."""
    model = Model()
    det = make_detector(model.dictionary)
    body_of = {i: b for b in model.bodies() for i in b.ids}
    out = {}
    for v in videos:
        rows, scale, zr = [], [], []
        for n, f in frames(v, step, 0):
            w = f.shape[1] // 2
            if cal.size[0] != (w, f.shape[0]):
                cal = cal.scaled(w / cal.size[0][0])
            d1, d2 = det(f[:, :w]), det(f[:, w:])
            for i in set(d1) & set(d2):
                if i not in body_of:
                    continue
                s = tag_side(body_of[i], i)
                X = triangulate(cal, d1[i], d2[i])
                scale.append(np.mean(np.linalg.norm(X - np.roll(X, 1, 0), axis=1)) / s)
                ra = cv2.undistortPoints(d1[i].reshape(-1, 1, 2), cal.K[0], cal.D[0], R=cal.R1, P=cal.P1).reshape(-1, 2)
                rb = cv2.undistortPoints(d2[i].reshape(-1, 1, 2), cal.K[1], cal.D[1], R=cal.R2, P=cal.P2).reshape(-1, 2)
                rows.extend(rb[:, 1] - ra[:, 1])
                obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * s / 2
                ok, _, tv = cv2.solvePnP(obj, d1[i], cal.K[0], cal.D[0], flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok and X[:, 2].mean() > 0:
                    zr.append(float(tv[2, 0]) / X[:, 2].mean())
        out[os.path.basename(os.path.dirname(v))] = {
            'tags': len(scale),
            'rows': float(np.median(rows)) if rows else None,
            'rows_abs': float(np.median(np.abs(rows))) if rows else None,
            'scale': float(np.median(scale)) if scale else None,
            'scale_p10_p90': [float(np.percentile(scale, 10)), float(np.percentile(scale, 90))] if scale else None,
            'z': float(np.median(zr)) if zr else None}
    return out


def print_scores(name, sc):
    print(f'{name}:')
    for v, s in sc.items():
        if not s['tags']:
            print(f'  {v:34s} no tags seen by both eyes')
            continue
        print(f'  {v:34s} {s["tags"]:5d} tags  rows {s["rows"]:+5.1f} px (|.| {s["rows_abs"]:4.1f})  '
              f'scale {s["scale"]:.3f} ({s["scale_p10_p90"][0]:.2f}-{s["scale_p10_p90"][1]:.2f})  '
              f'PnP/stereo z {s["z"]:.3f}')


def fit(obs, cal, model_kind, outlier):
    K1, K2 = cal.K[0].copy(), cal.K[1].copy()
    D1, D2 = cal.D[0].copy(), cal.D[1].copy()
    # flatten: per point (obs index, eye, body xyz, measured uv)
    oi, eye, Xb, uv = [], [], [], []
    for k, (b, o1, o2, _) in enumerate(obs):
        for e, o in ((0, o1), (1, o2)):
            for i, c in o.items():
                oi += [k] * 4
                eye += [e] * 4
                Xb.append(b.corners[i])
                uv.append(c)
    oi, eye = np.array(oi), np.array(eye)
    Xb, uv = np.concatenate(Xb), np.concatenate(uv)
    r0 = Rotation.from_matrix(cal.R).as_rotvec()
    g0 = np.r_[r0, cal.T.ravel()]
    if model_kind == 'full':
        g0 = np.r_[g0, K1[0, 2], K1[1, 2], D1[0], D1[1], K2[0, 2], K2[1, 2], D2[0], D2[1]]
    ng = len(g0)
    p0 = [g0]
    for (_, _, _, T) in obs:
        p0.append(np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])
    p0 = np.concatenate(p0)

    def project(X, f, cx, cy, k1, k2):
        x, y = X[:, 0] / X[:, 2], X[:, 1] / X[:, 2]
        r2 = x * x + y * y
        d = 1 + k1 * r2 + k2 * r2 * r2
        return np.c_[f * x * d + cx, f * y * d + cy]

    def unpack(p):
        g = p[:ng]
        if model_kind == 'full':
            c1 = (K1[0, 0], g[6], g[7], g[8], g[9])
            c2 = (K2[0, 0], g[10], g[11], g[12], g[13])
        else:
            c1 = (K1[0, 0], K1[0, 2], K1[1, 2], D1[0], D1[1])
            c2 = (K2[0, 0], K2[0, 2], K2[1, 2], D2[0], D2[1])
        return g, c1, c2, p[ng:].reshape(-1, 6)

    def resid(p, idx=None):
        g, c1, c2, poses = unpack(p)
        Ro = Rotation.from_rotvec(poses[oi, :3])
        Xc = Ro.apply(Xb) + poses[oi, 3:]
        R = Rotation.from_rotvec(g[:3])
        out = np.empty_like(uv)
        m0, m1 = eye == 0, eye == 1
        out[m0] = project(Xc[m0], *c1) - uv[m0]
        out[m1] = project(R.apply(Xc[m1]) + g[3:6], *c2) - uv[m1]
        return out.ravel()

    def sparsity(n_obs):
        A = lil_matrix((2 * len(uv), ng + 6 * n_obs), dtype=int)
        rows = np.arange(len(uv))
        for c in range(ng):
            A[2 * rows, c] = 1
            A[2 * rows + 1, c] = 1
        for c in range(6):
            A[2 * rows, ng + 6 * oi + c] = 1
            A[2 * rows + 1, ng + 6 * oi + c] = 1
        return A

    t0 = time.time()
    e0 = resid(p0).reshape(-1, 2)
    print(f'fit ({model_kind}): {len(obs)} observations, {len(uv)} corners; start rms '
          f'{np.sqrt((e0 ** 2).sum(1).mean()):.2f} px', flush=True)
    sol = least_squares(resid, p0, jac_sparsity=sparsity(len(obs)), loss='huber', f_scale=1.5, x_scale='jac',
                        max_nfev=200, verbose=0)
    e = sol.fun.reshape(-1, 2)
    per = np.array([np.sqrt((np.linalg.norm(e[oi == k], axis=1) ** 2).mean()) for k in range(len(obs))])
    keep = per <= outlier
    print(f'  pass 1: rms {np.sqrt((np.linalg.norm(e, axis=1) ** 2).mean()):.2f} px, '
          f'{(~keep).sum()} observations over {outlier} px dropped', flush=True)
    if (~keep).any():
        return fit([o for o, k in zip(obs, keep) if k], cal, model_kind, outlier=1e9)
    g, c1, c2, _ = unpack(sol.x)
    en = np.linalg.norm(e, axis=1)
    print(f'  done in {time.time() - t0:.0f} s: rms {np.sqrt((en ** 2).mean()):.2f} px, median {np.median(en):.2f} px '
          f'(left {np.median(en[eye == 0]):.2f}, right {np.median(en[eye == 1]):.2f})')
    K1n, K2n, D1n, D2n = K1.copy(), K2.copy(), D1.copy(), D2.copy()
    K1n[0, 2], K1n[1, 2], D1n[0], D1n[1] = c1[1], c1[2], c1[3], c1[4]
    K2n[0, 2], K2n[1, 2], D2n[0], D2n[1] = c2[1], c2[2], c2[3], c2[4]
    R = Rotation.from_rotvec(g[:3]).as_matrix()
    return K1n, D1n, K2n, D2n, R, g[3:6].copy(), float(np.sqrt((en ** 2).mean())), len(obs)


def write(init_path, out_path, K1, D1, K2, D2, R, T, rms, n_obs, sources):
    d = json.load(open(init_path))
    size = tuple(d['camera1']['image_size'])
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, size, R, T.reshape(3, 1), alpha=0)
    tx = np.array([[0, -T[2], T[1]], [T[2], 0, -T[0]], [-T[1], T[0], 0]])
    E = tx @ R
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)

    def fov(K):
        return {'h': round(math.degrees(2 * math.atan(size[0] / (2 * K[0, 0]))), 2),
                'v': round(math.degrees(2 * math.atan(size[1] / (2 * K[1, 1]))), 2)}
    for key, K, D in (('camera1', K1, D1), ('camera2', K2, D2)):
        d[key].update({'K': K.round(6).tolist(), 'dist': [round(float(v), 7) for v in D], 'fov_deg': fov(K)})
    d.update({'made_by': 'calibration/selfcal_stereo.py', 'refined_from': os.path.relpath(init_path, ROOT),
              'refined_on': sources, 'refined_at': time.strftime('%Y-%m-%d %H:%M:%S'),
              'R': R.round(8).tolist(), 'T_m': [round(float(v), 7) for v in T],
              'baseline_mm': round(float(np.linalg.norm(T)) * 1000, 3),
              'rotation_deg': round(math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))), 4),
              'E': E.tolist(), 'F': F.tolist(), 'stereo_rms_px': round(rms, 4), 'selfcal_observations': n_obs,
              'rectification': {'R1': R1.tolist(), 'R2': R2.tolist(), 'P1': P1.tolist(), 'P2': P2.tolist(),
                                'Q': Q.tolist(), 'roi1': list(roi1), 'roi2': list(roi2)}})
    json.dump(d, open(out_path, 'w'), indent=1)
    fs = cv2.FileStorage(out_path[:-5] + '.yaml', cv2.FILE_STORAGE_WRITE)
    for k, v in (('K1', K1), ('D1', D1.reshape(1, -1)), ('K2', K2), ('D2', D2.reshape(1, -1)), ('R', R),
                 ('T', T.reshape(3, 1)), ('E', E), ('F', F), ('R1', R1), ('R2', R2), ('P1', P1), ('P2', P2), ('Q', Q)):
        fs.write(k, np.asarray(v, float))
    fs.write('image_width', int(size[0]))
    fs.write('image_height', int(size[1]))
    fs.release()
    print(f'wrote {os.path.relpath(out_path, ROOT)} (+ .yaml): baseline {np.linalg.norm(T) * 1000:.1f} mm, '
          f'c1 ({K1[0, 2]:.1f}, {K1[1, 2]:.1f}) c2 ({K2[0, 2]:.1f}, {K2[1, 2]:.1f})')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--init', help='calibration to start from (the right camera unit)')
    ap.add_argument('--train', nargs='*', default=[], help='side-by-side videos to fit on')
    ap.add_argument('--val', nargs='*', default=[], help='held-out videos to score on')
    ap.add_argument('--check', nargs='*', help='only score these calibrations on --val (no fit)')
    ap.add_argument('--model', choices=['extrinsic', 'full'], default='full')
    ap.add_argument('--step', type=int, default=2, help='use every Nth frame')
    ap.add_argument('--per-video', type=int, default=400, help='max observations per training video')
    ap.add_argument('--outlier', type=float, default=6.0, help='drop observations over this rms (px) after pass 1')
    ap.add_argument('--out', help='write the refined calibration here (json + yaml)')
    a = ap.parse_args()
    if a.check:
        for c in a.check:
            print_scores(c, score(Calibration(c), a.val or a.train, a.step))
        return
    cal = Calibration(a.init)
    print('collecting observations (initial poses from', os.path.relpath(a.init, ROOT) + ') ...')
    obs = collect(a.train, cal, a.step, a.per_video)
    res = fit(obs, cal, a.model, a.outlier)
    out = a.out or os.path.join(ROOT, 'calibration', f'stereo_selfcal_{time.strftime("%Y%m%d_%H%M%S")}.json')
    write(a.init, out, *res, sources=[os.path.relpath(v, ROOT) for v in a.train])
    if a.val:
        print_scores(f'held out, {os.path.relpath(a.init, ROOT)}', score(cal, a.val, a.step))
        print_scores(f'held out, {os.path.relpath(out, ROOT)}', score(Calibration(out), a.val, a.step))


if __name__ == '__main__':
    main()
