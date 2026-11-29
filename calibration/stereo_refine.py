#!/usr/bin/env python3
"""Robust stereo calibration with a MeshCalibrate rig, started from a good initial guess.

Why: MeshCalibrate's stereo_calibrate.py lets cv2.stereoCalibrate start the camera-to-camera pose from
scratch. With pairs spread over the whole image and 0.2-1.1 m, that diverged here (fx = 15 px, or a 30 deg
"rotation" between eyes) even though every pair on its own gave a sensible pose (~55 mm baseline, ~1 deg).

How:
  1. Detect the rig in every pair; calibrate each camera on its own (planar faces, Zhang), square pixels.
  2. Per pair: rig pose in each camera by PnP -> camera-2-from-camera-1 pose. Median over the pairs
     (outliers > 3 MAD dropped) = initial R, T.
  3. Joint bundle adjustment (scipy, robust loss) from that guess: both cameras' f, cx, cy, k1, k2 (square pixels),
     the camera-to-camera pose and the rig pose per pair, on every rig corner seen by either eye.
     (OpenCV 5's stereoCalibrate does not accept an initial extrinsic guess.)
  4. Rectification, epipolar (Sampson) error, per-pair agreement; writes the same stereo.json / stereo.yaml
     format as stereo_calibrate.py (what shinai and the C++ tracker read).

    python calibration/stereo_refine.py --left 'calibration/stereo_frames_v2/left_*.png' \
        --right 'calibration/stereo_frames_v2/right_*.png' --out calibration/stereo_v2.json --yaml calibration/stereo_v2.yaml
"""
import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.model import load_rig_body  # noqa: E402
from shinai.pose import make_detector  # noqa: E402

DEFAULT_RIG = os.path.join(ROOT, 'ArucoPrintModels', 'Camera Calibration and Target 1', 'rig(2).json')


def rot_deg(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def sampson(F, p1, p2):
    x1 = np.hstack([p1, np.ones((len(p1), 1))])
    x2 = np.hstack([p2, np.ones((len(p2), 1))])
    Fx1, Ftx2 = x1 @ F.T, x2 @ F
    num = np.sum(x2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-18))


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--left', required=True)
    ap.add_argument('--right', required=True)
    ap.add_argument('--rig', default=DEFAULT_RIG)
    ap.add_argument('--hfov', type=float, default=85.0, help='initial horizontal FOV guess (deg)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'calibration', 'stereo.json'))
    ap.add_argument('--yaml')
    ap.add_argument('--k3', action='store_true',
                    help='also fit the 3rd radial distortion term (strong barrel lenses; measured gain ~0.1 px at the image edge)')
    a = ap.parse_args()

    rig = load_rig_body(a.rig, 'rig')
    with open(a.rig) as fh:
        rigd = json.load(fh)
    plane_of = {t['id']: t['plane'] for t in rigd['tags']}
    planes = {p['name']: p for p in rigd['planes']}
    det = make_detector(rigd.get('dictionary', 'DICT_ARUCO_ORIGINAL'))
    L, R = sorted(glob.glob(a.left)), sorted(glob.glob(a.right))
    if len(L) != len(R) or not L:
        sys.exit(f'need matching left/right images (got {len(L)} and {len(R)})')
    size = cv2.imread(L[0]).shape[1::-1]
    pairs = []
    for l, r in zip(L, R):
        d1, d2 = det(cv2.imread(l)), det(cv2.imread(r))
        d1 = {i: c for i, c in d1.items() if i in rig.ids}
        d2 = {i: c for i, c in d2.items() if i in rig.ids}
        pairs.append((os.path.basename(l), d1, d2))
    print(f'{len(pairs)} pairs, {size[0]}x{size[1]} per eye')

    # 1. each camera on its own: every rig face in every image is a planar view (Zhang)
    def plane_local(tid):
        p = planes[plane_of[tid]]
        c = rig.corners[tid]
        u, v = np.asarray(p['u'], float), np.asarray(p['v'], float)
        return np.stack([c @ u, c @ -v, np.zeros(4)], 1).astype(np.float32)

    f0 = (size[0] / 2) / math.tan(math.radians(a.hfov) / 2)
    K0 = np.array([[f0, 0, size[0] / 2], [0, f0, size[1] / 2], [0, 0, 1]])
    cams = []
    for e in (0, 1):
        obj, img = [], []
        for _, d1, d2 in pairs:
            d = (d1, d2)[e]
            per = {}
            for i, c in d.items():
                per.setdefault(plane_of[i], []).append(i)
            for ids in per.values():
                if len(ids) >= 2:
                    obj.append(np.concatenate([plane_local(i) for i in ids]))
                    img.append(np.concatenate([d[i] for i in ids]).astype(np.float32))
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO
                 | (0 if a.k3 else cv2.CALIB_FIX_K3))
        rms, K, D, _, _ = cv2.calibrateCamera(obj, img, size, K0.copy(), None, flags=flags)
        print(f'camera {e + 1} alone: {len(obj)} planar views, rms {rms:.3f} px, f {K[0, 0]:.1f}, c ({K[0, 2]:.1f}, {K[1, 2]:.1f}), '
              f'k1 {D.ravel()[0]:+.4f} k2 {D.ravel()[1]:+.4f}' + (f' k3 {D.ravel()[4]:+.4f}' if a.k3 else ''))
        cams.append([K, D.ravel()])

    # 2. per-pair camera-2-from-camera-1 pose -> robust median initial guess
    def pnp(d, e):
        ids = list(d)
        X, x = rig.points(ids), np.concatenate([d[i] for i in ids])
        ok, r, t = cv2.solvePnP(X, x, cams[e][0], cams[e][1], flags=cv2.SOLVEPNP_SQPNP)
        ok, r, t = cv2.solvePnP(X, x, cams[e][0], cams[e][1], r, t, True)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
        return T

    rel, used = [], []
    obj_l, img1_l, img2_l = [], [], []
    for name, d1, d2 in pairs:
        common = sorted(set(d1) & set(d2))
        if len(common) < 3 or len(d1) < 3 or len(d2) < 3:
            print(f'  {name}: skipped ({len(d1)}/{len(d2)} rig tags, {len(common)} shared)')
            continue
        T21 = pnp(d2, 1) @ np.linalg.inv(pnp(d1, 0))
        rel.append(T21)
        used.append(name)
        obj_l.append(rig.points(common).astype(np.float32))
        img1_l.append(np.concatenate([d1[i] for i in common]).astype(np.float32))
        img2_l.append(np.concatenate([d2[i] for i in common]).astype(np.float32))
    t_all = np.array([T[:3, 3] for T in rel])
    med = np.median(t_all, 0)
    mad = np.median(np.abs(t_all - med), 0) + 1e-4
    keep = [k for k in range(len(rel)) if np.all(np.abs(t_all[k] - med) < 3 * 1.4826 * mad + 0.005)]
    dropped = [used[k] for k in range(len(rel)) if k not in keep]
    if dropped:
        print('  pairs dropped as outliers (pose between eyes disagrees with the rest):', dropped)
    U, _, Vt = np.linalg.svd(sum(rel[k][:3, :3] for k in keep))
    R0 = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    T0 = np.median(t_all[keep], 0)
    print(f'initial guess from {len(keep)} pairs: baseline {np.linalg.norm(T0) * 1000:.1f} mm, T {np.round(T0 * 1000, 1)} mm, rotation {rot_deg(R0):.2f} deg')
    obj_l = [obj_l[k] for k in keep]
    img1_l = [img1_l[k] for k in keep]
    img2_l = [img2_l[k] for k in keep]
    used = [used[k] for k in keep]

    # 3. joint bundle adjustment from the guess (OpenCV 5's stereoCalibrate takes no extrinsic guess):
    #    unknowns = both cameras' f, cx, cy, k1, k2 (square pixels) + camera-2-from-camera-1 pose + rig pose per pair
    #    residuals = every rig corner seen by EITHER eye (not only the shared ones)
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    keep_names = set(used)
    views = [(n, d1, d2) for n, d1, d2 in pairs if n in keep_names]
    rig_T = [pnp(d1, 0) for _, d1, _ in views]

    NI = 6 if a.k3 else 5                      # per camera: f, cx, cy, k1, k2 (, k3)

    def intr(K, D):
        D = np.asarray(D).ravel()
        return [K[0, 0], K[0, 2], K[1, 2], D[0], D[1]] + ([D[4] if len(D) > 4 else 0.0] if a.k3 else [])

    def KD(v):
        return (np.array([[v[0], 0, v[1]], [0, v[0], v[2]], [0, 0, 1]]),
                np.array([v[3], v[4], 0, 0, v[5] if a.k3 else 0.0]))
    I2, X0 = 2 * NI, 2 * NI + 6                # end of both intrinsics, start of the per-pair rig poses

    def pack():
        x = intr(*cams[0]) + intr(*cams[1]) + list(cv2.Rodrigues(R0)[0].ravel()) + list(T0)
        for T in rig_T:
            x += list(cv2.Rodrigues(T[:3, :3])[0].ravel()) + list(T[:3, 3])
        return np.array(x, float)

    def resid(x):
        K1_, D1_ = KD(x[0:NI])
        K2_, D2_ = KD(x[NI:I2])
        R21 = cv2.Rodrigues(x[I2:I2 + 3])[0]
        t21 = x[I2 + 3:X0]
        out = []
        for j, (_, d1, d2) in enumerate(views):
            o = X0 + 6 * j
            Rr = cv2.Rodrigues(x[o:o + 3])[0]
            tr = x[o + 3:o + 6]
            for d, K_, D_, R_, t_ in ((d1, K1_, D1_, Rr, tr), (d2, K2_, D2_, R21 @ Rr, R21 @ tr + t21)):
                ids = list(d)
                X = rig.points(ids)
                pr = cv2.projectPoints(X, cv2.Rodrigues(R_)[0], t_, K_, D_)[0].reshape(-1, 2)
                out.append((pr - np.concatenate([d[i] for i in ids])).ravel())
        return np.concatenate(out)

    n_res = sum(8 * (len(d1) + len(d2)) for _, d1, d2 in views)
    J = lil_matrix((n_res, X0 + 6 * len(views)), dtype=np.int8)
    r0 = 0
    for j, (_, d1, d2) in enumerate(views):
        n1, n2 = 8 * len(d1), 8 * len(d2)
        J[r0:r0 + n1, 0:NI] = 1
        J[r0:r0 + n1, X0 + 6 * j:X0 + 6 * j + 6] = 1
        J[r0 + n1:r0 + n1 + n2, NI:X0] = 1
        J[r0 + n1:r0 + n1 + n2, X0 + 6 * j:X0 + 6 * j + 6] = 1
        r0 += n1 + n2
    x0 = pack()
    e0 = np.linalg.norm(resid(x0).reshape(-1, 2), axis=1)
    sol = least_squares(resid, x0, jac_sparsity=J, loss='soft_l1', f_scale=1.5, x_scale='jac', max_nfev=500)
    e = np.linalg.norm(sol.fun.reshape(-1, 2) if False else resid(sol.x).reshape(-1, 2), axis=1)
    rms = float(np.sqrt(np.mean(e ** 2)))
    print(f'bundle adjustment: {len(views)} pairs, {len(e)} corners: median {np.median(e0):.2f} -> {np.median(e):.3f} px '
          f'(rms {rms:.3f}, 90% {np.percentile(e, 90):.3f})')
    K1, D1 = KD(sol.x[0:NI])
    K2, D2 = KD(sol.x[NI:I2])
    Rs = cv2.Rodrigues(sol.x[I2:I2 + 3])[0]
    T = sol.x[I2 + 3:X0]
    print(f'camera 2 from camera 1: baseline {np.linalg.norm(T) * 1000:.2f} mm, T {np.round(T * 1000, 2)} mm, rotation {rot_deg(Rs):.3f} deg')

    # 4. checks + rectification
    E = skew(T) @ Rs
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
    F = F / F[2, 2]
    errs, per = [], []
    for name, i1, i2 in zip(used, img1_l, img2_l):
        u1 = cv2.undistortPoints(i1.reshape(-1, 1, 2).astype(np.float64), K1, D1, P=K1).reshape(-1, 2)
        u2 = cv2.undistortPoints(i2.reshape(-1, 1, 2).astype(np.float64), K2, D2, P=K2).reshape(-1, 2)
        s = sampson(F, u1, u2)
        errs.append(s)
        per.append({'pair': name, 'sampson_px': round(float(s.mean()), 4), 'corners': len(s)})
    allerr = np.concatenate(errs)
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, size, Rs, T.reshape(3, 1), alpha=0)
    rows = []
    for i1, i2 in zip(img1_l, img2_l):
        r1 = cv2.undistortPoints(i1.reshape(-1, 1, 2).astype(np.float64), K1, D1, R=R1, P=P1).reshape(-1, 2)
        r2 = cv2.undistortPoints(i2.reshape(-1, 1, 2).astype(np.float64), K2, D2, R=R2, P=P2).reshape(-1, 2)
        rows.append(np.abs(r1[:, 1] - r2[:, 1]))
    rows = np.concatenate(rows)

    def fov(K):
        return {'h': round(math.degrees(2 * math.atan(size[0] / (2 * K[0, 0]))), 2), 'v': round(math.degrees(2 * math.atan(size[1] / (2 * K[1, 1]))), 2)}
    out = {'format': 'meshcalibrate-stereo/1', 'rig': rigd.get('name', 'rig'), 'made_by': 'calibration/stereo_refine.py',
           'camera1': {'image_size': list(size), 'K': K1.round(6).tolist(), 'dist': [round(float(v), 7) for v in D1], 'fov_deg': fov(K1)},
           'camera2': {'image_size': list(size), 'K': K2.round(6).tolist(), 'dist': [round(float(v), 7) for v in D2], 'fov_deg': fov(K2)},
           'R': Rs.round(8).tolist(), 'T_m': [round(float(v), 7) for v in T], 'baseline_mm': round(float(np.linalg.norm(T)) * 1000, 3),
           'rotation_deg': round(rot_deg(Rs), 4), 'E': E.tolist(), 'F': F.tolist(), 'stereo_rms_px': round(float(rms), 4),
           'epipolar_sampson_px': {'mean': round(float(allerr.mean()), 4), 'max': round(float(allerr.max()), 4), 'points': int(len(allerr))},
           'pairs_used': per, 'pairs_dropped': dropped,
           'rectification': {'R1': R1.tolist(), 'R2': R2.tolist(), 'P1': P1.tolist(), 'P2': P2.tolist(), 'Q': Q.tolist(),
                             'roi1': list(roi1), 'roi2': list(roi2),
                             'row_error_px': {'mean': round(float(rows.mean()), 4), 'max': round(float(rows.max()), 4)}},
           'conventions': {'R_T': 'x2 = R x1 + T: camera-1 coordinates to camera-2 coordinates, metres'}}
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1)
    if a.yaml:
        fs = cv2.FileStorage(a.yaml, cv2.FILE_STORAGE_WRITE)
        for k, v in (('K1', K1), ('D1', D1.reshape(1, -1)), ('K2', K2), ('D2', D2.reshape(1, -1)), ('R', Rs), ('T', T.reshape(3, 1)),
                     ('E', E), ('F', F), ('R1', R1), ('R2', R2), ('P1', P1), ('P2', P2), ('Q', Q)):
            fs.write(k, np.asarray(v, float))
        fs.write('image_width', int(size[0]))
        fs.write('image_height', int(size[1]))
        fs.release()
    print(f"epipolar (Sampson) mean {allerr.mean():.3f} px, max {allerr.max():.3f} px over {len(allerr)} corners; "
          f"rectified rows differ by {rows.mean():.3f} px on average")
    print(f"camera 1: f {K1[0, 0]:.1f} c ({K1[0, 2]:.1f}, {K1[1, 2]:.1f}) k1 {D1[0]:+.4f} k2 {D1[1]:+.4f}")
    print(f"camera 2: f {K2[0, 0]:.1f} c ({K2[0, 2]:.1f}, {K2[1, 2]:.1f}) k1 {D2[0]:+.4f} k2 {D2[1]:+.4f}")
    print(f'wrote {a.out}' + (f' and {a.yaml}' if a.yaml else ''))


if __name__ == '__main__':
    main()
