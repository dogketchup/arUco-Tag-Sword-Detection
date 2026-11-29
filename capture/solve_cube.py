#!/usr/bin/env python3
"""Measure how MeshCalibrate plates are assembled on a cube, from a turnaround recording.

    python capture/solve_cube.py recordings/sword2_tipcube_*/ \
        --plates sword_2/plane_1_top sword_2/plane_2_top sword_1/plane_5_top sword_2/plane_4_top

How it works (bundle adjustment)
  Unknowns: the pose of every plate in the cube frame (the first plate is the reference) and the cube's
  pose in every frame. Observations: every tag corner detected in the frames where 2+ plates are visible
  in the same eye. Least squares on the reprojection error (scipy, robust soft-L1 loss) finds them all
  at once. Each tag's printed size fixes the scale, so this does not depend on the stereo depth scale.
  Initialisation: the plates seen together in the same frames give the ring order around the cube;
  both turning directions and the 4 printed-up rolls of each plate are tried and the best fit kept.

Then a cube frame is built from the solved plates (assuming SIDE plates around a shaft):
  axis   = direction perpendicular to every plate normal (smallest singular vector), signed so that
           the plates' printed-up direction points along +axis (toward the tip) on average
  +y     = normal of the reference plate (the smallest ids = spine / false edge)
  origin = the point on the axis equidistant from the plates (least squares), at the plates' mean height
and each plate is reported as normal angle, axis offset (mm), roll of printed-up from +axis, and the
4x4 T_cube_plate (mm) that shinai/config/swords.json accepts as "T_cube_plate".

Output: <recording>/cube_solve.json and a printed summary.
"""
import argparse
import functools
import itertools
import json
import math
import os
import pickle
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.optimize import least_squares

print = functools.partial(print, flush=True)   # noqa: A001  (progress visible when piped)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.camera import Calibration  # noqa: E402
from shinai.model import load_plate  # noqa: E402
from shinai.pose import T_from_rt, make_detector, rt_from_T  # noqa: E402


def detect_video(path, cache):
    if os.path.exists(cache):
        with open(cache, 'rb') as fh:
            return pickle.load(fh)
    from concurrent.futures import ThreadPoolExecutor
    det, pool = make_detector(), ThreadPoolExecutor(2)
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        w = img.shape[1] // 2
        a, b = pool.submit(det, img[:, :w]), pool.submit(det, img[:, w:])
        out.append((a.result(), b.result()))
        if len(out) % 200 == 0:
            print(f'  detected {len(out)} frames', flush=True)
    with open(cache, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def rot_about(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, float) * math.radians(deg))[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording', help='recordings/<take>/ (video.avi inside) or a video file')
    ap.add_argument('--plates', nargs='+', required=True, help='plate folders under ArucoPrintModels/, reference (spine) plate FIRST')
    ap.add_argument('--calib', default=os.path.join(ROOT, 'calibration', 'stereo.json'))
    ap.add_argument('--eyes', default='0,1', help='which eyes to use (0 = left, 1 = right)')
    ap.add_argument('--offset-mm', type=float, default=None, help='initial guess: axis to tag surface (default: half the plate size + 3 mm)')
    ap.add_argument('--max-frames', type=int, default=400)
    ap.add_argument('--min-tag-px', type=float, default=22.0, help='ignore tags smaller than this (side length, px)')
    ap.add_argument('--max-radius', type=float, default=0.65,
                    help='ignore tags farther from the image centre than this fraction of the half-diagonal '
                         '(the lens model is only trustworthy where the calibration rig was seen)')
    ap.add_argument('--face-mm', type=float, help='plate size for plates that only have a CSV (no rig.json), e.g. 24 or 64.8')
    a = ap.parse_args()

    rec = a.recording if os.path.isdir(a.recording) else os.path.dirname(a.recording)
    video = os.path.join(a.recording, 'video.avi') if os.path.isdir(a.recording) else a.recording
    cal = Calibration(a.calib)
    eyes = [int(e) for e in a.eyes.split(',')]

    # plates: tag corners in each plate's own frame (metres, z = 0), plate frame = (right, up, out of face)
    plates = []
    tag_plate = {}
    for k, p in enumerate(a.plates):
        tags, S, f = load_plate(os.path.join(ROOT, 'ArucoPrintModels', p), a.face_mm)
        plates.append({'name': p, 'S': S / 1000, 'tags': {i: np.c_[c, np.zeros(4)] / 1000 for i, c in tags.items()}, 'file': f})
        for i in tags:
            tag_plate[i] = k
    P = len(plates)
    print(f'plates: ' + ', '.join(f"{k}={pl['name']} (tags {sorted(pl['tags'])})" for k, pl in enumerate(plates)))

    dets = detect_video(video, os.path.join(rec, 'detections.pkl'))
    print(f'{len(dets)} frames')

    # observations: (frame, eye) with tags from 2+ plates
    views, pairs, single = [], Counter(), Counter()
    half_diag = [math.hypot(*cal.size[e]) / 2 for e in range(len(cal.size))]
    dropped = Counter()

    def usable(c, e):
        side = float(np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1)))
        rad = float(np.linalg.norm(c.mean(0) - np.array(cal.size[e]) / 2)) / half_diag[e]
        if side < a.min_tag_px:
            dropped['too small'] += 1
            return False
        if rad > a.max_radius:
            dropped['near image edge'] += 1
            return False
        return True

    for fi, d in enumerate(dets):
        for e in eyes:
            obs = {i: c for i, c in d[e].items() if i in tag_plate and usable(c, e)}
            ps = sorted({tag_plate[i] for i in obs})
            for k in ps:
                single[k] += 1
            if len(ps) >= 2:
                views.append((fi, e, obs))
                for x, y in itertools.combinations(ps, 2):
                    pairs[(x, y)] += 1
    print(f'tag detections ignored: {dict(dropped)} (--min-tag-px {a.min_tag_px}, --max-radius {a.max_radius})')
    print('plate seen (eye-frames):', {plates[k]['name']: n for k, n in sorted(single.items())})
    print('plates seen together:', {f'{x}+{y}': n for (x, y), n in sorted(pairs.items())})
    if not views:
        sys.exit('no frame shows two plates at once: record the cube turned 45 deg to the camera')
    if len(views) > a.max_frames:
        views = [views[i] for i in np.linspace(0, len(views) - 1, a.max_frames).astype(int)]

    # ring order around the cube from co-visibility (each side plate has two neighbours)
    adj = defaultdict(set)
    for (x, y), n in pairs.items():
        if n >= 3:
            adj[x].add(y)
            adj[y].add(x)

    def chain(members):
        """Order `members` around the axis by co-visibility (neighbours are seen together, opposites never)."""
        members = list(members)
        start = min(members, key=lambda k: (len(adj[k] & set(members)), k))   # an end of an open chain, else the lowest
        out = [start]
        while len(out) < len(members):
            nxt = [n for n in sorted(adj[out[-1]] & set(members), key=lambda n: -pairs.get(tuple(sorted((out[-1], n))), 0)) if n not in out]
            if not nxt:
                break
            out.append(nxt[0])
        return out + [k for k in members if k not in out]

    # candidate layouts: all plates on the sides, or one plate on the end cap and the rest on the sides
    layouts = [('ring', None, chain(range(P)))]
    for k in range(P):
        layouts.append(('cap', k, chain([j for j in range(P) if j != k])))

    off0 = a.offset_mm / 1000 if a.offset_mm else max(pl['S'] for pl in plates) / 2 + 0.003

    def place(k, n, up, roll):
        """T_cube_plate: plate k's face centred at off0 along normal n, printed-up = `up` rolled about n."""
        u = rot_about(n, roll) @ np.asarray(up, float)
        r = np.cross(u, n)
        S = plates[k]['S']
        T = np.eye(4)
        T[:3, :3] = np.stack([r, u, n], 1)
        T[:3, 3] = n * off0 - (S / 2) * (r + u)
        return T

    def layout_model(layout, direction, rolls):
        kind, cap, ring = layout
        model = [None] * P
        for slot, k in enumerate(ring):
            n = rot_about([0, 0, 1], direction * 90 * slot) @ np.array([0, 1.0, 0])
            model[k] = place(k, n, [0, 0, 1.0], rolls[k])
        if kind == 'cap':
            model[cap] = place(cap, np.array([0, 0, 1.0]), [0, 1.0, 0], rolls[cap])
        return model

    def tag_pts(Tcp, k, ids):
        pl = plates[k]
        return np.concatenate([(Tcp[:3, :3] @ pl['tags'][i].T).T + Tcp[:3, 3] for i in ids])

    def frame_init(model, obs, e):
        """Cube pose in camera-1 frame for one view, from PnP on all its tags with the model."""
        X = np.concatenate([tag_pts(model[tag_plate[i]], tag_plate[i], [i]) for i in obs])
        x = np.concatenate(list(obs.values()))
        K, D = cal.K[e], cal.D[e]
        best = None
        for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
            try:
                ok, r, t = cv2.solvePnP(X, x, K, D, flags=flag)
            except cv2.error:
                continue
            if not ok:
                continue
            ok, r, t = cv2.solvePnP(X, x, K, D, r, t, True, cv2.SOLVEPNP_ITERATIVE)
            err = np.linalg.norm(cv2.projectPoints(X, r, t, K, D)[0].reshape(-1, 2) - x, axis=1).mean()
            if best is None or err < best[0]:
                best = (err, r.reshape(3), t.reshape(3))
        T = T_from_rt(best[1], best[2])
        return (np.linalg.inv(cal.T21) @ T if e == 1 else T), best[0]

    def pack(model, frames):
        v = []
        for k in range(1, P):
            r, t = rt_from_T(np.linalg.inv(model[0]) @ model[k])     # plates relative to the reference plate
            v += [*r, *t]
        for T in frames:
            r, t = rt_from_T(T)
            v += [*r, *t]
        return np.array(v)

    def unpack(v, ref):
        model = [ref]
        for k in range(1, P):
            model.append(ref @ T_from_rt(v[6 * (k - 1):6 * (k - 1) + 3], v[6 * (k - 1) + 3:6 * k]))
        o = 6 * (P - 1)
        frames = [T_from_rt(v[o + 6 * j:o + 6 * j + 3], v[o + 6 * j + 3:o + 6 * j + 6]) for j in range(len(views))]
        return model, frames

    def residuals(v, ref):
        model, frames = unpack(v, ref)
        res = []
        for (fi, e, obs), Tc in zip(views, frames):
            Te = Tc if e == 0 else cal.T21 @ Tc
            rv, tv = rt_from_T(Te)
            X = np.concatenate([tag_pts(model[tag_plate[i]], tag_plate[i], [i]) for i in obs])
            x = np.concatenate(list(obs.values()))
            res.append((cv2.projectPoints(X, rv, tv, cal.K[e], cal.D[e])[0].reshape(-1, 2) - x).ravel())
        return np.concatenate(res)

    # every plate may be glued with its own roll (0/90/180/270 about its normal): search all combinations
    # (reference plate fixed) for both turning directions, scoring the median PnP error of the views
    sample = views[::max(1, len(views) // 40)]
    scored = []
    for layout in layouts:
        best_l = None
        for direction in (1, -1):
            for rolls in itertools.product((0, 90, 180, 270), repeat=P):
                model = layout_model(layout, direction, rolls)
                med = float(np.median([frame_init(model, obs, e)[1] for _, e, obs in sample]))
                if best_l is None or med < best_l[0]:
                    best_l = (med, layout, direction, rolls, model)
        scored.append(best_l)
        kind, cap, ring = layout
        name = 'all sides' if kind == 'ring' else f"{plates[cap]['name'].split('/')[-1]} on the END CAP"
        print(f"  layout {name:32s} ring {' -> '.join(plates[k]['name'].split('/')[-1] for k in ring)}: initial error {best_l[0]:.1f} px")
    med, layout, direction, rr, model = min(scored, key=lambda x: x[0])
    kind, cap, order = layout
    frames = [frame_init(model, obs, e)[0] for _, e, obs in views]
    print(f'best initial layout: {"all plates on the sides" if kind == "ring" else plates[cap]["name"] + " on the end cap"}, '
          f'direction {"+" if direction > 0 else "-"}90 deg per slot, rolls {rr} (median initial error {med:.1f} px)')
    ref = model[0]
    # Jacobian sparsity: a view's residuals depend only on the plate parameters and its own 6 pose parameters
    from scipy.sparse import lil_matrix
    nplate = 6 * (P - 1)
    rows = sum(8 * len(obs) for _, _, obs in views)
    J = lil_matrix((rows, nplate + 6 * len(views)), dtype=np.int8)
    r0 = 0
    for j, (_, _, obs) in enumerate(views):
        n = 8 * len(obs)
        J[r0:r0 + n, :nplate] = 1
        J[r0:r0 + n, nplate + 6 * j:nplate + 6 * j + 6] = 1
        r0 += n
    sol = least_squares(residuals, pack(model, frames), args=(ref,), loss='soft_l1', f_scale=2.0, x_scale='jac',
                        jac_sparsity=J, max_nfev=200)
    model, frames = unpack(sol.x, ref)
    err = np.linalg.norm(residuals(sol.x, ref).reshape(-1, 2), axis=1)
    per_plate = defaultdict(list)
    i0 = 0
    for _, _, obs in views:
        for tid in obs:
            per_plate[tag_plate[tid]] += list(err[i0:i0 + 4])
            i0 += 4
    per_view = []
    i0 = 0
    for _, _, obs in views:
        per_view.append(float(np.median(err[i0:i0 + 4 * len(obs)])))
        i0 += 4 * len(obs)
    per_view = np.array(per_view)
    by_pair = defaultdict(list)
    for (fi, e, obs), pv in zip(views, per_view):
        by_pair['+'.join(plates[k]['name'].split('/')[-1].split('_')[1] for k in sorted({tag_plate[i] for i in obs}))].append(pv)
    print('view error by plates in view (median px): ' + ', '.join(f'{k}: {np.median(v):.2f} (n={len(v)})' for k, v in sorted(by_pair.items())))
    print(f'views: {np.sum(per_view < 2)} fit < 2 px, {np.sum((per_view >= 2) & (per_view < 10))} at 2-10 px, {np.sum(per_view >= 10)} > 10 px')
    print('reprojection per plate (median px): ' + ', '.join(f"{plates[k]['name'].split('/')[-1]} {np.median(v):.2f}" for k, v in sorted(per_plate.items())))
    print(f'bundle adjustment: {len(views)} views, {len(err)} corners, reprojection error median {np.median(err):.2f} px, '
          f'90% {np.percentile(err, 90):.2f} px')

    # cube frame from the solved plates (in the reference plate's frame)
    Rel = [np.linalg.inv(model[0]) @ M for M in model]
    normals = np.array([M[:3, 2] for M in Rel])
    ups = np.array([M[:3, 1] for M in Rel])
    centres = np.array([(M @ np.r_[plates[k]['S'] / 2, plates[k]['S'] / 2, 0, 1])[:3] for k, M in enumerate(Rel)])
    sides = [k for k in range(P) if not (kind == 'cap' and k == cap)]
    axis = np.linalg.svd(normals[sides])[2][-1]
    if kind == 'cap':
        if normals[cap] @ axis < 0:      # the cap faces out of the free end: +axis = toward the tip
            axis = -axis
    elif (ups @ axis).sum() < 0:
        axis = -axis
    yref = ups[0] if (kind == 'cap' and cap == 0) else normals[0]       # a reference cap: its printed-up = spine
    y = yref - axis * (yref @ axis)
    y /= np.linalg.norm(y)
    x = np.cross(y, axis)
    Rc = np.stack([x, y, axis], 1)                      # cube axes in the reference plate frame
    # centre: point c (on the cross-section) with n_i . (centre_i - c) = d_i, d_i ~ common d
    A = np.c_[normals[sides], -np.ones(len(sides))]
    bvec = np.einsum('ij,ij->i', normals[sides], centres[sides])
    sol_c, *_ = np.linalg.lstsq(A, bvec, rcond=None)
    c = sol_c[:3]
    c = c - axis * (axis @ c) + axis * float(np.mean(centres[sides] @ axis))   # origin at the side plates' mean height
    T_ref_cube = np.eye(4)
    T_ref_cube[:3, :3], T_ref_cube[:3, 3] = Rc, c
    T_cube_ref = np.linalg.inv(T_ref_cube)

    out_plates = []
    print('\nplate                    normal(cube)            angle-around-axis  offset_mm  printed-up vs +axis  tilt-from-side')
    for k, M in enumerate(Rel):
        Tcp = T_cube_ref @ M
        n, u = Tcp[:3, 2], Tcp[:3, 1]
        ctr = (Tcp @ np.r_[plates[k]['S'] / 2, plates[k]['S'] / 2, 0, 1])[:3]
        around = math.degrees(math.atan2(-n[0], n[1]))           # 0 = +y (spine), +90 = -x (CCW seen from the tip)
        offset = float(ctr @ n) * 1000
        u_perp = u - n * (u @ n)
        roll_deg = math.degrees(math.atan2(np.cross(np.array([0, 0, 1.0]), u_perp) @ n, u_perp @ np.array([0, 0, 1.0])))
        tilt = 90 - math.degrees(math.acos(np.clip(abs(n[2]), 0, 1)))
        print(f'{plates[k]["name"]:24s} {np.round(n, 3)!s:22s} {around:8.1f} deg      {offset:6.1f}     {roll_deg:7.1f} deg         {abs(tilt - 90):5.1f} deg')
        if kind == 'cap' and k == cap:
            print(f'  ^ END CAP: {offset:.1f} mm from the cube centre along the axis')
        out_plates.append({'role': 'cap' if (kind == 'cap' and k == cap) else 'side', 'plate': plates[k]['name'], 'tags': sorted(plates[k]['tags']), 'normal_cube': n.round(5).tolist(),
                           'angle_around_axis_deg': round(around, 2), 'offset_mm': round(offset, 2),
                           'roll_deg': round(roll_deg, 2), 'centre_along_axis_mm': round(float(ctr[2]) * 1000, 2),
                           'T_cube_plate_mm': np.r_[np.c_[Tcp[:3, :3], Tcp[:3, 3] * 1000], [[0, 0, 0, 1]]].round(5).tolist()})
    angs = [p['angle_around_axis_deg'] for p in out_plates]
    gaps = [((angs[order[(i + 1) % len(order)]] - angs[order[i]]) + 180) % 360 - 180 for i in range(len(order))] if len(order) > 1 else []
    print('angle steps around the ring:', [round(g, 1) for g in gaps], '(90 = square cube)')
    res = {'recording': rec, 'plates': out_plates, 'ring_order': [plates[k]['name'] for k in order],
           'cap': plates[cap]['name'] if kind == 'cap' else None,
           'turn_direction_seen_from_tip': 'counter-clockwise' if np.mean(gaps) > 0 else 'clockwise',
           'views': len(views), 'reprojection_px': {'median': round(float(np.median(err)), 3), 'p90': round(float(np.percentile(err, 90)), 3)},
           'pairs_seen': {f'{plates[x]["name"]}+{plates[y]["name"]}': n for (x, y), n in pairs.items()},
           'conventions': 'cube frame: +z axis (plates printed-up direction on average = toward tip), +y = normal of the first plate, '
                          'origin on the axis at the plates mean height; T_cube_plate maps plate-frame mm (MeshCalibrate plate: '
                          'origin at marker-face corner, x right, y up, z out of face) to cube mm'}
    with open(os.path.join(rec, 'cube_solve.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(f'\nwrote {os.path.join(rec, "cube_solve.json")}')


if __name__ == '__main__':
    main()
