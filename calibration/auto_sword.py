#!/usr/bin/env python3
"""Auto-detect a tagged sword in ONE mono video and build its tracking model (prompt 257: the mini-shinai).

    python calibration/auto_sword.py VIDEO|SESSION_DIR [--tag-mm 50] [--name minishinai] [--out-dir shinai/config]

For a sword with a small tag cube at each end (one tag per face, no MeshCalibrate plate files) filmed by any camera
(no calibration needed). Steps:
  1. dictionary + ids: every ArUco / AprilTag dictionary is tried on sampled frames; the one whose MOVING tags are
     seen most wins (a tag that stays put in the image, e.g. a print on the wall, is background and left out);
  2. the camera: the focal length (and k1) from the tags themselves (every tag is a known square: Zhang's method),
     refined again in step 4;
  3. the layout: every tag's mono pose per frame (IPPE), the relative poses of co-visible tags (robust means), one
     rigid group (tags that do not keep their place relative to it are left out);
  4. a bundle adjustment of the whole layout + a pose per frame + the focal length on the tag-corner pixels;
  5. the two cubes: the tags split by distance (two clusters); the TIP is the cube that moves more (the hand holds
     the base); each cube's centre and half size from its tags (centre = tag centre - h x tag normal, least squares);
  6. the sword frame as in swords.json: origin = base cube centre, +z toward the tip cube centre, +y = the normal of
     the base tag with the smallest id; length = base centre -> tip centre.
Writes <out-dir>/<name>.json (a model file: `python -m shinai track --model ...`) and calibration/<camera>.json, then
the existing tracker can follow it:  python -m shinai track --source video:VIDEO --model OUT --calib CAL --rigid
The SCALE comes from --tag-mm (the printed tag's black square edge, mm): a video alone cannot tell a 5 cm tag at
1 m from a 2.5 cm tag at 0.5 m. Shapes, angles and the tracking itself do not depend on it; lengths do (linearly).
"""
import argparse
import collections
import json
import math
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.pose import make_detector, rt_from_T, T_from_rt  # noqa: E402

DICTS = [n for n in dir(cv2.aruco) if n.startswith('DICT_')]


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(sum(Rs))
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def read_frames(path, every=1, max_frames=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f'cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, k = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if k % every == 0:
            frames.append(f)
            if max_frames and len(frames) >= max_frames:
                break
        k += 1
    return frames, fps


def pick_dictionary(grays, min_frac=0.03, static_px=6.0):
    """The dictionary whose moving tags are seen most. Returns (name, ids, static ids, table)."""
    table = {}
    P = cv2.aruco.DetectorParameters()
    sample = grays[::max(1, len(grays) // 60)]
    for name in DICTS:
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)), P)
        seen = collections.defaultdict(list)
        for g in sample:
            c, ids, _ = det.detectMarkers(g)
            if ids is not None:
                for cc, i in zip(c, ids.ravel()):
                    seen[int(i)].append(cc.reshape(4, 2).mean(0))
        if seen:
            table[name] = seen
    best = None
    for name, seen in table.items():
        need = max(2, int(min_frac * len(sample)))
        real = {i: np.array(v) for i, v in seen.items() if len(v) >= need}
        moving = {i for i, v in real.items() if np.linalg.norm(v.std(0)) > static_px}
        static = set(real) - moving
        score = sum(len(real[i]) for i in moving)
        # families nest (4X4_50 inside 4X4_1000): a tie keeps the smaller dictionary (sorted names: 50 < 100 < ...)
        if moving and (best is None or score > best[3]):
            best = (name, sorted(moving), sorted(static), score)
    if best is None:
        raise SystemExit('no moving tag of any dictionary found')
    return best[0], best[1], best[2], {n: {i: len(v) for i, v in s.items()} for n, s in table.items()}


def square(s):                     # a tag's corners in its own frame (OpenCV order TL, TR, BR, BL; z out of the tag)
    h = s / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def self_calibrate(obs, size, max_views=400):
    """Focal length + k1 from the tag squares (each one a tiny planar target). obs: [(frame, id, 4x2)]."""
    w, h = size
    big = [o for o in obs if np.linalg.norm(o[2][1] - o[2][0]) > 25]
    rng = np.random.default_rng(0)
    if len(big) > max_views:
        big = [big[i] for i in rng.choice(len(big), max_views, replace=False)]
    f0 = 0.5 * w / math.tan(math.radians(65) / 2)          # the browser's guess (65 deg horizontal)
    K0 = np.array([[f0, 0, w / 2], [0, f0, h / 2], [0, 0, 1]])
    if len(big) < 15:
        return K0, np.zeros(5), 'guess (65 deg): too few large tags to self-calibrate'
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    obj = [square(1.0).astype(np.float32) for _ in big]
    img = [o[2].astype(np.float32) for o in big]
    try:
        rms, K, D, _, _ = cv2.calibrateCamera(obj, img, (w, h), K0.copy(), np.zeros(5), flags=flags)
    except cv2.error as e:
        return K0, np.zeros(5), f'guess (65 deg): calibrateCamera failed ({e})'
    fov = 2 * math.degrees(math.atan(w / 2 / K[0, 0]))
    if not 30 < fov < 120:
        return K0, np.zeros(5), f'guess (65 deg): self-calibration gave an implausible {fov:.0f} deg'
    return K, D.ravel(), f'tag squares: {len(big)} views, rms {rms:.2f} px'


def tag_poses(obs, K, D, s):
    """Each detection's pose candidates (camera <- tag): BOTH IPPE solutions, best first. A small tag's pose is
    ambiguous (the mirror solution tilts the other way with a similar error); the layout picks the consistent one."""
    out = {}
    for f, i, c in obs:
        ok, rv, tv, err = cv2.solvePnPGeneric(square(s), c, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or not len(rv):
            continue
        order = np.argsort(np.ravel(err))
        out[(f, i)] = [T_from_rt(np.ravel(rv[k]), np.ravel(tv[k])) for k in order]
    return out


def rot_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def initial_layout(poses, ids, s, rigid_tol):
    """Relative poses of co-visible tags (robust means) -> every tag in the frame of the most seen one."""
    by_frame = collections.defaultdict(dict)
    for (f, i), Ts in poses.items():
        by_frame[f][i] = Ts
    pair = collections.defaultdict(list)               # per frame: the 2 x 2 candidate relative poses
    for f, d in by_frame.items():
        for a in d:
            for b in d:
                if a != b:
                    pair[(a, b)].append([np.linalg.inv(Ta) @ Tb for Ta in d[a] for Tb in d[b]])
    cnt = collections.Counter(i for (_, i) in poses)
    ref = max(ids, key=lambda i: cnt[i])
    rel, weak = {}, {}
    for (a, b), per in pair.items():
        if len(per) < 3:
            weak[(a, b)] = (per[0][0], len(per))
            continue
        cands = [T for c in per for T in c]
        # consensus: the candidate that most frames agree with (one candidate per frame within 10 deg / rigid_tol)
        def support(T0):
            hits = []
            for c in per:
                best = min(c, key=lambda T: rot_deg(T0[:3, :3].T @ T[:3, :3]) + 100 * np.linalg.norm(T[:3, 3] - T0[:3, 3]))
                if rot_deg(T0[:3, :3].T @ best[:3, :3]) < 10 and np.linalg.norm(best[:3, 3] - T0[:3, 3]) < rigid_tol:
                    hits.append(best)
            return hits
        hits = max((support(T0) for T0 in cands[::max(1, len(cands) // 80)]), key=len)
        if len(hits) < max(3, 0.3 * len(per)):
            # too few frames to check: a WEAK link (the best-fitting IPPE pair of its best frame), used only when a tag
            # has no strong path; the bundle adjustment then checks it (its tag's error shows a wrong one)
            weak[(a, b)] = (per[0][0], len(per))
            continue
        rel[(a, b)] = (to4(chordal_mean([T[:3, :3] for T in hits]), np.mean([T[:3, 3] for T in hits], 0)), len(hits), len(per))
    # spanning tree from ref: strong links first (most frames); a weak link only when no strong one reaches a new tag
    L = {ref: np.eye(4)}
    weak_used = []
    while True:
        cand = [(n, a, b) for (a, b), (_, n, _) in rel.items() if a in L and b not in L]
        if cand:
            n, a, b = max(cand)
            L[b] = L[a] @ rel[(a, b)][0]
            continue
        cand = [(n, a, b) for (a, b), (_, n) in weak.items() if a in L and b not in L]
        if not cand:
            break
        n, a, b = max(cand)
        L[b] = L[a] @ weak[(a, b)][0]
        weak_used.append((a, b, n))
    return ref, L, by_frame, weak_used


def to4(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def bundle_adjust(layout, ref, by_frame, obs, K, D, s, refine_f=True):
    """Unknowns: each tag's pose in the body (= ref tag) frame (ref fixed), a body pose per frame, focal length.
    Residuals: tag corner reprojection (px), Huber loss."""
    tags = sorted(i for i in layout if i != ref)
    frames = sorted(f for f, d in by_frame.items() if any(i in layout for i in d))
    sq = square(s)
    # each frame's body pose from all its tags (PnP on the initial layout)
    fT = {}
    obs_f = collections.defaultdict(list)
    for f, i, c in obs:
        if i in layout:
            obs_f[f].append((i, c))
    for f in frames:
        P3 = np.concatenate([(layout[i][:3, :3] @ sq.T).T + layout[i][:3, 3] for i, _ in obs_f[f]])
        P2 = np.concatenate([c for _, c in obs_f[f]])
        ok, rv, tv = cv2.solvePnP(P3, P2, K, D, flags=cv2.SOLVEPNP_SQPNP if len(P3) > 4 else cv2.SOLVEPNP_IPPE)
        if ok:
            fT[f] = T_from_rt(rv.ravel(), tv.ravel())
    frames = [f for f in frames if f in fT]
    ti = {i: k for k, i in enumerate(tags)}
    fi = {f: k for k, f in enumerate(frames)}
    nT, nF = len(tags), len(frames)
    x0 = np.concatenate([np.concatenate(rt_from_T(layout[i])) for i in tags] +
                        [np.concatenate(rt_from_T(fT[f])) for f in frames] + [[K[0, 0]]])
    rows = [(f, i, c) for f, i, c in obs if f in fi and i in layout]

    def unpack(x):
        TL = {ref: np.eye(4)}
        for i in tags:
            k = 6 * ti[i]
            TL[i] = T_from_rt(x[k:k + 3], x[k + 3:k + 6])
        TF = {f: T_from_rt(x[6 * nT + 6 * fi[f]:6 * nT + 6 * fi[f] + 3], x[6 * nT + 6 * fi[f] + 3:6 * nT + 6 * fi[f] + 6]) for f in frames}
        return TL, TF, x[-1]

    def res(x):
        TL, TF, fx = unpack(x)
        Kx = K.copy()
        Kx[0, 0] = Kx[1, 1] = fx
        out = []
        for f, i, c in rows:
            T = TF[f] @ TL[i]
            P = (T[:3, :3] @ sq.T).T + T[:3, 3]
            p, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), Kx, D)
            out.append((p.reshape(4, 2) - c).ravel())
        return np.concatenate(out)

    S = lil_matrix((8 * len(rows), len(x0)), dtype=int)
    for r, (f, i, _) in enumerate(rows):
        if i != ref:
            S[8 * r:8 * r + 8, 6 * ti[i]:6 * ti[i] + 6] = 1
        S[8 * r:8 * r + 8, 6 * nT + 6 * fi[f]:6 * nT + 6 * fi[f] + 6] = 1
        if refine_f:
            S[8 * r:8 * r + 8, -1] = 1
    lb = np.full(len(x0), -np.inf)
    ub = np.full(len(x0), np.inf)
    if not refine_f:
        lb[-1], ub[-1] = x0[-1] - 1e-6, x0[-1] + 1e-6
    else:
        lb[-1], ub[-1] = 0.3 * x0[-1], 3 * x0[-1]
    r0 = res(x0)
    sol = least_squares(res, x0, jac_sparsity=S, loss='huber', f_scale=2.0, x_scale='jac', bounds=(lb, ub), max_nfev=200)
    TL, TF, fx = unpack(sol.x)
    rr = sol.fun.reshape(-1, 2)
    per_tag = collections.defaultdict(list)
    for r, (f, i, _) in enumerate(rows):
        per_tag[i].append(float(np.median(np.linalg.norm(rr[4 * r:4 * r + 4], axis=1))))
    return TL, TF, fx, {'frames': nF, 'detections': len(rows), 'rms_px_before': float(np.sqrt(np.mean(r0 ** 2)) * math.sqrt(2)),
                        'median_px': float(np.median(np.linalg.norm(rr, axis=1))), 'rms_px': float(np.sqrt(np.mean(np.sum(rr ** 2, 1)))),
                        'status': int(sol.status), 'nfev': int(sol.nfev),
                        'tag_median_px': {int(i): round(float(np.median(v)), 2) for i, v in sorted(per_tag.items())}}


def split_cubes(TL, s):
    """Two clusters of tag centres (single linkage, the largest gap). Returns [ids_a, ids_b]."""
    ids = sorted(TL)
    C = np.array([TL[i][:3, 3] for i in ids])
    if len(ids) < 2:
        return [ids]
    # single linkage: cut the minimum spanning tree's longest edge
    n = len(ids)
    D = np.linalg.norm(C[:, None] - C[None], axis=2)
    inT, edges = {0}, []
    while len(inT) < n:
        a, b = min(((a, b) for a in inT for b in range(n) if b not in inT), key=lambda e: D[e])
        edges.append((D[a, b], a, b))
        inT.add(b)
    edges.sort()
    gap = edges[-1]
    if gap[0] < 4 * s:                   # no clear gap: one cube / plate only
        return [ids]
    keep = edges[:-1]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for _, a, b in keep:
        parent[find(a)] = find(b)
    groups = collections.defaultdict(list)
    for k in range(n):
        groups[find(k)].append(ids[k])
    return sorted(groups.values(), key=len, reverse=True)


def cube_centre(TL, ids, s):
    """Centre c and half size h: c = p_i - h n_i for each tag (centre p_i, outward normal n_i = its +z)."""
    P = np.array([TL[i][:3, 3] for i in ids])
    N = np.array([TL[i][:3, 2] for i in ids])
    if len(ids) == 1:
        h = 0.6 * s
        return P[0] - h * N[0], h, 'one tag: half size assumed 0.6 x tag'
    A = np.zeros((3 * len(ids), 4))
    b = np.zeros(3 * len(ids))
    for k in range(len(ids)):
        A[3 * k:3 * k + 3, :3] = np.eye(3)
        A[3 * k:3 * k + 3, 3] = N[k]
        b[3 * k:3 * k + 3] = P[k]
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c, h = x[:3], x[3]
    if not (0.4 * s < h < 5 * s):
        return P.mean(0) - 0.6 * s * N.mean(0), 0.6 * s, f'fit gave h = {h * 1000:.1f} mm: half size assumed 0.6 x tag'
    return c, h, f'{len(ids)} tags'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', help='a video, or a /play session folder (feed.webm + session.json)')
    ap.add_argument('--tag-mm', type=float, help='printed tag edge (black square), mm; default: the session\'s setting, else 50')
    ap.add_argument('--name', default='shoto')
    ap.add_argument('--handle-mm', type=float, help='grip length for the game (default: 0.28 x length)')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'shinai', 'config'))
    ap.add_argument('--calib-out', help='camera calibration to write (default calibration/<name>_camera.json)')
    ap.add_argument('--calib', help='use this camera calibration instead of self-calibrating')
    ap.add_argument('--tip-ids', help='tags on the TIP cube (comma list), when the automatic choice is wrong')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--max-frames', type=int)
    a = ap.parse_args()

    src, meta = a.source, {}
    if os.path.isdir(src):
        sj = os.path.join(src, 'session.json')
        if os.path.exists(sj):
            meta = json.load(open(sj)).get('meta', {})
        vids = [f for f in sorted(os.listdir(src)) if f.split('.')[-1].lower() in ('webm', 'mp4', 'mov', 'mkv', 'avi')]
        if not vids:
            raise SystemExit(f'no video in {src}')
        src = os.path.join(src, vids[0])
    tag_mm = a.tag_mm or (meta.get('tag', {}) or {}).get('size_m', 0.05) * 1000
    s = tag_mm / 1000.0
    frames, fps = read_frames(src, a.every, a.max_frames)
    if not frames:
        raise SystemExit('no frames')
    H, W = frames[0].shape[:2]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    print(f'{src}: {len(frames)} frames {W}x{H} @ {fps:.1f} fps; tag {tag_mm:g} mm'
          + ('' if a.tag_mm else ' (NOT measured: pass --tag-mm; lengths scale with it)'))

    # 1. dictionary + ids
    dname, ids, static, table = pick_dictionary(grays)
    print(f'1. dictionary {dname}: moving tags {ids}' + (f'; static (background, left out): {static}' if static else ''))
    for n, t in sorted(table.items(), key=lambda kv: -sum(kv[1].values()))[:4]:
        print(f'     {n}: {dict(sorted(t.items()))}')
    det = make_detector(dname)
    obs = []
    for k, g in enumerate(grays):
        for i, c in det(g).items():
            if i in ids:
                obs.append((k, i, c))
    seen = collections.Counter(i for _, i, _ in obs)
    print(f'   {len(obs)} detections, in {len(set(f for f, _, _ in obs))}/{len(frames)} frames; per tag {dict(sorted(seen.items()))}')

    # 2. camera
    if a.calib:
        cj = json.load(open(a.calib))
        k = cj.get('intrinsics', cj)
        K, D, how = np.array(k['K'], float), np.array(k['dist'], float).ravel(), f'from {a.calib}'
    else:
        K, D, how = self_calibrate(obs, (W, H))
    print(f'2. camera: f = {K[0, 0]:.0f} px ({2 * math.degrees(math.atan(W / 2 / K[0, 0])):.0f} deg wide), k1 {D[0]:+.3f} [{how}]')

    # 3. layout (initial)
    poses = tag_poses(obs, K, D, s)
    ref, L0, by_frame, weak_used = initial_layout(poses, ids, s, rigid_tol=0.02 + 0.3 * s)
    left = sorted(set(ids) - set(L0))
    print(f'3. rigid group: {sorted(L0)} (reference tag {ref})' + (f'; not linked: {left}' if left else '') +
          (f'; weak links (too few shared frames to check): {[f"{x}-{y} ({n} frames)" for x, y, n in weak_used]}' if weak_used else ''))

    # 4. bundle adjustment
    TL, TF, fx, st = bundle_adjust(L0, ref, by_frame, obs, K, D, s, refine_f=not a.calib)
    K[0, 0] = K[1, 1] = fx
    bad = [i for i, e in st['tag_median_px'].items() if e > 4.0 and i != ref]
    if bad:                                   # a tag that does not fit (a wrong weak link, a loose tag): out, solve again
        print(f'   tags {bad} do not fit ({[st["tag_median_px"][i] for i in bad]} px): left out')
        L0 = {i: T for i, T in TL.items() if i not in bad}
        TL, TF, fx, st = bundle_adjust(L0, ref, by_frame, obs, K, D, s, refine_f=not a.calib)
        K[0, 0] = K[1, 1] = fx
    print(f'4. bundle adjustment: {st["frames"]} frames, {st["detections"]} detections, corner error {st["rms_px_before"]:.2f} -> '
          f'{st["rms_px"]:.2f} px rms (median {st["median_px"]:.2f}); f = {fx:.0f} px ({2 * math.degrees(math.atan(W / 2 / fx)):.0f} deg)\n'
          f'   per tag median px {st["tag_median_px"]}')

    # 5. cubes
    groups = split_cubes(TL, s)
    if len(groups) < 2:
        raise SystemExit(f'5. only one cluster of tags {groups[0]}: no second cube found (a sword needs a tag group at each end)')
    if len(groups) > 2:
        print(f'   {len(groups)} clusters {groups}: using the two largest')
    ga, gb = groups[0], groups[1]
    cubes = {}
    for g in (ga, gb):
        c, h, note = cube_centre(TL, g, s)
        cubes[tuple(g)] = (c, h, note)
    # the TIP moves more (the hand holds the base): mean speed of each cube centre in the camera frame
    fr = sorted(TF)

    def speed(c):
        P = np.array([TF[f][:3, :3] @ c + TF[f][:3, 3] for f in fr])
        dt = np.diff(fr) * a.every / fps
        return float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1) / dt))
    va, vb = speed(cubes[tuple(ga)][0]), speed(cubes[tuple(gb)][0])
    # which end is the tip: (1) --tip-ids; (2) an END CAP (a tag facing along the shaft, outward) is on the tip, as in
    # swords.json; (3) else the cube that moves more (the hand holds the base)
    def has_cap(g, other):
        ax = cubes[tuple(g)][0] - cubes[tuple(other)][0]
        ax /= np.linalg.norm(ax)
        return [i for i in g if TL[i][:3, 2] @ ax > math.cos(math.radians(35))]
    capA, capB = has_cap(ga, gb), has_cap(gb, ga)
    if a.tip_ids:
        tipset = {int(x) for x in a.tip_ids.split(',')}
        base_g, tip_g, why = (gb, ga, '--tip-ids') if tipset & set(ga) else (ga, gb, '--tip-ids')
    elif bool(capA) != bool(capB):
        base_g, tip_g = (gb, ga) if capA else (ga, gb)
        why = f'end cap tag {capA or capB}'
    else:
        base_g, tip_g = (ga, gb) if va < vb else (gb, ga)
        why = f'moves more ({max(va, vb):.2f} vs {min(va, vb):.2f} m/s){" - weak: check it, or pass --tip-ids" if max(va, vb) < 1.3 * min(va, vb) else ""}'
    cb, hb, nb = cubes[tuple(base_g)]
    ct, ht, nt = cubes[tuple(tip_g)]
    print(f'5. cubes: base {base_g} ({2 * hb * 1000:.1f} mm, {nb}), tip {tip_g} ({2 * ht * 1000:.1f} mm, {nt}); tip = {why}')

    # 6. sword frame
    z = ct - cb
    length = float(np.linalg.norm(z))
    z /= length
    y = TL[min(base_g)][:3, 2]
    y = y - z * (y @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R_bs = np.stack([x, y, z], 1)               # columns = sword axes in the body (ref tag) frame
    T_body_sword = to4(R_bs, cb)
    T_sword_body = np.linalg.inv(T_body_sword)
    sq = square(s)

    def corners_in(T_cube_body, g):
        out = {}
        for i in sorted(g):
            T = T_cube_body @ TL[i]
            out[str(i)] = np.round(((T[:3, :3] @ sq.T).T + T[:3, 3]) * 1000, 3).tolist()
        return out
    T_tip_body = to4(np.eye(3), np.array([0, 0, -length])) @ T_sword_body
    off = {i: (T_sword_body @ np.r_[TL[i][:3, 3], 1])[:3] for i in TL}
    # the hilt's distance from the camera in this footage: the tracker's "never closer than" check (min_hilt_depth)
    zb = np.array([(TF[f] @ np.r_[cb, 1])[2] for f in fr])
    min_hilt = round(max(100.0, min(400.0, 0.7 * float(np.percentile(zb, 5)) * 1000)), 0)
    print(f'   hilt {np.percentile(zb, 5):.2f}-{np.percentile(zb, 95):.2f} m (5-95%) from the camera -> min_hilt_depth {min_hilt:g} mm')
    axis_off = max(float(np.hypot(*off[i][:2])) for i in base_g)
    print(f'6. length (base centre -> tip centre) {length * 1000:.1f} mm; base tags {axis_off * 1000:.0f} mm off the axis')

    cam_out = a.calib or a.calib_out or os.path.join(ROOT, 'calibration', f'{a.name}_camera.json')
    if not a.calib:
        json.dump({'format': 'meshcalibrate-calibration/1',
                   'camera': f'{meta.get("camera", {}).get("label", "camera")} (self-calibrated from the {a.name} tags, calibration/auto_sword.py)',
                   'image_size': [W, H], 'K': np.round(K, 6).tolist(), 'dist': np.round(D, 6).tolist(),
                   'source': os.path.abspath(src)}, open(cam_out, 'w'), indent=1)
    handle = a.handle_mm or round(0.28 * length * 1000, 1)
    measured = (f'calibration/auto_sword.py on {os.path.basename(os.path.dirname(os.path.abspath(src)))}/{os.path.basename(src)}: '
                f'{st["frames"]} frames, {st["rms_px"]:.2f} px rms, tag {tag_mm:g} mm' + ('' if a.tag_mm else ' (assumed)'))
    model = {
        'format': 'shinai-swords/1', 'dictionary': dname, 'units': 'mm',
        'sword_frame': 'as shinai/config/swords.json: origin = base cube centre, +z toward the tip cube centre, '
                       '+y = outward normal of the base tag with the smallest id',
        'auto_detect': {'source': os.path.abspath(src), 'dictionary': dname, 'ids': ids, 'static_ids_left_out': static,
                        'tag_mm': tag_mm, 'tag_mm_measured': bool(a.tag_mm), 'camera': os.path.abspath(cam_out),
                        'camera_how': how, 'ba': st},
        'swords': [{
            'name': a.name, 'side': 'left', 'length_mm': round(length * 1000, 1), 'handle_mm': handle,
            'point1': 'base cube centre', 'point2': 'tip cube centre', 'min_hilt_depth_mm': min_hilt,
            'base': {'measured_from': measured, 'face_offset_mm': round(hb * 1000, 2), 'faces': [],
                     'tag_corners_mm': corners_in(T_sword_body, base_g)},
            'tip': {'measured_from': measured, 'face_offset_mm': round(ht * 1000, 2), 'faces': [],
                    'tag_corners_mm': corners_in(T_tip_body, tip_g)},
            'T_base_tip_mm': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, round(length * 1000, 3)], [0, 0, 0, 1]],
        }],
    }
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f'{a.name}.json')
    json.dump(model, open(out, 'w'), indent=1)
    print(f'wrote {out}\n      {cam_out}\ntrack it:  python -m shinai track --source video:{src} --model {out} --calib {cam_out} --rigid')


if __name__ == '__main__':
    main()
