"""Marker detection and rigid-body pose (camera-1 frame).

Pose of a body = T_cam1_body (4x4, metres): x_cam1 = T x_body.

Stereo path (both eyes see >= 1 tag of the body):
  1. triangulate every shared tag corner from the rectified pair  -> metric 3D points (depth from stereo)
  2. Kabsch / Umeyama: best rotation + translation from model corners to those 3D points
  3. Levenberg-Marquardt on the reprojection error in BOTH images (camera 2 through x2 = R x1 + T)
Mono path: PnP (IPPE for one square tag, SQPnP for several), then the same LM with one camera.
Tags that do not fit the refined pose (> max_err_px) are dropped and the pose re-solved.
"""
import math

import cv2
import numpy as np

from . import accel


def make_detector(dictionary='DICT_ARUCO_ORIGINAL'):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    if hasattr(cv2.aruco, 'ArucoDetector'):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(d, p)
        fn = lambda g: det.detectMarkers(g)[:2]   # noqa: E731
    else:
        p = cv2.aruco.DetectorParameters_create()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        fn = lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)[:2]   # noqa: E731

    if hasattr(cv2.aruco, 'ArucoDetector'):
        fn3 = lambda g: det.detectMarkers(g)   # noqa: E731
    else:
        fn3 = lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)   # noqa: E731

    def detect(img):
        """{id: 4x2 corners}. The result also carries .rejected (square outlines whose bits did not decode:
        unrefined 4x2 quads) and .gray, for contour tracking (match_contours)."""
        out = Detections()
        if img is None:
            return out
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if accel.opencl_on():                    # OpenCL (T-API): detect on a UMat, bring the results back
            corners, ids, rejected = (_host(v) for v in fn3(cv2.UMat(g))[:3])
        else:
            corners, ids, rejected = fn3(g)[:3]
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                out.setdefault(int(i), c.reshape(4, 2).astype(np.float64))   # duplicate id in one image: keep first
        out.rejected = [q.reshape(4, 2).astype(np.float64) for q in (rejected or [])]
        out.gray = g
        return out
    return detect


def _host(v):
    """UMat (or a tuple of them, as the T-API returns) -> numpy."""
    if isinstance(v, cv2.UMat):
        return v.get()
    if isinstance(v, (tuple, list)):
        return [x.get() if isinstance(x, cv2.UMat) else x for x in v]
    return v


class Detections(dict):
    """Decoded tags {id: corners} plus .rejected undecoded square outlines and the .gray image."""
    rejected = ()
    gray = None


def to_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def rt_from_T(T):
    return cv2.Rodrigues(T[:3, :3])[0].reshape(3), T[:3, 3].copy()


def T_from_rt(r, t):
    return to_T(cv2.Rodrigues(np.asarray(r, float).reshape(3))[0], t)


def kabsch(A, B):
    """R, t minimising |R A_i + t - B_i|^2 (A, B: Nx3)."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - R @ ca


def triangulate(cal, p1, p2):
    """Nx2 distorted pixels in each eye -> Nx3 points in camera-1 frame (metres)."""
    u1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), cal.K[0], cal.D[0], R=cal.R1, P=cal.P1).reshape(-1, 2)
    u2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), cal.K[1], cal.D[1], R=cal.R2, P=cal.P2).reshape(-1, 2)
    X = cv2.triangulatePoints(cal.P1, cal.P2, u1.T, u2.T)
    X = (X[:3] / X[3]).T
    return X @ cal.R1            # rectified-1 -> camera-1  (x = R1^T x_rect)


class PoseResult:
    __slots__ = ('T', 'mode', 'n_tags', 'ids', 'rms_px', 'stereo_ids', 'contour_ids')

    def __init__(self, T, mode, ids, rms, stereo_ids=()):
        self.T, self.mode, self.ids, self.rms_px = T, mode, list(ids), rms
        self.n_tags = len(self.ids)
        self.stereo_ids = list(stereo_ids)
        self.contour_ids = []


def _residuals(r, t, views, cal):
    out = []
    T = T_from_rt(r, t)
    for v in views:
        cam, X, x = v[:3]
        w = v[3] if len(v) > 3 else 1.0          # optional weight (contour-only tags count less)
        Tc = T if cam == 0 else cal.T21 @ T
        rv, tv = rt_from_T(Tc)
        proj = cv2.projectPoints(X, rv, tv, cal.K[cam], cal.D[cam])[0].reshape(-1, 2)
        out.append((proj - x).reshape(-1) * w)
    return np.concatenate(out)


def _residuals_jac(r, t, views, cal):
    """Residuals and their analytic Jacobian d res / d (r, t) (n x 6). projectPoints gives d proj / d (rvec, tvec)
    of each camera's pose; camera 2's pose is T21 @ T, so its rotation part is chained through
    r2 = log(R21 exp(r)) with the Rodrigues Jacobians, and d t2 / d t = R21."""
    R, Jr = cv2.Rodrigues(np.asarray(r, float).reshape(3))            # Jr[k] = d vec(R) / d r_k
    out, jac = [], []
    for v in views:
        cam, X, x = v[:3]
        w = v[3] if len(v) > 3 else 1.0          # optional weight (contour-only tags count less)
        if cam == 0:
            rv, tv, M, Rt = r, t, None, None
        else:
            R21 = cal.T21[:3, :3]
            rv, Jl = cv2.Rodrigues(R21 @ R)                              # Jl: d rv / d vec(R21 R) (9 x 3)
            rv = rv.reshape(3)
            tv = R21 @ t + cal.T21[:3, 3]
            M = np.stack([Jl.T @ (R21 @ Jr[k].reshape(3, 3)).reshape(9) for k in range(3)], axis=1)
            Rt = R21
        proj, J = cv2.projectPoints(X, rv, tv, cal.K[cam], cal.D[cam])
        Jrv, Jtv = J[:, :3], J[:, 3:6]
        if M is not None:
            Jrv, Jtv = Jrv @ M, Jtv @ Rt
        out.append((proj.reshape(-1, 2) - x).reshape(-1) * w)
        jac.append(np.hstack([Jrv, Jtv]) * w)
    return np.concatenate(out), np.vstack(jac)


def refine(T, views, cal, iters=12):
    """LM over (rvec, t) on the reprojection error of every view (cam index, 3D body pts, 2D pts),
    with the analytic Jacobian from projectPoints (one projection per view per evaluation)."""
    r, t = rt_from_T(T)
    p = np.concatenate([r, t])
    res, J = _residuals_jac(p[:3], p[3:], views, cal)
    cost = res @ res
    lam = 1e-3
    for _ in range(iters):
        A = J.T @ J
        g = J.T @ res
        while True:
            try:
                dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                return T_from_rt(p[:3], p[3:]), float(np.sqrt(cost / len(res) * 2))
            q = p + dp
            r2, J2 = _residuals_jac(q[:3], q[3:], views, cal)
            c2 = r2 @ r2
            if c2 < cost:
                p, res, J, cost = q, r2, J2, c2
                lam = max(lam / 3, 1e-7)
                break
            lam *= 4
            if lam > 1e6:
                break
        if np.linalg.norm(dp) < 1e-8 or lam > 1e6:
            break
    rms = float(np.sqrt(cost / (len(res) / 2)))
    return T_from_rt(p[:3], p[3:]), rms


def _pnp(body, obs, K, D, prev_T=None):
    ids = list(obs)
    X = body.points(ids)
    x = np.concatenate([obs[i] for i in ids])
    if len(ids) == 1:
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(X, x, K, D, flags=cv2.SOLVEPNP_IPPE)
        cands = [T_from_rt(r.reshape(3), t.reshape(3)) for r, t in zip(rvecs, tvecs)]
        if prev_T is not None and len(cands) == 2:     # IPPE's two mirror solutions: take the one nearer the track
            def ang(T):
                c = (np.trace(prev_T[:3, :3].T @ T[:3, :3]) - 1) / 2
                return np.arccos(np.clip(c, -1, 1))
            return min(cands, key=ang)
        return cands[0]
    ok, r, t = cv2.solvePnP(X, x, K, D, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    return T_from_rt(r.reshape(3), t.reshape(3))


def _plane_normal(P):
    P = np.asarray(P, float)
    return np.linalg.svd(P - P.mean(0))[2][-1]


def _stereo_normal(cal, o1, o2, shared):
    """Unit normal (camera 1) of the plane through the triangulated corners of the tags both eyes see."""
    try:
        X = triangulate(cal, np.concatenate([o1[i] for i in shared]), np.concatenate([o2[i] for i in shared]))
    except Exception:  # noqa: BLE001
        return None
    if len(X) < 4 or not np.all(X[:, 2] > 0):
        return None
    return _plane_normal(X)


def _coplanar(body, ids, tol=1e-4):
    P = body.points(sorted(ids))
    return np.linalg.svd(P - P.mean(0), compute_uv=False)[-1] / np.sqrt(len(P)) < tol


def estimate(body, det1, det2, cal, prev_T=None, max_err_px=4.0, min_tag_px=8.0, cont_T=None):
    """Pose of `body` in camera-1 frame, or None.
    cont_T (opt-in, prompt 263; the offline analysis passes it, the live tracker / C++ port do not): a FRESH previous
    pose. One camera on small tags spread over a few faces (the shoto's 18.5 mm cube) can still fit a flipped pose
    about as well; then among the candidates that fit about as well, the one nearest cont_T is kept (the browser's
    continuity rule, play.js solvePlate)."""
    o1 = {i: c for i, c in det1.items() if i in body.ids}
    o2 = {i: c for i, c in (det2 or {}).items() if i in body.ids} if cal.stereo else {}
    for o in (o1, o2):
        for i in [i for i, c in o.items() if np.linalg.norm(c[0] - c[2]) < min_tag_px]:
            del o[i]
    if not o1 and not o2:
        return None
    for _ in range(3):
        shared = sorted(set(o1) & set(o2))
        T = None
        mode = 'mono'
        if shared:
            Xc = triangulate(cal, np.concatenate([o1[i] for i in shared]), np.concatenate([o2[i] for i in shared]))
            if np.all(Xc[:, 2] > 0):
                R, t = kabsch(body.points(shared), Xc)
                T = to_T(R, t)
                mode = 'stereo'
        if T is None:
            if o1:
                T = _pnp(body, o1, cal.K[0], cal.D[0], prev_T)
            elif o2:
                prev2 = cal.T21 @ prev_T if prev_T is not None else None
                T2 = _pnp(body, o2, cal.K[1], cal.D[1], prev2)
                T = np.linalg.inv(cal.T21) @ T2 if T2 is not None else None
            if T is None:
                return None
        views = []
        if o1:
            views.append((0, body.points(list(o1)), np.concatenate(list(o1.values()))))
        if o2:
            views.append((1, body.points(list(o2)), np.concatenate(list(o2.values()))))
        T, rms = refine(T, views, cal)
        if T[2, 3] <= 0:
            return None
        # per-tag error; drop the worst tag if it does not fit and retry
        worst, wid, wcam = 0.0, None, None
        for cam, o in ((0, o1), (1, o2)):
            if not o:                           # mono calibrations have no camera 2 (T21 is None)
                continue
            Tc = T if cam == 0 else cal.T21 @ T
            rv, tv = rt_from_T(Tc)
            for i, c in o.items():
                e = float(np.mean(np.linalg.norm(
                    cv2.projectPoints(body.corners[i], rv, tv, cal.K[cam], cal.D[cam])[0].reshape(-1, 2) - c, axis=1)))
                if e > worst:
                    worst, wid, wcam = e, i, cam
        if worst <= max_err_px or len(o1) + len(o2) <= 1:
            break
        (o1 if wcam == 0 else o2).pop(wid)
        if not o1 and not o2:
            return None
    if worst > 3 * max_err_px:
        return None
    # Planar ambiguity: when every seen tag lies on ONE face, a mirrored pose can fit almost as well
    # (measured: a 42 deg flip at 0.78 px rms, stereo, 1.2 m). Refine both IPPE solutions in both eyes and,
    # among those that fit about as well, keep:
    #  - with tags seen by BOTH eyes: the one whose face plane matches the TRIANGULATED plane. Stereo fixes the
    #    face's tilt even when its fit is poor (close range: measured 9.4 px stereo rms at 0.6 m, while each eye
    #    alone fits at 1 px) - and the tilt is exactly what tells the two mirror poses apart;
    #  - else the one nearest the previous pose (one eye: no other information; this can carry a mirrored pose
    #    forward, which is why stereo decides whenever it can).
    shared_all = sorted(set(o1) & set(o2))
    if (prev_T is not None or shared_all) and _coplanar(body, set(o1) | set(o2)):
        cands = [(rms, T)]
        for cam, o in ((0, o1), (1, o2)):
            if not o:
                continue
            X = body.points(list(o))
            x = np.concatenate(list(o.values()))
            try:
                _, rvecs, tvecs, _ = cv2.solvePnPGeneric(X, x, cal.K[cam], cal.D[cam], flags=cv2.SOLVEPNP_IPPE)
            except cv2.error:
                continue
            for r, t in zip(rvecs, tvecs):
                Tc = T_from_rt(r.reshape(3), t.reshape(3))
                T0 = Tc if cam == 0 else np.linalg.inv(cal.T21) @ Tc
                if T0[2, 3] > 0:
                    cands.append(refine(T0, views, cal)[::-1])
            break
        ok = [c for c in cands if c[0] < 1.5 * min(c[0] for c in cands) + 0.3]
        n_st = _stereo_normal(cal, o1, o2, shared_all) if shared_all else None
        n_body = _plane_normal(body.points(shared_all)) if n_st is not None else None
        if n_st is not None:
            def tilt(Tc):                                  # angle between the face planes (lines: sign-free)
                return np.arccos(np.clip(abs(float(n_st @ (Tc[:3, :3] @ n_body))), 0, 1))
            rms, T = min(cands, key=lambda c: (c[0] > 3 * min(x[0] for x in cands) + 1.0, tilt(c[1])))
        else:
            def ang(Tc):
                return np.arccos(np.clip((np.trace(prev_T[:3, :3].T @ Tc[:3, :3]) - 1) / 2, -1, 1))
            rms, T = min(ok, key=lambda c: ang(c[1]))
    if cont_T is not None and not (set(o1) & set(o2)):
        T, rms = _continuity(body, o1, o2, cal, T, rms, cont_T)
    if o1 and o2 and set(o1) & set(o2):
        mode = 'stereo'
    elif o2 and not o1:
        mode = 'mono2'
    return PoseResult(T, mode, sorted(set(o1) | set(o2)), rms, sorted(set(o1) & set(o2)))


def _rot_dist(A, B):
    return float(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))


def _continuity(body, o1, o2, cal, T, rms, cont_T):
    """One eye: candidates = the current fit, a refit started from cont_T, and both IPPE solutions of every single
    tag, each refined on all the tags; of those fitting within 1.5 x best + 0.5 px, the one nearest cont_T."""
    cam, o = (0, o1) if o1 else (1, o2)
    if not o:
        return T, rms
    views = [(cam, body.points(list(o)), np.concatenate(list(o.values())))]
    to0 = (lambda Tc: Tc) if cam == 0 else (lambda Tc: np.linalg.inv(cal.T21) @ Tc)
    starts = [cont_T]
    for i, c in o.items():
        try:
            _, rvecs, tvecs, _ = cv2.solvePnPGeneric(body.corners[i], c, cal.K[cam], cal.D[cam], flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            continue
        starts += [to0(T_from_rt(r.reshape(3), t.reshape(3))) for r, t in zip(rvecs, tvecs)]
    cands = [(rms, T)]
    for T0 in starts:
        if T0[2, 3] <= 0:
            continue
        Tr, e = refine(T0, views, cal)
        if Tr[2, 3] > 0:
            cands.append((e, Tr))
    best = min(c[0] for c in cands)
    ok = [c for c in cands if c[0] <= 1.5 * best + 0.5]
    e, Tb = min(ok, key=lambda c: _rot_dist(c[1], cont_T))
    return Tb, e


# ---------------------------------------------------------------------------------------------
# contour tracking: undecoded square outlines, matched to tags predicted from the previous pose
# ---------------------------------------------------------------------------------------------
def match_contours(body, T_pred, dets, cal, cam, exclude=(), min_side_px=6.0):
    """Assign undecoded square outlines (dets.rejected) to this body's tags, using the pose predicted from
    the previous frame (camera-1 frame). Returns {tag id: 4x2 sub-pixel corners in the TL,TR,BR,BL order}.

    For every tag of the body that was not decoded and faces the camera, its 4 corners are projected; an
    outline is accepted if its centre is within 0.6 of a tag side of the prediction, its size within 0.6-1.6x,
    and - over the 4 possible corner rotations (an unlabeled square has no "top-left") - the best rotation's
    mean corner distance is under 0.35 of a side. Each outline goes to at most one tag (closest first)."""
    rej = getattr(dets, 'rejected', ()) or ()
    if not len(rej) or T_pred is None:
        return {}
    Tc = T_pred if cam == 0 else cal.T21 @ T_pred
    rv, tv = rt_from_T(Tc)
    R = Tc[:3, :3]
    cands = []
    rej_c = np.array([q.mean(0) for q in rej])
    rej_s = np.array([np.mean(np.linalg.norm(q - np.roll(q, 1, 0), axis=1)) for q in rej])
    for tid in body.ids:
        if tid in exclude:
            continue
        C = body.corners[tid]
        Xc = (R @ C.T).T + Tc[:3, 3]
        if np.any(Xc[:, 2] < 0.05):
            continue
        n = np.cross(Xc[1] - Xc[0], Xc[3] - Xc[0])           # points into the face for a tag seen front-on
        if n @ Xc.mean(0) <= 0:
            continue
        pr = cv2.projectPoints(C, rv, tv, cal.K[cam], cal.D[cam])[0].reshape(4, 2)
        side = float(np.mean(np.linalg.norm(pr - np.roll(pr, 1, 0), axis=1)))
        if side < min_side_px:
            continue
        near = np.where((np.linalg.norm(rej_c - pr.mean(0), axis=1) < 0.6 * side) &
                        (rej_s > 0.6 * side) & (rej_s < 1.6 * side))[0]
        for k in near:
            q = rej[k]
            errs = [float(np.mean(np.linalg.norm(np.roll(q, -r, 0) - pr, axis=1))) for r in range(4)]
            r = int(np.argmin(errs))
            if errs[r] < 0.35 * side:
                cands.append((errs[r] / side, tid, k, np.roll(q, -r, 0), side))
    out, used = {}, set()
    for _, tid, k, q, side in sorted(cands, key=lambda c: c[0]):
        if tid in out or k in used:
            continue
        q = q.astype(np.float32).reshape(-1, 1, 2)
        if getattr(dets, 'gray', None) is not None:
            win = int(max(1, min(5, round(side / 7 * 0.5))))
            cv2.cornerSubPix(dets.gray, q, (win, win), (-1, -1),
                             (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.01))
        out[tid] = q.reshape(4, 2).astype(np.float64)
        used.add(k)
    return out


def planar_candidates(body, pr, det1, det2, cal, min_tag_px=8.0):
    """Every pose that fits a SINGLE-EYE, SINGLE-FACE measurement about as well as pr: [(rms, T)], pr first.
    A flat face seen by one camera has two mirror poses (IPPE); with small or distant tags they fit almost equally
    well, so the caller decides with outside knowledge (e.g. where the sword's other end can physically be).
    Stereo or multi-face measurements are unambiguous: [(pr.rms_px, pr.T)]."""
    if pr is None:
        return []
    out = [(pr.rms_px, pr.T)]
    mode = pr.mode.split('+')[0]
    if mode not in ('mono', 'mono2'):
        return out
    cam = 0 if mode == 'mono' else 1
    det = det1 if cam == 0 else (det2 or {})
    o = {i: det[i] for i in pr.ids if i in det and np.linalg.norm(det[i][0] - det[i][2]) >= min_tag_px}
    if not o or not _coplanar(body, set(o)):
        return out
    X = body.points(list(o))
    x = np.concatenate(list(o.values()))
    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(X, x, cal.K[cam], cal.D[cam], flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return out
    views = [(cam, X, x)]
    for r, t in zip(rvecs, tvecs):
        Tc = T_from_rt(r.reshape(3), t.reshape(3))
        T0 = Tc if cam == 0 else np.linalg.inv(cal.T21) @ Tc
        if T0[2, 3] <= 0:
            continue
        T, rms = refine(T0, views, cal)
        if np.linalg.norm(log_rot(T[:3, :3].T @ pr.T[:3, :3])) > np.radians(5):   # not pr itself
            out.append((rms, T))
    best = min(c[0] for c in out)
    return [out[0]] + [c for c in out[1:] if c[0] < 1.5 * best + 0.3]


def log_rot(R):
    """Rotation vector of a rotation matrix."""
    return cv2.Rodrigues(R)[0].reshape(3)


def estimate_with_contours(body, det1, det2, cal, prev_T=None, max_err_px=4.0, contour_weight=0.5,
                           use_contours=True, cont_T=None):
    """estimate() on the decoded tags, then add the undecoded outlines matched from the previous pose.
    With no decoded tag at all the pose comes from the outlines alone (needs a recent prev_T): mode 'contour'.
    Contour corners count with `contour_weight` in the fit; a contour tag that does not fit is dropped."""
    pr = estimate(body, det1, det2, cal, prev_T, max_err_px, cont_T=cont_T)
    if not use_contours or prev_T is None:
        return pr
    T0 = pr.T if pr is not None else prev_T
    c1 = match_contours(body, T0, det1, cal, 0, exclude=set(det1))
    c2 = match_contours(body, T0, det2, cal, 1, exclude=set(det2 or {})) if cal.stereo and det2 is not None else {}
    if not c1 and not c2:
        return pr
    o1 = {i: c for i, c in det1.items() if i in body.ids and pr is not None and i in pr.ids}
    o2 = {i: c for i, c in (det2 or {}).items() if i in body.ids and pr is not None and i in pr.ids} if cal.stereo else {}
    if pr is None and sum(len(c) for c in (c1, c2)) < 2:
        return None                                     # one undecoded square alone is too ambiguous
    for _ in range(3):
        views = []
        for cam, o, w in ((0, o1, 1.0), (1, o2, 1.0), (0, c1, contour_weight), (1, c2, contour_weight)):
            if o:
                views.append((cam, body.points(list(o)), np.concatenate(list(o.values())), w))
        T, rms = refine(T0, views, cal)
        if T[2, 3] <= 0:
            return pr
        worst, wid, wset = 0.0, None, None
        for cam, cset in ((0, c1), (1, c2)):
            if not cset:
                continue
            Tc = T if cam == 0 else cal.T21 @ T
            rv, tv = rt_from_T(Tc)
            for i, c in cset.items():
                e = float(np.mean(np.linalg.norm(
                    cv2.projectPoints(body.corners[i], rv, tv, cal.K[cam], cal.D[cam])[0].reshape(-1, 2) - c, axis=1)))
                if e > worst:
                    worst, wid, wset = e, i, cset
        if worst <= 1.5 * max_err_px:
            break
        wset.pop(wid)
        if not c1 and not c2:
            return pr
    if pr is None and (not (c1 or c2) or rms > 2 * max_err_px or
                       math.degrees(math.acos(np.clip((np.trace(prev_T[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))) > 45):
        return None                                     # contour-only solution jumped too far from the track
    ids = sorted(set(o1) | set(o2) | set(c1) | set(c2))
    if pr is None:
        mode = 'contour'
    else:
        mode = pr.mode + '+contour'
    res = PoseResult(T, mode, ids, rms, sorted(set(o1) & set(o2)))
    res.contour_ids = sorted(set(c1) | set(c2))
    return res
