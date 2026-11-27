"""Marker detection and rigid-body pose (camera-1 frame).

Pose of a body = T_cam1_body (4x4, metres): x_cam1 = T x_body.

Stereo path (both eyes see >= 1 tag of the body):
  1. triangulate every shared tag corner from the rectified pair  -> metric 3D points (depth from stereo)
  2. Kabsch / Umeyama: best rotation + translation from model corners to those 3D points
  3. Levenberg-Marquardt on the reprojection error in BOTH images (camera 2 through x2 = R x1 + T)
Mono path: PnP (IPPE for one square tag, SQPnP for several), then the same LM with one camera.
Tags that do not fit the refined pose (> max_err_px) are dropped and the pose re-solved.
"""
import cv2
import numpy as np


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

    def detect(img):
        if img is None:
            return {}
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        corners, ids = fn(g)
        out = {}
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                out.setdefault(int(i), c.reshape(4, 2).astype(np.float64))   # duplicate id in one image: keep first
        return out
    return detect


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
    __slots__ = ('T', 'mode', 'n_tags', 'ids', 'rms_px', 'stereo_ids')

    def __init__(self, T, mode, ids, rms, stereo_ids=()):
        self.T, self.mode, self.ids, self.rms_px = T, mode, list(ids), rms
        self.n_tags = len(self.ids)
        self.stereo_ids = list(stereo_ids)


def _residuals(r, t, views, cal):
    out = []
    T = T_from_rt(r, t)
    for cam, X, x in views:
        Tc = T if cam == 0 else cal.T21 @ T
        rv, tv = rt_from_T(Tc)
        proj = cv2.projectPoints(X, rv, tv, cal.K[cam], cal.D[cam])[0].reshape(-1, 2)
        out.append((proj - x).reshape(-1))
    return np.concatenate(out)


def refine(T, views, cal, iters=12):
    """LM over (rvec, t) on the reprojection error of every view (cam index, 3D body pts, 2D pts)."""
    r, t = rt_from_T(T)
    p = np.concatenate([r, t])
    res = _residuals(p[:3], p[3:], views, cal)
    cost = res @ res
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(res), 6))
        for k in range(6):
            h = 1e-6 if k < 3 else 1e-6
            q = p.copy()
            q[k] += h
            J[:, k] = (_residuals(q[:3], q[3:], views, cal) - res) / h
        A = J.T @ J
        g = J.T @ res
        while True:
            try:
                dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                return T_from_rt(p[:3], p[3:]), float(np.sqrt(cost / len(res) * 2))
            q = p + dp
            r2 = _residuals(q[:3], q[3:], views, cal)
            c2 = r2 @ r2
            if c2 < cost:
                p, res, cost = q, r2, c2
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


def _coplanar(body, ids, tol=1e-4):
    P = body.points(sorted(ids))
    return np.linalg.svd(P - P.mean(0), compute_uv=False)[-1] / np.sqrt(len(P)) < tol


def estimate(body, det1, det2, cal, prev_T=None, max_err_px=4.0, min_tag_px=8.0):
    """Pose of `body` in camera-1 frame, or None."""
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
    # (measured: a 42 deg flip at 0.78 px rms, stereo, 1.2 m). Refine both IPPE solutions in both eyes
    # and, among those that fit about as well, keep the one nearest the previous pose.
    if prev_T is not None and _coplanar(body, set(o1) | set(o2)):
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

        def ang(Tc):
            return np.arccos(np.clip((np.trace(prev_T[:3, :3].T @ Tc[:3, :3]) - 1) / 2, -1, 1))
        rms, T = min(ok, key=lambda c: ang(c[1]))
    if o1 and o2 and set(o1) & set(o2):
        mode = 'stereo'
    elif o2 and not o1:
        mode = 'mono2'
    return PoseResult(T, mode, sorted(set(o1) | set(o2)), rms, sorted(set(o1) & set(o2)))
