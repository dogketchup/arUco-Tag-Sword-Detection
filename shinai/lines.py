"""Shaft (blade) line tracking: RANSAC line matching around the PREDICTED shaft.

When the tags are blurred or too small, the bamboo shaft is often still a clear straight band. Given where the
Kalman filter predicts the shaft (base-cube centre -> tip-cube centre), this:
  1. takes the edge pixels (Canny) in a band around the predicted shaft segment in one image,
  2. undistorts them (a wide lens bends straight shafts),
  3. RANSAC: fits the straight line with the most edge pixels within 1.5 px, only accepting lines within
     `max_angle_deg` of the predicted direction - that is what tells the shaft from pipes, door frames, table edges,
  4. looks for the shaft's second, parallel edge; with both, the centreline is their middle.
The result is a line in normalised camera coordinates (A x + B y + C = 0, x = X/Z, y = Y/Z), i.e. the PLANE
A X + B Y + C Z = 0 through the camera that contains the shaft axis. That plane is a partial measurement: it fixes
the shaft sideways but not where the cubes are along it, nor the roll (see PointKF.update_plane).
It can only continue a track (it needs the prediction), never start one.
"""
import math

import cv2
import numpy as np


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def _line_from(p, q):
    d = q - p
    n = np.array([-d[1], d[0]])
    n /= max(np.linalg.norm(n), 1e-12)
    return np.array([n[0], n[1], -n @ p])                  # a x + b y + c = 0, (a, b) unit


def _fit(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ c])


def _ransac(P, ref_dir, max_angle, tol, iters, rng, min_inl):
    best, best_inl = None, None
    if len(P) < 2:
        return None, None
    cos_max = math.cos(math.radians(max_angle))
    for _ in range(iters):
        i, j = rng.choice(len(P), 2, replace=False)
        d = P[j] - P[i]
        nd = np.linalg.norm(d)
        if nd < 10 or abs(d @ ref_dir) / nd < cos_max:
            continue
        L = _line_from(P[i], P[j])
        inl = np.abs(P @ L[:2] + L[2]) < tol
        if best_inl is None or inl.sum() > best_inl.sum():
            best, best_inl = L, inl
    if best is None or best_inl.sum() < min_inl:
        return None, None
    L = _fit(P[best_inl])
    return L, np.abs(P @ L[:2] + L[2]) < tol


def find_shaft_line(gray, seg_px, K, D, max_angle_deg=12.0, tol_px=1.5, rng=None):
    """seg_px: predicted shaft segment (2 x 2, distorted pixels). Returns dict with 'plane' (unit 3-vector in camera
    coordinates), 'edges' (1 or 2), 'inliers', 'draw' (2 x 2 distorted-pixel endpoints of the found centreline) or None."""
    if gray is None:
        return None
    rng = rng or np.random.default_rng(0)
    a, b = np.asarray(seg_px, float)
    L = float(np.linalg.norm(b - a))
    if L < 40:
        return None
    h, w = gray.shape[:2]
    m = max(25.0, 0.12 * L)
    x0, y0 = int(max(0, min(a[0], b[0]) - m)), int(max(0, min(a[1], b[1]) - m))
    x1, y1 = int(min(w, max(a[0], b[0]) + m)), int(min(h, max(a[1], b[1]) + m))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    roi = gray[y0:y1, x0:x1]
    v = float(np.median(roi))
    edges = cv2.Canny(cv2.GaussianBlur(roi, (5, 5), 0), int(max(10, 0.5 * v)), int(min(255, 1.3 * v + 20)))
    ys, xs = np.nonzero(edges)
    if len(xs) < 20:
        return None
    P = np.stack([xs + x0, ys + y0], 1).astype(np.float64)
    P = P[_seg_dist(P, a, b) < m]
    if len(P) > 4000:
        P = P[rng.choice(len(P), 4000, replace=False)]
    if len(P) < 20:
        return None
    f = float(K[0, 0])
    U = cv2.undistortPoints(P.reshape(-1, 1, 2), K, D).reshape(-1, 2) * f        # undistorted, pixel-scaled
    ends = cv2.undistortPoints(np.array([a, b]).reshape(-1, 1, 2), K, D).reshape(-1, 2) * f
    ref = ends[1] - ends[0]
    ref /= max(np.linalg.norm(ref), 1e-9)
    Lu = float(np.linalg.norm(ends[1] - ends[0]))
    L1, in1 = _ransac(U, ref, max_angle_deg, tol_px, 250, rng, min_inl=max(15, int(0.35 * Lu)))
    if L1 is None:
        return None
    rest = U[~in1]
    n_edges, line = 1, L1
    if len(rest) > 15:
        L2, in2 = _ransac(rest, ref, max_angle_deg, tol_px, 150, rng, min_inl=max(15, int(0.25 * Lu)))
        if L2 is not None:
            if L2[:2] @ L1[:2] < 0:
                L2 = -L2
            ang = math.degrees(math.acos(np.clip(abs(L1[:2] @ L2[:2]), -1, 1)))
            sep = abs(L2[2] - L1[2])                       # (a, b) unit and aligned: |c1 - c2| = distance
            if ang < 4 and 3 < sep < 0.25 * Lu:
                line = (L1 + L2) / 2
                line /= np.linalg.norm(line[:2])
                n_edges = 2
    # undistorted pixel-scaled line -> normalised coordinates -> plane through the camera centre
    plane = np.array([line[0] * f, line[1] * f, line[2]])
    plane /= np.linalg.norm(plane)
    # endpoints for drawing: predicted endpoints projected onto the found line, re-distorted
    nl = line[:2]
    pe = ends - np.outer(ends @ nl + line[2], nl)
    pn = np.c_[pe / f, np.ones(2)]
    draw = cv2.projectPoints(pn, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    return {'plane': plane, 'edges': n_edges, 'inliers': int(in1.sum()), 'draw': draw}
