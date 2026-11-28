"""Synthetic stereo frames of the tagged shinai, rendered with the real calibration, for ground-truth tests.

Each visible tag (facing the camera) is drawn by warping its ArUco image onto the projected corners.
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from shinai.pose import T_from_rt  # noqa: E402

_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
_cache = {}


def marker_img(i, px=140):
    if i not in _cache:
        gen = cv2.aruco.generateImageMarker if hasattr(cv2.aruco, 'generateImageMarker') else cv2.aruco.drawMarker
        _cache[i] = gen(_DICT, i, px)
    return _cache[i]


def blank_marker(px=140):
    """A tag whose bits cannot be read: black border, white inside (like a tag too far away to decode)."""
    m = np.zeros((px, px), np.uint8)
    b = px // 7
    m[b:-b, b:-b] = 255
    return m


def render(cal, bodies_T, cam, size=None, bg=170, noise=2.0, rng=None, undecodable=False, shaft=None, no_tags=False):
    """bodies_T: [(Body, T_cam1_body)]. Returns BGR image of camera `cam` (0/1).
    undecodable=True draws every tag as an outline only (bits blanked); no_tags=True draws none.
    shaft=(a, b, radius) in camera-1 coordinates (metres) draws the bamboo shaft as a dark band (drawn first)."""
    w, h = size or cal.size[cam]
    img = np.full((h, w), bg, np.uint8)
    K, D = cal.K[cam], cal.D[cam]
    items = []
    for body, T in bodies_T:
        Tc = T if cam == 0 else cal.T21 @ T
        rv = cv2.Rodrigues(Tc[:3, :3])[0]
        for tid, C in body.corners.items():
            Xc = (Tc[:3, :3] @ C.T).T + Tc[:3, 3]
            if np.any(Xc[:, 2] < 0.05):
                continue
            n = np.cross(Xc[1] - Xc[0], Xc[3] - Xc[0])       # TL->TR x TL->BL: points into the face for a tag seen front-on
            if n @ Xc.mean(0) <= 0:                          # back-facing
                continue
            p = cv2.projectPoints(C, rv, Tc[:3, 3], K, D)[0].reshape(4, 2)
            items.append((float(Xc[:, 2].mean()), tid, p))
    if shaft is not None:
        a, b, rad = shaft
        Tc = np.eye(4) if cam == 0 else cal.T21
        ab = np.array([Tc[:3, :3] @ a + Tc[:3, 3], Tc[:3, :3] @ b + Tc[:3, 3]])
        if np.all(ab[:, 2] > 0.05):
            px = cv2.projectPoints(ab, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
            thick = max(2, int(K[0, 0] * 2 * rad / float(ab[:, 2].mean())))
            cv2.line(img, tuple(px[0].astype(int)), tuple(px[1].astype(int)), 95, thick, cv2.LINE_AA)
    if no_tags:
        items = []
    for _, tid, p in sorted(items, reverse=True):            # far to near (painter)
        m = blank_marker() if undecodable else marker_img(tid)
        s = m.shape[0]
        # white quiet zone (the printed plate is white around each tag)
        q = 0.25
        c = p.mean(0)
        white = (p - c) * (1 + q) + c
        cv2.fillConvexPoly(img, white.astype(np.int32), 255, cv2.LINE_AA)
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), p.astype(np.float32))
        warped = cv2.warpPerspective(m, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(m, 255), H, (w, h), flags=cv2.INTER_NEAREST)
        img[mask > 0] = warped[mask > 0]
    if noise:
        rng = rng or np.random.default_rng(0)
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def look_at(eye, target, up=(0, 0, 1)):
    """T_world_cam for an OpenCV camera (z forward, y down) at `eye` looking at `target`."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


def swing(t, side=0):
    """Ground-truth T_world_sword for a kendo-ish swing (sword frame z = blade). Hands at ~1.1 m height."""
    a = math.radians(70) * math.sin(2 * math.pi * 0.8 * t) - math.radians(10)     # pitch of the blade
    yaw = math.radians(8) * math.sin(2 * math.pi * 0.3 * t) + (0.0 if side == 0 else math.pi)
    base = np.array([0.0 + (0 if side == 0 else 1.0), 0.15 * math.sin(2 * math.pi * 0.2 * t), 0.15])
    # blade direction in world: start horizontal (+x for side 0), pitch up by a, then yaw
    Rz = cv2.Rodrigues(np.array([0, 0, yaw]))[0]
    Ry = cv2.Rodrigues(np.array([0, -a, 0]))[0]
    blade_to_x = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)     # sword z -> world +x, sword y -> world +y
    roll = cv2.Rodrigues(np.array([0, 0, math.radians(90)]))[0]       # about the blade: spine (sword +y) -> world +z at rest
    R = Rz @ Ry @ blade_to_x @ roll
    return T_from_rt(cv2.Rodrigues(R)[0].reshape(3), base)
