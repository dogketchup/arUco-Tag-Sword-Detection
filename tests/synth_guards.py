"""Synthetic Messer guard / cut sessions, seen first-person (fpv) or by a camera facing the fencer (opponent),
fed through capture/svm_guards.py's state machine. Poses are defined in the fencer frame (x right, y toward the
opponent, z up, origin = the Langort hilt) and mapped into each camera's stream frame."""
import csv
import io
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'capture'))
import svm_guards as sg  # noqa: E402

L_BLADE = 0.81
# guard: (hilt, blade direction) in the fencer frame
GUARD_POSE = {
    'langort': ((0.0, 0.0, 0.0), (0.0, 1.0, -0.05)),
    'vom_tag_right': ((0.25, -0.30, 0.50), (0.1, -0.3, 0.95)),
    'vom_tag_left': ((-0.25, -0.30, 0.50), (-0.1, -0.3, 0.95)),
    'alber': ((0.0, -0.10, -0.25), (0.0, 0.6, -0.8)),
    'pflug_right': ((0.20, -0.30, -0.20), (-0.2, 0.8, 0.4)),
    'pflug_left': ((-0.20, -0.30, -0.20), (0.2, 0.8, 0.4)),
    'ochs_right': ((0.20, -0.30, 0.45), (-0.25, 0.85, -0.3)),
    'ochs_left': ((-0.20, -0.30, 0.45), (0.25, 0.85, -0.3)),
}
# cut: (start hilt, start dir, end hilt, end dir)
CUT_PATH = {
    'oberhau_right': ((0.25, -0.2, 0.5), (0.3, -0.3, 0.9), (-0.1, 0.2, -0.1), (-0.3, 0.7, -0.6)),
    'unterhau_right': ((0.25, -0.1, -0.25), (0.3, 0.5, -0.8), (-0.1, 0.2, 0.3), (-0.3, 0.7, 0.6)),
}
for k in list(CUT_PATH):
    h0, d0, h1, d1 = CUT_PATH[k]
    m = lambda v: (-v[0], v[1], v[2])  # noqa: E731
    CUT_PATH[k.replace('right', 'left')] = (m(h0), m(d0), m(h1), m(d1))

_c, _s = math.cos(math.radians(35)), math.sin(math.radians(35))
_TILT = np.array([[1, 0, 0], [0, _c, -_s], [0, _s, _c]])   # a worn camera looking 35 deg down: level reads 35 deg up
VIEWS = {   # view: (frame_id, fencer frame -> stream point, fencer axes -> stream axes)
    'fpv': ('camera_upright@place(0,0,1.5,0)', lambda q: np.array([0.0, 0.45, 1.05]) + q, np.eye(3)),
    'opponent': ('camera_upright', lambda q: np.array([0.0, 2.6, 1.1]) + np.array([-q[0], -q[1], q[2]]),
                 np.diag([-1.0, -1.0, 1.0])),
    'fpv_tilted': ('camera_upright@place(0,0,1.5,0)', lambda q: _TILT @ (np.array([0.0, 0.45, -0.45]) + q)
                   + np.array([0.0, 0.0, 1.5]), _TILT),
}


def spine_of(d, twist_deg=0.0):
    """The edge held 'spine up across the blade' (fencer frame), turned twist_deg about the blade: a sword whose
    cube is mounted at a different twist reports its spine rotated by that constant angle."""
    d = unit(d)
    up = np.array([0, 0, 1.0]) - d[2] * d
    if np.linalg.norm(up) < 0.2:
        up = np.array([0, 1.0, 0]) - d[1] * d
    up = unit(up)
    th = math.radians(twist_deg)
    return up * math.cos(th) + np.cross(d, up) * math.sin(th)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def session(view, reps=2, fps=10.0, seed=0, guards=None, depth_noise=0.0, angle_noise_deg=0.0, cam=None,
            twist_deg=0.0):
    """-> (csv text, GuardCapture)"""
    rng = np.random.default_rng(seed)
    fid, to_stream, Rot = VIEWS[view]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(sg.CSV_FIELDS + sg.EXTRA_FIELDS)
    cap = sg.GuardCapture(guards or sg.DEFAULT_GUARDS + sg.DEFAULT_CUTS, reps=reps, hold=2.0, settle=0.8,
                          skip_check=True, writer=w)
    t = [0.0]
    prev = [None]

    def emit(hilt, d, n):
        for _ in range(n):
            q1 = to_stream(np.asarray(hilt))
            q2 = to_stream(np.asarray(hilt) + L_BLADE * unit(d))
            v1 = v2 = np.zeros(3)                              # filter-like velocity: of the true motion,
            if prev[0] is not None:                            # plus a little noise
                v1 = (q1 - prev[0][0]) * fps + rng.normal(0, 0.03, 3)
                v2 = (q2 - prev[0][1]) * fps + rng.normal(0, 0.05, 3)
            prev[0] = (q1, q2)
            p1, p2 = q1 + rng.normal(0, 0.008, 3), q2 + rng.normal(0, 0.008, 3)
            if depth_noise or angle_noise_deg:                 # a far, single-eye cube: the pose jumps along the
                c = np.zeros(3) if cam is None else cam        # camera ray, and its orientation wobbles
                ray = p1 - c
                ray /= np.linalg.norm(ray)
                p1 = p1 + rng.normal(0, depth_noise) * ray
                dd = unit((p2 - q1) + rng.normal(0, math.radians(angle_noise_deg), 3) * L_BLADE)
                p2 = p1 + L_BLADE * dd
            cap.feed({'head': {'t': t[0], 'frame': int(t[0] * fps), 'sword': 'sword_2', 'side': 'right',
                               'valid': True, 'source': 'mono', 'base_seen': True, 'tip_seen': False, 'n_tags': 2,
                               'frame_id': fid, 'spine': list(Rot @ spine_of(d, twist_deg)),
                               'kf': {'w': [0, 0, 0]}},
                      'p1': list(p1), 'p2': list(p2), 'v1': list(v1), 'v2': list(v2)})
            t[0] += 1 / fps

    cur = GUARD_POSE['langort']
    while not cap.finished:
        g = cap.current[1]
        jit = rng.normal(0, 0.04, 3), rng.normal(0, 0.08, 3)
        if g in GUARD_POSE:
            hilt, d = GUARD_POSE[g]
            hilt, d = np.asarray(hilt) + jit[0], unit(np.asarray(d) + jit[1])
            for k in range(1, 9):                              # move there (~0.8 s)
                a = k / 8
                emit((1 - a) * np.asarray(cur[0]) + a * hilt, unit((1 - a) * np.asarray(cur[1]) + a * d), 1)
            emit(hilt, d, int(4.5 * fps))                      # hold
            cur = (hilt, d)
        else:
            h0, d0, h1, d1 = (np.asarray(x, float) for x in CUT_PATH[g])
            for k in range(1, 9):                              # wind up to the start
                a = k / 8
                emit((1 - a) * np.asarray(cur[0]) + a * h0, unit((1 - a) * np.asarray(cur[1]) + a * d0), 1)
            emit(h0, d0, int(0.8 * fps))
            n = 6                                              # the cut: 0.6 s
            for k in range(1, n + 1):
                a = 0.5 - 0.5 * math.cos(math.pi * k / n)
                emit((1 - a) * h0 + a * h1, unit((1 - a) * d0 + a * d1), 1)
            emit(h1, d1, int(2.0 * fps))
            cur = (h1, d1)
    return buf.getvalue(), cap
