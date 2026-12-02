"""Simulated demo: a 3-D model of the tagged sword moving through the Messer guards the guard SVM is trained on,
rendered with the real camera calibration and fed into the tracker as if it were the camera.

    python -m shinai track --source sim --web 8080          # always simulated
    python -m shinai track --sim-fallback ...               # the camera, and the simulation while it is off/unplugged
    make webserver SIM=1 / make up SIM_DEMO=1

Everything downstream runs for real on the rendered images: ArUco detection, stereo pose, the Kalman filters,
the extra filters, the web UI and the UDP stream. Every message is flagged (head.flags.sim = True), and the web UI
shows a SIMULATED DEMO banner, so simulated data can't be mistaken for a capture.

Scene: a fencer stands SIM_DISTANCE m in front of the stereo camera (opponent view), turned SIM_YAW_DEG so the
blade doesn't point straight into the lens. Guards (fencer frame: x = the fencer's right, y = toward the opponent,
z = up, origin = the Langort hilt; same poses as tests/synth_guards.py) are held HOLD_S s, with smooth HOLD_MOVE_S s
transitions and a little breathing sway. Order = capture/svm_guards.py's DEFAULT_GUARDS.
"""
import math
import threading
import time

import cv2
import numpy as np

GUARDS = ['langort', 'vom_tag_right', 'vom_tag_left', 'alber', 'pflug_right', 'pflug_left', 'ochs_right', 'ochs_left']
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
NAMES = {'langort': 'LANGORT', 'vom_tag_right': 'VOM TAG right', 'vom_tag_left': 'VOM TAG left', 'alber': 'ALBER',
         'pflug_right': 'PFLUG right', 'pflug_left': 'PFLUG left', 'ochs_right': 'OCHS right', 'ochs_left': 'OCHS left'}
HOLD_S = 3.0
MOVE_S = 1.2
SIM_DISTANCE = 1.30        # m, camera to the fencer's Langort hilt (tuned on calibration/sim_stereo.json - the fixed
                           # virtual camera of --source sim - every guard tracks 100% in its hold)
SIM_HEIGHT = -0.30         # m, Langort hilt below the camera (the guards span ~1.9 m vertically)
SIM_YAW_DEG = 12.0         # fencer turned so Langort's point passes beside the lens
BG = 150
SHAFT_RADIUS = 0.015

_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
_markers = {}
T_CAM_UPRIGHT = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])   # upright -> OpenCV camera


def _marker(i, px=140):
    if i not in _markers:
        gen = cv2.aruco.generateImageMarker if hasattr(cv2.aruco, 'generateImageMarker') else cv2.aruco.drawMarker
        _markers[i] = gen(_DICT, i, px)
    return _markers[i]


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def spine_of(d):
    """The edge held spine-up across the blade (fencer frame)."""
    d = _unit(d)
    up = np.array([0, 0, 1.0]) - d[2] * d
    if np.linalg.norm(up) < 0.2:
        up = np.array([0, 1.0, 0]) - d[1] * d
    return _unit(up)


def _smooth(a):
    return a * a * (3 - 2 * a)


class GuardAnimation:
    """Hilt + blade direction in the fencer frame over time: hold each guard, move smoothly to the next."""

    def __init__(self, guards=GUARDS, hold=HOLD_S, move=MOVE_S):
        self.guards, self.hold, self.move = list(guards), hold, move
        self.period = len(self.guards) * (hold + move)

    def at(self, t):
        """-> (hilt, direction, spine, guard id, phase 'hold' | 'move', seconds into the phase)"""
        t = t % self.period
        k = int(t // (self.hold + self.move))
        tk = t - k * (self.hold + self.move)
        g0, g1 = self.guards[k], self.guards[(k + 1) % len(self.guards)]
        h0, d0 = (np.asarray(v, float) for v in GUARD_POSE[g0])
        if tk < self.hold:
            h, d, g, phase, tin = h0, _unit(d0), g0, 'hold', tk
        else:
            a = _smooth((tk - self.hold) / self.move)
            h1, d1 = (np.asarray(v, float) for v in GUARD_POSE[g1])
            h, d, g, phase, tin = (1 - a) * h0 + a * h1, _unit((1 - a) * _unit(d0) + a * _unit(d1)), g1, 'move', \
                tk - self.hold
        sway = np.array([0.012 * math.sin(1.3 * t), 0.008 * math.sin(0.9 * t + 1), 0.010 * math.sin(1.7 * t + 2)])
        return h + sway, d, spine_of(d), g, phase, tin


class SimRenderer:
    """Renders the stereo pair the calibrated camera would see of the animated sword."""

    def __init__(self, model, cal, sword=None, fps=30.0, distance=SIM_DISTANCE, height=SIM_HEIGHT, yaw_deg=SIM_YAW_DEG,
                 animation=None):
        self.cal = cal
        self.sword = next((s for s in model.swords if s.name == sword), model.swords[0]) if sword else model.swords[0]
        self.fps = fps
        self.anim = animation or GuardAnimation()
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        # fencer frame -> upright camera frame (x right, y forward, z up): the fencer faces the camera
        Rf = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.T_up_f = np.eye(4)
        self.T_up_f[:3, :3], self.T_up_f[:3, 3] = Rf, (0.0, distance, height)
        self.t0 = time.time()
        self._next = None
        self.lock = threading.Lock()
        self.state = {}
        rng = np.random.default_rng(0)
        h, w = cal.size[0][1], cal.size[0][0]
        self._noise = rng.normal(0, 2.0, (h, w)).astype(np.float32)
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        self._bg = np.clip(BG + 25 * (0.5 - yy) + np.zeros((1, w), np.float32), 0, 255)     # soft light from above

    # ------------------------------------------------------------------ scene
    def sword_pose(self, t):
        """T_cam1_sword (OpenCV camera 1) at time t, plus the animation state."""
        hilt, d, spine, g, phase, tin = self.anim.at(t)
        R = np.stack([np.cross(spine, d), spine, d], 1)           # sword x, y = spine, z = blade
        T_f = np.eye(4)
        T_f[:3, :3], T_f[:3, 3] = R, hilt
        return T_CAM_UPRIGHT @ self.T_up_f @ T_f, g, phase, tin

    def _eye(self, cam, bodies, shaft):
        cal = self.cal
        K, D = cal.K[cam], cal.D[cam]
        w, h = cal.size[cam]
        img = self._bg[:h, :w] + self._noise[:h, :w]
        Tc0 = np.eye(4) if cam == 0 else cal.T21
        a, b = (Tc0[:3, :3] @ p + Tc0[:3, 3] for p in shaft)
        if a[2] > 0.05 and b[2] > 0.05:
            px = cv2.projectPoints(np.array([a, b]), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
            thick = max(2, int(K[0, 0] * 2 * SHAFT_RADIUS / float((a[2] + b[2]) / 2)))
            cv2.line(img, tuple(px[0].astype(int)), tuple(px[1].astype(int)), 95.0, thick, cv2.LINE_AA)
        items = []
        for body, T in bodies:
            Tc = Tc0 @ T
            rv = cv2.Rodrigues(Tc[:3, :3])[0]
            for tid, C in body.corners.items():
                Xc = (Tc[:3, :3] @ C.T).T + Tc[:3, 3]
                if np.any(Xc[:, 2] < 0.05):
                    continue
                n = np.cross(Xc[1] - Xc[0], Xc[3] - Xc[0])
                if n @ Xc.mean(0) <= 0:                               # back-facing
                    continue
                p = cv2.projectPoints(C, rv, Tc[:3, 3], K, D)[0].reshape(4, 2)
                items.append((float(Xc[:, 2].mean()), tid, p))
        for _, tid, p in sorted(items, key=lambda x: -x[0]):          # far to near
            c = p.mean(0)
            white = (p - c) * 1.25 + c                                # the printed plate's white quiet zone
            x0, y0 = np.floor(white.min(0)).astype(int) - 2
            x1, y1 = np.ceil(white.max(0)).astype(int) + 2
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            cv2.fillConvexPoly(img, np.round(white).astype(np.int32), 245.0, cv2.LINE_AA)
            m = _marker(tid)
            s = m.shape[0]
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), (p - [x0, y0]).astype(np.float32))
            roi = (y1 - y0, x1 - x0)
            warped = cv2.warpPerspective(m, H, roi[::-1], flags=cv2.INTER_LINEAR, borderValue=0)
            mask = cv2.warpPerspective(np.full_like(m, 255), H, roi[::-1], flags=cv2.INTER_NEAREST)
            sub = img[y0:y1, x0:x1]
            sub[mask > 0] = warped[mask > 0] * 0.85 + 15                # ink is not pure black, paper not pure white
        return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    def render(self, t):
        """(left, right or None) images at animation time t."""
        T, g, phase, tin = self.sword_pose(t)
        s = self.sword
        Tt = T @ s.T_base_tip
        bodies = [(s.base, T), (s.tip, Tt)]
        ax = Tt[:3, 3] - T[:3, 3]
        L = np.linalg.norm(ax)
        ax = ax / L
        shaft = (T[:3, 3] + ax * s.base_cube / 2, T[:3, 3] + ax * (L - s.tip_cube / 2))
        left = self._eye(0, bodies, shaft)
        right = self._eye(1, bodies, shaft) if self.cal.stereo else None
        label = f'SIMULATED DEMO  {NAMES[g]}' + ('' if phase == 'hold' else ' (moving)')
        for img in (left, right):
            if img is not None:
                cv2.rectangle(img, (0, 0), (img.shape[1], 34), (40, 40, 40), -1)
                tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0][0]
                # right-aligned: the tracker draws its fps / world line at the top left
                cv2.putText(img, label, (img.shape[1] - tw - 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 200, 255), 2,
                            cv2.LINE_AA)
        with self.lock:
            self.state = {'guard': g, 'name': NAMES[g], 'phase': phase, 'seconds': round(tin, 1),
                          'hold_s': self.anim.hold, 'move_s': self.anim.move, 'sword': s.name,
                          'cycle_s': round(self.anim.period, 1)}
        return left, right

    def frame(self):
        """The next frame, paced to self.fps in real time: (left, right, t)."""
        now = time.time()
        if self._next is not None and now < self._next:
            time.sleep(self._next - now)
            now = time.time()
        self._next = max(now, (self._next or now)) + 1.0 / self.fps
        left, right = self.render(now - self.t0)
        return left, right, now

    def status(self):
        with self.lock:
            return dict(self.state)
