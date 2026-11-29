"""Motion blur -> velocity (shinai/lines.measure_blur, RigidBodyKF.update_velocity, Tracker --blur), on synthetic
frames with REAL motion blur: each frame is the average of sub-renders across the exposure while the sword moves."""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shinai.camera import Calibration  # noqa: E402
from shinai.lines import measure_blur  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.rigid_kf import RigidBodyKF  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402
from synth import look_at, render, swing  # noqa: E402

CAL = os.path.join(ROOT, 'calibration', 'stereo.json')
EXP = 0.006              # s exposure
T_WC = look_at(np.array([0.45, -1.15, 0.35]), np.array([0.45, 0.0, 0.35]))


def _frame(cal, s, v, t, cam, no_tags, sub=21):
    """Sword level (swing(0.15)) moving straight up at v m/s; the frame integrates the whole exposure."""
    Tcw = np.linalg.inv(T_WC)
    acc = None
    for u in np.linspace(-EXP / 2, EXP / 2, sub):
        T = swing(0.15)
        T[:3, 3] += np.array([0, 0, v * (t + u)])
        Tc = Tcw @ T
        Ttip = Tc @ s.T_base_tip
        img = render(cal, [(s.base, Tc), (s.tip, Ttip)], cam, shaft=(Tc[:3, 3], Ttip[:3, 3], 0.014), no_tags=no_tags,
                     rng=np.random.default_rng(1)).astype(np.float32)
        acc = img if acc is None else acc + img
    return (acc / sub).astype(np.uint8)


def test_blur_length_matches_the_motion():
    """0.5-10 m/s: the measured across-shaft blur is within 25% of the true one (edge regime below ~5 m/s here,
    merged-band regime above)."""
    cal = Calibration(CAL)
    s = Model().swords[0]
    Tcw = np.linalg.inv(T_WC)
    T = Tcw @ swing(0.15)
    a, b = T[:3, 3], (T @ s.T_base_tip)[:3, 3]
    ax = (b - a) / np.linalg.norm(b - a)
    L = np.linalg.norm(b - a)
    q0, q1 = a + ax * (s.base_cube / 2 + 0.25 * L), b - ax * (s.tip_cube / 2 + 0.05 * L)
    seg = cv2.projectPoints(np.array([q0, q1]), np.zeros(3), np.zeros(3), cal.K[0], cal.D[0])[0].reshape(-1, 2)
    d = (seg[1] - seg[0]) / np.linalg.norm(seg[1] - seg[0])
    f, Z = cal.K[0][0, 0], float(np.mean([q0[2], q1[2]]))
    for v in (1.0, 4.0, 8.0):
        img = _frame(cal, s, v, 0.0, 0, True, sub=41)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        bl = measure_blur(g, seg, f * 0.014 / Z)
        expected = v * EXP * f / Z * abs(d[0])              # image motion is vertical; across-shaft component
        got = float(np.median(bl['L']))
        print(f'{v} m/s: blur {got:.1f} px, expected {expected:.1f} px ({bl["regime"]})')
        assert abs(got / expected - 1) < 0.25


def test_velocity_updates_keep_the_speed_through_a_gap():
    """0.3 s without any position: with blur velocity measurements the filter keeps the true speed (and does not
    brake); without them the coasting model brakes it to near zero."""
    T_tip = np.eye(4)
    T_tip[2, 3] = 0.8
    n = np.array([0, 0, 1.0])
    out = {}
    for blur in (False, True):
        kf = RigidBodyKF(T_tip)
        for k in range(30):                                  # 1 s of positions moving up at 2 m/s
            T = np.eye(4)
            T[:3, :3] = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])     # blade along +y
            T[:3, 3] = [0, 0, 2.0 * k / 30]
            kf.update_cube(T, np.eye(4), k / 30, 0.003, np.radians(1))
        for k in range(30, 39):                              # 0.3 s: only the blur says "still 2 m/s up"
            if blur:
                for s_m in (0.2, 0.6):
                    kf.update_velocity(n, s_m, 2.0, 0.3, k / 30)
            kf.predict(k / 30)
        out[blur] = float(kf.state(38 / 30)[1][2])
    print(f'vertical speed after a 0.3 s gap: with blur {out[True]:.2f} m/s, without {out[False]:.2f} m/s (true 2.0)')
    assert abs(out[True] - 2.0) < 0.3 and out[False] < 0.5


def test_tracker_blur_measurements_on_blurred_frames():
    """Tracker --blur on stereo frames of a sword moving up at 0.8 m/s (6 ms exposure; tags still decode - at 2 m/s
    the ~11 px blur already stops them decoding, which is the point of this measurement): blur velocity measurements
    are produced, point the right way, and are about the right size."""
    cal = Calibration(CAL)
    m = Model()
    s = m.swords[0]
    wp = os.path.join(ROOT, 'tests', '_world_blur.json')
    with open(wp, 'w') as fh:
        json.dump({'rig': 'synthetic', 'T_world_cam1': T_WC.tolist()}, fh)
    tr = Tracker(m, cal, world=wp, rigid=True, shaft_lines=True, contours=False, blur=True, exposure_ms=EXP * 1000)
    vs = []
    for k in range(12):
        t = -0.15 + k / 30.0
        msg = tr.process(_frame(cal, s, 0.8, t, 0, False), _frame(cal, s, 0.8, t, 1, False), t)[0]
        for x in msg['head']['meas']:
            if x['k'] == 'blur' and x['used']:
                vs.append(x['v'] / (0.8 * x['n'][2]))           # measured / true velocity along n (n . v_true)
    os.remove(wp)
    print(f'{len(vs)} blur velocity measurements, measured/true along the plane normal: median {np.median(vs):.2f}')
    assert len(vs) >= 8 and 0.7 < np.median(vs) < 1.3
