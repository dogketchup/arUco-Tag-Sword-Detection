"""End-to-end tests on synthetic stereo frames rendered with the real calibration.

    .venv/bin/python -m pytest tests -q        (or: .venv/bin/python tests/test_pipeline.py)
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from shinai.camera import Calibration  # noqa: E402
from shinai.kalman import PointKF  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.pose import estimate, make_detector, T_from_rt  # noqa: E402
from shinai.recording import JudgeSession, segment_closest  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402
from synth import look_at, render, swing  # noqa: E402

CAL = os.path.join(ROOT, 'calibration', 'stereo.json')


def rot_err_deg(A, B):
    return math.degrees(math.acos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))


def test_model_geometry():
    m = Model()
    s = m.swords[0]
    assert len(s.base.ids) == 16 and min(s.base.ids) == 40
    # face 0 (smallest ids, spine) faces +y in the sword frame
    c = s.base.corners[40]
    assert np.ptp(c[:, 1]) < 0.002 and 0.03 < c[:, 1].mean() < 0.06      # flat on the +y face, ~35-60 mm off the axis
    # TL->TR x TL->BL points INTO the face, i.e. -normal (OpenCV marker frame z is out of the face)
    n = np.cross(c[1] - c[0], c[3] - c[0])
    assert n[1] < 0
    # printed-up of a side plate points to the tip: TL is above BL
    assert c[0][2] > c[3][2]
    for t in m.swords:
        assert len(t.tip.ids) in (4, 5)


def test_single_body_stereo_pose():
    cal = Calibration(CAL)
    m = Model()
    det = make_detector()
    body = m.swords[0].base
    rng = np.random.default_rng(1)
    errs_t, errs_r = [], []
    for k in range(12):
        T = T_from_rt(rng.normal(0, 0.8, 3), [rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1), rng.uniform(0.5, 1.2)])
        f1 = render(cal, [(body, T)], 0, rng=rng)
        f2 = render(cal, [(body, T)], 1, rng=rng)
        pr = estimate(body, det(f1), det(f2), cal)
        if pr is None:
            continue
        errs_t.append(np.linalg.norm(pr.T[:3, 3] - T[:3, 3]) * 1000)
        errs_r.append(rot_err_deg(pr.T, T))
    assert len(errs_t) >= 9, f'only {len(errs_t)}/12 poses'
    print(f'stereo base-cube pose: {np.median(errs_t):.2f} mm median, {np.median(errs_r):.3f} deg median')
    assert np.median(errs_t) < 3.0 and np.median(errs_r) < 1.0


def test_mono_pose():
    cal = Calibration(CAL)
    m = Model()
    det = make_detector()
    body = m.swords[0].base
    T = T_from_rt([0.3, 0.6, 0.2], [0.05, 0.0, 0.7])
    f1 = render(cal, [(body, T)], 0)
    pr = estimate(body, det(f1), {}, cal)
    assert pr is not None and pr.mode == 'mono'
    assert np.linalg.norm(pr.T[:3, 3] - T[:3, 3]) < 0.02


def test_tracker_swing_and_kalman():
    cal = Calibration(CAL)
    m = Model()
    # camera ~1.2 m from the swordsman, looking at the swing
    T_wc = look_at(np.array([0.45, -1.15, 0.55]), np.array([0.45, 0.0, 0.35]))
    world_path = os.path.join(ROOT, 'tests', '_world.json')
    import json
    with open(world_path, 'w') as fh:
        json.dump({'rig': 'synthetic', 'T_world_cam1': T_wc.tolist()}, fh)
    tr = Tracker(m, cal, world=world_path)
    Tcw = np.linalg.inv(T_wc)
    s = m.swords[0]
    e1, e2, ev, valid = [], [], [], 0
    fps = 30.0
    N = 45
    for k in range(N):
        t = k / fps
        Tws = swing(t)
        Tc_base = Tcw @ Tws
        Tc_tip = Tc_base @ T_from_rt([0, 0, 0], s.tip_in_base)
        bodies = [(s.base, Tc_base), (s.tip, Tc_tip)]
        msgs = tr.process(render(cal, bodies, 0), render(cal, bodies, 1), t)
        m0 = msgs[0]
        if not m0['head']['valid']:
            continue
        valid += 1
        p1 = Tws[:3, 3]
        p2 = (Tws @ np.r_[s.tip_in_base, 1])[:3]
        e1.append(np.linalg.norm(np.array(m0['p1']) - p1) * 1000)
        e2.append(np.linalg.norm(np.array(m0['p2']) - p2) * 1000)
        if k > 10:
            h = 1e-4
            p2b = (swing(t + h) @ np.r_[s.tip_in_base, 1])[:3]
            v_true = (p2b - p2) / h
            ev.append(np.linalg.norm(np.array(m0['v2']) - v_true) / max(np.linalg.norm(v_true), 0.5))
    os.remove(world_path)
    print(f'swing: valid {valid}/{N}, p1 err median {np.median(e1):.1f} mm, p2 err median {np.median(e2):.1f} mm, '
          f'tip velocity rel err median {np.median(ev):.2f}')
    assert valid >= N * 0.8
    assert np.median(e1) < 10 and np.median(e2) < 25
    assert np.median(ev) < 0.35
    assert msgs[1]['head']['valid'] is False      # sword_2 never shown


def test_kalman_constant_velocity():
    kf = PointKF(q=0.5)
    rng = np.random.default_rng(0)
    v = np.array([1.0, -2.0, 0.5])
    for k in range(60):
        t = k / 60
        kf.update(v * t + rng.normal(0, 0.003, 3), t, 0.003)
    p, vv = kf.state(59 / 60)
    assert np.linalg.norm(vv - v) < 0.3


def test_segment_and_judge(tmp_path):
    d, s, u, _, _ = segment_closest(np.zeros(3), np.array([1.0, 0, 0]), np.array([0.5, -1, 0.1]), np.array([0.5, 1, 0.1]))
    assert abs(d - 0.1) < 1e-9 and abs(s - 0.5) < 1e-9 and abs(u - 0.5) < 1e-9
    js = JudgeSession(out_dir=str(tmp_path))
    js.start('tester')
    mk = lambda name, side, p1, p2: {'head': {'t': 1.0, 'frame': 1, 'sword': name, 'side': side, 'valid': True, 'source': 'stereo',  # noqa: E731
                                              'tip_seen': True, 'n_tags': 4, 'spine': [0, 0, 1]},
                                     'p1': p1, 'p2': p2, 'v1': [0, 0, 0], 'v2': [1, 0, 0]}
    js.write([mk('sword_1', 'left', [0, 0, 0], [1, 0, 0]), mk('sword_2', 'right', [0.5, -1, 0.01], [0.5, 1, 0.01])])
    js.stop()
    path = js.label('point_left', note='men')
    import json
    meta = json.load(open(os.path.join(path, 'meta.json')))
    assert meta['label'] == 'point_left' and meta['contacts'] == 1
    assert os.path.exists(os.path.join(str(tmp_path), 'index.csv'))


if __name__ == '__main__':
    import tempfile
    import pathlib
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            if 'tmp_path' in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                fn(pathlib.Path(tempfile.mkdtemp()))
            else:
                fn()
            print('ok', name)
