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


def test_contour_tracking_continues_when_tags_stop_decoding():
    """Tags readable for 15 frames, then only their outlines (bits blanked, as when too far away): with contour
    tracking the sword stays tracked from the outlines; without it, it is lost."""
    cal = Calibration(CAL)
    m = Model()
    s = m.swords[0]
    T_wc = look_at(np.array([0.45, -1.15, 0.55]), np.array([0.45, 0.0, 0.35]))
    Tcw = np.linalg.inv(T_wc)
    world_path = os.path.join(ROOT, 'tests', '_world_c.json')
    import json
    with open(world_path, 'w') as fh:
        json.dump({'rig': 'synthetic', 'T_world_cam1': T_wc.tolist()}, fh)
    results = {}
    for contours in (True, False):
        tr = Tracker(m, cal, world=world_path, contours=contours)
        modes, errs, valid = [], [], 0
        for k in range(45):
            t = k / 30.0
            Tws = swing(t * 0.25)                      # a slow movement
            Tc = Tcw @ Tws
            bodies = [(s.base, Tc), (s.tip, Tc @ T_from_rt([0, 0, 0], s.tip_in_base))]
            blank = k >= 15
            msg = tr.process(render(cal, bodies, 0, undecodable=blank), render(cal, bodies, 1, undecodable=blank), t)[0]
            if k >= 15:
                modes.append(msg['head']['source'])
                if msg['head']['valid']:
                    valid += 1
                    errs.append(np.linalg.norm(np.array(msg['p1']) - Tws[:3, 3]) * 1000)
        results[contours] = (valid, modes, errs)
    os.remove(world_path)
    v_on, modes_on, errs_on = results[True]
    v_off = results[False][0]
    print(f'outlines only for 30 frames: with contours {v_on}/30 valid (modes {sorted(set(modes_on))}), '
          f'p1 err median {np.median(errs_on):.1f} mm max {np.max(errs_on):.1f} mm; without contours {v_off}/30 valid')
    assert v_on >= 27 and 'contour' in modes_on
    assert np.median(errs_on) < 15
    assert v_off <= 8                                  # only the 0.25 s coast


def test_shaft_lines_keep_tracking_sideways_without_tags():
    """Tags readable for 15 frames, then GONE for 30 frames (1 s) while the sword slides sideways. With shaft-line
    RANSAC the sideways (cross-shaft) position stays accurate and the sword stays tracked; without it, it is lost."""
    cal = Calibration(CAL)
    m = Model()
    s = m.swords[0]
    import json
    T_wc = look_at(np.array([0.45, -1.15, 0.55]), np.array([0.45, 0.0, 0.35]))
    Tcw = np.linalg.inv(T_wc)
    wp = os.path.join(ROOT, 'tests', '_world_l.json')
    with open(wp, 'w') as fh:
        json.dump({'rig': 'synthetic', 'T_world_cam1': T_wc.tolist()}, fh)

    def pose(t):                       # blade level along +x, sliding in +y... toward the camera's right at 0.3 m/s
        T = swing(0.15)
        T[:3, 3] += np.array([0.0, 0.0, 0.0]) + np.array([0, 0, 0.3]) * t
        return T
    res = {}
    for lines in (True, False):
        tr = Tracker(m, cal, world=wp, shaft_lines=lines, contours=False)
        valid, lat, dep = 0, [], []
        for k in range(45):
            t = k / 30.0
            Tws = pose(t)
            Tc = Tcw @ Tws
            Ttip = Tc @ T_from_rt([0, 0, 0], s.tip_in_base)
            shaft = (Tc[:3, 3], Ttip[:3, 3], 0.014)
            gone = k >= 15
            bodies = [(s.base, Tc), (s.tip, Ttip)]
            msg = tr.process(render(cal, bodies, 0, shaft=shaft, no_tags=gone),
                             render(cal, bodies, 1, shaft=shaft, no_tags=gone), t)[0]
            if gone and msg['head']['valid']:
                valid += 1
                p1, p2 = np.array(msg['p1']), np.array(msg['p2'])
                a, b = Tws[:3, 3], (Tws @ np.r_[s.tip_in_base, 1])[:3]
                u = (b - a) / np.linalg.norm(b - a)
                for p, q in ((p1, a), (p2, b)):          # error split: image-sideways (what a line fixes) vs depth
                    e = p - q
                    view = q - T_wc[:3, 3]
                    view /= np.linalg.norm(view)
                    side = np.cross(u, view)
                    side /= np.linalg.norm(side)
                    lat.append(abs(e @ side) * 1000)
                    dep.append(abs(e @ view) * 1000)
        res[lines] = (valid, lat, dep)
    os.remove(wp)
    v_on, lat_on, dep_on = res[True]
    v_off, lat_off, dep_off = res[False]
    print(f'tags gone for 30 frames: shaft lines {v_on}/30 tracked, sideways error median {np.median(lat_on):.1f} mm '
          f'(max {np.max(lat_on):.1f}), depth error median {np.median(dep_on):.1f} mm; without lines {v_off}/30 tracked'
          + (f', sideways {np.median(lat_off):.1f} mm' if lat_off else ''))
    assert v_on >= 20 and v_on > v_off
    # lines pin the sideways position (median ~11 mm here, about the tag-based bias just before); depth is not
    # observable from a line, and the rigid-length constraint stops the two ends drifting along the blade
    assert np.median(lat_on) < 15 and np.max(lat_on) < 80


def test_point_filter_restart_with_matrix_noise():
    """Regression (benchmark crash on sword2_tipcube): a track restart after repeated gate rejections must work when
    the measurement noise is a 3x3 covariance (adaptive confidences)."""
    kf = PointKF()
    R = np.diag([1e-6, 1e-6, 1e-4])
    kf.update(np.zeros(3), 0.0, R)
    for k in range(1, 6):                                   # far away every time -> rejected, then restarted
        kf.update(np.array([5.0, 0, 0]), k / 30, R)
    assert np.allclose(kf.x[:3], [5.0, 0, 0])
