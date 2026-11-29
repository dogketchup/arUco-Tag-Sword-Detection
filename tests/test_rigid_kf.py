"""Rigid-body Kalman filter (shinai/rigid_kf.py) and the tracker's --rigid mode, on synthetic data."""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shinai.camera import Calibration  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.pose import T_from_rt  # noqa: E402
from shinai.rigid_kf import RigidBodyKF, exp_so3, log_so3  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402
from synth import look_at, render, swing  # noqa: E402

CAL = os.path.join(ROOT, 'calibration', 'stereo.json')


def test_so3_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        phi = rng.normal(size=3)
        phi *= rng.uniform(0, 3.0) / np.linalg.norm(phi)          # |phi| < pi: log returns the shortest rotation
        assert np.allclose(log_so3(exp_so3(phi)), phi, atol=1e-6)


def _spin(t, w=np.array([6.0, 0.0, 0.0])):
    """Sword spinning about its base at 6 rad/s about world x (a vertical cut: the blade starts along +y), base drifting 0.5 m/s in x."""
    T = np.eye(4)
    T[:3, :3] = exp_so3(w * t) @ np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])   # blade starts along +y
    T[:3, 3] = [0.5 * t, 0, 1.0]
    return T


def _braking(t, t0, w=6.0, stop=0.25):
    """Pose of a cut spinning at w rad/s about world x until t0, then braking linearly to a stop over `stop` s."""
    if t <= t0:
        return _spin(t)
    tau = min(t - t0, stop)
    ang = w * t0 + w * (tau - tau * tau / (2 * stop))
    T = np.eye(4)
    T[:3, :3] = exp_so3([ang, 0, 0]) @ np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    T[:3, 3] = [0.5 * t0, 0, 1.0]                      # (base drift stops too: the hands brake)
    return T


def test_filter_tracks_spin_and_predicts_through_a_gap():
    """1 s of noisy base-cube poses (3 mm, 1 deg) of a sword cutting at 6 rad/s, then the cameras lose it for 0.2 s
    while the fencer brakes the cut (linear stop over 0.25 s). The rigid filter's coasting model (damped twist)
    follows the braking arc; a point filter's constant-velocity prediction flies off along the tangent."""
    L = 0.8
    T_tip = np.eye(4)
    T_tip[2, 3] = L
    t0, gap = 29 / 30, 0.2
    true_tip = (_braking(t0 + gap, t0) @ T_tip)[:3, 3]
    tip0 = (_spin(t0) @ T_tip)[:3, 3]
    straight = tip0 + ((_spin(t0 + 1e-4) @ T_tip)[:3, 3] - tip0) / 1e-4 * gap       # exact tangent, best case
    err_straight = np.linalg.norm(straight - true_tip) * 1000
    errs, werrs = [], []
    for seed in range(10):
        kf = RigidBodyKF(T_tip, q_a=50, q_al=50)            # steady spin: low angular-acceleration noise
        rng = np.random.default_rng(seed)
        for k in range(30):
            t = k / 30
            T = _spin(t)
            Tm = T.copy()
            Tm[:3, :3] = exp_so3(rng.normal(size=3) * np.radians(1.0)) @ T[:3, :3]
            Tm[:3, 3] += rng.normal(size=3) * 0.003
            kf.update_cube(Tm, np.eye(4), t, 0.003, np.radians(1.0))
        werrs.append(np.linalg.norm(kf.w - [6, 0, 0]))
        p1, v1, p2, v2, _ = kf.state(t0 + gap)
        assert abs(np.linalg.norm(p2 - p1) - L) < 1e-9          # length exact by construction
        errs.append(np.linalg.norm(p2 - true_tip) * 1000)
    print(f'0.2 s gap, braking cut from 6 rad/s (10 noise seeds): rigid tip error median {np.median(errs):.0f} mm, '
          f'angular velocity error median {np.median(werrs):.2f} rad/s; straight-line (point filter, exact velocity) '
          f'{err_straight:.0f} mm')
    assert np.median(werrs) < 1.5 and np.median(errs) < err_straight / 2


def test_coasting_settles_instead_of_spinning_forever():
    """Lost for 3 s: the prediction carries on briefly, then stops (damped), and its uncertainty keeps growing."""
    T_tip = np.eye(4)
    T_tip[2, 3] = 0.8
    kf = RigidBodyKF(T_tip)
    for k in range(30):
        kf.update_cube(_spin(k / 30), np.eye(4), k / 30, 0.003, np.radians(1.0))
    t0 = 29 / 30
    a, b = kf.state(t0 + 1.0)[2], kf.state(t0 + 3.0)[2]
    assert np.linalg.norm(b - a) < 1e-3                         # at rest after ~1 s
    swing = np.degrees(np.arccos(np.clip((kf.state(t0 + 3.0)[2] - kf.state(t0 + 3.0)[0]) @
                                         (_spin(t0) @ T_tip - _spin(t0))[:3, 3] / 0.64, -1, 1)))
    assert 10 < swing < 90                                      # carried on through part of the arc
    s0 = kf.sigmas()[1]
    kf.predict(t0 + 1.0)
    assert kf.sigmas()[1] > 3 * s0                              # confidence drops while it coasts


def _tracker_run(rigid, hide=None, N=45):
    cal = Calibration(CAL)
    m = Model()
    T_wc = look_at(np.array([0.45, -1.15, 0.55]), np.array([0.45, 0.0, 0.35]))
    wp = os.path.join(ROOT, 'tests', f'_world_r{int(rigid)}.json')
    with open(wp, 'w') as fh:
        json.dump({'rig': 'synthetic', 'T_world_cam1': T_wc.tolist()}, fh)
    tr = Tracker(m, cal, world=wp, rigid=rigid, contours=False)
    Tcw = np.linalg.inv(T_wc)
    s = m.swords[0]
    e1, e2, ev, lens, valid = [], [], [], [], 0
    for k in range(N):
        t = k / 30.0
        Tws = swing(t)
        Tc_base = Tcw @ Tws
        Tc_tip = Tc_base @ s.T_base_tip
        bodies = [(s.base, Tc_base), (s.tip, Tc_tip)]
        if hide == 'base' and k >= 15:
            bodies = [(s.tip, Tc_tip)]
        msg = tr.process(render(cal, bodies, 0), render(cal, bodies, 1), t)[0]
        if not msg['head']['valid']:
            continue
        valid += 1
        p1, p2 = np.array(msg['p1']), np.array(msg['p2'])
        P1, P2 = Tws[:3, 3], (Tws @ s.T_base_tip)[:3, 3]
        e1.append(np.linalg.norm(p1 - P1) * 1000)
        e2.append(np.linalg.norm(p2 - P2) * 1000)
        lens.append(abs(np.linalg.norm(p2 - p1) - s.length) * 1000)
        if k > 10:
            h = 1e-4
            vt = ((swing(t + h) @ s.T_base_tip)[:3, 3] - P2) / h
            ev.append(np.linalg.norm(np.array(msg['v2']) - vt) / max(np.linalg.norm(vt), 0.5))
        assert msg['head']['filter'] == ('rigid' if rigid else 'points')
    os.remove(wp)
    return valid, np.median(e1), np.median(e2), np.median(ev), np.max(lens)


def test_tracker_rigid_vs_points_swing():
    out = {r: _tracker_run(r) for r in (False, True)}
    for r, (v, e1, e2, ev, lm) in out.items():
        print(f"{'rigid ' if r else 'points'}: valid {v}/45, p1 {e1:.1f} mm, p2 {e2:.1f} mm, tip-velocity rel err "
              f"{ev:.2f}, max length error {lm:.1f} mm")
    v, e1, e2, ev, lm = out[True]
    assert v >= 36 and e1 < 10 and e2 < 25 and ev < 0.35
    assert lm < 0.05                                          # rigid: length exact (messages round to 10 um)


def test_tracker_rigid_tip_cube_only():
    """Base cube hidden after 0.5 s (the small far tip cube decodes only now and then in this swing). The rigid filter
    keeps the sword whole (exact length) through the tip cube + T_base_tip and its own prediction; the two point
    filters drift apart (measured: 573 mm length error)."""
    vp, e1p, e2p, _, lmp = _tracker_run(False, hide='base')
    v, e1, e2, ev, lm = _tracker_run(True, hide='base')
    print(f'base hidden: rigid valid {v}/45, p1 {e1:.1f} mm, p2 {e2:.1f} mm, max length err {lm:.2f} mm | '
          f'points valid {vp}/45, max length err {lmp:.0f} mm')
    assert v >= vp and e1 < 15 and e2 < 25 and lm < 0.05 and lmp > 50


def test_flipped_mono_orientation_is_not_fused():
    """A mono single-face pose can come out flipped (planar ambiguity) while its position is right. The rotation
    must be gated on its own: position used, orientation ignored, no spin injected (iPhone IMG_7608 regression:
    accepted 138-deg flips drove the tip speed p95 to 50 m/s)."""
    T_tip = np.eye(4)
    T_tip[2, 3] = 0.8
    kf = RigidBodyKF(T_tip)
    T = np.eye(4)
    T[:3, 3] = [0, 0, 1.0]
    for k in range(10):
        kf.update_cube(T, np.eye(4), k / 30, 0.012, np.radians(2.5))
    for k in range(10, 18):                                 # every other frame flipped by 140 deg, same position
        Tf = T.copy()
        if k % 2 == 0:
            Tf[:3, :3] = exp_so3([np.radians(140), 0, 0])
        assert kf.update_cube(Tf, np.eye(4), k / 30, 0.012, np.radians(2.5))
    assert kf.rot_rejects == 4 and kf.reanchors == 0
    assert np.linalg.norm(kf.w) < 1.0 and np.degrees(np.linalg.norm(log_so3(kf.R))) < 5


def test_gate_cannot_lock_the_filter_out():
    """If the filter's orientation is wrong (here: off by 90 deg) every measurement fails the orientation gate. The
    gate must not lock it out forever: 3 agreeing rejected orientations re-anchor it (session replay regression:
    the blade spun around the base with 700 deg of orientation sigma)."""
    T_tip = np.eye(4)
    T_tip[2, 3] = 0.8
    kf = RigidBodyKF(T_tip)
    T = np.eye(4)
    T[:3, 3] = [0, 0, 1.0]
    kf.update_cube(T, np.eye(4), 0.0, 0.003, np.radians(1))
    kf.R = exp_so3([np.radians(90), 0, 0]) @ kf.R            # corrupt the filter
    kf.w = np.array([5.0, 0, 0])
    for k in range(1, 8):
        kf.update_cube(T, np.eye(4), k / 30, 0.003, np.radians(1))
    assert kf.reanchors >= 1
    assert np.degrees(np.linalg.norm(log_so3(kf.R))) < 3 and np.linalg.norm(kf.w) < 1.0
