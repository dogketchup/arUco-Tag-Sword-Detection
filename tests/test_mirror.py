"""Mirrored single-cube poses: when only the tip cube is seen by one eye on one face, the tracker keeps the mirror
solution whose hilt is physically possible (tracker._unmirror_tip / pose.planar_candidates)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synth import render  # noqa: E402
from shinai.camera import Calibration  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.pose import estimate, make_detector, planar_candidates  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def test_planar_candidates_and_unmirror():
    cal = Calibration(os.path.join(ROOT, 'calibration', 'stereo.json'))
    m = Model()
    sw = m.swords[1] if len(m.swords) > 1 else m.swords[0]
    # tip cube 0.8 m away, one side face toward the camera, tilted 12 deg; the blade runs down to the hilt
    T_tip = np.eye(4)
    T_tip[:3, :3] = rot_x(np.radians(102))
    T_tip[:3, 3] = [0.05, 0.1, 0.8]
    T_base = T_tip @ np.linalg.inv(sw.T_base_tip)
    det = make_detector(m.dictionary)
    rng = np.random.default_rng(0)
    img = render(cal, [(sw.tip, T_tip)], 0, rng=rng)
    d1 = det(img)
    pr = estimate(sw.tip, d1, {}, cal)
    assert pr is not None and pr.mode == 'mono'
    cands = planar_candidates(sw.tip, pr, d1, {}, cal)
    errs = [np.degrees(np.linalg.norm(cv_log(T[:3, :3].T @ T_tip[:3, :3]))) for _, T in cands]
    assert min(errs) < 6.0, errs                           # the true pose is among the candidates

    tr = Tracker(m, cal, world='camera', rigid=True)
    track = next(x for x in tr.tracks if x.sword is sw)
    # hand anchor: the base cube was seen where it really is -> the true-ish solution must win
    track.hand = (tr.world.apply(T_base[:3, 3]), 0.0)
    for k, (rms, T) in enumerate(cands):
        pr.T, pr.rms_px = T, rms                            # start from EACH candidate: the result must not depend on it
        out = tr._unmirror_tip(track, pr, d1, {}, 1.0)
        assert out is not None
        hilt = (out.T @ np.linalg.inv(sw.T_base_tip))[:3, 3]
        assert np.linalg.norm(hilt - T_base[:3, 3]) < 0.5, (k, hilt, T_base[:3, 3])


def test_hilt_rules():
    cal = Calibration(os.path.join(ROOT, 'calibration', 'stereo.json'))
    m = Model()
    tr = Tracker(m, cal, world='camera', rigid=True)
    track = tr.tracks[0]
    T = np.eye(4)
    T[:3, 3] = [0, 0, 0.2]                                  # hilt 20 cm from the lens: impossible for a fixed camera
    assert not tr.hilt_ok(track, T, 0.0, is_hilt=True)
    tr.world.name += '@place(0,0,1.5,0)'                   # ... but fine for a worn (FPV) camera
    assert tr.hilt_ok(track, T, 0.0, is_hilt=True)
    T[:3, 3] = [0, 0, 1.0]
    track.hand = (tr.world.apply(np.array([0, 0, 2.5])), 0.0)   # base cube last seen 1.5 m away from this hilt
    assert not tr.hilt_ok(track, T, 5.0, is_hilt=True)
    assert tr.hilt_ok(track, T, 60.0, is_hilt=True)          # ... long ago: no longer binding


def cv_log(R):
    import cv2
    return cv2.Rodrigues(R)[0].reshape(3)
