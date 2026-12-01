"""ROI re-detection (Tracker roi=True): far-away cubes whose tags are too small to decode in the full image are
found again in an upscaled crop around their predicted position."""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shinai.camera import Calibration  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.pose import make_detector  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402
from synth import look_at, render, swing  # noqa: E402

CAL = os.path.join(ROOT, 'calibration', 'sim_stereo.json')   # fixed synthetic camera


def test_centre_aligned_mapping_back_from_an_upscaled_crop():
    """cv2.resize aligns pixel centres: crop corner x' maps to (x' + 0.5) / s - 0.5 + x0 (not x' / s + x0)."""
    cal = Calibration(CAL)
    s = Model().swords[0]
    Tc = np.linalg.inv(look_at(np.array([0.45, -0.8, 0.35]), np.array([0.45, 0, 0.35]))) @ swing(0.15)
    img = render(cal, [(s.base, Tc)], 0, noise=0.5, rng=np.random.default_rng(0))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    det = make_detector()
    full = det(g)
    c = next(iter(full.values())).mean(0)
    x0, y0, sc = int(c[0] - 60), int(c[1] - 60), 3.0
    crop = det(cv2.resize(g[y0:y0 + 120, x0:x0 + 120], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC))
    common = set(full) & set(crop)
    assert common
    err = np.mean([np.abs((crop[i] + 0.5) / sc - 0.5 + [x0, y0] - full[i]).mean() for i in common])
    naive = np.mean([np.abs(crop[i] / sc + [x0, y0] - full[i]).mean() for i in common])
    assert err < naive and err < 0.3


def test_roi_finds_far_tags():
    """A sword walking away at 1 m/s from 1 m to ~4 m (tracked from the close start); full-image detection loses it at
    ~1.6 m, ROI re-detection keeps it to ~3 m. Each re-detected cube counts as
    a measurement, which keeps the prediction - and so the next frame's search window - fresh; far away, ROI
    re-detection decodes cubes the full-image detector no longer can."""
    cal = Calibration(CAL)
    m = Model()
    s = m.swords[0]
    T_wc = look_at(np.array([0.45, -1.0, 0.35]), np.array([0.45, 0.0, 0.35]))
    Tcw = np.linalg.inv(T_wc)
    wp = os.path.join(ROOT, 'tests', '_world_roi.json')
    with open(wp, 'w') as fh:
        json.dump({'rig': 'synthetic', 'T_world_cam1': T_wc.tolist()}, fh)
    res = {}
    for roi in (False, True):
        tr = Tracker(m, cal, world=wp, rigid=True, contours=False, roi=roi)
        measured = 0
        for k in range(95):
            t = k / 30.0
            T = swing(0.15)
            T[:3, 3] += np.array([0.0, t, 0.0])                         # 1 m/s away: 1 m -> ~4.2 m
            Tc = Tcw @ T
            bodies = [(s.base, Tc), (s.tip, Tc @ s.T_base_tip)]
            msg = tr.process(render(cal, bodies, 0, rng=np.random.default_rng(k)),
                             render(cal, bodies, 1, rng=np.random.default_rng(k + 100)), t)[0]
            if 0.7 <= t <= 2.0:                                          # 1.7 - 3 m from the camera
                measured += int(msg['head']['base_seen'] or msg['head']['tip_seen'])
        res[roi] = (measured, tr.roi_added)
    os.remove(wp)
    print(f'frames at 1.7-3 m with a cube measurement: ROI off {res[False][0]}/40, on {res[True][0]}/40 '
          f'({res[True][1]} tags added by ROI)')
    # measured: full-image detection stops at ~1.6 m here; ROI keeps decoding to ~3 m (12 px tags, <2 px per bit
    # cell: beyond that there is no information left to upscale)
    assert res[True][1] > 0 and res[True][0] >= 25 and res[False][0] <= 5
