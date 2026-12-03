"""analysis/fight_parry.py: the blade crossing, the stereo match along the rows, the wearer's depth at the crossing."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_parry as fpa  # noqa: E402
import fight_stick as fst  # noqa: E402

CAL = os.path.join(ROOT, 'calibration', 'stereo.json')


def test_segments_cross_only_within_both():
    x = fpa.seg_intersection([0, 0], [10, 10], [0, 10], [10, 0])
    assert np.allclose(x[0], [5, 5]) and abs(x[1] - 0.5) < 1e-9
    assert fpa.seg_intersection([0, 0], [4, 4], [0, 10], [10, 0]) is None          # the stick stops short
    assert fpa.seg_intersection([0, 0], [4, 4], [0, 10], [10, 0], extend=0.3) is not None
    assert fpa.seg_intersection([0, 0], [10, 0], [0, 1], [10, 1]) is None          # parallel


def test_the_row_match_recovers_a_known_disparity():
    import cv2
    rng = np.random.default_rng(1)
    L = np.full((200, 300), 90, np.uint8)
    cv2.line(L, (120, 20), (170, 180), 200, 12)                                    # a slanted, textured stick
    L = np.clip(L.astype(int) + rng.integers(-25, 25, L.shape), 0, 255).astype(np.uint8)
    d = 23.4
    M = np.float32([[1, 0, -d], [0, 1, 0]])
    R = cv2.warpAffine(L, M, (300, 200), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    st = fpa.Stereo.__new__(fpa.Stereo)
    st.cv2 = cv2
    got = st.match(L, R, 145.0, 100.0)
    assert abs(got - d) < 0.5


def test_the_wearers_depth_at_the_crossing_is_on_its_blade():
    cam = fst.Camera(CAL, 800)
    st = fpa.Stereo(CAL, 800)
    p1 = cam.c + cam.R @ np.array([0.05, 0.2, 0.4])
    p2 = cam.c + cam.R @ np.array([-0.05, -0.3, 1.2])
    X = p1 + 0.6 * (p2 - p1)
    uv = cam.project([X])[0]
    z = fpa.wearer_at(cam, st, p1, p2, uv)
    assert abs(z - float((st.cal.R1 @ ((X - cam.c) @ cam.R))[2])) < 1e-3
