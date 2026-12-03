"""analysis/fight_stick.py: the hands-line / stick geometry (plane, sign, tip ray, wearer-sword rejection, fusion)."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_stick as fst  # noqa: E402

CAL = os.path.join(ROOT, 'calibration', 'stereo.json')


def _cam():
    return fst.Camera(CAL, 800)


def _sword(cam):
    """An opponent sword ~2 m ahead (upright frame: points in front of the camera project into the image)."""
    hands = cam.c + cam.R @ np.array([0.1, 0.1, 2.0])
    d = fst.unit(cam.R @ np.array([0.3, -0.8, -0.4]))
    return hands, d


def test_the_image_line_plane_contains_the_sword_and_the_sign_follows_the_tip():
    cam = _cam()
    hands, d = _sword(cam)
    tip = hands + d * 1.0
    uv = cam.project([hands, tip])
    n = cam.plane(uv[0], uv[1])
    assert abs(np.dot(n, d)) < 1e-3                                       # the sword lies in the plane
    wrong = fst.unit(d + 0.5 * n)                                          # a prior tilted out of the plane
    p = fst.into_plane(wrong, n)
    assert fst.angle_deg(p, d) < 30                                        # in the plane, near the sword
    assert abs(np.dot(p, n)) < 1e-9
    flipped = fst.signed(-p, fst.unit(uv[1] - uv[0]), hands, cam)          # sign from the tip direction
    assert np.dot(flipped, d) > 0


def test_the_tip_ray_recovers_the_tilt_at_the_swords_length():
    cam = _cam()
    hands, d = _sword(cam)
    R = 1.0
    tip_uv = cam.project([hands + d * R])[0]
    assert fst.angle_deg(fst.tip_ray(cam, tip_uv, hands, R, d), d) < 0.5   # exact with a good prior
    # two solutions (near / far along the ray): a prior 17 deg off may pick the other one, which is only the
    # near/far ambiguity away (a few degrees for a sword across the line of sight)
    prior = fst.unit(d + 0.3 * fst.unit(np.cross(d, [0, 0, 1.0])))
    assert fst.angle_deg(fst.tip_ray(cam, tip_uv, hands, R, prior), d) < 8.0


def test_a_stick_along_the_wearers_projected_blade_is_rejected():
    cam = _cam()
    wp1 = cam.c + cam.R @ np.array([0.05, 0.25, 0.6])
    wp2 = cam.c + cam.R @ np.array([0.0, -0.4, 1.4])
    uv = cam.project([wp1, wp2])
    assert fst.wearer_crossing(cam, uv[1], uv[0], wp1, wp2)                # the same line: the wearer's sword
    rot = np.array([[0, -1.0], [1.0, 0]]) @ (uv[1] - uv[0])                 # crossing at 90 deg: the opponent's
    mid = 0.5 * (uv[0] + uv[1])
    assert not fst.wearer_crossing(cam, mid + 0.4 * rot, mid - 0.4 * rot, wp1, wp2)


def test_fusion_only_changes_unmeasured_steps():
    cam = _cam()
    hands, d = _sword(cam)
    n = 30
    ts = np.arange(n) / 60.0
    prior = fst.unit(d + 0.4 * fst.unit(np.cross(d, [0, 0, 1.0])))
    hh, L = 0.15, 0.8
    syn = {'dir': np.tile(prior, (n, 1)), 'p1': np.tile(hands + prior * hh, (n, 1)),
           'p2': np.tile(hands + prior * (hh + L), (n, 1)), 'spine': np.tile([0, 0, 1.0], (n, 1)),
           'kind': np.array(['synth_guard'] * n, dtype=object), 'gap': np.zeros(n)}
    uv = cam.project([hands - d * 0.1, hands + d * 0.1])
    vis = {'cam': cam, 'hands': {'t': ts.copy(), 'n': np.tile(cam.plane(uv[0], uv[1]), (n, 1)), 'uv': np.tile(uv, (n, 1, 1))},
           'stick': {'t': np.zeros(0)}}
    measured = np.zeros(n, bool)
    measured[:5] = True
    wearer = {'p1': np.full((n, 3), np.nan), 'p2': np.full((n, 3), np.nan)}
    out, src, cand, info = fst.fuse(syn, ts, vis, hh, L, measured, wearer)
    assert np.allclose(out['dir'][:5], prior)                              # measured steps untouched
    assert (src[5:] == 'hands_line').all() and info['steps_hands_line'] == n - 5
    assert fst.angle_deg(out['dir'][-1], d) < fst.angle_deg(prior, d)      # closer to the true sword
    assert np.allclose(out['p1'][-1] - out['dir'][-1] * hh, hands)         # the hands stay where they were


def test_the_kalman_smoother_follows_a_turn_and_beats_the_raw_noise():
    rng = np.random.default_rng(0)
    n, dt = 120, 1 / 60.0
    th = np.linspace(0, 1.5, n)                                           # a steady turn, 1.5 rad over 2 s
    truth = np.c_[np.cos(th), np.sin(th), np.zeros(n)]
    Z = truth + rng.normal(0, 0.1, (n, 3))
    Z[40:50] = np.nan                                                     # a gap: predicted through
    out = fst.kalman_smooth(Z, np.full(n, 0.1), dt)
    ok = np.isfinite(Z).all(1)
    assert np.isfinite(out).all()
    assert np.median(np.linalg.norm(out - truth, axis=1)) < 0.6 * np.median(np.linalg.norm(Z[ok] - truth[ok], axis=1))
    assert np.linalg.norm(out[45] - truth[45]) < 0.2              # across the gap: interpolated, not lost


def test_tag_anchors_pull_the_filtered_direction_onto_the_measured_one():
    n = 60
    D = np.tile(fst.unit([1.0, 0.3, 0.0]), (n, 1))
    real = np.tile([1.0, 0.0, 0.0], (n, 1))
    anchors = np.where((np.arange(n) >= 30)[:, None], real, np.nan)
    out = fst.smooth_dir(D, np.array([''] * n, dtype=object), 60.0, anchors=anchors, method='kalman')
    assert fst.angle_deg(out[45], real[45]) < 2.0                         # anchored: on the measured direction
    assert fst.angle_deg(out[5], D[5]) < 2.0                              # far from the anchors: the prior
