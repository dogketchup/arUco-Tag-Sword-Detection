"""The analytic LM Jacobian in pose.refine matches finite differences, and refine converges to the true pose."""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)

from shinai.camera import Calibration  # noqa: E402
from shinai.pose import T_from_rt, _residuals, _residuals_jac, refine, rt_from_T  # noqa: E402

CAL = Calibration(os.path.join(ROOT, 'calibration', 'stereo.json'))


def _views(T, rng, noise=0.0, weights=False):
    """A cube-ish body seen by both cameras: (cam, X, x[, w])."""
    X = rng.uniform(-0.05, 0.05, (12, 3))
    out = []
    for cam in (0, 1):
        Tc = T if cam == 0 else CAL.T21 @ T
        r, t = rt_from_T(Tc)
        x = cv2.projectPoints(X, r, t, CAL.K[cam], CAL.D[cam])[0].reshape(-1, 2) + rng.normal(0, noise, (12, 2))
        out.append((cam, X, x, 0.5) if weights and cam == 1 else (cam, X, x))
    return out


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(3)
    for k in range(5):
        T = T_from_rt(rng.normal(size=3) * 0.8, np.array([0.1, -0.05, 0.9]) + rng.normal(size=3) * 0.1)
        views = _views(T, rng, noise=1.0, weights=k % 2 == 1)
        r, t = rt_from_T(T)
        r = r + rng.normal(size=3) * 0.05                      # off the optimum
        p = np.concatenate([r, t])
        res, J = _residuals_jac(p[:3], p[3:], views, CAL)
        assert np.allclose(res, _residuals(p[:3], p[3:], views, CAL))
        N = np.empty_like(J)
        h = 1e-6
        for i in range(6):
            e = np.zeros(6)
            e[i] = h
            N[:, i] = (_residuals((p + e)[:3], (p + e)[3:], views, CAL) - _residuals((p - e)[:3], (p - e)[3:], views, CAL)) / (2 * h)
        assert np.abs(J - N).max() < 1e-3 * max(1.0, np.abs(N).max()), np.abs(J - N).max()


def test_refine_recovers_pose():
    rng = np.random.default_rng(7)
    T = T_from_rt(np.array([0.3, -0.6, 0.2]), np.array([0.05, 0.02, 0.8]))
    views = _views(T, rng)
    T0 = T_from_rt(rt_from_T(T)[0] + 0.05, rt_from_T(T)[1] + 0.01)
    Tr, rms = refine(T0, views, CAL)
    assert rms < 1e-6 and np.abs(Tr - T).max() < 1e-6
