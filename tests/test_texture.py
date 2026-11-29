"""Texture candidates as single-eye bearing updates of the rigid filter (rigid_kf.update_bearing)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shinai.rigid_kf import RigidBodyKF, exp_so3  # noqa: E402


def make_kf():
    T_tip = np.eye(4)
    T_tip[:3, 3] = [0, 0, 0.8]
    kf = RigidBodyKF(T_tip)
    kf.reset(np.eye(3), np.array([0.1, 0.0, 1.5]), 0.0, 0.02, np.radians(5))
    return kf


def h(kf, Tcw, t_c):
    Xc = Tcw[:3, :3] @ (kf.p + kf.R @ t_c) + Tcw[:3, 3]
    return Xc[:2] / Xc[2]


def test_bearing_jacobian_and_pull():
    Tcw = np.eye(4)                                         # camera at the world origin, looking along +z
    t_c = np.array([0, 0, 0.8])                              # the tip cube (lever arm)
    kf = make_kf()
    # numerical Jacobian of h w.r.t. position and orientation error vs the analytic one used in update_bearing
    R0, p0 = kf.R.copy(), kf.p.copy()
    Xc = kf.p + kf.R @ t_c
    X, Y, Z = Xc
    Jp = np.array([[1 / Z, 0, -X / Z ** 2], [0, 1 / Z, -Y / Z ** 2]])
    a = kf.R @ t_c
    Ja = -Jp @ np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    eps = 1e-6
    for k in range(3):
        d = np.zeros(3)
        d[k] = eps
        kf.p = p0 + d
        num = (h(kf, Tcw, t_c) - h(make_kf(), Tcw, t_c)) / eps
        assert np.allclose(num, Jp[:, k], atol=1e-4)
        kf.p = p0
        kf.R = exp_so3(d) @ R0
        num = (h(kf, Tcw, t_c) - h(make_kf(), Tcw, t_c)) / eps
        assert np.allclose(num, Ja[:, k], atol=1e-4)
        kf.R = R0
    # a bearing 2 cm to the right of the predicted tip pulls the tip right, not along the ray
    kf = make_kf()
    tip0 = kf.p + kf.R @ t_c
    target = tip0 + np.array([0.02, 0, 0])
    assert kf.update_bearing(target[:2] / target[2], Tcw, t_c, 0.005, 0.01)
    tip1 = kf.p + kf.R @ t_c
    assert tip1[0] - tip0[0] > 0.005 and abs(tip1[2] - tip0[2]) < 0.01


def test_bearing_gate_and_staleness():
    Tcw = np.eye(4)
    kf = make_kf()
    far = np.array([0.6, 0.0])                               # 0.6 rad off: rejected by the chi-square gate
    assert not kf.update_bearing(far, Tcw, np.zeros(3), 0.005, 0.01)
    t0 = kf.t_meas
    ok = kf.update_bearing(kf.p[:2] / kf.p[2], Tcw, np.zeros(3), 0.01, 0.5, fresh=False)
    assert ok and kf.t_meas == t0                            # fresh=False corrects but does not count as measured
