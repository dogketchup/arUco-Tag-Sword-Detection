"""Ghost sword: the rigid-body Kalman filter's prediction, shown while the sword is not seen.

The point is to keep tracking the trajectory and an approximate pose when the cameras lose the sword. With the
rigid filter (--rigid) the tracker itself keeps sending the filter's predicted pose for up to GHOST_MAX seconds
(messages with head.source == 'ghost', valid = False, plus the filter's uncertainty in head.kf). That prediction is
the filter's own predict step (shinai/rigid_kf.py): constant twist while measurements arrive, then, once frames
are missing, a damped twist - the hands and the spin slow down with TAU_COAST_V / TAU_COAST_W, so a lost cut carries
on through its arc and settles, while the covariance grows (bounded by arm's reach / 90 deg).

This module gives the viewers the same motion model for:
  * coast_path(): the predicted future path drawn as fading dots (from a message's pose + velocity + spin);
  * GhostSword: a fallback when NO messages arrive at all (camera or tracker offline) or with the point filters
    (no spin in the messages): it continues from the last message with the same damped equations;
  * ghost_alpha(): the filter's tip uncertainty -> the ghost's opacity (confident = solid-ish, unknown = faint).
"""
import numpy as np

from .rigid_kf import GHOST_MAX, propagate

__all__ = ['GhostSword', 'coast_path', 'ghost_alpha', 'GHOST_MAX']


def _frame(p1, p2, spine):
    z = np.asarray(p2, float) - p1
    L = float(np.linalg.norm(z))
    z = z / L if L > 1e-9 else np.array([0, 0, 1.0])
    sp = np.asarray(spine, float)
    y = sp - z * (sp @ z)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.9 else np.array([0, 1.0, 0])
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], 1), L


def ghost_alpha(sig_tip_mm=None, age=None):
    """Opacity from the filter's tip 1-sigma (30 mm -> 0.42, 1 m+ -> 0.08, log scale); age-based if no sigma."""
    if sig_tip_mm:
        f = np.clip((np.log(sig_tip_mm) - np.log(30)) / (np.log(1000) - np.log(30)), 0, 1)
        return float(0.42 - 0.34 * f)
    a = 0.0 if age is None else min(age / GHOST_MAX, 1.0)
    return float(0.35 - 0.27 * a)


class GhostSword:
    def __init__(self, v_max=15.0, w_max=30.0, floor_z=None):
        self.v_max, self.w_max = v_max, w_max
        self.floor_z = floor_z
        self.t0 = None

    def seed(self, p1, p2, v1, v2, spine, t, w=None, coasting=False):
        """Start from a message's state at time t. w: the filter's spin if known (rigid filter), else derived from
        the end velocities, w = u x (v2 - v1) / L. coasting=True: already past the grace period (damped at once)."""
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
        R, L = _frame(p1, p2, spine)
        if L < 1e-3:
            self.t0 = None
            return
        v1 = np.array(v1, float)
        w = np.cross(R[:, 2], np.asarray(v2, float) - v1) / L if w is None else np.array(w, float)
        for vec, cap in ((v1, self.v_max), (w, self.w_max)):
            n = float(np.linalg.norm(vec))
            if n > cap:
                vec *= cap / n
        self.p, self.R, self.L, self.v, self.w = p1, R, L, v1, w
        self.t0 = t
        self.t_meas = t - 1.0 if coasting else t

    @property
    def ok(self):
        return self.t0 is not None

    def age(self, t):
        return None if self.t0 is None else max(0.0, t - self.t0)

    def state(self, t):
        """(p1, p2, v1, v2, spine) at time t (>= seed time) with the filter's motion model."""
        p, R, v, w, _ = propagate(self.p, self.R, self.v, self.w, self.t0, max(t, self.t0), self.t_meas)
        p2 = p + R[:, 2] * self.L
        if self.floor_z is not None:                        # resting on the floor: lift the body out of it
            low = min(p[2], p2[2]) - self.floor_z
            if low < 0:
                p, p2 = p - [0, 0, low], p2 - [0, 0, low]
        return p, p2, v, v + np.cross(w, p2 - p), R[:, 1]

    def trajectory(self, t, horizon=0.6, n=12):
        return [self.state(t + horizon * k / n)[:2] for k in range(1, n + 1)]


def coast_path(msg, horizon=0.6, n=12):
    """Predicted future (p1, p2) path from a message (typically a 'ghost' one) with the filter's motion model."""
    h = msg['head']
    g = GhostSword()
    g.seed(msg['p1'], msg['p2'], msg['v1'], msg['v2'], h['spine'], 0.0, w=(h.get('kf') or {}).get('w'),
           coasting=h.get('source') == 'ghost')
    return g.trajectory(0.0, horizon, n) if g.ok else []
