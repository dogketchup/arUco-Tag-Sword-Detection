"""Constant-velocity Kalman filter for a 3D point, driven by white-noise acceleration.

State x = [p (3), v (3)].  Over a step dt:
    p' = p + v dt,  v' = v                       F = [[I, dt I], [0, I]]
    Q  = q * [[dt^3/3 I, dt^2/2 I], [dt^2/2 I, dt I]]     (q = acceleration spectral density, m^2/s^3)
Measurement z = p + noise,  H = [I 0],  R = r^2 I  (r from the pose source: stereo ~2 mm, mono ~10 mm).
A measurement whose Mahalanobis distance exceeds the gate is rejected (outlier); after `max_misses`
rejected/absent updates in a row the track is reset on the next measurement.
"""
import numpy as np


class PointKF:
    def __init__(self, q=200.0, gate=25.0, max_coast=0.25):
        self.q = q            # a fast kendo cut reaches ~100+ m/s^2; q ~ a^2 * dt
        self.gate = gate      # chi-square(3) gate on the innovation (25 ~ p < 1e-5)
        self.max_coast = max_coast
        self.x = None
        self.P = None
        self.t = None
        self.t_meas = None
        self.misses = 0
        self.last_d2 = None   # Mahalanobis distance of the last cube measurement (innovation test)

    @property
    def ok(self):
        return self.x is not None

    def reset(self, z, t, r):
        self.x = np.concatenate([z, np.zeros(3)])
        self.P = np.diag([r * r] * 3 + [4.0] * 3)      # velocity unknown: ~2 m/s sigma
        self.t = self.t_meas = t
        self.misses = 0

    def predict(self, t):
        if self.x is None:
            return
        dt = max(0.0, t - self.t)
        if dt == 0:
            return
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        q = self.q
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.eye(3) * q * dt ** 3 / 3
        Q[:3, 3:] = Q[3:, :3] = np.eye(3) * q * dt ** 2 / 2
        Q[3:, 3:] = np.eye(3) * q * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def update(self, z, t, r):
        """r: 1-sigma (m) or a 3x3 measurement covariance (e.g. stretched along the line of sight).
        Returns True if the measurement was used."""
        Rm = np.asarray(r, float) if np.ndim(r) == 2 else np.eye(3) * float(r) ** 2
        r = float(np.sqrt(np.trace(Rm) / 3))          # scalar 1-sigma for (re)starting the track
        if self.x is None or (self.t_meas is not None and t - self.t_meas > self.max_coast):
            self.reset(z, t, r)
            return True
        self.predict(t)
        H = np.zeros((3, 6))
        H[:, :3] = np.eye(3)
        S = H @ self.P @ H.T + Rm
        y = z - H @ self.x
        d2 = float(y @ np.linalg.solve(S, y))
        self.last_d2 = d2
        if d2 > self.gate:
            self.misses += 1
            if self.misses > 3:          # consistently far away: the track was wrong, restart
                self.reset(z, t, r)
                return True
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        self.t_meas = t
        self.misses = 0
        return True

    def update_plane(self, n, d, t, sigma, gate=9.0):
        """Partial measurement: the point lies on the plane n.p + d = 0 (n unit, world frame), e.g. the plane through
        the camera that contains the shaft line seen in the image. Fixes only the component along n. Does not
        start a track; returns True if used."""
        if self.x is None:
            return False
        self.predict(t)
        H = np.zeros((1, 6))
        H[0, :3] = n
        y = -(float(n @ self.x[:3]) + d)
        S = (H @ self.P @ H.T).item() + sigma * sigma
        if y * y / S > gate:
            return False
        K = (self.P @ H.T) / S
        self.x = self.x + (K * y).ravel()
        self.P = (np.eye(6) - K @ H) @ self.P
        self.t_meas = t
        return True

    def state(self, t=None):
        """(p, v) predicted to time t (no state change)."""
        if self.x is None:
            return None, None
        if t is None or t <= self.t:
            return self.x[:3].copy(), self.x[3:].copy()
        dt = t - self.t
        return self.x[:3] + self.x[3:] * dt, self.x[3:].copy()

    def sigma(self):
        """1-sigma position uncertainty (m, RMS over the axes)."""
        return None if self.P is None else float(np.sqrt(np.trace(self.P[:3, :3]) / 3))

    def stale(self, t):
        return self.x is None or self.t_meas is None or t - self.t_meas > self.max_coast


class DirectionFilter:
    """Exponential smoothing of a unit vector (spine direction) with a time constant tau."""

    def __init__(self, tau=0.03):
        self.tau = tau
        self.v = None
        self.t = None

    def update(self, v, t):
        v = np.asarray(v, float)
        v = v / (np.linalg.norm(v) + 1e-12)
        if self.v is None or self.t is None or t - self.t > 0.5:
            self.v = v
        else:
            a = 1 - np.exp(-max(t - self.t, 0) / self.tau)
            w = (1 - a) * self.v + a * v
            self.v = w / (np.linalg.norm(w) + 1e-12)
        self.t = t
        return self.v
