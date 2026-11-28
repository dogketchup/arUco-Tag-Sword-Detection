"""Rigid-body Kalman filter for a sword: ONE filter for the whole body (pose + twist), instead of two point filters.

State (nominal):  p  sword origin (base-cube centre) in the world          [m]
                  R  sword orientation (columns = sword x, y=spine, z=blade) in the world
                  v  linear velocity of the origin                         [m/s]
                  w  angular velocity, world axes                          [rad/s]
Error state (12): dx = [dp, dth, dv, dw],  with R = Exp(dth) R_hat   (a small rotation applied on the left, world axes)

Predict (constant twist; white-noise linear acceleration q_a and angular acceleration q_al):
    p' = p + v dt,   R' = Exp(w dt) R,   v' = v,   w' = w
    F  = [[I, 0, dt I, 0], [0, Exp(w dt), 0, dt I], [0, 0, I, 0], [0, 0, 0, I]]
    Q  = per pair (pos, vel) and (angle, angular vel):  q [[dt^3/3, dt^2/2], [dt^2/2, dt]]  (x I3)

Measurements (all in the world frame):
  cube pose     a cube with known mount T_sword_cube = (R_c, t_c) was seen at (R_m, t_m):
                  position  h = p + R t_c          H_p = I, H_th = -[R t_c]x
                  rotation  r = Log(R_m (R R_c)^T)  H_th = I
                so the TIP cube measures the base origin and the blade direction directly (no lever-arm blow-up)
  shaft plane   the plane n.x + d = 0 contains the blade axis, i.e. both ends a = p + R s e_z, s in {0, L}:
                  h = n.a + d = 0                  H_p = n^T, H_th = -n^T [R s e_z]x
Each update is gated on the Mahalanobis distance (chi-square); 4 rejections in a row reset the track.
The two ends are p and p + R t_tip, so the blade length is exact by construction and v2 = v + w x (R t_tip).
Write-up with the derivations: docs/RIGID_BODY_FILTER.md
"""
import numpy as np

CHI2_6 = 22.46          # chi-square(6) at p = 0.001
CHI2_1 = 10.83
CHI2_3 = 16.27          # chi-square(3) at p = 0.001


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0.0]])


def exp_so3(phi):
    th = float(np.linalg.norm(phi))
    K = skew(phi)
    if th < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * (K @ K)


def log_so3(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = float(np.arccos(c))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return v / 2
    if np.pi - th < 1e-4:                           # near 180 deg: axis from the symmetric part
        A = (R + np.eye(3)) / 2
        ax = A[:, int(np.argmax(np.diag(A)))]
        ax = ax / np.linalg.norm(ax)
        return ax * th
    return th / (2 * np.sin(th)) * v


class RigidBodyKF:
    def __init__(self, T_sword_tip, q_a=200.0, q_al=500.0, max_coast=0.25, w_max=30.0, max_rot_jump_deg=35.0):
        """T_sword_tip: 4x4 pose of the tip cube in the sword (= base cube) frame, metres. q_a: linear acceleration
        noise (m^2/s^3, like PointKF.q); q_al: angular acceleration noise (rad^2/s^3) - a cut spins the blade up to
        ~20 rad/s within ~0.1 s, i.e. ~200 rad/s^2."""
        self.T_tip = np.asarray(T_sword_tip, float)
        self.q_a, self.q_al = q_a, q_al
        self.max_coast = max_coast
        self.w_max = w_max                    # rad/s: a kendo tip (0.8 m) tops out around 20-25 m/s -> ~30 rad/s
        self.max_rot_jump = np.radians(max_rot_jump_deg)   # bigger orientation jumps = a flipped mono pose
        self.rot_rejects = 0
        self.p = self.R = self.v = self.w = None
        self.P = None
        self.t = self.t_meas = None
        self.misses = 0

    # ------------------------------------------------------------------ basics
    @property
    def ok(self):
        return self.p is not None

    def stale(self, t):
        return self.p is None or self.t_meas is None or t - self.t_meas > self.max_coast

    def reset(self, R, p, t, sig_p, sig_th):
        self.p, self.R = np.asarray(p, float).copy(), np.asarray(R, float).copy()
        self.v, self.w = np.zeros(3), np.zeros(3)
        self.P = np.diag([sig_p ** 2] * 3 + [sig_th ** 2] * 3 + [4.0] * 3 + [100.0] * 3)   # v ~2 m/s, w ~10 rad/s
        self.t = self.t_meas = t
        self.misses = 0

    def predict(self, t):
        if self.p is None:
            return
        dt = t - self.t
        if dt <= 0:
            return
        Rw = exp_so3(self.w * dt)
        self.p = self.p + self.v * dt
        self.R = Rw @ self.R
        I = np.eye(3)
        F = np.eye(12)
        F[0:3, 6:9] = I * dt
        F[3:6, 3:6] = Rw
        F[3:6, 9:12] = I * dt
        Q = np.zeros((12, 12))
        for (i, j), q in (((0, 6), self.q_a), ((3, 9), self.q_al)):
            Q[i:i + 3, i:i + 3] = I * q * dt ** 3 / 3
            Q[i:i + 3, j:j + 3] = Q[j:j + 3, i:i + 3] = I * q * dt ** 2 / 2
            Q[j:j + 3, j:j + 3] = I * q * dt
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def _correct(self, y, H, Rn, gate):
        S = H @ self.P @ H.T + Rn
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > gate:
            return False, d2
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        self.p = self.p + dx[0:3]
        self.R = exp_so3(dx[3:6]) @ self.R
        self.v = self.v + dx[6:9]
        self.w = self.w + dx[9:12]
        wn = float(np.linalg.norm(self.w))
        if wn > self.w_max:                                # physical limit (one bad update must not spin it up)
            self.w *= self.w_max / wn
        IKH = np.eye(12) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ Rn @ K.T       # Joseph form: stays symmetric positive definite
        return True, d2

    # ------------------------------------------------------------------ measurements
    def update_cube(self, T_world_cube, T_sword_cube, t, sig_p, sig_th):
        """A cube's measured pose (world). T_sword_cube = identity for the base cube, T_sword_tip for the tip.
        Returns True if used (or the track was (re)started from it)."""
        Rm, tm = T_world_cube[:3, :3], T_world_cube[:3, 3]
        Rc, tc = T_sword_cube[:3, :3], T_sword_cube[:3, 3]
        R0 = Rm @ Rc.T                                     # sword orientation implied by this cube
        p0 = tm - R0 @ tc
        if self.p is None or (self.t_meas is not None and t - self.t_meas > self.max_coast):
            self.reset(R0, p0, t, sig_p, sig_th)
            return True
        self.predict(t)
        a = self.R @ tc
        y_th = log_so3(Rm @ (self.R @ Rc).T)
        # The orientation is checked on its own first: a mono pose of a single flat face can come out FLIPPED
        # (planar ambiguity, measured 100-145 deg jumps on iPhone footage) while its position is fine. A flipped
        # orientation must not reach the filter - it would spin w up to tens of rad/s. Then use position only.
        S_th = self.P[3:6, 3:6] + np.eye(3) * sig_th ** 2
        rot_ok = (np.linalg.norm(y_th) < self.max_rot_jump and float(y_th @ np.linalg.solve(S_th, y_th)) < CHI2_3)
        H = np.zeros((6, 12))
        H[0:3, 0:3] = np.eye(3)
        H[0:3, 3:6] = -skew(a)
        H[3:6, 3:6] = np.eye(3)
        y = np.r_[tm - (self.p + a), y_th]
        Rn = np.diag([sig_p ** 2] * 3 + [sig_th ** 2] * 3)
        if rot_ok:
            used, _ = self._correct(y, H, Rn, CHI2_6)
        else:
            self.rot_rejects += 1
            used, _ = self._correct(y[:3], H[:3], Rn[:3, :3], CHI2_3)
        if not used:
            self.misses += 1
            if self.misses > 3:                            # consistently far away: the track was wrong, restart
                self.reset(R0, p0, t, sig_p, sig_th)
                return True
            return False
        self.t_meas, self.misses = t, 0
        return True

    def update_plane(self, n, d, t, sigmas):
        """Shaft line seen in an image = plane n.x + d = 0 (world, n unit) that contains the blade axis. Applied to
        both ends (sigma per end). Partial: fixes the blade sideways, not along itself, not the roll."""
        if self.p is None:
            return False
        self.predict(t)
        used = False
        for s, sig in zip((0.0, self._L()), sigmas):
            a = self.R @ np.array([0, 0, s])
            H = np.zeros((1, 12))
            H[0, 0:3] = n
            H[0, 3:6] = -n @ skew(a)
            y = np.array([-(float(n @ (self.p + a)) + d)])
            ok, _ = self._correct(y, H, np.array([[sig * sig]]), CHI2_1)
            used |= ok
        if used:
            self.t_meas = t
        return used

    # ------------------------------------------------------------------ outputs
    def _L(self):
        return float(self.T_tip[2, 3])

    def state(self, t=None):
        """(p1, v1, p2, v2, spine) predicted to time t without changing the filter."""
        if self.p is None:
            return None
        dt = 0.0 if t is None else max(0.0, t - self.t)
        p = self.p + self.v * dt
        R = exp_so3(self.w * dt) @ self.R
        a = R @ self.T_tip[:3, 3]
        return p, self.v.copy(), p + a, self.v + np.cross(self.w, a), R[:, 1].copy()

    def pose(self):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.p
        return T
