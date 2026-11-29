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

# Coasting (no measurement for longer than COAST_GRACE): the fencer brakes, so velocity and spin decay
# exponentially (a damped / Singer-type model) instead of staying constant - a lost cut carries on through its arc
# and settles instead of spinning forever. While measurements keep arriving the model is constant twist.
TAU_COAST_V = 0.15      # s, hand velocity decay while coasting
TAU_COAST_W = 0.10      # s, spin decay while coasting (a 10 rad/s cut swings ~57 deg more, then stops)
COAST_GRACE = 0.05      # s after the last measurement before the damping starts (one missed frame is not a stop)
# While coasting, the noise is that of a sword being held/moved normally (not a peak cut), as a damped velocity
# process with steady-state spread SIG_COAST_V / SIG_COAST_W (q = 2 sigma^2 / tau), and the spread is bounded by
# what a fencer can physically do: the sword stays within reach, and orientation can't be less known than ~90 deg.
SIG_COAST_V = 1.0       # m/s
SIG_COAST_W = 3.0       # rad/s
MAX_SIG_P = 0.8         # m   (arm's reach)
MAX_SIG_TH = np.pi / 2  # rad
REANCHOR_WINDOW = 1.5   # s: rejected orientations within this long that agree re-anchor the filter
GHOST_MAX = 8.0         # s: the tracker keeps sending the filter's prediction (source 'ghost') this long


def propagate(p, R, v, w, t0, t1, t_meas):
    """The predict step's motion model, shared by the filter and the ghost: constant twist until t_meas +
    COAST_GRACE, damped after that. Returns (p, R, v, w, segments) with segments = [(dt, gain_v, gain_w, a_v, a_w)]."""
    segs = []
    knee = (t_meas if t_meas is not None else t0) + COAST_GRACE
    for a, b, damped in ((t0, min(t1, knee), False), (max(t0, knee), t1, True)):
        dt = b - a
        if dt <= 0:
            continue
        if damped:
            av, aw = np.exp(-dt / TAU_COAST_V), np.exp(-dt / TAU_COAST_W)
            gv, gw = TAU_COAST_V * (1 - av), TAU_COAST_W * (1 - aw)
        else:
            av = aw = 1.0
            gv = gw = dt
        p = p + v * gv
        R = exp_so3(w * gw) @ R
        v, w = v * av, w * aw
        segs.append((dt, gv, gw, av, aw))
    return p, R, v, w, segs


CHI2_6 = 22.46          # chi-square(6) at p = 0.001
CHI2_1 = 10.83
CHI2_2 = 13.82        # chi-square 2 dof, 99.9%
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
    def __init__(self, T_sword_tip, q_a=200.0, q_al=500.0, max_coast=0.25, w_max=30.0, max_rot_jump_deg=35.0,
                 adaptive_q=True, q_min_scale=0.0005):
        """T_sword_tip: 4x4 pose of the tip cube in the sword (= base cube) frame, metres. q_a: linear acceleration
        noise (m^2/s^3, like PointKF.q); q_al: angular acceleration noise (rad^2/s^3) - a cut spins the blade up to
        ~20 rad/s within ~0.1 s, i.e. ~200 rad/s^2."""
        self.T_tip = np.asarray(T_sword_tip, float)
        self.q_a, self.q_al = q_a, q_al
        self.max_coast = max_coast
        # Adaptive process noise: q_a / q_al are the MAXIMUM (a hard cut). Most of the time the sword moves
        # predictably, and a filter that always assumes a cut trusts every measurement blindly (measured NIS ~0).
        # q_scale follows the innovations: NIS below chi2(3)'s median -> less process noise, above -> more; a
        # measurement that fails the gate while q is turned down re-inflates to full q and is retried (a cut began).
        self.adaptive_q = adaptive_q
        self.q_min_scale = q_min_scale
        self.q_scale = 1.0
        self._dQ = None                       # Q withheld by the scale since the last update (for the maneuver retry)
        self.maneuvers = 0
        self.w_max = w_max                    # rad/s: a kendo tip (0.8 m) tops out around 20-25 m/s -> ~30 rad/s
        self.max_rot_jump = np.radians(max_rot_jump_deg)   # bigger orientation jumps = a flipped mono pose
        self.rot_rejects = 0
        self.last_d2 = None                   # Mahalanobis distance of the last cube measurement
        self._rejected = []                   # recent rejected sword orientations (for re-anchoring)
        self.reanchors = 0
        self.last_rot_used = False
        self.last_nis_r = None                # orientation NIS of the last cube measurement
        self.last_nis_p = None                # position-only NIS of the last cube measurement (~chi2(3) if consistent)            # did the last cube update fuse its orientation?
        self.p = self.R = self.v = self.w = None
        self.t_vel = None                     # last velocity (motion-blur) measurement: keeps coasting undamped
        self.P = None
        self.t = self.t_meas = None
        self.misses = 0

    # ------------------------------------------------------------------ basics
    @property
    def ok(self):
        return self.p is not None

    def _knee(self):
        """Coasting (damping) starts COAST_GRACE after the last measurement of position OR motion."""
        return self.t_meas if self.t_vel is None or (self.t_meas is not None and self.t_meas > self.t_vel) else self.t_vel

    def stale(self, t):
        return self.p is None or self.t_meas is None or t - self.t_meas > self.max_coast

    def reset(self, R, p, t, sig_p, sig_th):
        self.p, self.R = np.asarray(p, float).copy(), np.asarray(R, float).copy()
        self.v, self.w = np.zeros(3), np.zeros(3)
        self.P = np.diag([sig_p ** 2] * 3 + [sig_th ** 2] * 3 + [4.0] * 3 + [100.0] * 3)   # v ~2 m/s, w ~10 rad/s
        self.t = self.t_meas = t
        self.t_vel = None
        self.misses = 0
        self.q_scale = 1.0
        self._dQ = None
        self.last_nis_p = self.last_nis_r = None

    def predict(self, t):
        if self.p is None:
            return
        if t <= self.t:
            return
        if t - self.t > 1 / 60:                          # long gaps: sub-steps (the per-step Q is a short-dt form)
            n = int(np.ceil((t - self.t) * 60))
            for tk in np.linspace(self.t, t, n + 1)[1:-1]:
                self.predict(float(tk))
        w0 = self.w
        self.p, self.R, self.v, self.w, segs = propagate(self.p, self.R, self.v, self.w, self.t, t, self._knee())
        I = np.eye(3)
        for dt, gv, gw, av, aw in segs:
            F = np.eye(12)
            F[0:3, 6:9] = I * gv
            F[3:6, 3:6] = exp_so3(w0 * gw)
            F[3:6, 9:12] = I * gw
            F[6:9, 6:9] = I * av
            F[9:12, 9:12] = I * aw
            w0 = w0 * aw
            Q = np.zeros((12, 12))
            damped = av < 1.0
            sc = 1.0 if damped else (self.q_scale if self.adaptive_q else 1.0)
            qa = 2 * SIG_COAST_V ** 2 / TAU_COAST_V if damped else self.q_a
            qal = 2 * SIG_COAST_W ** 2 / TAU_COAST_W if damped else self.q_al
            for (i, j), q in (((0, 6), qa), ((3, 9), qal)):
                Q[i:i + 3, i:i + 3] = I * q * dt ** 3 / 3
                Q[i:i + 3, j:j + 3] = Q[j:j + 3, i:i + 3] = I * q * dt ** 2 / 2
                Q[j:j + 3, j:j + 3] = I * q * dt
            self.P = F @ self.P @ F.T + Q * sc
            if sc < 1.0:
                self._dQ = Q * (1 - sc) if self._dQ is None else F @ self._dQ @ F.T + Q * (1 - sc)
            if damped:                                   # physical bounds on the spread (keeps P positive definite)
                d = np.ones(12)
                for (i, cap) in ((0, MAX_SIG_P), (3, MAX_SIG_TH)):
                    sg = np.sqrt(np.trace(self.P[i:i + 3, i:i + 3]) / 3)
                    if sg > cap:
                        d[i:i + 3] = cap / sg
                if np.any(d < 1):
                    self.P = self.P * np.outer(d, d)
        self.t = t

    def _correct(self, y, H, Rn, gate):
        S = H @ self.P @ H.T + Rn
        d2 = float(y @ np.linalg.solve(S, y))
        if len(y) > 1:
            self.last_d2 = d2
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
    def update_cube(self, T_world_cube, T_sword_cube, t, sig_p, sig_th, use_rot=True, Rp=None, trusted=False):
        """A cube's measured pose (world). T_sword_cube = identity for the base cube, T_sword_tip for the tip.
        use_rot=False: position only (e.g. a tip cube whose mount twist was never measured - its orientation would
        disagree with the base cube's by that unknown twist). Rp: optional 3x3 position covariance (world) - e.g.
        stretched along the camera's line of sight; else sig_p^2 I. Returns True if used (or the track was (re)started)."""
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
        self.last_nis_r = float(y_th @ np.linalg.solve(S_th, y_th)) if use_rot else None
        rot_ok = use_rot and (np.linalg.norm(y_th) < self.max_rot_jump and self.last_nis_r < CHI2_3)
        if use_rot and not rot_ok:
            # Re-anchoring: the gate must not lock the filter out forever. If the last rejected orientations agree
            # with each other (within 15 deg) they are not random flips - the FILTER is wrong (it drifted while
            # coasting, or started from a mirrored single-eye pose). Take the measured orientation, stop the spin,
            # and make both uncertain again. 3 agreeing rejections (2 if stereo: no mirror ambiguity) within
            # REANCHOR_WINDOW s - a frame count, not a time: at 4-5 fps three frames already span 0.6 s.
            self._rejected = [(tt, RR) for tt, RR in self._rejected if t - tt < REANCHOR_WINDOW] + [(t, R0)]
            need = 2 if trusted else 3
            if len(self._rejected) >= need and all(np.linalg.norm(log_so3(RR @ R0.T)) < np.radians(15)
                                                   for _, RR in self._rejected[-need:]):
                self.R = R0.copy()
                self.w = np.zeros(3)
                self.P[3:6, :] = 0
                self.P[:, 3:6] = 0
                self.P[9:12, :] = 0
                self.P[:, 9:12] = 0
                self.P[3:6, 3:6] = np.eye(3) * sig_th ** 2
                self.P[9:12, 9:12] = np.eye(3) * 100.0
                self._rejected = []
                self.reanchors += 1
                a = self.R @ tc
                y_th = np.zeros(3)
                rot_ok = True
        else:
            self._rejected = []
        H = np.zeros((6, 12))
        H[0:3, 0:3] = np.eye(3)
        H[0:3, 3:6] = -skew(a)
        H[3:6, 3:6] = np.eye(3)
        y = np.r_[tm - (self.p + a), y_th]
        Rn = np.diag([sig_p ** 2] * 3 + [sig_th ** 2] * 3)
        if Rp is not None:
            Rn[:3, :3] = Rp
        Sp = H[:3] @ self.P @ H[:3].T + Rn[:3, :3]         # position-only innovation test (for noise tuning)
        self.last_nis_p = float(y[:3] @ np.linalg.solve(Sp, y[:3]))
        self.last_rot_used = bool(rot_ok)
        rows = slice(0, 6) if rot_ok else slice(0, 3)
        if not rot_ok:
            self.rot_rejects += 1
        used, _ = self._correct(y[rows], H[rows], Rn[rows, rows], CHI2_6 if rot_ok else CHI2_3)
        if not used and self.adaptive_q and self._dQ is not None:
            # maneuver: the measurement is "impossible" only because q was turned down -> full q, retry once
            self.P = self.P + self._dQ
            self._dQ = None
            self.q_scale = 1.0
            self.maneuvers += 1
            a = self.R @ tc
            H[0:3, 3:6] = -skew(a)
            Sp = H[:3] @ self.P @ H[:3].T + Rn[:3, :3]
            self.last_nis_p = float(y[:3] @ np.linalg.solve(Sp, y[:3]))
            used, _ = self._correct(y[rows], H[rows], Rn[rows, rows], CHI2_6 if rot_ok else CHI2_3)
        if used:
            self._dQ = None
            if self.adaptive_q and self.last_nis_p is not None:   # follow the innovations towards chi2(3)'s median
                nis = max(self.last_nis_p, self.last_nis_r if (rot_ok and self.last_nis_r is not None) else 0.0)
                r = max(nis, 1e-3) / 2.366
                # asymmetric: rise fast when the motion gets less predictable (a cut spinning up), settle slowly
                self.q_scale = float(np.clip(self.q_scale * r ** (0.8 if r > 1 else 0.15), self.q_min_scale, 1.0))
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

    def update_bearing(self, x_n, T_cam_world, t_c, sigma_n, t, fresh=True):
        """A cube SEEN in one image but not decoded (shinai/texture.py): its centre lies on the ray through the
        undistorted normalised image point x_n = (X/Z, Y/Z) of a camera at T_cam_world (world -> camera). t_c: the
        cube centre in sword coordinates (0 = base, T_tip[:3, 3] = tip). Fixes the cube sideways in that view, not
        in depth. fresh=False: correct the state but do not count it as a measurement (staleness unchanged)."""
        if self.p is None:
            return False
        self.predict(t)
        Rcw, tcw = T_cam_world[:3, :3], T_cam_world[:3, 3]
        a = self.R @ np.asarray(t_c, float)
        Xc = Rcw @ (self.p + a) + tcw
        if Xc[2] < 0.1:
            return False
        X, Y, Z = Xc
        Jp = np.array([[1 / Z, 0, -X / Z ** 2], [0, 1 / Z, -Y / Z ** 2]]) @ Rcw
        H = np.zeros((2, 12))
        H[:, 0:3] = Jp
        H[:, 3:6] = -Jp @ skew(a)
        y = np.asarray(x_n, float) - Xc[:2] / Z
        ok, _ = self._correct(y, H, np.eye(2) * sigma_n ** 2, CHI2_2)
        if ok and fresh:
            self.t_meas = t
        return ok

    def update_velocity(self, n, s_m, v_meas, sigma, t):
        """Motion-blur velocity: the blade point s_m metres from the origin moves at v_meas (m/s) along the unit
        world direction n (the shaft-line plane's normal = sideways in the image). h = n . (v + w x R s e_z)."""
        if self.p is None:
            return False
        self.predict(t)
        a = self.R @ np.array([0, 0, s_m])
        H = np.zeros((1, 12))
        H[0, 6:9] = n
        H[0, 9:12] = -n @ skew(a)                          # d(w x a)/dw = -[a]x
        y = np.array([v_meas - float(n @ (self.v + np.cross(self.w, a)))])
        ok, _ = self._correct(y, H, np.array([[sigma * sigma]]), CHI2_1)
        if ok:
            self.t_vel = t                     # motion is still being observed: no braking assumed (not a position fix)
        return ok

    def point_velocity(self, s_m, n):
        """Predicted n . velocity of the blade point s_m from the origin."""
        a = self.R @ np.array([0, 0, s_m])
        return float(n @ (self.v + np.cross(self.w, a)))

    # ------------------------------------------------------------------ outputs
    def _L(self):
        return float(self.T_tip[2, 3])

    def state(self, t=None):
        """(p1, v1, p2, v2, spine) predicted to time t without changing the filter."""
        if self.p is None:
            return None
        p, R, v, w = self.p, self.R, self.v, self.w
        if t is not None and t > self.t:
            p, R, v, w, _ = propagate(p, R, v, w, self.t, t, self._knee())
        a = R @ self.T_tip[:3, 3]
        return p, v.copy(), p + a, v + np.cross(w, a), R[:, 1].copy()

    def path(self, t, horizon=0.6, n=12):
        """Predicted future (p1, p2) from t to t + horizon with the same motion model (for drawing)."""
        out = []
        for k in range(1, n + 1):
            st = self.state(t + horizon * k / n)
            out.append((st[0], st[2]))
        return out

    def sigmas(self):
        """1-sigma (RMS over axes) of: base position (m), tip position (m, through the lever arm), orientation (rad),
        angular velocity (rad/s)."""
        if self.P is None:
            return None
        a = self.R @ self.T_tip[:3, 3]
        J = np.zeros((3, 12))
        J[:, 0:3] = np.eye(3)
        J[:, 3:6] = -skew(a)
        r = lambda M: float(np.sqrt(np.trace(M) / 3))
        return r(self.P[0:3, 0:3]), r(J @ self.P @ J.T), r(self.P[3:6, 3:6]), r(self.P[9:12, 9:12])

    def pose(self):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.p
        return T
