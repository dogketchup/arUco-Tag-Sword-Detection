"""Ghost sword: physics extrapolation of a sword after its tracking data disappears.

When a sword is lost (tags out of view, blur) or the stream stops (camera unplugged, tracker restarting), the
viewer keeps showing where the sword is most likely going. It continues the Kalman filter's predict step
(p' = p + v dt), but treats the sword as one rigid body instead of two free points:

  * the base (hands) keeps the last filtered velocity v1;
  * the blade keeps its spin  w = u x (v2 - v1) / L   (u = blade direction, L = base-to-tip length);
  * both are slowed by damping (the fencer brakes the cut) with time constants tau_v and tau_w:
        v(t) = v0 e^(-t/tau)   ->   displacement = v0 tau (1 - e^(-t/tau))
        angle(t) = |w0| tau_w (1 - e^(-t/tau_w))      (closed form: no integration error, any frame rate)
  * a cut is a braked motion, so the damping is strong (tau ~0.12 s) and the ghost swings at most max_swing
    (90 deg) and moves the hands at most max_travel (0.5 m) in total;
  * the length L stays fixed (rigid body), and the spine turns with the blade;
  * optionally the tip and base stay above a floor plane z >= floor_z.

So a fast cut that vanishes mid-swing keeps sweeping through its arc and comes to rest a short way on, and a
still guard just stays put. `trajectory()` samples the same motion into the future for drawing the predicted path.
Velocities are clipped (|v| <= v_max, |w| <= w_max) so a glitchy last measurement can't throw the ghost away.
"""
import numpy as np


def _rot(axis, ang):
    """Rotation matrix about the unit vector `axis` by `ang` radians (Rodrigues)."""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


class GhostSword:
    def __init__(self, tau_v=0.12, tau_w=0.12, v_max=15.0, w_max=40.0, max_swing=np.pi / 2, max_travel=0.5, floor_z=None):
        self.tau_v, self.tau_w = tau_v, tau_w
        self.v_max, self.w_max = v_max, w_max
        self.max_swing, self.max_travel = max_swing, max_travel
        self.floor_z = floor_z
        self.t0 = None

    def seed(self, p1, p2, v1, v2, spine, t):
        """Start (or restart) from the last valid filtered state at time t."""
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
        v1, v2 = np.asarray(v1, float), np.asarray(v2, float)
        d = p2 - p1
        L = float(np.linalg.norm(d))
        if L < 1e-3:
            self.t0 = None
            return
        u = d / L
        w = np.cross(u, v2 - v1) / L                    # spin perpendicular to the blade (roll is unobservable)
        sp = float(np.linalg.norm(v1))
        sp_cap = min(self.v_max, self.max_travel / self.tau_v)      # total hand travel v tau <= max_travel
        if sp > sp_cap:
            v1 = v1 * sp_cap / sp
        wn = float(np.linalg.norm(w))
        w_cap = min(self.w_max, self.max_swing / self.tau_w)         # total swing |w| tau_w <= max_swing
        if wn > w_cap:
            w, wn = w * w_cap / wn, w_cap
        self.p1, self.u, self.L, self.v1 = p1, u, L, v1
        self.w_axis = w / wn if wn > 1e-9 else np.array([0, 0, 1.0])
        self.w_mag = wn
        self.spine = np.asarray(spine, float)
        self.t0 = t

    @property
    def ok(self):
        return self.t0 is not None

    def age(self, t):
        return None if self.t0 is None else max(0.0, t - self.t0)

    def state(self, t):
        """(p1, p2, v1, v2, spine) of the ghost at time t (t >= seed time)."""
        s = self.age(t)
        ev, ew = np.exp(-s / self.tau_v), np.exp(-s / self.tau_w)
        p1 = self.p1 + self.v1 * self.tau_v * (1 - ev)
        R = _rot(self.w_axis, self.w_mag * self.tau_w * (1 - ew))
        u = R @ self.u
        p2 = p1 + u * self.L
        if self.floor_z is not None:                    # resting on the floor: lift the whole body out of it
            low = min(p1[2], p2[2]) - self.floor_z
            if low < 0:
                p1, p2 = p1 - [0, 0, low], p2 - [0, 0, low]
        v1 = self.v1 * ev
        v2 = v1 + np.cross(self.w_axis * self.w_mag * ew, u * self.L)
        return p1, p2, v1, v2, R @ self.spine

    def trajectory(self, t, horizon=0.6, n=12):
        """Predicted future (p1, p2) samples from t to t + horizon, for drawing the ghost's path."""
        return [self.state(t + horizon * k / n)[:2] for k in range(1, n + 1)]
