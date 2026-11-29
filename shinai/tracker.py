"""camera -> ArUco tags -> body poses -> world frame -> Kalman -> stream of sword poses.

    tracker = Tracker(Model(), Calibration('calibration/stereo.json'), world='auto')
    tracker.run(Source('sbs:2', '3200x1200'), callback=lambda msgs: ...)   # or msgs = tracker.process(f1, f2, t)
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .rigid_kf import GHOST_MAX, RigidBodyKF
from .kalman import DirectionFilter, PointKF
from .pose import estimate, estimate_with_contours, make_detector, triangulate

MEAS_SIGMA = {'stereo': 0.003, 'mono': 0.012, 'mono2': 0.012,     # metres, per pose source
              'stereo+contour': 0.004, 'mono+contour': 0.012, 'mono2+contour': 0.012,
              'contour': 0.02}                                      # outlines only (no tag decoded): trusted least
LINE_MAX_AGE = 0.6                                                  # s: shaft lines only continue a track this fresh
LINE_SIGMA_PX = 2.0                                                 # shaft-line plane noise, in pixels at the point's depth
CONTOUR_MAX_AGE = 0.25                                              # s: outlines only continue a track this fresh
ROT_SIGMA = {'stereo': np.radians(1.0), 'mono': np.radians(2.5), 'mono2': np.radians(2.5),   # cube orientation noise
             'stereo+contour': np.radians(1.5), 'mono+contour': np.radians(3.0), 'mono2+contour': np.radians(3.0),
             'contour': np.radians(6.0)}
EXTRAP_SIGMA = 0.03                                                 # other end inferred through the 0.9 m shaft


# OpenCV camera axes are x right, y DOWN, z forward. MuJoCo / RViz / the rig use z UP. Until a rig is found,
# report in this upright camera frame: x right, y forward, z up (origin at camera 1, camera assumed level).
# Without it, anything vertical in front of the camera showed up in MuJoCo pointing away from the camera.
T_UPRIGHT_CAM = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


class WorldFrame:
    """T_world_cam1. 'camera' = upright camera frame (z up); 'camera_raw' = OpenCV camera frame (y down);
    'auto' = upright camera frame until a calibration rig is seen, then the rig frame (averaged, locked, saved);
    a path = load {'T_world_cam1': 4x4} (written by auto)."""

    def __init__(self, spec, save_path=None, n_lock=15):
        self.T = T_UPRIGHT_CAM.copy()
        self.name = 'camera_upright'
        self.locked = True
        self.auto = False
        self.save_path = save_path
        self.n_lock = n_lock
        self._acc = []
        if spec == 'auto':
            self.locked, self.auto = False, True
        elif spec == 'camera_raw':
            self.T = np.eye(4)
            self.name = 'camera1'
        elif spec and spec != 'camera':
            with open(spec) as fh:
                d = json.load(fh)
            self.T = np.array(d['T_world_cam1'], float)
            self.name = d.get('rig', 'world')

    def offer(self, rig_name, T_cam_rig, n_tags):
        if self.locked or n_tags < 4:
            return
        self._acc.append(np.linalg.inv(T_cam_rig))
        if len(self._acc) >= self.n_lock:
            ts = np.array([a[:3, 3] for a in self._acc])
            med = np.median(ts, axis=0)
            keep = [a for a in self._acc if np.linalg.norm(a[:3, 3] - med) < 0.01] or self._acc
            t = np.mean([a[:3, 3] for a in keep], axis=0)
            U, _, Vt = np.linalg.svd(sum(a[:3, :3] for a in keep))      # chordal mean of rotations
            R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
            self.T = np.eye(4)
            self.T[:3, :3], self.T[:3, 3] = R, t
            self.name = rig_name
            self.locked = True
            if self.save_path:
                os.makedirs(os.path.dirname(os.path.abspath(self.save_path)), exist_ok=True)
                with open(self.save_path, 'w') as fh:
                    json.dump({'rig': rig_name, 'T_world_cam1': self.T.round(9).tolist(),
                               'camera1_in_world_mm': (self.T[:3, 3] * 1000).round(2).tolist(),
                               'frames': len(keep), 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}, fh, indent=1)
            print(f'[world] locked to {rig_name}: camera 1 at {np.round(self.T[:3, 3] * 1000, 1)} mm')

    def apply(self, p):
        return self.T[:3, :3] @ p + self.T[:3, 3]

    def apply_dir(self, d):
        return self.T[:3, :3] @ d


class SwordTrack:
    def __init__(self, sword, q):
        self.sword = sword
        self.kf1, self.kf2 = PointKF(q=q), PointKF(q=q)
        self.rkf = RigidBodyKF(sword.T_base_tip, q_a=q)       # --rigid: one filter for the whole sword
        self.spine = DirectionFilter()
        self.prev_base = None
        self.prev_tip = None
        self.t_base = self.t_tip = -1e9
        self.last = None
        self.raw = {}                                # Kalman off: last raw positions {1: (t, p), 2: (t, p)}


class Tracker:
    def __init__(self, model, cal, world='camera', world_save=None, q=200.0, max_err_px=4.0, contours=True,
                 undistort=None, undistort_detect=False, use_kalman=True, shaft_lines=False, rigid=False):
        """undistort=ALPHA straightens the lens distortion in what is SHOWN/RECORDED (draw()); detection stays on the
        raw images, which decodes more tags (measured on a real session: 1093 raw vs 846-906 straightened, edge tags
        129 vs 26-36) - the distortion is already modelled in the pose maths. undistort_detect=True also detects on
        the straightened images (experimental)."""
        self.model = model
        self.raw_cal = cal
        self.maps = None                            # remap BEFORE detection (undistort_detect)
        self.view_maps, self.view_cal = None, cal   # remap for drawing only
        if undistort is not None:
            ucal, umaps = cal.undistorted(undistort)
            self.view_maps, self.view_cal = umaps, ucal
            if undistort_detect:
                cal, self.maps = ucal, umaps
        self.cal = cal
        self._uf = (None, None)
        self.detect = make_detector(model.dictionary)
        self.world = WorldFrame(world, world_save)
        self.tracks = [SwordTrack(s, q) for s in model.swords]
        self.max_err_px = max_err_px
        # pose-source toggles (can be flipped while running, e.g. from the web UI):
        self.use_kalman = use_kalman                # fuse with the Kalman filter (off: raw per-frame poses)
        self.contours = contours                    # undecoded tag outlines (box contours) continue a track
        self.shaft_lines = shaft_lines              # RANSAC shaft-line matching continues a track sideways
        self.rigid = rigid                          # rigid-body filter (pose + twist) instead of two point filters
        self.last_lines = []                        # [(cam, 2x2 px endpoints)] for drawing
        self.frame = 0
        self._pool = ThreadPoolExecutor(1)          # detect eye 2 while eye 1 runs (OpenCV releases the GIL)
        self.last_dets = ({}, {})
        self.last_poses = {}
        self.last_points = None
        self.points_enabled = True
        self.fps = 0.0
        self._tprev = None

    # ------------------------------------------------------------------
    def check_size(self, f1):
        h, w = f1.shape[:2]
        cw, ch = self.cal.size[0]
        if (w, h) != (cw, ch):
            raise SystemExit(f'camera image is {w}x{h} per eye but {self.cal.path} was calibrated at {cw}x{ch}: '
                             f'capture at the calibrated size (sbs: --size {2 * cw}x{ch}) or recalibrate at this size')

    def process(self, f1, f2, t):
        if self.frame == 0:
            self.check_size(f1)
        if self.maps is not None:
            f1 = cv2.remap(f1, *self.maps[0], cv2.INTER_LINEAR)
            if f2 is not None and len(self.maps) > 1:
                f2 = cv2.remap(f2, *self.maps[1], cv2.INTER_LINEAR)
            self._uf = (f1, f2)
        fut = self._pool.submit(self.detect, f2) if (f2 is not None and self.cal.stereo) else None
        self.last_lines = []
        d1 = self.detect(f1)
        d2 = fut.result() if fut else {}
        self.last_dets = (d1, d2)
        poses = {}
        if not self.world.locked:
            for rig in self.model.rigs:
                pr = estimate(rig, d1, d2, self.cal, max_err_px=self.max_err_px)
                if pr:
                    poses[rig.name] = pr
                    self.world.offer(rig.name, pr.T, pr.n_tags)
        msgs = []
        for tr in self.tracks:
            s = tr.sword
            fresh_b = self.contours and t - tr.t_base <= CONTOUR_MAX_AGE
            fresh_t = self.contours and t - tr.t_tip <= CONTOUR_MAX_AGE
            pb = estimate_with_contours(s.base, d1, d2, self.cal, tr.prev_base, self.max_err_px, use_contours=fresh_b)
            pt = estimate_with_contours(s.tip, d1, d2, self.cal, tr.prev_tip, self.max_err_px, use_contours=fresh_t)
            if pb:
                tr.prev_base, tr.t_base = pb.T, t
                poses[s.base.name] = pb
            if pt:
                tr.prev_tip, tr.t_tip = pt.T, t
                poses[s.tip.name] = pt
            W = self.world
            m1 = m2 = None
            line_used = False
            ghost_age = None
            tr.meas = []                    # every measurement offered to the update step this frame (for display)
            if self.use_kalman and self.rigid:
                rk = tr.rkf
                for which, pr, T_sc, rot in (('base', pb, np.eye(4), True), ('tip', pt, s.T_base_tip, s.tip_mount_measured)):
                    if pr:      # tip orientation only once its mount was measured (calibration/measure_sword.py)
                        Tw = W.T @ pr.T
                        ok = rk.update_cube(Tw, T_sc, t, MEAS_SIGMA[pr.mode], ROT_SIGMA[pr.mode], use_rot=rot)
                        tr.meas.append(self._cube_meas(which, pr, Tw, ok, rk.last_rot_used))
                if (self.shaft_lines and not (pb and pt) and rk.ok
                        and t - max(tr.t_base, tr.t_tip) <= LINE_MAX_AGE):
                    line_used = self._shaft_line_update(tr, d1, d2, t)
                rk.predict(t)
                st = rk.state(t)
                p1 = v1 = p2 = v2 = None
                if st is not None:
                    p1, v1, p2, v2, sp = st
                    tr.spine.v, tr.spine.t = sp, t
                stale = rk.stale(t)
                if stale and rk.ok and rk.t_meas is not None and t - rk.t_meas <= GHOST_MAX:
                    ghost_age = t - rk.t_meas                # lost: keep sending the filter's prediction
                if p1 is None:
                    source = 'lost'
                elif pb or pt:
                    source = (pb or pt).mode + ('+line' if line_used else '')
                else:
                    source = ('line' if line_used else 'predicted') if not stale else ('ghost' if ghost_age is not None else 'lost')
            else:
                spine = None
                m1 = m2 = None                                   # this frame's measured points (world), for Kalman-off
                if pb:
                    m1 = W.apply(pb.T[:3, 3])
                    ok = tr.kf1.update(m1, t, MEAS_SIGMA[pb.mode])
                    tr.meas.append(self._cube_meas('base', pb, W.T @ pb.T, ok, False))
                    spine = W.apply_dir(pb.T[:3, 1])
                    if not pt:
                        m2 = W.apply((pb.T @ s.T_base_tip)[:3, 3])
                        tr.kf2.update(m2, t, EXTRAP_SIGMA)
                if pt:
                    m2 = W.apply(pt.T[:3, 3])
                    ok = tr.kf2.update(m2, t, MEAS_SIGMA[pt.mode])
                    tr.meas.append(self._cube_meas('tip', pt, W.T @ pt.T, ok, False))
                    if not pb:
                        Tb = pt.T @ np.linalg.inv(s.T_base_tip)
                        m1 = W.apply(Tb[:3, 3])
                        tr.kf1.update(m1, t, EXTRAP_SIGMA)
                        spine = W.apply_dir(Tb[:3, 1])
                line_used = False
                if (self.shaft_lines and self.use_kalman and not (pb and pt) and tr.kf1.ok and tr.kf2.ok
                        and t - max(tr.t_base, tr.t_tip) <= LINE_MAX_AGE):
                    line_used = self._shaft_line_update(tr, d1, d2, t)
                    if line_used and not (pb or pt):
                        self._rigid_length(tr, t)
                if spine is not None:
                    tr.spine.update(spine, t)
                for kf in (tr.kf1, tr.kf2):
                    kf.predict(t)
                p1, v1 = tr.kf1.state(t)
                p2, v2 = tr.kf2.state(t)
                stale = tr.kf1.stale(t) and tr.kf2.stale(t)
                if p1 is None or p2 is None:
                    source = 'lost'
                elif pb or pt:
                    source = (pb or pt).mode + ('+line' if line_used else '')
                else:
                    source = ('line' if line_used else 'predicted') if not stale else 'lost'
            if not self.use_kalman:                          # raw per-frame poses, velocity by differencing
                outs = []
                for k, m in ((1, m1), (2, m2)):
                    prev = tr.raw.get(k)
                    if m is None:
                        outs.append((None, None))
                        continue
                    v = (m - prev[1]) / (t - prev[0]) if prev and 0 < t - prev[0] <= 0.2 else np.zeros(3)
                    tr.raw[k] = (t, m)
                    outs.append((m, v))
                (p1, v1), (p2, v2) = outs
                stale = p1 is None or p2 is None
                source = (pb or pt).mode + '/raw' if (pb or pt) else 'lost'
            z = [0.0, 0.0, 0.0]
            msg = {'head': {'t': t, 'frame': self.frame, 'sword': s.name, 'side': s.side,
                            'valid': bool(p1 is not None and p2 is not None and not stale),
                            'source': source, 'base_seen': bool(pb), 'tip_seen': bool(pt),
                            'n_tags': (pb.n_tags if pb else 0) + (pt.n_tags if pt else 0),
                            'rms_px': round(max([p.rms_px for p in (pb, pt) if p] or [0.0]), 3),
                            'spine': [round(float(v), 5) for v in (tr.spine.v if tr.spine.v is not None else [0, 1, 0])],
                            'frame_id': W.name,
                            'filter': ('rigid' if self.rigid else 'points') if self.use_kalman else 'raw',
                            'kf': self._kf_terms(tr),
                            'ghost_age': None if ghost_age is None else round(ghost_age, 3),
                            'meas': tr.meas},
                   'p1': [round(float(v), 5) for v in (p1 if p1 is not None else z)],
                   'p2': [round(float(v), 5) for v in (p2 if p2 is not None else z)],
                   'v1': [round(float(v), 4) for v in (v1 if v1 is not None else z)],
                   'v2': [round(float(v), 4) for v in (v2 if v2 is not None else z)]}
            tr.last = msg
            msgs.append(msg)
        self.last_poses = poses
        self.last_points = self.points_message(t, d1, d2, poses) if self.points_enabled else None
        self.frame += 1
        if self._tprev is not None and t > self._tprev:
            self.fps = 0.9 * self.fps + 0.1 / (t - self._tprev) if self.fps else 1 / (t - self._tprev)
        self._tprev = t
        return msgs

    @staticmethod
    def _cube_meas(which, pr, Tw, used, rot_used):
        """A cube-pose measurement for display: where it says the cube is (world), its 1-sigma, and whether the
        filter used it (position) and its orientation."""
        return {'k': 'cube', 'body': which, 'mode': pr.mode, 'p': [round(float(v), 4) for v in Tw[:3, 3]],
                'z': [round(float(v), 4) for v in Tw[:3, 2]], 'sig_mm': round(MEAS_SIGMA[pr.mode] * 1000, 1),
                'sig_rot_deg': round(float(np.degrees(ROT_SIGMA[pr.mode])), 2), 'used': bool(used),
                'rot_used': bool(rot_used), 'n_tags': pr.n_tags, 'rms_px': round(pr.rms_px, 2)}

    def _kf_terms(self, tr):
        """Filter internals for display/logging: 1-sigma of each end (mm), innovation (Mahalanobis d2 of the last
        cube measurement; ~chi-square, large = surprising), and for the rigid filter the spin and its sigma."""
        if not self.use_kalman:
            return {}
        if self.rigid:
            rk = tr.rkf
            sg = rk.sigmas()
            if sg is None:
                return {}
            return {'sig1_mm': round(sg[0] * 1000, 1), 'sig2_mm': round(sg[1] * 1000, 1),
                    'sig_rot_deg': round(float(np.degrees(sg[2])), 2), 'w': [round(float(v), 3) for v in rk.w],
                    'sig_w': round(sg[3], 2), 'd2': None if rk.last_d2 is None else round(rk.last_d2, 2),
                    'rot_rejects': rk.rot_rejects, 'reanchors': rk.reanchors}
        s1, s2 = tr.kf1.sigma(), tr.kf2.sigma()
        d = [k.last_d2 for k in (tr.kf1, tr.kf2) if k.last_d2 is not None]
        return {'sig1_mm': None if s1 is None else round(s1 * 1000, 1), 'sig2_mm': None if s2 is None else round(s2 * 1000, 1),
                'd2': round(max(d), 2) if d else None}

    # ------------------------------------------------------------------
    def points_message(self, t, d1, d2, poses):
        """Raw 3D points for visualisation (world frame, metres), one datagram per frame:
          stereo  - corners of every known tag seen by BOTH eyes, triangulated (the measurement itself)
          fitted  - corners of every tracked body's tags where its fitted pose puts them (the model)
          T_world_cam1 - the camera pose, for drawing the camera / ROS TF"""
        W = self.world
        owner = {i: b.name for b in self.model.bodies() for i in b.ids}
        stereo = []
        if self.cal.stereo and d2:
            shared = sorted(i for i in set(d1) & set(d2) if i in owner)
            if shared:
                X = triangulate(self.cal, np.concatenate([d1[i] for i in shared]), np.concatenate([d2[i] for i in shared]))
                for k, i in enumerate(shared):
                    c = X[4 * k:4 * k + 4]
                    if np.all(c[:, 2] > 0):
                        stereo.append({'id': i, 'body': owner[i], 'xyz': [[round(float(v), 5) for v in W.apply(p)] for p in c]})
        fitted = []
        bodies = {b.name: b for b in self.model.bodies()}
        for name, pr in poses.items():
            b = bodies[name]
            for i in pr.ids:
                c = (pr.T[:3, :3] @ b.corners[i].T).T + pr.T[:3, 3]
                fitted.append({'id': i, 'body': name, 'xyz': [[round(float(v), 5) for v in W.apply(p)] for p in c]})
        return {'type': 'points', 't': t, 'frame': self.frame, 'frame_id': W.name,
                'T_world_cam1': W.T.round(6).tolist(), 'stereo': stereo, 'fitted': fitted}

    # ------------------------------------------------------------------
    def _shaft_line_update(self, tr, d1, d2, t):
        """RANSAC shaft line around the Kalman-predicted shaft in each eye -> plane constraint on both points."""
        from .lines import find_shaft_line
        s = tr.sword
        if self.rigid:
            P1, _, P2, _, _ = tr.rkf.state(t)
        else:
            P1, _ = tr.kf1.state(t)
            P2, _ = tr.kf2.state(t)
        Wi = np.linalg.inv(self.world.T)                     # world -> camera 1
        a_c = Wi[:3, :3] @ P1 + Wi[:3, 3]
        b_c = Wi[:3, :3] @ P2 + Wi[:3, 3]
        ax = b_c - a_c
        Lw = np.linalg.norm(ax)
        if Lw < 0.2:
            return False
        ax /= Lw
        # the bamboo between the cubes, trimmed away from the cubes and hands
        q0 = a_c + ax * (s.base_cube / 2 + 0.25 * (Lw - s.base_cube / 2 - s.tip_cube / 2))
        q1 = b_c - ax * (s.tip_cube / 2 + 0.05 * Lw)
        used = False
        eyes = [(0, d1, np.eye(4))] + ([(1, d2, self.cal.T21)] if self.cal.stereo and d2 is not None else [])
        for cam, dets, Tc in eyes:
            Q = (Tc[:3, :3] @ np.array([q0, q1]).T).T + Tc[:3, 3]
            if np.any(Q[:, 2] < 0.1):
                continue
            K, D = self.cal.K[cam], self.cal.D[cam]
            seg = cv2.projectPoints(Q, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
            res = find_shaft_line(getattr(dets, 'gray', None), seg, K, D)
            if res is None:
                continue
            self.last_lines.append((cam, res['draw']))
            # plane n_c . x_cam = 0 in this camera -> world: x_cam = R x_w + t  =>  (R^T n_c) . x_w + n_c . t = 0
            T_cam_world = Tc @ Wi
            n_c = res['plane']
            n_w = T_cam_world[:3, :3].T @ n_c
            d_w = float(n_c @ T_cam_world[:3, 3])
            sig = [max(0.004, Pc[2] * LINE_SIGMA_PX / K[0, 0]) * (1.5 if res['edges'] == 1 else 1.0) for Pc in Q]
            if self.rigid:
                # both ends of the axis; sigma at each end from the trimmed segment ends' depths
                ok = tr.rkf.update_plane(n_w, d_w, t, sig)
            else:
                ok = False
                for kf, sigma in ((tr.kf1, sig[0]), (tr.kf2, sig[1])):
                    ok |= kf.update_plane(n_w, d_w, t, sigma)
            used |= ok
            # for display: the measured plane around the predicted blade (both ends projected onto it)
            ends = [P - (n_w @ P + d_w) * n_w for P in (P1, P2)]
            cam_w = np.linalg.inv(T_cam_world)[:3, 3]
            tr.meas.append({'k': 'line', 'eye': cam, 'n': [round(float(v), 5) for v in n_w], 'd': round(d_w, 5),
                            'a': [round(float(v), 4) for v in ends[0]], 'b': [round(float(v), 4) for v in ends[1]],
                            'cam': [round(float(v), 4) for v in cam_w], 'sig_mm': [round(x * 1000, 1) for x in sig],
                            'edges': res['edges'], 'used': bool(ok)})
        return used

    @staticmethod
    def _rigid_length(tr, t):
        """With no cube measured, a line fixes the blade sideways only and the two point filters drift along it
        independently (the sword 'shrinks'). The sword is rigid: put the points back at the measured base-to-tip
        length about their midpoint, and give both the same velocity along the blade."""
        k1, k2 = tr.kf1, tr.kf2
        a, b = k1.x[:3].copy(), k2.x[:3].copy()
        u = b - a
        n = np.linalg.norm(u)
        if n < 1e-6:
            return
        u /= n
        mid, L = (a + b) / 2, tr.sword.length
        k1.x[:3], k2.x[:3] = mid - u * L / 2, mid + u * L / 2
        va, vb = k1.x[3:] @ u, k2.x[3:] @ u
        common = (va + vb) / 2
        k1.x[3:] += u * (common - va)
        k2.x[3:] += u * (common - vb)

    # ------------------------------------------------------------------
    def draw(self, f1, f2):
        """Annotated image(s): markers, each body's axes, the two sword points."""
        if self.maps is not None and self._uf[0] is not None:
            f1, f2 = self._uf                        # already straightened for detection
        elif self.view_maps is not None:             # straighten for display only
            f1 = cv2.remap(f1, *self.view_maps[0], cv2.INTER_LINEAR) if f1 is not None else None
            if f2 is not None and len(self.view_maps) > 1:
                f2 = cv2.remap(f2, *self.view_maps[1], cv2.INTER_LINEAR)
        out = []
        for cam, (img, dets) in enumerate(((f1, self.last_dets[0]), (f2, self.last_dets[1]))):
            if img is None or (cam == 1 and not self.cal.stereo):
                continue
            v = img.copy()
            if dets:
                cv2.aruco.drawDetectedMarkers(v, [c.reshape(1, 4, 2).astype(np.float32) for c in dets.values()],
                                              np.array([[i] for i in dets], np.int32))
            K, D = self.view_cal.K[cam], self.view_cal.D[cam]     # the lens model of the image being drawn on
            if self.view_maps is None:                               # shaft lines found this frame (raw-image pixels)
                for c, pts in self.last_lines:
                    if c == cam:
                        cv2.line(v, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), (0, 230, 255), 3)
            for name, pr in self.last_poses.items():
                T = pr.T if cam == 0 else self.cal.T21 @ pr.T
                rv = cv2.Rodrigues(T[:3, :3])[0]
                cv2.drawFrameAxes(v, K, D, rv, T[:3, 3], 0.04, 3)
            Wi = np.linalg.inv(self.world.T)
            for tr in self.tracks:
                if not tr.last or not tr.last['head']['valid']:
                    continue
                pts = np.array([tr.last['p1'], tr.last['p2']])
                pc = (Wi[:3, :3] @ pts.T).T + Wi[:3, 3]
                if cam == 1:
                    pc = (self.cal.R @ pc.T).T + self.cal.T
                if np.any(pc[:, 2] <= 0.05):
                    continue
                px = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
                a, b = (int(px[0][0]), int(px[0][1])), (int(px[1][0]), int(px[1][1]))
                col = (0, 200, 255) if tr.sword.side == 'left' else (255, 120, 0)
                cv2.line(v, a, b, col, 4)
                cv2.circle(v, a, 10, col, -1)
                cv2.circle(v, b, 10, (0, 0, 255), -1)
                cv2.putText(v, tr.sword.name, (a[0] + 12, a[1]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
            out.append(v)
        vis = np.hstack(out) if len(out) == 2 and out[0].shape[0] == out[1].shape[0] else out[0]
        txt = f'{self.fps:5.1f} fps  world: {self.world.name}{"" if self.world.locked else " (searching rig)"}'
        cv2.putText(vis, txt, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        return vis

    # ------------------------------------------------------------------
    def run(self, source, callback=None, frame_hook=None, max_frames=None, show=False, realtime_clock=True, raw_hook=None):
        """Process frames until the source ends. callback(msgs) gets every frame's sword messages;
        frame_hook(annotated_bgr) gets the drawn image (only computed if a hook or show is set);
        raw_hook(left, right, t) gets the raw frames (e.g. for a dense stereo cloud)."""
        n = 0
        try:
            while max_frames is None or n < max_frames:
                fr = source.read()
                if fr is None:
                    if source.live:
                        continue
                    break
                f1, f2, t = fr
                msgs = self.process(f1, f2, t)
                if callback:
                    callback(msgs)
                if raw_hook:
                    raw_hook(f1, f2, t)
                if frame_hook or show:
                    vis = self.draw(f1, f2)
                    if frame_hook:
                        frame_hook(vis)
                    if show:
                        s = 1600 / vis.shape[1]
                        cv2.imshow('shinai tracker', cv2.resize(vis, None, fx=s, fy=s))
                        if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                            break
                n += 1
        finally:
            source.close()
            if show:
                cv2.destroyAllWindows()
        return n
