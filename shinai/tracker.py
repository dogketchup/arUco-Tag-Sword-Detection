"""camera -> ArUco tags -> body poses -> world frame -> Kalman -> stream of sword poses.

    tracker = Tracker(Model(), Calibration('calibration/stereo.json'), world='auto')
    tracker.run(Source('sbs:auto', '3200x1200'), callback=lambda msgs: ...)   # or msgs = tracker.process(f1, f2, t)
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import accel
from .rigid_kf import GHOST_MAX, RigidBodyKF, skew
from .kalman import DirectionFilter, PointKF
from .pose import estimate, estimate_with_contours, make_detector, planar_candidates, triangulate

MEAS_SIGMA = {'stereo': 0.003, 'mono': 0.012, 'mono2': 0.012,     # metres, per pose source
              'stereo+contour': 0.004, 'mono+contour': 0.012, 'mono2+contour': 0.012,
              'contour': 0.02}                                      # outlines only (no tag decoded): trusted least
LINE_MAX_AGE = 0.6                                                  # s: shaft lines only continue a track this fresh
LINE_SIGMA_PX = 2.0                                                 # shaft-line plane noise, in pixels at the point's depth
CONTOUR_MAX_AGE = 0.25                                              # s: outlines only continue a track this fresh
ROT_SIGMA = {'stereo': np.radians(1.0), 'mono': np.radians(2.5), 'mono2': np.radians(2.5),   # cube orientation noise
             'stereo+contour': np.radians(1.5), 'mono+contour': np.radians(3.0), 'mono2+contour': np.radians(3.0),
             'contour': np.radians(6.0)}
# Detection-based measurement noise (noise='adaptive'): each cube pose gets its own covariance from how it was seen.
#   sideways  sigma_lat = k * Z * s_px / f                      (one pixel at distance Z)
#   depth     mono:   Z^2 * s_px / (f * span)                   (depth from the cube's apparent size)
#             stereo: 1/sig^2 = 1/(Z^2 s_px / (f B))^2 + 1/mono^2   (disparity over the baseline B, plus size)
#   R = k^2 [ lat^2 I + (depth^2 - lat^2) l l^T ]               (an ellipsoid stretched along the line of sight l)
#   orientation sigma_th = k_rot * s_px * Z / (f * span)
# s_px = max(PX_FLOOR, reprojection rms of the fit) / sqrt(tags in the fit / 2) (more tags = better averaged).
# k per family (stereo / mono / contour-assisted / contour-only) was tuned so that the normalised innovation squared
# (NIS) of the cube positions averages ~3 (= chi-square(3): a consistent filter) on real footage - see
# analysis/tune_noise.py and docs/RIGID_BODY_FILTER.md (1.4b).
PX_FLOOR = 0.5
# ROI re-detection (roi=True): cubes not decoded in an eye are searched again in a crop around their PREDICTED
# position, upscaled so the cube spans ~ROI_TARGET_PX - small far-away tags then pass the detector's size /
# threshold steps. Only tags of that cube, not already found, are added.
ROI_TARGET_PX = 160.0
ROI_MAX_SCALE = 4.0
ROI_MAX_AGE = 0.5                                                   # s: only while the last measurement is this recent
TEX_MAX_AGE = 2.0       # s since the last decoded cube for texture search (the prediction must still be near)
TEX_EXTEND = 1.0        # s: texture updates keep the track 'measured' at most this long after the last decode
TEX_SIGMA_PX = 40.0     # px: texture centroid vs cube centre (median 33 px where decoded) - a weak measurement
MIN_HILT_DEPTH = 0.40   # m: the hilt (in the fencer's hands) is never closer to the camera than this
HAND_REACH = 1.20       # m: ... nor further than this from where the base cube was last seen (within HAND_MAX_AGE)
HAND_MAX_AGE = 20.0     # s
CONT_MAX_AGE = 0.3      # s: continuity's reference pose must be this fresh (the browser uses the same)
HAND_FRESH = 3.0        # s: base cube seen this recently -> of the plausible mirror poses, the hilt nearest it wins
ROI_SIGMAS = 3.0                                                    # window covers the prediction's 3-sigma ellipse
ROI_MAX_HALF_PX = 400.0                                             # px, cap on the half window (cost / false hits)
ROI_DEPTH_SIGMAS = 2.0                                              # zoom for the far end Z + 2 sigma_Z of the prediction
ROI_BUDGET_PX = 1100.0 * 1100.0                                     # max pixels of an upscaled crop (bounded cost; tuned)
SHAFT_RADIUS = 0.015                                                # m, bamboo shaft (for the blur profile width)
BLUR_W0_PX = 2.5                                                    # px, a sharp edge's equivalent width
BLUR_SIGMA_FLOOR = 0.15                                             # m/s, model error of a blur velocity
NOISE_K = {'stereo': 1.0, 'mono': 1.0, 'contour+': 1.0, 'contour': 1.0}
ROT_K = {'stereo': 1.0, 'mono': 1.0, 'contour+': 1.0, 'contour': 1.0}
MIN_SIG_P = 0.001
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
        self.hand = None                             # (world position, t) of the hilt where the BASE cube was last seen
        self.mirror_fixed = 0                        # tip poses swapped for their plausible mirror solution
        self.mirror_dropped = 0                      # tip poses dropped: neither mirror solution is plausible
        self.t_base = self.t_tip = -1e9
        self.last = None
        self.raw = {}                                # Kalman off: last raw positions {1: (t, p), 2: (t, p)}


class Tracker:
    def __init__(self, model, cal, world='camera', world_save=None, q=200.0, max_err_px=4.0, contours=True,
                 undistort=None, undistort_detect=False, use_kalman=True, shaft_lines=False, rigid=False,
                 noise='adaptive', blur=False, exposure_ms=None, roi=False, texture=False, continuity=False):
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
        self._undistort, self._undistort_detect, self._q = undistort, undistort_detect, q
        self._check_size = True                     # check the image size against the calibration on the next frame
        self._uf = (None, None)
        self.detect = make_detector(model.dictionary)
        self.world = WorldFrame(world, world_save)
        self.tracks = [SwordTrack(s, q) for s in model.swords]
        self.max_err_px = max_err_px
        # pose-source toggles (can be flipped while running, e.g. from the web UI):
        self.use_kalman = use_kalman                # fuse with the Kalman filter (off: raw per-frame poses)
        self.contours = contours                    # undecoded tag outlines (box contours) continue a track
        self.shaft_lines = shaft_lines              # RANSAC shaft-line matching continues a track sideways
        self.continuity = continuity                # one-eye flip fix (pose.estimate cont_T), opt-in
        self.rigid = rigid                          # rigid-body filter (pose + twist) instead of two point filters
        self.noise = noise                          # 'adaptive' (per-detection covariance) or 'fixed' (per-mode table)
        for tr_ in self.tracks:                     # adaptive process noise goes with adaptive measurement noise
            tr_.rkf.adaptive_q = noise == 'adaptive'
        # motion blur -> velocity (rigid filter): blur length / exposure time. exposure_ms None = estimate it from
        # frames where the tags track and the velocity is known (median of L Z / (f |v|))
        self.blur = blur
        self.roi = roi
        self.texture = texture          # undecoded cubes found by their black/white texture -> bearing updates
        self.roi_added = 0                          # tags found by ROI re-detection (total)
        self.last_roi = []                          # this frame's ROI windows, for drawing
        self.exposure_ms = exposure_ms
        self._exp_samples = []
        self.exposure_est_ms = None
        self.last_lines = []                        # [(cam, 2x2 px endpoints)] for drawing
        self.frame = 0
        self._pool = ThreadPoolExecutor(1)          # detect eye 2 while eye 1 runs (OpenCV releases the GIL)
        self.last_dets = ({}, {})
        self.last_poses = {}
        self.last_points = None
        self.points_enabled = True
        self.fps = 0.0
        self._tprev = None
        self._rows = []                  # rectified row offsets of tag corners seen by both eyes (calibration check)
        self.calib_warning = None
        self.sim_active = False                     # frames come from the simulated demo (shinai/sim.py)

    # ------------------------------------------------------------------
    def check_size(self, f1):
        h, w = f1.shape[:2]
        cw, ch = self.cal.size[0]
        s = w / cw
        if (w, h) != (cw, ch) and s < 1 and abs(h / ch - s) < 1e-6 and self.maps is None:
            # same aspect, smaller: a binned high-fps mode (1600x600 @120 fps of the 3200x1200 camera)
            print(f'[tracker] image {w}x{h} per eye = calibrated {cw}x{ch} x{s:g}: scaling the calibration '
                  f'(higher fps, but tags have {s:g}x the pixels - far tags decode less)', file=sys.stderr)
            self.cal = self.raw_cal = self.cal.scaled(s)
            if self.view_maps is not None:
                self.view_cal, self.view_maps = self.cal.undistorted(self.view_cal.undistort_alpha)
            return
        if (w, h) != (cw, ch):
            raise SystemExit(f'camera image is {w}x{h} per eye but {self.cal.path} was calibrated at {cw}x{ch}: '
                             f'capture at the calibrated size (sbs: --size {2 * cw}x{ch}) or recalibrate at this size')

    def set_calibration(self, cal):
        """Swap in a new camera calibration while running (web UI Calibration tab). The sword filters restart (their
        state was in the old camera geometry) and a rig-based world frame is searched again (a new calibration moves
        the camera frame; the installer moved world.json aside)."""
        self.raw_cal = cal
        self.maps, self.view_maps, self.view_cal = None, None, cal
        if self._undistort is not None:
            ucal, umaps = cal.undistorted(self._undistort)
            self.view_maps, self.view_cal = umaps, ucal
            if self._undistort_detect:
                cal, self.maps = ucal, umaps
        self.cal = cal
        self._uf = (None, None)
        self._check_size = True
        if self.world.auto or self.world.save_path and self.world.name not in ('camera_upright', 'camera1'):
            self.world = WorldFrame('auto', self.world.save_path, self.world.n_lock)
        self.tracks = [SwordTrack(s, self._q) for s in self.model.swords]
        for tr_ in self.tracks:
            tr_.rkf.adaptive_q = self.noise == 'adaptive'
        self.last_dets, self.last_poses, self.last_points = ({}, {}), {}, None
        self._exp_samples, self.exposure_est_ms = [], None

    def _check_calibration(self, d1, d2, need=400, max_rows_px=3.0):
        """Do the two eyes agree with the calibration? The same tag corner must land on the same rectified row in
        both eyes. Two units of the 3D USB Camera share one USB id, and a calibration from the other unit (or a
        knocked camera) gives tags triangulated 1.5-3.5x their size while every eye on its own still fits:
        measured 7-9 px row offsets then, ~1 px with the right calibration. Checked once on the first `need`
        corners; the warning is printed and kept in self.calib_warning ('' = OK)."""
        c = self.cal
        for i in set(d1) & set(d2):
            a = cv2.undistortPoints(d1[i].reshape(-1, 1, 2), c.K[0], c.D[0], R=c.R1, P=c.P1).reshape(-1, 2)
            b = cv2.undistortPoints(d2[i].reshape(-1, 1, 2), c.K[1], c.D[1], R=c.R2, P=c.P2).reshape(-1, 2)
            self._rows.extend(b[:, 1] - a[:, 1])
        if len(self._rows) < need:
            return
        med = float(np.median(self._rows))
        if abs(med) * 1600 / c.size[0][0] > max_rows_px:      # in full-size (1600 px wide eye) pixels
            self.calib_warning = (f'{c.path} does not fit this camera: tag corners sit {med:+.1f} px apart '
                                  'between the eyes (~1 px when it fits). Another camera unit, or it moved: stereo '
                                  'depth is wrong. Check: make check-calib VIDEO=<a recording>; refit: '
                                  'python calibration/selfcal_stereo.py')
            print('[tracker] WARNING: ' + self.calib_warning, file=sys.stderr)
        else:
            self.calib_warning = ''
        self._rows = []

    def process(self, f1, f2, t):
        if self._check_size:
            self._check_size = False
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
        if d2 and self.calib_warning is None:
            self._check_calibration(d1, d2)
        self.last_roi = []
        roi_new = self._roi_redetect(d1, d2, t) if self.roi else {}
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
            # continuity (opt-in, prompt 263): one-eye flips resolved toward a pose at most CONT_MAX_AGE old
            cb = tr.prev_base if self.continuity and t - tr.t_base <= CONT_MAX_AGE else None
            ct = tr.prev_tip if self.continuity and t - tr.t_tip <= CONT_MAX_AGE else None
            pb = estimate_with_contours(s.base, d1, d2, self.cal, tr.prev_base, self.max_err_px, use_contours=fresh_b,
                                        cont_T=cb)
            pt = estimate_with_contours(s.tip, d1, d2, self.cal, tr.prev_tip, self.max_err_px, use_contours=fresh_t,
                                        cont_T=ct)
            if pt and not pb:
                pt = self._unmirror_tip(tr, pt, d1, d2, t)
            if pb:
                tr.prev_base, tr.t_base = pb.T, t
                poses[s.base.name] = pb
                tr.hand = (self.world.apply(pb.T[:3, 3]), t)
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
                        nz = self._meas_noise(pr, s.base_cube if which == 'base' else s.tip_cube)
                        ok = rk.update_cube(Tw, T_sc, t, nz['sig_p'], nz['sig_th'], use_rot=rot, Rp=nz['R'],
                                            trusted=pr.mode.startswith('stereo'))
                        tr.meas.append(self._cube_meas(which, pr, Tw, ok, rk.last_rot_used, nz, rk.last_nis_p))
                        tr.meas[-1]['nis_r'] = None if rk.last_nis_r is None else round(rk.last_nis_r, 2)
                if (self.shaft_lines and not (pb and pt) and rk.ok
                        and t - max(tr.t_base, tr.t_tip) <= LINE_MAX_AGE):
                    line_used = self._shaft_line_update(tr, d1, d2, t)
                if self.blur and rk.ok and t - max(tr.t_base, tr.t_tip) <= LINE_MAX_AGE:
                    self._blur_update(tr, d1, d2, t, measured=bool(pb or pt))
                tex_used = 0
                # gap filler only: in a frame where a cube DID decode, a 40 px texture bearing on the other cube just
                # adds noise (benchmark 3906ff2: jumps 0.53 -> 1.00 / 100 frames with texture on every frame)
                if self.texture and rk.ok and not (pb or pt) and t - max(tr.t_base, tr.t_tip) <= TEX_MAX_AGE:
                    tex_used = self._texture_update(tr, f1, f2, t, base=not pb, tip=not pt)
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
                    source = (pb or pt).mode + ('+line' if line_used else '') + ('+tex' if tex_used else '')
                else:
                    source = (('line' if line_used else 'tex' if tex_used else 'predicted') if not stale else
                              ('ghost' if ghost_age is not None else 'lost'))
            else:
                spine = None
                m1 = m2 = None                                   # this frame's measured points (world), for Kalman-off
                if pb:
                    m1 = W.apply(pb.T[:3, 3])
                    nz = self._meas_noise(pb, s.base_cube)
                    ok = tr.kf1.update(m1, t, nz['R'])
                    tr.meas.append(self._cube_meas('base', pb, W.T @ pb.T, ok, False, nz, tr.kf1.last_d2))
                    spine = W.apply_dir(pb.T[:3, 1])
                    if not pt:
                        m2 = W.apply((pb.T @ s.T_base_tip)[:3, 3])
                        tr.kf2.update(m2, t, EXTRAP_SIGMA)
                if pt:
                    m2 = W.apply(pt.T[:3, 3])
                    nz = self._meas_noise(pt, s.tip_cube)
                    ok = tr.kf2.update(m2, t, nz['R'])
                    tr.meas.append(self._cube_meas('tip', pt, W.T @ pt.T, ok, False, nz, tr.kf2.last_d2))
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
                            'mirror': {'fixed': tr.mirror_fixed, 'dropped': tr.mirror_dropped},
                            'filter': ('rigid' if self.rigid else 'points') if self.use_kalman else 'raw',
                            'kf': self._kf_terms(tr),
                            'ghost_age': None if ghost_age is None else round(ghost_age, 3),
                            'flags': self.flags(),
                            'roi_tags': roi_new.get(s.name, 0),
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

    @classmethod
    def from_flags(cls, model, cal, flags, **kw):
        """A tracker set up the way the native pipeline (python -m shinai track / make up) was when it wrote these
        flags (head.flags of every message, = Tracker.flags(); SVM captures keep them as meta tracker_flags).
        Missing flags take the make-up defaults (rigid, ROI, shaft lines on; texture off). kw: world=..., q=... etc."""
        f = flags or {}
        rigid = f.get('rigid', True)
        blur = bool(f.get('blur', False)) and rigid
        tr = cls(model, cal, use_kalman=f.get('kalman', True), rigid=rigid, contours=f.get('contours', True),
                 shaft_lines=f.get('shaft_lines', True), roi=f.get('roi', True), noise=f.get('noise', 'adaptive'),
                 blur=blur, exposure_ms=f.get('exposure_ms') if blur else None, texture=f.get('texture', False), **kw)
        if f.get('opencl'):
            try:
                accel.set_opencl(True)
            except ValueError as e:                 # same poses either way: OpenCL only moves where detection runs
                print(f'[accel] OpenCL requested by the flags but unavailable ({e}): detecting on the CPU')
        return tr

    def place(self, x, y, z, yaw_deg):
        """FPV --place: put this (moving) camera's upright frame into a shared world (metres, yaw about z)."""
        c, sn = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        P = np.array([[c, -sn, 0, x], [sn, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])
        self.world.T = P @ self.world.T
        self.world.name = f'{self.world.name}@place({x:g},{y:g},{z:g},{yaw_deg:g})'

    def flags(self):
        """Every pose-source / filter switch, as sent in each message (head.flags) - for benchmarking."""
        return {'kalman': self.use_kalman, 'rigid': self.rigid, 'noise': self.noise, 'contours': self.contours,
                'shaft_lines': self.shaft_lines, 'blur': self.blur, 'roi': self.roi, 'texture': self.texture, 'opencl': accel.opencl_on(),
                'sim': self.sim_active,
                'exposure_ms': self.exposure_ms if self.exposure_ms else
                (None if self.exposure_est_ms is None else round(self.exposure_est_ms, 2))}

    def _predicted_cubes(self, tr, t):
        """The Kalman PREDICT step for the ROI search: predicted base / tip cube centres in camera-1 coordinates at
        time t with their 3x3 position covariance (camera-1 axes): {'base': (X, C), 'tip': (X, C)}. From the rigid
        filter (tip covariance through the lever arm), the point filters, or - Kalman off - the last measured poses
        with a nominal 5 cm sigma; {} if nothing recent enough."""
        if t - max(tr.t_base, tr.t_tip) > ROI_MAX_AGE:
            return {}
        Wi = np.linalg.inv(self.world.T)
        Rc = Wi[:3, :3]
        cam = lambda P: Rc @ P + Wi[:3, 3]                   # noqa: E731
        rot = lambda C: Rc @ C @ Rc.T                        # noqa: E731
        if self.use_kalman and self.rigid and tr.rkf.ok:
            rk = copy.deepcopy(tr.rkf)                       # predict a copy to time t (the filter itself is untouched)
            rk.predict(t)
            p1, _, p2, _, _ = rk.state(t)
            a = rk.R @ rk.T_tip[:3, 3]
            J = np.zeros((3, 12))
            J[:, 0:3] = np.eye(3)
            J[:, 3:6] = -skew(a)                             # tip = p + R a: orientation error moves it by the lever arm
            return {'base': (cam(p1), rot(rk.P[0:3, 0:3])), 'tip': (cam(p2), rot(J @ rk.P @ J.T))}
        if self.use_kalman and tr.kf1.ok and tr.kf2.ok:
            out = {}
            for k, kf in (('base', tr.kf1), ('tip', tr.kf2)):
                kc = copy.deepcopy(kf)
                kc.predict(t)
                out[k] = (cam(kc.x[:3]), rot(kc.P[:3, :3]))
            return out
        out = {}
        if tr.prev_base is not None:
            out['base'] = (tr.prev_base[:3, 3], np.eye(3) * 0.05 ** 2)
        if tr.prev_tip is not None:
            out['tip'] = (tr.prev_tip[:3, 3], np.eye(3) * 0.05 ** 2)
        return out

    @staticmethod
    def _image_covariance(Xe, C, K):
        """Project a 3-D position covariance to the image: pinhole Jacobian J = [[fx/Z, 0, -fx X/Z^2],
        [0, fy/Z, -fy Y/Z^2]], Sigma_img = J C J^T (2x2, px^2); also sigma along the line of sight (m)."""
        X, Y, Z = Xe
        J = np.array([[K[0, 0] / Z, 0, -K[0, 0] * X / Z ** 2], [0, K[1, 1] / Z, -K[1, 1] * Y / Z ** 2]])
        los = Xe / np.linalg.norm(Xe)
        return J @ C @ J.T, float(np.sqrt(max(los @ C @ los, 0.0)))

    def _roi_redetect(self, d1, d2, t):
        """Search again for cubes that were not decoded, in an upscaled crop around their predicted position. Adds the
        found tags to d1 / d2 (full-image pixel coordinates). Returns {sword: tags added}."""
        added = {}
        eyes = [(0, d1, None)] + ([(1, d2, self.cal.T21)] if self.cal.stereo and d2 else [])
        for tr in self.tracks:
            s = tr.sword
            pred = self._predicted_cubes(tr, t)
            for which, (X, C) in pred.items():
                body = s.base if which == 'base' else s.tip
                span = s.base_cube if which == 'base' else s.tip_cube
                for e, dets, T21 in eyes:
                    gray = getattr(dets, 'gray', None)
                    if gray is None or body.ids & set(dets):          # missing image, or already decoded
                        continue
                    Xe = X if T21 is None else T21[:3, :3] @ X + T21[:3, 3]
                    Ce = C if T21 is None else T21[:3, :3] @ C @ T21[:3, :3].T
                    if Xe[2] < 0.15:
                        continue
                    K, D = self.cal.K[e], self.cal.D[e]
                    uv = cv2.projectPoints(Xe.reshape(1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(2)
                    S_img, sig_z = self._image_covariance(Xe, Ce, K)
                    # zoom for the FAR end of the predicted depth range: the smallest plausible cube still gets
                    # ~ROI_TARGET_PX (an uncertain depth -> more zoom, not less)
                    z_far = float(Xe[2]) + ROI_DEPTH_SIGMAS * sig_z
                    cube_px = float(K[0, 0]) * span / float(Xe[2])
                    cube_far = float(K[0, 0]) * span / z_far
                    scale = min(ROI_MAX_SCALE, ROI_TARGET_PX / max(cube_far, 1.0))
                    if scale < 1.5:                                  # already big: upscaling would not help
                        continue
                    # focus region: the cube plus the predicted 3-sigma ELLIPSE (bounding box: 3 sqrt(Sigma_xx),
                    # 3 sqrt(Sigma_yy)) - long along the direction the filter is unsure about, tight across it
                    hx = min(max(0.8 * cube_px + ROI_SIGMAS * np.sqrt(S_img[0, 0]), 1.6 * cube_px, 40.0), ROI_MAX_HALF_PX)
                    hy = min(max(0.8 * cube_px + ROI_SIGMAS * np.sqrt(S_img[1, 1]), 1.6 * cube_px, 40.0), ROI_MAX_HALF_PX)
                    h, w = gray.shape[:2]
                    x0, y0 = int(max(0, uv[0] - hx)), int(max(0, uv[1] - hy))
                    x1, y1 = int(min(w, uv[0] + hx)), int(min(h, uv[1] + hy))
                    if x1 - x0 < 16 or y1 - y0 < 16:
                        continue
                    # pixel budget: a confident prediction (small window) gets the full zoom, an unsure one (big
                    # window) less, so the upscaled crop - the cost - stays bounded
                    scale = min(scale, np.sqrt(ROI_BUDGET_PX / ((x1 - x0) * (y1 - y0))))
                    if scale < 1.2:
                        continue
                    crop = cv2.resize(gray[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    found = self.detect(crop)
                    got = []
                    for i, c in found.items():
                        if i in body.ids and i not in dets:
                            # cv2.resize aligns pixel CENTRES: crop pixel x' <-> image x = (x' + 0.5) / s - 0.5 + x0
                            dets[i] = (c + 0.5) / scale - 0.5 + np.array([x0, y0], float)
                            added[s.name] = added.get(s.name, 0) + 1
                            self.roi_added += 1
                            got.append(i)
                    self.last_roi.append({'eye': e, 'box': (x0, y0, x1, y1), 'scale': round(scale, 2), 'found': got,
                                          'sword': s.name, 'cube': which, 'centre': uv.tolist(),
                                          'cov_px': S_img.tolist(), 'z': float(Xe[2]), 'sig_z': sig_z})
        return added

    def set_noise(self, noise):
        self.noise = noise
        for tr_ in self.tracks:
            tr_.rkf.adaptive_q = noise == 'adaptive'

    def _blur_update(self, tr, d1, d2, t, measured):
        """Motion blur across the shaft -> sideways velocity of two blade points (rigid filter). The blur length L
        (px) over the exposure is the image speed; times Z / f it is metres per second along the shaft-line plane's
        normal. Direction (blur is symmetric) from the filter's prediction; skipped when that is ambiguous."""
        from .lines import find_shaft_line, measure_blur
        s, rk = tr.sword, tr.rkf
        P1, _, P2, _, _ = rk.state(t)
        Wi = np.linalg.inv(self.world.T)
        a_c, b_c = Wi[:3, :3] @ P1 + Wi[:3, 3], Wi[:3, :3] @ P2 + Wi[:3, 3]
        ax = b_c - a_c
        Lw = float(np.linalg.norm(ax))
        if Lw < 0.2:
            return False
        ax /= Lw
        r0 = s.base_cube / 2 + 0.25 * (Lw - s.base_cube / 2 - s.tip_cube / 2)       # same trimmed shaft as the lines
        r1 = Lw - s.tip_cube / 2 - 0.05 * Lw
        q0, q1 = a_c + ax * r0, a_c + ax * r1                                       # camera-1 coordinates
        used = False
        eyes = [(0, d1, np.eye(4))] + ([(1, d2, self.cal.T21)] if self.cal.stereo and d2 is not None else [])
        for cam, dets, Tc in eyes:
            Q = (Tc[:3, :3] @ np.array([q0, q1]).T).T + Tc[:3, 3]
            if np.any(Q[:, 2] < 0.1):
                continue
            K, D = self.cal.K[cam], self.cal.D[cam]
            f = float(K[0, 0])
            seg = cv2.projectPoints(Q, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
            gray = getattr(dets, 'gray', None)
            res = find_shaft_line(gray, seg, K, D)
            # a heavily blurred shaft has no crisp edges for the line finder: then profile across the PREDICTED
            # shaft, and take the direction from the predicted plane through the camera and both ends
            draw = res['draw'] if res is not None else seg
            plane = res['plane'] if res is not None else np.cross(Q[0], Q[1]) / np.linalg.norm(np.cross(Q[0], Q[1]))
            bl = measure_blur(gray, draw, f * SHAFT_RADIUS / float(np.mean(Q[:, 2])), w0_px=BLUR_W0_PX)
            if bl is None:
                continue
            A = np.c_[np.ones_like(bl['s']), bl['s']]
            coef, *_ = np.linalg.lstsq(A, bl['L'], rcond=None)            # L(s) = a + b s: rigid-body rotation
            sig_L = float(np.std(bl['L'] - A @ coef) / np.sqrt(len(bl['s'])) + 1.0)
            n_w = (Tc @ Wi)[:3, :3].T @ plane                            # plane normal, world
            for sf in (0.2, 0.8):
                Lpx = float(max(coef[0] + coef[1] * sf, 0.0))
                Z = float(Q[0, 2] + (Q[1, 2] - Q[0, 2]) * sf)
                s_m = r0 + (r1 - r0) * sf
                h_pred = rk.point_velocity(s_m, n_w)
                # exposure: known, or learnt from frames where the cubes were measured and the point clearly moves
                if measured and abs(h_pred) > 0.8 and Lpx > 3 and not self.exposure_ms:
                    self._exp_samples = (self._exp_samples + [Lpx * Z / (f * abs(h_pred))])[-60:]
                    if len(self._exp_samples) >= 8:
                        self.exposure_est_ms = float(np.clip(np.median(self._exp_samples) * 1000, 0.5, 40))
                exp_ms = self.exposure_ms or self.exposure_est_ms
                if not exp_ms:
                    continue
                vmag = Lpx * Z / (f * exp_ms / 1000)
                sig = sig_L * Z / (f * exp_ms / 1000) + BLUR_SIGMA_FLOOR
                if vmag > 0.5 and abs(h_pred) < 0.3 * vmag:              # fast but the direction is unknown: skip
                    continue
                v_meas = vmag * (1.0 if h_pred >= 0 else -1.0)
                ok = rk.update_velocity(n_w, s_m, v_meas, sig, t)
                used |= ok
                Pw = self.world.apply(q0 + (q1 - q0) * sf)
                tr.meas.append({'k': 'blur', 'eye': cam, 'p': [round(float(v), 4) for v in Pw],
                                'n': [round(float(v), 5) for v in n_w], 'v': round(v_meas, 3), 'sig': round(sig, 3),
                                'L_px': round(Lpx, 1), 'exp_ms': round(exp_ms, 2), 'used': bool(ok),
                                'regime': bl['regime'], 'line_found': res is not None})
        return used

    @staticmethod
    def _family(mode):
        return 'contour' if mode == 'contour' else 'contour+' if 'contour' in mode else \
            'stereo' if mode.startswith('stereo') else 'mono'

    def _meas_noise(self, pr, span):
        """Measurement covariance for one cube pose (see the NOISE_K comment). Returns dict with R (3x3, world),
        sig_p (RMS 1-sigma), sig_th, and the parts for display: sig_lat, sig_depth, los (world line of sight)."""
        fam = self._family(pr.mode)
        Rw = self.world.T[:3, :3]
        t = pr.T[:3, 3]
        Z = float(np.linalg.norm(t))
        los = Rw @ (t / max(Z, 1e-6))
        if self.noise == 'fixed':
            sp = MEAS_SIGMA[pr.mode]
            return {'R': np.eye(3) * sp * sp, 'sig_p': sp, 'sig_th': ROT_SIGMA[pr.mode], 'sig_lat': sp, 'sig_depth': sp,
                    'los': los, 'family': fam}
        f = float(self.cal.K[0][0, 0])
        spx = max(PX_FLOOR, float(pr.rms_px)) / np.sqrt(max(pr.n_tags, 1) / 2.0)
        spx = max(spx, 0.25)
        lat = Z * spx / f
        dep = Z * Z * spx / (f * span)                                # depth from the cube's apparent size
        if pr.mode.startswith('stereo') and self.cal.baseline > 0:
            ds = Z * Z * spx / (f * self.cal.baseline)                # depth from disparity
            dep = 1.0 / np.sqrt(1.0 / ds ** 2 + 1.0 / dep ** 2)
        k = NOISE_K[fam]
        lat, dep = max(k * lat, MIN_SIG_P), max(k * dep, MIN_SIG_P)
        R = lat * lat * np.eye(3) + (dep * dep - lat * lat) * np.outer(los, los)
        sth = float(np.clip(ROT_K[fam] * spx * Z / (f * span), np.radians(0.3), np.radians(20)))
        return {'R': R, 'sig_p': float(np.sqrt(np.trace(R) / 3)), 'sig_th': sth, 'sig_lat': lat, 'sig_depth': dep,
                'los': los, 'family': fam}

    def _texture_update(self, tr, f1, f2, t, base=True, tip=True):
        """Undecoded cubes, found by their black-and-white texture near the prediction (shinai/texture.py), as
        single-eye bearing updates of the rigid filter (each eye separately: stereo triangulation of two texture
        centroids is useless - 1 px of disagreement is ~4 cm of depth at 1.5 m with this baseline). They keep the
        track fresh for at most TEX_EXTEND s after the last decoded cube, so texture alone never tracks for long.
        Returns the number of updates used."""
        from .texture import find_texture
        rk = tr.rkf
        Wi = np.linalg.inv(self.world.T)                     # world -> camera 1
        cams = [(f1, Wi, 0)]
        if f2 is not None and self.cal.stereo:
            cams.append((f2, self.cal.T21 @ Wi, 1))
        fresh = t - max(tr.t_base, tr.t_tip) <= TEX_EXTEND
        used = 0
        for which, want, t_c in (('base', base, np.zeros(3)), ('tip', tip, tr.sword.T_base_tip[:3, 3])):
            if not want:
                continue
            for img, Tcw, eye in cams:
                rk.predict(t)
                Xw = rk.p + rk.R @ t_c
                Xc = Tcw[:3, :3] @ Xw + Tcw[:3, 3]
                if Xc[2] < 0.15:
                    continue
                K, D = self.cal.K[eye], self.cal.D[eye]
                uv = cv2.projectPoints(Xc.reshape(1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(2)
                size_px = K[0, 0] * (0.060 if which == 'base' else 0.043) / Xc[2]
                c = find_texture(img, uv, size_px)
                if c is None:
                    continue
                xn = cv2.undistortPoints(c.reshape(1, 1, 2), K, D).reshape(2)
                if rk.update_bearing(xn, Tcw, t_c, TEX_SIGMA_PX / K[0, 0], t, fresh=fresh):
                    used += 1
                    tr.meas.append({'k': 'texture', 'cube': which, 'eye': eye, 'uv': [round(float(v), 1) for v in c]})
        return used

    def _unmirror_tip(self, tr, pt, d1, d2, t):
        """Only the tip cube seen, by one eye, on one face (blade pointing at the camera: Langort, Pflug, Ochs):
        the hilt is extrapolated along that cube's orientation, and the MIRROR pose of the face (planar ambiguity)
        puts it in front of the fencer, next to the lens. Of the poses that fit, keep one whose hilt is physically
        possible: at least MIN_HILT_DEPTH from the camera and, if the base cube was seen in the last HAND_MAX_AGE s,
        within HAND_REACH of where it was. The current pose wins if it qualifies; if none does, drop the measurement."""
        cands = planar_candidates(tr.sword.tip, pt, d1, d2, self.cal)
        if len(cands) < 2 and not self.hilt_ok(tr, pt.T, t):
            tr.mirror_dropped += 1
            return None
        Tbi = np.linalg.inv(tr.sword.T_base_tip)
        ok = [k for k, (rms, T) in enumerate(cands) if self.hilt_ok(tr, T @ Tbi, t, is_hilt=True)]
        if not ok:
            tr.mirror_dropped += 1
            return None
        k = ok[0]                                    # the current pose (nearest the track) if it qualifies
        if len(ok) > 1 and tr.hand is not None and t - tr.hand[1] <= HAND_FRESH:
            # the hilt cube was seen moments ago: the hands can't have gone far - nearest hilt wins
            k = min(ok, key=lambda j: np.linalg.norm(self.world.apply((cands[j][1] @ Tbi)[:3, 3]) - tr.hand[0]))
        if k:
            pt.T, pt.rms_px = cands[k][1], cands[k][0]
            tr.mirror_fixed += 1
        return pt

    def hilt_ok(self, tr, T, t, is_hilt=False):
        """Is a hilt (base cube) pose T (camera 1) physically possible? T may be the tip pose (is_hilt=False)."""
        Tb = T if is_hilt else T @ np.linalg.inv(tr.sword.T_base_tip)
        if Tb[2, 3] < getattr(tr.sword, 'min_hilt_depth', MIN_HILT_DEPTH) and '@place' not in self.world.name:   # a WORN camera (FPV) can be that close
            return False
        if tr.hand is not None and t - tr.hand[1] <= HAND_MAX_AGE:
            return bool(np.linalg.norm(self.world.apply(Tb[:3, 3]) - tr.hand[0]) <= HAND_REACH)
        return True

    @staticmethod
    def _cube_meas(which, pr, Tw, used, rot_used, nz, nis=None):
        """A cube-pose measurement for display/tuning: where it says the cube is (world), its uncertainty (sideways,
        along the line of sight), whether the filter used it (position) and its orientation, and its NIS."""
        r = lambda v: [round(float(x), 4) for x in v]
        return {'k': 'cube', 'body': which, 'mode': pr.mode, 'family': nz['family'], 'p': r(Tw[:3, 3]), 'z': r(Tw[:3, 2]),
                'sig_mm': round(nz['sig_p'] * 1000, 1), 'sig_lat_mm': round(nz['sig_lat'] * 1000, 1),
                'sig_depth_mm': round(nz['sig_depth'] * 1000, 1), 'los': r(nz['los']),
                'sig_rot_deg': round(float(np.degrees(nz['sig_th'])), 2), 'used': bool(used),
                'rot_used': bool(rot_used), 'n_tags': pr.n_tags, 'rms_px': round(pr.rms_px, 2),
                'dist_m': round(float(np.linalg.norm(pr.T[:3, 3])), 3), 'nis': None if nis is None else round(nis, 2)}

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
                    'rot_rejects': rk.rot_rejects, 'reanchors': rk.reanchors, 'q_scale': round(rk.q_scale, 3),
                    'maneuvers': rk.maneuvers}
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
            for r in self.last_roi:                                  # ROI re-detection windows (raw-image pixels)
                if r['eye'] != cam or self.view_maps is not None:
                    continue
                x0, y0, x1, y1 = r['box']
                col = (0, 255, 255) if r['found'] else (150, 150, 150)
                cv2.rectangle(v, (x0, y0), (x1, y1), col, 3 if r['found'] else 1)
                ev, evec = np.linalg.eigh(np.asarray(r['cov_px']))          # predicted 3-sigma ellipse (Kalman)
                ang = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
                axes = tuple(int(min(ROI_SIGMAS * np.sqrt(max(x, 0)), 2000)) for x in ev[::-1])
                cv2.ellipse(v, tuple(int(c) for c in r['centre']), axes, ang, 0, 360, (255, 160, 0), 2)
                lab = f"ROI x{r['scale']:.1f} " + (f"+{len(r['found'])} tags" if r['found'] else 'none')
                cv2.putText(v, lab, (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
                if r['found']:
                    dts = self.last_dets[cam]
                    for i in r['found']:
                        if i in dts:
                            cv2.polylines(v, [dts[i].astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 3)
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
    def run(self, source, callback=None, frame_hook=None, max_frames=None, show=False, realtime_clock=True, raw_hook=None,
            frame_wanted=None, intercept=None):
        """Process frames until the source ends. callback(msgs) gets every frame's sword messages;
        frame_hook(annotated_bgr) gets the drawn image (only computed if a hook or show is set, and, when
        frame_wanted() is given, only on frames it returns True for: drawing costs ~7 ms at 3200x1200);
        raw_hook(left, right, t) gets the raw frames (e.g. for a dense stereo cloud).
        intercept(left, right, t) -> True takes a frame away from tracking (the web UI's stereo calibration)."""
        n = 0
        try:
            while max_frames is None or n < max_frames:
                fr = source.read()
                if fr is None:
                    if source.live:
                        continue
                    break
                f1, f2, t = fr
                self.sim_active = bool(getattr(source, 'simulating', False))
                if intercept is not None and intercept(f1, f2, t):
                    continue
                msgs = self.process(f1, f2, t)
                if callback:
                    callback(msgs)
                if raw_hook:
                    raw_hook(f1, f2, t)
                hook = frame_hook if frame_hook and (frame_wanted is None or frame_wanted()) else None
                if hook or show:
                    vis = self.draw(f1, f2)
                    if hook:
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
