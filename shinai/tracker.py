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

from .kalman import DirectionFilter, PointKF
from .pose import estimate, make_detector

MEAS_SIGMA = {'stereo': 0.003, 'mono': 0.012, 'mono2': 0.012}     # metres, per pose source
EXTRAP_SIGMA = 0.03                                                 # other end inferred through the 0.9 m shaft


class WorldFrame:
    """T_world_cam1. 'camera' = identity; 'auto' = locate a calibration rig, average N frames, then lock;
    a path = load {'T_world_cam1': 4x4} (written by auto)."""

    def __init__(self, spec, save_path=None, n_lock=15):
        self.T = np.eye(4)
        self.name = 'camera1'
        self.locked = True
        self.auto = False
        self.save_path = save_path
        self.n_lock = n_lock
        self._acc = []
        if spec == 'auto':
            self.locked, self.auto = False, True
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
        self.spine = DirectionFilter()
        self.prev_base = None
        self.prev_tip = None
        self.last = None


class Tracker:
    def __init__(self, model, cal, world='camera', world_save=None, q=200.0, max_err_px=4.0):
        self.model = model
        self.cal = cal
        self.detect = make_detector(model.dictionary)
        self.world = WorldFrame(world, world_save)
        self.tracks = [SwordTrack(s, q) for s in model.swords]
        self.max_err_px = max_err_px
        self.frame = 0
        self._pool = ThreadPoolExecutor(1)          # detect eye 2 while eye 1 runs (OpenCV releases the GIL)
        self.last_dets = ({}, {})
        self.last_poses = {}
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
        fut = self._pool.submit(self.detect, f2) if (f2 is not None and self.cal.stereo) else None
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
            pb = estimate(s.base, d1, d2, self.cal, tr.prev_base, self.max_err_px)
            pt = estimate(s.tip, d1, d2, self.cal, tr.prev_tip, self.max_err_px)
            if pb:
                tr.prev_base = pb.T
                poses[s.base.name] = pb
            if pt:
                tr.prev_tip = pt.T
                poses[s.tip.name] = pt
            W = self.world
            spine = None
            if pb:
                p1 = W.apply(pb.T[:3, 3])
                tr.kf1.update(p1, t, MEAS_SIGMA[pb.mode])
                spine = W.apply_dir(pb.T[:3, 1])
                if not pt:
                    tr.kf2.update(W.apply((pb.T @ np.r_[s.tip_in_base, 1])[:3]), t, EXTRAP_SIGMA)
            if pt:
                tr.kf2.update(W.apply(pt.T[:3, 3]), t, MEAS_SIGMA[pt.mode])
                if not pb:
                    tr.kf1.update(W.apply((pt.T @ np.r_[-s.tip_in_base, 1])[:3]), t, EXTRAP_SIGMA)
                    spine = W.apply_dir(pt.T[:3, 1])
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
                source = (pb or pt).mode
            else:
                source = 'predicted' if not stale else 'lost'
            z = [0.0, 0.0, 0.0]
            msg = {'head': {'t': t, 'frame': self.frame, 'sword': s.name, 'side': s.side,
                            'valid': bool(p1 is not None and p2 is not None and not stale),
                            'source': source, 'tip_seen': bool(pt),
                            'n_tags': (pb.n_tags if pb else 0) + (pt.n_tags if pt else 0),
                            'rms_px': round(max([p.rms_px for p in (pb, pt) if p] or [0.0]), 3),
                            'spine': [round(float(v), 5) for v in (tr.spine.v if tr.spine.v is not None else [0, 1, 0])],
                            'frame_id': W.name},
                   'p1': [round(float(v), 5) for v in (p1 if p1 is not None else z)],
                   'p2': [round(float(v), 5) for v in (p2 if p2 is not None else z)],
                   'v1': [round(float(v), 4) for v in (v1 if v1 is not None else z)],
                   'v2': [round(float(v), 4) for v in (v2 if v2 is not None else z)]}
            tr.last = msg
            msgs.append(msg)
        self.last_poses = poses
        self.frame += 1
        if self._tprev is not None and t > self._tprev:
            self.fps = 0.9 * self.fps + 0.1 / (t - self._tprev) if self.fps else 1 / (t - self._tprev)
        self._tprev = t
        return msgs

    # ------------------------------------------------------------------
    def draw(self, f1, f2):
        """Annotated image(s): markers, each body's axes, the two sword points."""
        out = []
        for cam, (img, dets) in enumerate(((f1, self.last_dets[0]), (f2, self.last_dets[1]))):
            if img is None or (cam == 1 and not self.cal.stereo):
                continue
            v = img.copy()
            if dets:
                cv2.aruco.drawDetectedMarkers(v, [c.reshape(1, 4, 2).astype(np.float32) for c in dets.values()],
                                              np.array([[i] for i in dets], np.int32))
            K, D = self.cal.K[cam], self.cal.D[cam]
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
    def run(self, source, callback=None, frame_hook=None, max_frames=None, show=False, realtime_clock=True):
        """Process frames until the source ends. callback(msgs) gets every frame's sword messages;
        frame_hook(annotated_bgr) gets the drawn image (only computed if a hook or show is set)."""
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
