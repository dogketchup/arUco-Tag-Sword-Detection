"""Record every feed of a tracking session (python -m shinai track --record [DIR], or `make record-all`).

recordings/session_<time>/
  raw.avi        the raw side-by-side stereo frames (MJPG): re-track later with --source "video:raw.avi,sbs"
  combined.avi   ONE video with all the feeds: top = annotated stereo camera view (tags, every body's x/y/z axes,
                 the sword lines), bottom = offscreen MuJoCo render of the same instant: LEFT from the real camera's
                 own pose and field of view (should line up with the image above: any flipped axis is obvious),
                 RIGHT an orbit view; WORLD axes and every sword's axes drawn (red x, green y, blue z;
                 sword z = blade toward the tip, y = spine),
                 header = time, frame, world frame, each sword's source
  stream.jsonl   every message the tracker produced (sword messages + points datagrams), one JSON per line
  frames.csv     frame, capture time, sword sources (one row per frame)
  meta.json      settings, calibration, world frame, counts
Writing happens in a background thread (the MuJoCo context lives there); if it falls behind, frames are
dropped from the videos (counted in meta.json), never from tracking.
"""
import json
import os
import queue
import threading
import time

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


class SessionRecorder:
    def __init__(self, model, out_dir=None, fps=30.0, combined_width=1600, mj_height=600, raw=True, calib_path='', fovy_deg=69.0):
        self.dir = out_dir or os.path.join(ROOT, 'recordings', time.strftime('session_%Y%m%d_%H%M%S'))
        os.makedirs(self.dir, exist_ok=True)
        self.model = model
        self.fps = fps
        self.W = combined_width
        self.mjH = mj_height
        self.raw = raw
        self.fovy = fovy_deg
        self.q = queue.Queue(maxsize=90)
        self.rq = queue.Queue(maxsize=240)            # raw frames: own writer thread (full-size MJPG encode)
        self.raw_dropped = 0
        self.n_in = self.n_written = self.dropped = 0
        self.meta = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'calibration': calib_path, 'fps_nominal': fps,
                     'files': ['raw.avi', 'combined.avi', 'stream.jsonl', 'frames.csv']}
        self._jsonl = open(os.path.join(self.dir, 'stream.jsonl'), 'w')
        self._csv = open(os.path.join(self.dir, 'frames.csv'), 'w')
        self._csv.write('frame,t,' + ','.join(f'{s.name}_source' for s in model.swords) + '\n')
        self._err = None
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        self.rth = threading.Thread(target=self._raw_loop, daemon=True)
        self.rth.start()

    # called from the tracker loop -------------------------------------------------------------
    def add(self, f1, f2, vis, msgs, points, t, frame):
        self._jsonl.write(''.join(json.dumps(m, separators=(',', ':')) + '\n' for m in msgs + ([points] if points else [])))
        self._csv.write(f'{frame},{t:.6f},' + ','.join(m['head']['source'] for m in msgs) + '\n')
        self.n_in += 1
        if self.raw:
            try:
                self.rq.put_nowait(np.hstack([f1, f2]) if f2 is not None else f1)
            except queue.Full:
                self.raw_dropped += 1
        try:
            self.q.put_nowait((None, vis, msgs, points, t, frame))
        except queue.Full:
            self.dropped += 1

    def close(self, extra_meta=None):
        self.q.put(None)
        self.rq.put(None)
        self.th.join(timeout=30)
        self.rth.join(timeout=30)
        self._jsonl.close()
        self._csv.close()
        self.meta.update({'frames_tracked': self.n_in, 'frames_in_combined': self.n_written, 'dropped_from_combined': self.dropped,
                          'dropped_from_raw': self.raw_dropped,
                          'stopped': time.strftime('%Y-%m-%d %H:%M:%S'), **(extra_meta or {})})
        if self._err:
            self.meta['writer_error'] = self._err
        with open(os.path.join(self.dir, 'meta.json'), 'w') as fh:
            json.dump(self.meta, fh, indent=1)
        return self.dir

    # writer thread ----------------------------------------------------------------------------
    def _raw_loop(self):
        w = None
        while True:
            raw = self.rq.get()
            if raw is None:
                break
            if w is None:
                w = cv2.VideoWriter(os.path.join(self.dir, 'raw.avi'), cv2.VideoWriter_fourcc(*'MJPG'), self.fps, raw.shape[1::-1])
                w.set(cv2.VIDEOWRITER_PROP_QUALITY, 92)
            w.write(raw)
        if w is not None:
            w.release()

    def _loop(self):
        raw_w = comb_w = None
        mj = None
        try:
            mj = _MjOffscreen(self.model, self.W, self.mjH, self.fovy)
        except Exception as e:                 # no GL: still write raw + camera view
            self._err = f'MuJoCo offscreen render unavailable: {e}'
        while True:
            item = self.q.get()
            if item is None:
                break
            raw, vis, msgs, points, t, frame = item
            if raw is not None:
                if raw_w is None:
                    raw_w = cv2.VideoWriter(os.path.join(self.dir, 'raw.avi'), cv2.VideoWriter_fourcc(*'MJPG'), self.fps, raw.shape[1::-1])
                    raw_w.set(cv2.VIDEOWRITER_PROP_QUALITY, 92)
                raw_w.write(raw)
            cam = cv2.resize(vis, (self.W, int(self.W * vis.shape[0] / vis.shape[1])), interpolation=cv2.INTER_AREA)
            parts = [self._header(msgs, t, frame), cam]
            if mj is not None:
                parts.append(mj.render(msgs, points))
            comb = np.vstack(parts)
            if comb_w is None:
                comb_w = cv2.VideoWriter(os.path.join(self.dir, 'combined.avi'), cv2.VideoWriter_fourcc(*'MJPG'), self.fps, comb.shape[1::-1])
                comb_w.set(cv2.VIDEOWRITER_PROP_QUALITY, 85)
            comb_w.write(comb)
            self.n_written += 1
        for w in (raw_w, comb_w):
            if w is not None:
                w.release()

    def _header(self, msgs, t, frame):
        bar = np.zeros((44, self.W, 3), np.uint8)
        fid = msgs[0]['head'].get('frame_id', '?') if msgs else '?'
        txt = f"frame {frame}   t {time.strftime('%H:%M:%S', time.localtime(t))}.{int((t % 1) * 1000):03d}   world: {fid}"
        cv2.putText(bar, txt, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        x = 760
        for m in msgs:
            h = m['head']
            col = (80, 220, 80) if h['valid'] else (90, 90, 230)
            cv2.putText(bar, f"{h['sword']}: {h['source']}", (x, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
            x += 360
        return bar


class _MjOffscreen:
    """The MuJoCo viewer's scene, rendered offscreen, with world + sword axes for checking orientations."""

    def __init__(self, model, W, H, fovy_deg=69.0):
        import mujoco
        import sys
        sys.path.insert(0, ROOT)
        from viz.mujoco_viewer import build_mjcf
        self.mujoco = mujoco
        self.model = model
        self.m = mujoco.MjModel.from_xml_string(build_mjcf(model))
        self.d = mujoco.MjData(self.m)
        self.W2 = W // 2
        self.r = mujoco.Renderer(self.m, height=H, width=self.W2)
        self.fovy = fovy_deg
        self.orbit_fovy = float(self.m.vis.global_.fovy)
        self.opt = mujoco.MjvOption()
        self.opt.frame = mujoco.mjtFrame.mjFRAME_BODY           # x/y/z axes on every body (swords) ...
        self.m.vis.scale.framelength = 0.12
        self.m.vis.scale.framewidth = 0.012
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.0, -0.4, 0.3]
        self.cam.distance = 2.4
        self.cam.azimuth = -60
        self.cam.elevation = -22
        self.mocap = {s.name: (self.m.body(f'{s.name}_base').mocapid[0], self.m.body(f'{s.name}_tip').mocapid[0]) for s in model.swords}
        self.look = None
        # ghost (same physics + look as the live MuJoCo viewer), driven by the messages' own timestamps
        from shinai.ghost import GhostSword
        self.ghosts = {s.name: GhostSword() for s in model.swords}
        self.last_valid = {}
        self.ghost_info = {}                               # name -> (p1, p2, age_s, predicted path) this frame
        self.sword_geoms = {}
        for s in model.swords:
            bodies = {self.m.body(f'{s.name}_base').id, self.m.body(f'{s.name}_tip').id}
            ids = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in bodies]
            self.sword_geoms[s.name] = (ids, self.m.geom_rgba[ids].copy())

    def _geom(self, scn, typ, size, pos, mat, rgba):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        self.mujoco.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float), np.asarray(mat, float).reshape(-1), np.asarray(rgba, np.float32))
        scn.ngeom += 1
        return g

    def _line(self, scn, typ, w, a, b, rgba):
        g = self._geom(scn, typ, [0, 0, 0], [0, 0, 0], np.eye(3), rgba)
        if g is not None:
            self.mujoco.mjv_connector(g, typ, w, np.asarray(a, float), np.asarray(b, float))

    def render(self, msgs, points):
        mj = self.mujoco
        from viz.mujoco_viewer import frame_from
        from viz.mujoco_viewer import GHOST_TINT
        from shinai.ghost import GHOST_MAX, coast_path, ghost_alpha
        valid = []
        self.ghost_info = {}
        self._msgs = msgs
        for s in self.model.swords:
            ib, it = self.mocap[s.name]
            ids, rgba = self.sword_geoms[s.name]
            m = next((x for x in msgs if x['head']['sword'] == s.name), None)
            if m and m['head']['valid']:
                q, _ = frame_from(np.array(m['p1']), np.array(m['p2']), m['head']['spine'])
                self.d.mocap_pos[ib], self.d.mocap_quat[ib] = m['p1'], q
                self.d.mocap_pos[it], self.d.mocap_quat[it] = m['p2'], q
                self.m.geom_rgba[ids] = rgba
                valid.append(m)
                self.last_valid[s.name] = m
                continue
            if m and m['head'].get('source') == 'ghost':        # the rigid filter's own prediction
                h = m['head']
                p1, p2, spine = np.array(m['p1']), np.array(m['p2']), h['spine']
                age = h.get('ghost_age') or 0.0
                a = ghost_alpha((h.get('kf') or {}).get('sig2_mm'), age)
                path = coast_path(m)
                self.last_valid[s.name] = m
            else:                                              # fallback (point filters / no data): same model
                lv = self.last_valid.get(s.name)
                t = m['head']['t'] if m else None
                g = self.ghosts[s.name]
                if lv is None or t is None or t - lv['head']['t'] + (lv['head'].get('ghost_age') or 0.0) > GHOST_MAX:
                    self.d.mocap_pos[ib] = self.d.mocap_pos[it] = [0, 0, -5]
                    continue
                if g.t0 != lv['head']['t']:                   # data just disappeared: start the ghost
                    g.seed(lv['p1'], lv['p2'], lv['v1'], lv['v2'], lv['head']['spine'], lv['head']['t'],
                           w=(lv['head'].get('kf') or {}).get('w'), coasting=lv['head'].get('source') == 'ghost')
                if not g.ok:
                    self.d.mocap_pos[ib] = self.d.mocap_pos[it] = [0, 0, -5]
                    continue
                g.floor_z = 0.0 if '@place' in lv['head'].get('frame_id', '') else None
                p1, p2, _, _, spine = g.state(t)
                age = t - lv['head']['t'] + (lv['head'].get('ghost_age') or 0.0)
                a = ghost_alpha(None, age)
                path = g.trajectory(t)
            q, _ = frame_from(np.asarray(p1), np.asarray(p2), spine)
            self.d.mocap_pos[ib], self.d.mocap_quat[ib] = p1, q
            self.d.mocap_pos[it], self.d.mocap_quat[it] = p2, q
            self.m.geom_rgba[ids, :3] = 0.3 * rgba[:, :3] + 0.7 * GHOST_TINT
            self.m.geom_rgba[ids, 3] = rgba[:, 3] * a
            self.ghost_info[s.name] = (np.asarray(p1), np.asarray(p2), age, path, a)
        locked = bool(points) and points.get('frame_id') not in (None, 'camera_upright', 'camera1')
        for g in ('rig_floor', 'rig_xz', 'rig_yz'):              # the rig model means nothing before the lock
            self.m.geom_rgba[self.m.geom(g).id][3] = 1.0 if locked else 0.0
        mj.mj_forward(self.m, self.d)
        shown = [(np.array(m['p1']), np.array(m['p2'])) for m in valid] + [(g[0], g[1]) for g in self.ghost_info.values()]
        if shown:                                             # orbit view follows the swords (and ghosts)
            c = np.mean([a * 0.5 + b * 0.5 for a, b in shown], 0)
            self.look = c if self.look is None else 0.7 * self.look + 0.3 * c
            self.cam.lookat[:] = self.look
        views = []
        T = np.asarray(points.get('T_world_cam1'), float) if points and points.get('T_world_cam1') else None
        for kind in ('camera', 'orbit'):
            if kind == 'camera':
                if T is None:
                    continue
                f = T[:3, 2]                                  # camera forward (OpenCV z) in world
                vc = mj.MjvCamera()
                vc.distance = 1.0
                vc.lookat[:] = T[:3, 3] + f * vc.distance
                vc.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
                vc.elevation = float(np.degrees(np.arcsin(np.clip(f[2], -1, 1))))
                self.m.vis.global_.fovy = self.fovy
                self.r.update_scene(self.d, camera=vc, scene_option=self.opt)
            else:
                self.m.vis.global_.fovy = self.orbit_fovy
                self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
            locked = bool(points) and points.get('frame_id') not in (None, 'camera_upright', 'camera1')
            self._decorate(self.r.scene, valid, points, draw_camera=(kind == 'orbit'), world_axes=locked)
            img = cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)
            if kind == 'orbit':
                self._hud(img, msgs)
            label = ('MuJoCo from the CAMERA pose (should match the image above)' if kind == 'camera'
                     else 'MuJoCo orbit view')
            cv2.putText(img, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            views.append(img)
        if len(views) == 1:
            views.insert(0, np.zeros_like(views[0]))
        out = np.hstack(views)
        cv2.putText(out, 'axes: red x, green y, blue z (world z up; sword z = toward tip, sword y = spine)',
                    (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return out

    def _hud(self, img, msgs):
        """Kalman read-out per sword, top-left of the orbit view."""
        y = 56
        for m in msgs:
            if 'head' not in m:
                continue
            h, kf = m['head'], m['head'].get('kf') or {}
            name = h['sword']
            if name in self.ghost_info:
                txt = (f"{name}: GHOST {self.ghost_info[name][2]:.2f}s  (Kalman prediction, no data)"
                       + (f"  sig tip {kf['sig2_mm']:.0f} mm" if kf.get('sig2_mm') else ''))
                col = (255, 220, 170)
            elif not h['valid']:
                txt, col = f"{name}: no data", (150, 150, 150)
            else:
                f = h.get('filter', '')
                parts = [f"{name} [{f}] {h['source']}  |v2| {np.linalg.norm(m['v2']):.1f} m/s"]
                p2_ = []
                if kf.get('sig1_mm') is not None:
                    p2_.append(f"sig base {kf['sig1_mm']:.0f} / tip {kf['sig2_mm']:.0f} mm")
                if 'w' in kf:
                    p2_.append(f"|w| {np.linalg.norm(kf['w']):.1f}+-{kf.get('sig_w', 0):.1f} rad/s")
                if kf.get('d2') is not None:
                    p2_.append(f"innov d2 {kf['d2']:.1f}")
                if kf.get('rot_rejects'):
                    p2_.append(f"flips rejected {kf['rot_rejects']}")
                txt, col = parts[0] + ('\n   ' + '  '.join(p2_) if p2_ else ''), (255, 255, 255)
            for line in txt.split('\n'):
                cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4)
                cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2)
                y += 28
        from shinai.vis_meas import LEGEND
        legend = ['filter: yellow = 2-sigma of each end, green/red = base/tip velocity, magenta = spin',
                  'pale blue = ghost (filter prediction; faint bubbles = its 2-sigma, dots = predicted path)',
                  'measurements (2-sigma): cyan stereo tags, blue mono tags, orange box contours,',
                  'green slab = shaft line, pink arrow + band = motion-blur velocity, red = rejected by the gate']
        for k, line in enumerate(legend):
            yy = img.shape[0] - 100 + 20 * k
            cv2.putText(img, line, (10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(img, line, (10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)

    def _decorate(self, scn, valid, points, draw_camera=True, world_axes=True):
        mj = self.mujoco
        L = 0.25
        # world axes at the rig origin; skipped until the world frame is locked (before that the origin IS the camera)
        for axis, col in ((0, (1, 0.15, 0.15, 1)), (1, (0.15, 1, 0.15, 1)), (2, (0.2, 0.4, 1, 1))) if world_axes else ():
            e = np.zeros(3)
            e[axis] = L
            self._line(scn, mj.mjtGeom.mjGEOM_ARROW, 0.01, [0, 0, 0], e, col)
        for m in valid:
            s = next(x for x in self.model.swords if x.name == m['head']['sword'])
            p1, p2 = np.array(m['p1']), np.array(m['p2'])
            z = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-9)
            self._line(scn, mj.mjtGeom.mjGEOM_CAPSULE, 0.015, p1 + z * s.base_cube / 2, p2 - z * s.tip_cube / 2, (0.85, 0.71, 0.42, 1))
            kf = m['head'].get('kf') or {}
            # Kalman uncertainty: translucent 2-sigma bubbles at both ends
            for p, key in ((p1, 'sig1_mm'), (p2, 'sig2_mm')):
                if kf.get(key):
                    r = float(np.clip(2 * kf[key] / 1000, 0.006, 0.25))
                    self._geom(scn, mj.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], p, np.eye(3), (1.0, 0.85, 0.2, 0.22))
            # filtered velocities (green base, red tip) and, for the rigid filter, the spin axis (magenta)
            for p, v, col in ((p1, m['v1'], (0.3, 1, 0.45, 1)), (p2, m['v2'], (1, 0.35, 0.3, 1))):
                v = np.array(v)
                if np.linalg.norm(v) > 0.05:
                    self._line(scn, mj.mjtGeom.mjGEOM_ARROW, 0.01, p, p + v * 0.08, col)
            w = np.array(kf.get('w') or [0, 0, 0])
            if np.linalg.norm(w) > 0.3:
                c = (p1 + p2) / 2
                self._line(scn, mj.mjtGeom.mjGEOM_ARROW, 0.012, c, c + w * 0.03, (0.85, 0.3, 1, 1))
        from shinai.vis_meas import shapes
        T = {'sphere': mj.mjtGeom.mjGEOM_SPHERE, 'box': mj.mjtGeom.mjGEOM_BOX, 'ellipsoid': mj.mjtGeom.mjGEOM_ELLIPSOID}
        for msg in getattr(self, '_msgs', []) or []:         # every measurement the update step was offered
            if 'head' not in msg:
                continue
            for kind, size, pos, mat, rgba in shapes(msg):
                if kind == 'capsule':
                    self._line(scn, mj.mjtGeom.mjGEOM_CAPSULE, size[0], size[1], size[2], rgba)
                else:
                    self._geom(scn, T[kind], size, pos, mat, rgba)
        from viz.mujoco_viewer import GHOST_TINT
        for name, (g1, g2, age, path, a) in self.ghost_info.items():
            s = next(x for x in self.model.swords if x.name == name)
            z = (g2 - g1) / (np.linalg.norm(g2 - g1) + 1e-9)
            col = tuple(0.3 * np.array([0.85, 0.71, 0.42]) + 0.7 * GHOST_TINT)
            self._line(scn, mj.mjtGeom.mjGEOM_CAPSULE, 0.015, g1 + z * s.base_cube / 2, g2 - z * s.tip_cube / 2, (*col, a))
            gm = next((x for x in getattr(self, '_msgs', []) or [] if x.get('head', {}).get('sword') == name), None)
            kf = (gm or {}).get('head', {}).get('kf') or {}
            for p, key in ((g1, 'sig1_mm'), (g2, 'sig2_mm')):  # the filter's (growing) uncertainty while coasting
                if kf.get(key) and (gm['head'].get('source') == 'ghost'):
                    r = float(np.clip(2 * kf[key] / 1000, 0.006, 0.45))
                    self._geom(scn, mj.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], p, np.eye(3), (0.75, 0.85, 1.0, 0.10))
            for k, (q1, q2) in enumerate(path):               # predicted path, fading
                fa = a * (1 - k / len(path))
                self._geom(scn, mj.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], q2, np.eye(3), (0.75, 0.85, 1.0, fa))
                self._geom(scn, mj.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], q1, np.eye(3), (0.75, 0.85, 1.0, fa))
        if points:
            for key, rgba, r in (('stereo', (0, 0.9, 1, 1), 0.0035), ('fitted', (1, 0, 0.8, 0.9), 0.0022)):
                for tag in points.get(key, []):
                    for p in tag['xyz']:
                        self._geom(scn, mj.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], p, np.eye(3), rgba)
            if draw_camera:
                T = np.asarray(points.get('T_world_cam1', np.eye(4)), float)
                o = T[:3, 3]
                for c in ((-0.09, -0.07, 0.15), (0.09, -0.07, 0.15), (0.09, 0.07, 0.15), (-0.09, 0.07, 0.15)):
                    self._line(scn, mj.mjtGeom.mjGEOM_CAPSULE, 0.002, o, T[:3, :3] @ np.array(c) + o, (0.95, 0.95, 0.95, 1))
