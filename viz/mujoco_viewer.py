#!/usr/bin/env python3
"""MuJoCo sword viewer: receives the tracker's UDP pose stream and shows both swords.

    python viz/mujoco_viewer.py [--port 5005] [--model shinai/config/swords.json] [--demo]

The swords are mocap bodies (base cube + handle, tip cube), with the shaft drawn between point 1 and point 2.
Velocity arrows are shown at both points. While both swords are visible, the closest segment between the
blades is drawn, red when they are in contact (< 3 cm).

UI panel (right side, click the buttons or use the keys):
  C          Record CSV / Stop CSV        -> data/svm/stream_*.csv  (for an SVM classifier; --csv-label sets the label column)
  J          Judge: Start / Stop           -> then choose a decision:
  1 2 3 4    Draw / Point left / Point right / Dismiss    -> data/imitation/<episode>/
  X          discard the stopped episode
  mouse      left-drag rotate, right-drag pan, scroll zoom;  R = reset camera
  --demo     no tracker needed: two synthetic swords sparring (for trying the UI)
"""
import argparse
import math
import os
import sys
import time

import glfw
import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.model import DEFAULT_CONFIG, Model  # noqa: E402
from shinai.recording import CsvRecorder, JudgeSession, LABELS, interaction  # noqa: E402
from shinai.stream import UdpReceiver  # noqa: E402

COLORS = {'left': (0.88, 0.63, 0.0, 1), 'right': (0.16, 0.44, 0.84, 1)}


def build_mjcf(model):
    bodies = []
    for s in model.swords:
        c = COLORS.get(s.side, (0.8, 0.8, 0.8, 1))
        a, b = s.base_cube / 2, s.tip_cube / 2
        rgba = ' '.join(str(v) for v in c)
        bodies.append(f'''
    <body name="{s.name}_base" mocap="true" pos="0 0 -5">
      <geom type="box" size="{a} {a} {a}" rgba="0.08 0.08 0.08 1"/>
      <geom type="box" size="{a * 1.03} {a * 1.03} 0.006" rgba="{rgba}"/>
      <geom type="box" size="0.004 {0.003} {a * 0.9}" pos="0 {a + 0.002} 0" rgba="0.85 0.2 0.15 1"/>
      <geom type="cylinder" size="0.016 {s.handle / 2}" pos="0 0 {-a - s.handle / 2}" rgba="0.95 0.95 0.95 1"/>
    </body>
    <body name="{s.name}_tip" mocap="true" pos="0 0 -5">
      <geom type="box" size="{b} {b} {b}" rgba="0.08 0.08 0.08 1"/>
      <geom type="box" size="0.003 0.002 {b * 0.9}" pos="0 {b + 0.001} 0" rgba="0.85 0.2 0.15 1"/>
    </body>''')
    return f'''
<mujoco model="shinai">
  <visual><global offwidth="1920" offheight="1080"/><headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.22 0.23 0.25" rgb2="0.18 0.19 0.21" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="1 -1 3" dir="-0.3 0.3 -1"/>
    <geom name="floor" type="plane" size="3 3 0.05" pos="0 0 -0.0005" material="grid" contype="0" conaffinity="0"/>
    <geom name="rig_floor" type="box" size="0.05 0.05 0.0025" pos="0.05 0.05 -0.0025" rgba="0.92 0.92 0.92 1" contype="0" conaffinity="0"/>
    <geom name="rig_xz" type="box" size="0.05 0.0025 0.05" pos="0.05 -0.0025 0.05" rgba="0.92 0.92 0.92 1" contype="0" conaffinity="0"/>
    <geom name="rig_yz" type="box" size="0.0025 0.05 0.05" pos="-0.0025 0.05 0.05" rgba="0.92 0.92 0.92 1" contype="0" conaffinity="0"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>'''


def frame_from(p1, p2, spine):
    # sword frame: z along the blade, y = spine
    z = np.asarray(p2, float) - p1
    L = np.linalg.norm(z)
    z = z / L if L > 1e-6 else np.array([0, 0, 1.0])
    y = np.asarray(spine, float)
    y = y - z * (y @ z)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.9 else np.array([0, 1.0, 0])
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).reshape(-1))
    return q, L


class Button:
    def __init__(self, key, text, hotkey=None, color=(0.25, 0.27, 0.3)):
        self.key, self.text, self.hotkey, self.color = key, text, hotkey, color
        self.rect = None
        self.enabled = True
        self.visible = True


class Viewer:
    PANEL = 320

    def __init__(self, model, port, csv_label='', demo=False, data_dir=None):
        self.model = model
        self.m = mujoco.MjModel.from_xml_string(build_mjcf(model))
        self.d = mujoco.MjData(self.m)
        self.mocap = {}
        for s in model.swords:
            self.mocap[s.name] = (self.m.body(f'{s.name}_base').mocapid[0], self.m.body(f'{s.name}_tip').mocapid[0])
        self.rx = None if demo else UdpReceiver(port)
        self.demo = demo
        self.port = port
        data_dir = data_dir or os.path.join(ROOT, 'data')
        self.csv = CsvRecorder(os.path.join(data_dir, 'svm'))
        self.csv_label = csv_label
        self.judge = JudgeSession(os.path.join(data_dir, 'imitation'),
                                  extra_meta={'sides': {s.name: s.side for s in model.swords}, 'recorded_by': 'mujoco_viewer'})
        self.latest = {}
        self._group = []
        self._group_frame = None
        self.msg_times = []
        self.flash = ''
        self.flash_t = 0
        self.buttons = [Button('csv', 'Record CSV', glfw.KEY_C), Button('judge', 'Judge: Start', glfw.KEY_J)]
        keys = [glfw.KEY_1, glfw.KEY_2, glfw.KEY_3, glfw.KEY_4]
        names = {'draw': 'Draw', 'point_left': 'Point left', 'point_right': 'Point right', 'dismiss': 'Dismiss'}
        for lab, k in zip(LABELS, keys):
            self.buttons.append(Button('label:' + lab, f'{names[lab]}', k, (0.30, 0.22, 0.12)))
        self.buttons.append(Button('discard', 'Discard episode', glfw.KEY_X, (0.2, 0.2, 0.2)))
        self.drag = None

    # ------------------------------------------------------------ data
    def ingest(self, msgs):
        for m in msgs:
            self.latest[m['head']['sword']] = m
            self.msg_times.append(time.time())
            f = m['head']['frame']
            if self._group_frame is not None and f != self._group_frame:
                self._flush()
            self._group_frame = f
            self._group.append(m)
            if len(self._group) >= len(self.model.swords):
                self._flush()
        self.msg_times = [t for t in self.msg_times if time.time() - t < 1.0]

    def _flush(self):
        if self._group:
            self.csv.write(self._group)
            self.judge.write(self._group)
        self._group, self._group_frame = [], None

    def demo_msgs(self, t):
        out = []
        for k, s in enumerate(self.model.swords):
            sgn = 1 if k == 0 else -1
            base = np.array([0.3 + 0.75 * k, 0.4, 0.9])
            a = 0.9 * math.sin(2 * math.pi * 0.5 * t + k) + 0.3
            yaw = math.radians(15) * math.sin(t * 0.7 + k)
            d = np.array([sgn * math.cos(a) * math.cos(yaw), math.sin(yaw), math.sin(a)])
            p1, p2 = base, base + d * s.length
            h = 1e-3
            a2 = 0.9 * math.sin(2 * math.pi * 0.5 * (t + h) + k) + 0.3
            yaw2 = math.radians(15) * math.sin((t + h) * 0.7 + k)
            d2 = np.array([sgn * math.cos(a2) * math.cos(yaw2), math.sin(yaw2), math.sin(a2)])
            v2 = (d2 - d) * s.length / h
            out.append({'head': {'t': t, 'frame': int(t * 60), 'sword': s.name, 'side': s.side, 'valid': True,
                                 'source': 'demo', 'tip_seen': True, 'n_tags': 0, 'spine': [0, 0, 1]},
                        'p1': p1.tolist(), 'p2': p2.tolist(), 'v1': [0, 0, 0], 'v2': v2.tolist()})
        return out

    # ------------------------------------------------------------ actions
    def say(self, text):
        self.flash, self.flash_t = text, time.time()
        print(text)

    def press(self, key):
        if key == 'csv':
            if self.csv.active:
                p, n = self.csv.stop()
                self.say(f'CSV saved: {n} rows -> {os.path.relpath(p, ROOT)}')
            else:
                p = self.csv.start(self.csv_label)
                self.say(f'CSV recording -> {os.path.relpath(p, ROOT)}')
        elif key == 'judge':
            if self.judge.state == 'idle':
                self.judge.start()
                self.say('judge: recording')
            elif self.judge.state == 'recording':
                self.judge.stop()
                self.say('judge: stopped - choose Draw / Point left / Point right / Dismiss')
        elif key.startswith('label:') and self.judge.state in ('awaiting_label', 'recording'):
            p = self.judge.label(key.split(':', 1)[1])
            self.say(f'episode saved ({key[6:]}) -> {os.path.relpath(p, ROOT)}')
        elif key == 'discard' and self.judge.state == 'awaiting_label':
            self.judge.discard()
            self.say('episode discarded')

    def update_buttons(self):
        b = {x.key: x for x in self.buttons}
        b['csv'].text = 'Stop CSV  [C]' if self.csv.active else 'Record CSV  [C]'
        b['csv'].color = (0.6, 0.18, 0.12) if self.csv.active else (0.18, 0.45, 0.28)
        st = self.judge.state
        b['judge'].text = {'idle': 'Judge: Start  [J]', 'recording': 'Judge: Stop  [J]', 'awaiting_label': 'Judge: choose decision'}[st]
        b['judge'].color = {'idle': (0.18, 0.45, 0.28), 'recording': (0.6, 0.18, 0.12), 'awaiting_label': (0.3, 0.3, 0.3)}[st]
        b['judge'].enabled = st != 'awaiting_label'
        for k, lab in enumerate(LABELS):
            bt = b['label:' + lab]
            bt.visible = st == 'awaiting_label'
            bt.text = f'{k + 1}  ' + {'draw': 'Draw', 'point_left': 'Point left', 'point_right': 'Point right', 'dismiss': 'Dismiss'}[lab]
        b['discard'].visible = st == 'awaiting_label'
        b['discard'].text = 'Discard  [X]'

    # ------------------------------------------------------------ render
    def run(self, screenshot=None, script=()):
        """script: [(seconds, button key)] pressed automatically (self-test); screenshot: save PNG and exit."""
        glfw.init()
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(1500, 900, 'Shinai - MuJoCo sword viewer', None, None)
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.cam = mujoco.MjvCamera()
        self.reset_cam()
        self.opt = mujoco.MjvOption()
        self.scn = mujoco.MjvScene(self.m, maxgeom=2000)
        self.ctx = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_100)
        glfw.set_key_callback(self.win, self.on_key)
        glfw.set_mouse_button_callback(self.win, self.on_mouse)
        glfw.set_cursor_pos_callback(self.win, self.on_move)
        glfw.set_scroll_callback(self.win, self.on_scroll)
        t0 = time.time()
        script = list(script)
        while not glfw.window_should_close(self.win):
            el = time.time() - t0
            while script and el >= script[0][0]:
                self.press(script.pop(0)[1])
            if self.demo:
                self.ingest(self.demo_msgs(time.time() - t0))
            else:
                self.ingest(self.rx.poll())
            self.apply_poses()
            mujoco.mj_forward(self.m, self.d)
            self.render()
            if screenshot and not script and el > 1.0:
                W, H = glfw.get_framebuffer_size(self.win)
                rgb = np.zeros((H, W, 3), np.uint8)
                mujoco.mjr_readPixels(rgb, None, mujoco.MjrRect(0, 0, W, H), self.ctx)
                import cv2
                cv2.imwrite(screenshot, cv2.cvtColor(np.flipud(rgb), cv2.COLOR_RGB2BGR))
                print(f'screenshot -> {screenshot}')
                break
            glfw.swap_buffers(self.win)
            glfw.poll_events()
        if self.csv.active:
            self.csv.stop()
        glfw.terminate()

    def reset_cam(self):
        self.cam.lookat[:] = [0.6, 0.4, 0.6]
        self.cam.distance = 3.0
        self.cam.azimuth = -60
        self.cam.elevation = -20

    def apply_poses(self):
        now = time.time()
        for s in self.model.swords:
            ib, it = self.mocap[s.name]
            m = self.latest.get(s.name)
            fresh = self.demo or bool(self.msg_times and now - self.msg_times[-1] < 1.0)
            ok = bool(m and m['head']['valid'] and fresh)
            if not ok:
                self.d.mocap_pos[ib] = self.d.mocap_pos[it] = [0, 0, -5]
                continue
            q, _ = frame_from(np.array(m['p1']), np.array(m['p2']), m['head']['spine'])
            self.d.mocap_pos[ib], self.d.mocap_quat[ib] = m['p1'], q
            self.d.mocap_pos[it], self.d.mocap_quat[it] = m['p2'], q

    def _add(self, typ, size, pos, mat, rgba):
        if self.scn.ngeom >= self.scn.maxgeom:
            return None
        g = self.scn.geoms[self.scn.ngeom]
        mujoco.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float), np.asarray(mat, float).reshape(-1),
                            np.asarray(rgba, np.float32))
        self.scn.ngeom += 1
        return g

    def _connector(self, typ, width, a, b, rgba):
        g = self._add(typ, [0, 0, 0], [0, 0, 0], np.eye(3), rgba)
        if g is not None:
            mujoco.mjv_connector(g, typ, width, np.asarray(a, float), np.asarray(b, float))

    def render(self):
        W, H = glfw.get_framebuffer_size(self.win)
        sc = W / max(glfw.get_window_size(self.win)[0], 1)
        P = int(self.PANEL * sc)
        view = mujoco.MjrRect(0, 0, W - P, H)
        mujoco.mjv_updateScene(self.m, self.d, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        valid = []
        for s in self.model.swords:
            m = self.latest.get(s.name)
            ib, _ = self.mocap[s.name]
            if not m or self.d.mocap_pos[ib][2] < -1:
                continue
            valid.append(m)
            p1, p2 = np.array(m['p1']), np.array(m['p2'])
            z = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-9)
            a, b = p1 + z * s.base_cube / 2, p2 - z * s.tip_cube / 2
            self._connector(mujoco.mjtGeom.mjGEOM_CAPSULE, 0.015, a, b, (0.85, 0.71, 0.42, 1))
            for p, v in ((p1, m['v1']), (p2, m['v2'])):
                v = np.array(v)
                sp = np.linalg.norm(v)
                if sp > 0.05:
                    self._connector(mujoco.mjtGeom.mjGEOM_ARROW, 0.012, p, p + v * 0.08, (1, 0.35, 0.3, 1))
        self.inter = None
        if len(valid) >= 2:
            it = interaction(valid[0], valid[1])
            self.inter = it
            col = (1, 0.1, 0.1, 1) if it['contact'] else (0.5, 0.9, 0.5, 0.8)
            self._connector(mujoco.mjtGeom.mjGEOM_CYLINDER, 0.003, it['closest_a'], it['closest_b'], col)
            if it['contact']:
                self._add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], it['closest_a'], np.eye(3), (1, 0.1, 0.1, 0.6))
        mujoco.mjr_render(view, self.scn, self.ctx)
        self.draw_panel(W, H, P, sc)

    def draw_panel(self, W, H, P, sc):
        panel = mujoco.MjrRect(W - P, 0, P, H)
        mujoco.mjr_rectangle(panel, 0.1, 0.11, 0.12, 1)
        self.update_buttons()
        y = H - int(16 * sc)
        bh, gap, x0, bw = int(44 * sc), int(10 * sc), W - P + int(14 * sc), P - int(28 * sc)
        font = mujoco.mjtFont.mjFONT_NORMAL

        def text(t, yy, big=False):
            r = mujoco.MjrRect(x0, yy - int(26 * sc), bw, int(26 * sc))
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_BIG if big else font, mujoco.mjtGridPos.mjGRID_TOPLEFT, r, t, '', self.ctx)

        text('SHINAI', y, True)
        y -= int(40 * sc)
        rate = len(self.msg_times)
        src = 'demo' if self.demo else f'UDP :{self.port}'
        text(f'{src}  {rate} msg/s', y)
        y -= int(30 * sc)
        for s in self.model.swords:
            m = self.latest.get(s.name)
            st = (m['head']['source'] if m else 'no data') if not (m and m['head']['valid']) else \
                f"{m['head']['source']}  |v2| {np.linalg.norm(m['v2']):.1f}"
            text(f'{s.name} ({s.side}): {st}', y)
            y -= int(26 * sc)
        if getattr(self, 'inter', None):
            text(f"blade gap {self.inter['distance_m'] * 100:.1f} cm{'  CONTACT' if self.inter['contact'] else ''}", y)
        y -= int(36 * sc)
        for b in self.buttons:
            if not b.visible:
                b.rect = None
                continue
            r = mujoco.MjrRect(x0, y - bh, bw, bh)
            c = b.color if b.enabled else (0.2, 0.2, 0.2)
            mujoco.mjr_rectangle(r, *c, 1)
            mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               mujoco.MjrRect(x0 + int(6 * sc), y - bh + int(4 * sc), bw, bh - int(8 * sc)), b.text, '', self.ctx)
            b.rect = (x0, y - bh, bw, bh)
            y -= bh + gap
        y -= int(10 * sc)
        js = self.judge.status()
        if js['state'] == 'recording':
            text(f"REC {js['elapsed_s']}s  {js['frames']} fr  {js['contacts']} hits", y)
            y -= int(26 * sc)
        if self.csv.active:
            text(f'CSV {self.csv.rows} rows', y)
            y -= int(26 * sc)
        if self.flash and time.time() - self.flash_t < 6:
            for line in [self.flash[i:i + 40] for i in range(0, len(self.flash), 40)][:4]:
                text(line, y)
                y -= int(24 * sc)

    # ------------------------------------------------------------ input
    def on_key(self, win, key, sc, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_R:
            self.reset_cam()
        for b in self.buttons:
            if b.hotkey == key and (b.visible or b.key in ('csv', 'judge')) and b.enabled:
                self.press(b.key)
                break

    def _fb_xy(self):
        x, y = glfw.get_cursor_pos(self.win)
        W, H = glfw.get_framebuffer_size(self.win)
        s = W / max(glfw.get_window_size(self.win)[0], 1)
        return x * s, H - y * s, W, s

    def on_mouse(self, win, button, action, mods):
        fx, fy, W, s = self._fb_xy()
        if action == glfw.PRESS and fx > W - self.PANEL * s:
            for b in self.buttons:
                if b.rect and b.enabled and b.rect[0] <= fx <= b.rect[0] + b.rect[2] and b.rect[1] <= fy <= b.rect[1] + b.rect[3]:
                    self.press(b.key)
            return
        if action == glfw.PRESS:
            self.drag = (button, glfw.get_cursor_pos(win))
        else:
            self.drag = None

    def on_move(self, win, x, y):
        if not self.drag:
            return
        button, (px, py) = self.drag
        W, H = glfw.get_window_size(win)
        dx, dy = (x - px) / H, (y - py) / H
        act = mujoco.mjtMouse.mjMOUSE_ROTATE_V if button == glfw.MOUSE_BUTTON_LEFT else mujoco.mjtMouse.mjMOUSE_MOVE_V
        mujoco.mjv_moveCamera(self.m, act, dx, dy, self.scn, self.cam)
        self.drag = (button, (x, y))

    def on_scroll(self, win, dx, dy):
        mujoco.mjv_moveCamera(self.m, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * dy, self.scn, self.cam)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=5005)
    ap.add_argument('--model', default=DEFAULT_CONFIG)
    ap.add_argument('--csv-label', default='', help='label column written into recorded CSVs')
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--demo', action='store_true', help='synthetic sparring swords, no tracker needed')
    ap.add_argument('--screenshot', help='save a PNG after the self-test script and exit')
    ap.add_argument('--selftest', action='store_true', help='press CSV, Judge start/stop, label automatically')
    a = ap.parse_args()
    script = [(0.3, 'csv'), (0.5, 'judge'), (1.5, 'judge'), (1.7, 'csv'), (1.9, 'label:point_left'), (2.0, 'judge'), (2.6, 'judge')] if a.selftest else []
    Viewer(Model(a.model), a.port, a.csv_label, a.demo, a.data_dir).run(a.screenshot, script)


if __name__ == '__main__':
    main()
