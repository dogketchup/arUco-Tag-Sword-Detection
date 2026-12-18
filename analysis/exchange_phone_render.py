#!/usr/bin/env python3
"""Side-by-side render of a recorded exchange (shinai-exchange-v1): the phone app's first-person view (FPV) with the
finger and thumb input that produced it, next to a third-person view of both fencers.

    python analysis/exchange_phone_render.py data/game/exchanges/20261215185450_n369ut.json OUT.mp4 [--gif OUT.gif]

Left:  a landscape phone (the /play-record-mobile page) showing blue's (A's) FPV, as the app shows it (eye
       (0, 1.64, 0.02), looking at (0, 1.0, -1.8), 78 deg). Drawn on the screen: where the finger would be (one-finger
       drag = hands left / right and forward / back) and the height slider's thumb (left edge = hands up / down).
Right: a third-person view of both fencers, with an inset of the phone's tilt (the phone's turn steers the sword).

The finger is REVERSED from the recorded wanted hand pose (tracks.A[].th / tq) through the app's own mapping
(shinai/web/static/play.js mobPose / dragOff): pivot = hand + top * up(q); offset = pivot - HAND_REST - top * up(Q_NEUTRAL)
- arm-model lift; finger dx = offset.x / 0.40 * u, dy = offset.z / 0.50 * u (u = half the screen's short side, px);
height slider = offset.y. The app folds each drag into a running offset, so this shows the total offset as one drag
from a fixed anchor (where the thumb would rest), not the individual swipes. Phone tilt = the sword's turn from the
guard divided by the rotation gain (1.5). Each fencer was recorded tempo by tempo on the same phone; only blue's input
is drawn.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

# ---- the app's constants (shinai/web/static/play.js) ----
HANDLE, BLADE = 0.27, 0.83
HAND_REST = np.array([0.06, 1.12, -0.24])
TOP = HANDLE - 0.05 - 0.06
MOB_PAN, MOB_DEPTH = 0.40, 0.50
MOB_LIM = {'x': (-0.45, 0.45), 'y': (-0.25, 0.45), 'z': (-0.55, 0.20)}
FPV_EYE, FPV_LOOK, FPV_FOV = np.array([0, 1.64, 0.02]), np.array([0, 1.0, -1.8]), 78.
HEAD_Y, HEAD_R, TORSO_Y, TORSO_R = 1.62, 0.17, (1.02, 1.34), 0.17
PHONE_W, PHONE_H = 844, 390                      # iPhone landscape, CSS px (u = 195 px)

COL = {'A': (220, 140, 60), 'B': (70, 70, 215)}  # BGR: blue, red
SKIN, BLADE_C, HANDLE_C = (150, 185, 220), (80, 200, 235), (232, 241, 244)
BG_TOP, BG_BOT, FLOOR = (58, 44, 34), (40, 38, 36), (72, 70, 66)


def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def qinv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qrot(q, v):
    p = qmul(qmul(q, np.array([v[0], v[1], v[2], 0.])), qinv(q))
    return p[:3]


def q_from_units(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = np.cross(a, b)
    q = np.array([c[0], c[1], c[2], 1 + float(a @ b)])
    return q / np.linalg.norm(q)


Q_NEUTRAL = q_from_units(np.array([0, 1., 0]), np.array([0, 0.6, -1.]))
UP = np.array([0, 1., 0])


def scale_turn(q, g):
    q = q if q[3] >= 0 else -q
    ang = 2 * math.acos(min(1., q[3]))
    s = math.sqrt(max(1e-12, 1 - q[3] ** 2))
    if ang < 1e-6:
        return np.array([0, 0, 0, 1.])
    ax, a2 = q[:3] / s, min(ang * g, math.radians(175))
    return np.array([*(ax * math.sin(a2 / 2)), math.cos(a2 / 2)])


def finger_input(th, tq, arm=1.):
    """Wanted hand pose -> (offset x, y, z) of the app's finger / slider input (the inverse of mobPose)."""
    th, tq = np.asarray(th, float), np.asarray(tq, float)
    pivot = th + TOP * qrot(tq, UP)
    d, d0 = qrot(tq, UP), qrot(Q_NEUTRAL, UP)
    lift = min(.45, max(-.15, arm * (.45 * (d[1] - d0[1]) + .25 * max(0., d[2]))))
    off = pivot - HAND_REST - TOP * d0 - np.array([0, lift, 0])
    return np.array([np.clip(off[0], *MOB_LIM['x']), np.clip(off[1], *MOB_LIM['y']), np.clip(off[2], *MOB_LIM['z'])])


class Track:
    def __init__(self, rows):
        self.t = np.array([r['t'] for r in rows])
        self.rows = rows

    def at(self, t):
        i = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        a, b = self.rows[i - 1], self.rows[i]
        w = float(np.clip((t - a['t']) / max(1e-6, b['t'] - a['t']), 0, 1))
        out = {}
        for k in ('hand', 'tip', 'th'):
            out[k] = (1 - w) * np.asarray(a[k]) + w * np.asarray(b[k])
        for k in ('q', 'tq'):
            qa, qb = np.asarray(a[k], float), np.asarray(b[k], float)
            if qa @ qb < 0:
                qb = -qb
            q = (1 - w) * qa + w * qb
            out[k] = q / np.linalg.norm(q)
        return out


class Cam:
    def __init__(self, eye, look, fov_deg, w, h):
        self.eye = np.asarray(eye, float)
        f = np.asarray(look, float) - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, UP)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.R = np.stack([r, u, -f])            # world -> camera (OpenGL: -z forward)
        self.w, self.h = w, h
        self.fpx = 0.5 * h / math.tan(math.radians(fov_deg) / 2)

    def cam(self, p):
        return self.R @ (np.asarray(p, float) - self.eye)

    def px(self, c):
        z = -c[2]
        return np.array([self.w / 2 + self.fpx * c[0] / z, self.h / 2 - self.fpx * c[1] / z]), z


def draw_scene(img, cam, fencers, own=None):
    """Painter's algorithm over capsules / spheres / segments. fencers: {name: pose dict}; own: the fencer whose eyes
    the camera is (its head and torso are not drawn)."""
    H, W = img.shape[:2]
    yy = np.linspace(0, 1, H)[:, None, None]
    img[:] = (np.array(BG_TOP) * (1 - yy) + np.array(BG_BOT) * yy).astype(np.uint8)
    near = .05
    prims = []                                    # (depth, kind, data)

    def seg(a, b, r, col, outline=None):
        ca, cb = cam.cam(a), cam.cam(b)
        if -ca[2] < near and -cb[2] < near:
            return
        if -ca[2] < near or -cb[2] < near:        # clip to the near plane
            if -ca[2] < near:
                ca, cb = cb, ca
            s = (-near - ca[2]) / (cb[2] - ca[2])
            cb = ca + (cb - ca) * s
        prims.append((max(-ca[2], -cb[2]) * .5 + min(-ca[2], -cb[2]) * .5, 'seg', (ca, cb, r, col, outline)))

    def sph(c, r, col):
        cc = cam.cam(c)
        if -cc[2] > near:
            prims.append((-cc[2] + r, 'sph', (cc, r, col)))

    # floor grid (drawn first, under everything)
    for x in np.arange(-2, 2.01, .25):
        seg([x, 0, 1.5], [x, 0, -3], .002, FLOOR)
    for z in np.arange(-3, 1.51, .25):
        seg([-2, 0, z], [2, 0, z], .002, FLOOR)
    floor = [p for p in prims]
    prims.clear()
    origin = {'A': np.array([0, 0, 0.]), 'B': np.array([0, 0, -1.35])}
    for name, p in fencers.items():
        o = origin[name]
        if name != own:
            seg(o + [0, TORSO_Y[0], 0], o + [0, TORSO_Y[1], 0], TORSO_R, COL[name])
            sph(o + [0, HEAD_Y, 0], HEAD_R, SKIN)
        hand, tip = np.asarray(p['hand']), np.asarray(p['tip'])
        d = (tip - hand) / max(1e-6, np.linalg.norm(tip - hand))
        seg(hand - .05 * d, hand + (HANDLE - .05) * d, .018, HANDLE_C)
        seg(hand + (HANDLE - .05) * d, tip, .016, BLADE_C, COL[name])
        sph(hand + (HANDLE - .05) * d, .03, (60, 60, 60))          # tsuba
    for _, kind, data in floor:
        ca, cb, r, col, _o = data
        (pa, _), (pb, _) = cam.px(ca), cam.px(cb)
        cv2.line(img, tuple(np.int32(pa)), tuple(np.int32(pb)), col, 1, cv2.LINE_AA)
    for _, kind, data in sorted(prims, key=lambda x: -x[0]):
        if kind == 'seg':
            ca, cb, r, col, outline = data
            (pa, za), (pb, zb) = cam.px(ca), cam.px(cb)
            wpx = max(1, int(round(cam.fpx * r * 2 / max(.05, min(za, zb)))))
            if outline is not None:
                cv2.line(img, tuple(np.int32(pa)), tuple(np.int32(pb)), outline, wpx + 2, cv2.LINE_AA)
            cv2.line(img, tuple(np.int32(pa)), tuple(np.int32(pb)), col, wpx, cv2.LINE_AA)
        else:
            cc, r, col = data
            pc, z = cam.px(cc)
            rp = max(2, int(round(cam.fpx * r / z)))
            cv2.circle(img, tuple(np.int32(pc)), rp, col, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.int32(pc)), rp, (40, 40, 40), 1, cv2.LINE_AA)
    return img


def rounded(img, x0, y0, x1, y1, r, col):
    """A filled rounded rectangle."""
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), col, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), col, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)


def text(img, s, org, scale=.5, col=(235, 235, 235), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def phone_inset(img, cam, q_phone, cx, cy, s=34):
    """A small phone (wireframe box, screen toward the fencer) turned by q_phone, seen from the third-person camera."""
    hx, hy, hz = .9, .45, .06                     # landscape phone: long side x, short side y, thin z
    corners = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    # the phone at neutral: screen facing the fencer (+z of the avatar), held level in front of the chest
    P = np.array([cam.R @ qrot(q_phone, c) for c in corners])
    pts = np.int32(np.stack([cx + s * P[:, 0], cy - s * P[:, 1]], 1))
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    screen = [1, 3, 7, 5]                          # z = +hz face
    cv2.fillPoly(img, [pts[screen]], (90, 70, 40), cv2.LINE_AA)
    for a, b in edges:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), (220, 220, 220), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('exchange')
    ap.add_argument('out')
    ap.add_argument('--gif', default=None)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--gif-fps', type=int, default=8)
    ap.add_argument('--gif-width', type=int, default=800)
    ap.add_argument('--gif-max-kb', type=int, default=4096)
    a = ap.parse_args()
    ex = json.load(open(a.exchange))
    rg = float(ex['meta']['input'].get('rot_gain', 1.5))
    arm = float(ex['meta']['input'].get('arm_model', 1))
    tr = {k: Track(v) for k, v in ex['tracks'].items()}
    T = min(tr['A'].t[-1], tr['B'].t[-1])
    events = sorted(ex.get('events', []), key=lambda e: e['t'])

    PW, PH = 640, 400                              # panel size
    SW = 560                                       # phone screen width on the canvas (844 x 390 css px, scaled)
    SH = round(SW * PHONE_H / PHONE_W)
    k = SW / PHONE_W                               # canvas px per css px
    u = .5 * min(PHONE_W, PHONE_H) * k             # app's drag unit (half the short side), canvas px
    sx0, sy0 = (PW - SW) // 2, 70
    fpv = Cam(FPV_EYE, FPV_LOOK, FPV_FOV, SW, SH)
    tp = Cam([2.9, 2.0, 1.1], [0, 1.35, -0.68], 46, PW, PH - 40)
    anchor = np.array([sx0 + SW * .68, sy0 + SH * .62])   # where the dragging thumb rests at offset 0
    slider_x, sl_y0, sl_y1 = sx0 + 26, sy0 + 40, sy0 + SH - 30

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (2 * PW, PH))
    frames_gif, gstep = [], max(1, round(a.fps / a.gif_fps))
    trail = []
    n = int(T * a.fps)
    for i in range(n + 1):
        t = i / a.fps
        P = {f: tr[f].at(t) for f in 'AB'}
        canvas = np.zeros((PH, 2 * PW, 3), np.uint8)
        # ---- left: the phone ----
        left = canvas[:, :PW]
        left[:] = (30, 28, 26)
        rounded(left, sx0 - 36, sy0 - 18, sx0 + SW + 36, sy0 + SH + 18, 28, (95, 95, 95))   # phone edge
        rounded(left, sx0 - 33, sy0 - 15, sx0 + SW + 33, sy0 + SH + 15, 25, (14, 14, 14))   # bezel
        scr = np.zeros((SH, SW, 3), np.uint8)
        draw_scene(scr, fpv, P, own='A')
        left[sy0:sy0 + SH, sx0:sx0 + SW] = scr
        off = finger_input(P['A']['th'], P['A']['tq'], arm)
        fpos = anchor + np.array([off[0] / MOB_PAN * u, off[2] / MOB_DEPTH * u])
        trail.append(fpos)
        trail = trail[-12:]
        # height slider (left thumb)
        ov = left.copy()
        cv2.line(ov, (slider_x, sl_y0), (slider_x, sl_y1), (230, 230, 230), 6, cv2.LINE_AA)
        frac = (MOB_LIM['y'][1] - off[1]) / (MOB_LIM['y'][1] - MOB_LIM['y'][0])
        ky = int(sl_y0 + frac * (sl_y1 - sl_y0))
        zy = int(sl_y0 + MOB_LIM['y'][1] / (MOB_LIM['y'][1] - MOB_LIM['y'][0]) * (sl_y1 - sl_y0))
        cv2.line(ov, (slider_x - 9, zy), (slider_x + 9, zy), (200, 200, 200), 1, cv2.LINE_AA)
        cv2.circle(ov, (slider_x, ky), 22, (205, 225, 240), -1, cv2.LINE_AA)            # thumb pad
        # drag finger: anchor ring, trail, fingertip
        cv2.circle(ov, tuple(np.int32(anchor)), 9, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.line(ov, tuple(np.int32(anchor)), tuple(np.int32(fpos)), (200, 200, 200), 1, cv2.LINE_AA)
        for j, p in enumerate(trail[:-1]):
            cv2.circle(ov, tuple(np.int32(p)), 3 + j // 3, (190, 215, 235), -1, cv2.LINE_AA)
        cv2.circle(ov, tuple(np.int32(fpos)), 24, (205, 225, 240), -1, cv2.LINE_AA)
        cv2.addWeighted(ov, .55, left, .45, 0, left)
        cv2.circle(left, tuple(np.int32(fpos)), 24, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(left, (slider_x, ky), 22, (255, 255, 255), 2, cv2.LINE_AA)
        text(left, 'PHONE APP - FPV (blue)', (16, 26), .55)
        text(left, f'drag: x {off[0] * 100:+.0f} cm  fwd {-off[2] * 100:+.0f} cm   thumb: height {off[1] * 100:+.0f} cm',
             (16, 50), .45, (210, 225, 235))
        text(left, 'finger = hands left/right + forward/back   left thumb = hands up/down   tilt = sword',
             (16, PH - 16), .38, (170, 170, 170))
        # ---- right: third person ----
        right = canvas[:, PW:]
        sc = np.zeros((PH - 40, PW, 3), np.uint8)
        draw_scene(sc, tp, P)
        right[40:] = sc
        right[:40] = (30, 28, 26)
        text(right, 'THIRD PERSON', (16, 26), .55)
        text(right, f't {t:5.1f} s', (PW - 110, 26), .55)
        qp = scale_turn(qmul(P['A']['tq'], qinv(Q_NEUTRAL)), 1 / rg)
        cv2.circle(right, (PW - 62, 96), 46, (24, 24, 24), -1, cv2.LINE_AA)
        phone_inset(right, tp, qp, PW - 62, 96)
        text(right, 'phone tilt', (PW - 100, 156), .4, (190, 190, 190))
        # events (hits / parries) for 0.9 s
        y = 70
        for e in events:
            if 0 <= t - e['t'] < .9:
                if e['type'] == 'hit':
                    s, c = f"HIT  {'blue' if e['by'] == 'A' else 'red'} on {e.get('part', 'head')}", (90, 230, 255)
                elif e['type'] == 'blade_contact':
                    s, c = (f"PARRY  {'blue' if e['defender'] == 'A' else 'red'}" if e.get('parry') else 'blade contact'), (140, 235, 140)
                else:
                    continue
                text(right, s, (16, y), .6, c, 2)
                y += 26
        fw.write(canvas)
        if a.gif and i % gstep == 0:
            frames_gif.append(canvas.copy())
    fw.release()
    print('wrote', a.out, n + 1, 'frames', round(T, 2), 's')
    if a.gif:
        from PIL import Image
        h = round(PH * a.gif_width / (2 * PW) / 2) * 2
        ims = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (a.gif_width, h), interpolation=cv2.INTER_AREA),
                                            cv2.COLOR_BGR2RGB)).quantize(colors=96, method=Image.Quantize.FASTOCTREE)
               for f in frames_gif]
        m = len(ims)
        while True:
            ims[0].save(a.gif, save_all=True, append_images=ims[1:m], duration=round(1000 * gstep / a.fps), loop=0)
            sz = os.path.getsize(a.gif)
            if sz <= a.gif_max_kb * 1024 or m <= 1:
                break
            m = max(1, min(m - 1, int(m * a.gif_max_kb * 1024 * .97 / sz)))
        print('wrote', a.gif, sz // 1024, 'KB', m, 'of', len(ims), 'frames', round(m * gstep / a.fps, 1), 's')


if __name__ == '__main__':
    main()
