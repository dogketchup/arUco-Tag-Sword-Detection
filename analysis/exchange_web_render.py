#!/usr/bin/env python3
"""Render a recorded exchange in the REAL website (three.js), on a portrait phone, FPV next to third person, with the
fingers that would have produced it drawn on the screen.

    PLAYWRIGHT_BROWSERS_PATH=/mnt/shared/shinai-data/tools/ms-playwright \\
    python analysis/exchange_web_render.py data/game/exchanges/20261215185450_n369ut.json OUT.mp4 \\
        [--gif OUT.gif] [--server http://127.0.0.1:8081]

Two headless Chromium pages (software WebGL) open /play-record-mobile at an iPhone's portrait size (390 x 844 CSS px):
one with FPV on (the phone's own view, which follows the fencer whose tempo is playing, as the site does in playback),
one with FPV off (the third-person view). The exchange goes into the page's own playback engine
(window.__playRecord.load) and the page is stepped frame by frame (X.playT), so swords, collisions, hit / parry
popups and the camera are the site's own.

On both screens: the drag finger and the page's real height-slider knob, REVERSED from the playing fencer's recorded
wanted hand pose through the app's mapping (exchange_phone_render.finger_input: one finger = hands left / right
0.40 m and forward / back 0.50 m per half the screen's short side; the left-thumb slider = height). Shown as one drag
from a fixed anchor: the app folds swipes into a running offset, so the separate swipes are not recorded. B's pose is
taken into B's own frame first (its phone view is B's).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exchange_phone_render import MOB_DEPTH, MOB_LIM, MOB_PAN, Track, finger_input, qmul  # noqa: E402

VW, VH = 390, 844                                 # iPhone portrait, CSS px
ANCHOR = (225, 560)                               # where the dragging thumb rests (CSS px)
Q_Y180 = np.array([0, 1., 0, 0])                  # 180 deg about y


def to_own_frame(name, th, tq, d_opp):
    """World (A's frame) -> the fencer's own avatar frame (B stands at z = -d, facing +z)."""
    th, tq = np.asarray(th, float), np.asarray(tq, float)
    if name == 'A':
        return th, tq
    p = th - np.array([0, 0, -d_opp])
    return np.array([-p[0], p[1], -p[2]]), qmul(Q_Y180, tq)


OVERLAY_JS = """
([fx, fy, ax, ay, elev, show]) => {
  let f = document.getElementById('__finger');
  if (!f) {
    f = document.createElement('div'); f.id = '__finger'; document.body.appendChild(f);
    Object.assign(f.style, {position: 'fixed', width: '46px', height: '46px', marginLeft: '-23px', marginTop: '-23px',
      borderRadius: '50%', background: 'rgba(255,214,170,.55)', border: '2px solid rgba(255,255,255,.9)', zIndex: 50,
      boxShadow: '0 0 0 6px rgba(255,255,255,.12)', pointerEvents: 'none'});
    const a = document.createElement('div'); a.id = '__anchor'; document.body.appendChild(a);
    Object.assign(a.style, {position: 'fixed', width: '14px', height: '14px', marginLeft: '-7px', marginTop: '-7px',
      borderRadius: '50%', border: '1.5px dashed rgba(255,255,255,.7)', zIndex: 49, pointerEvents: 'none'});
    const t = document.createElement('div'); t.id = '__thumb'; document.body.appendChild(t);
    Object.assign(t.style, {position: 'fixed', width: '46px', height: '46px', marginLeft: '-23px', marginTop: '-23px',
      borderRadius: '50%', background: 'rgba(255,214,170,.55)', border: '2px solid rgba(255,255,255,.9)', zIndex: 50,
      pointerEvents: 'none'});
  }
  f.style.left = fx + 'px'; f.style.top = fy + 'px';
  const a = document.getElementById('__anchor'); a.style.left = ax + 'px'; a.style.top = ay + 'px';
  const el = document.getElementById('mElev'), k = el && el.querySelector('.knob');
  const t = document.getElementById('__thumb');
  if (k) {
    const H = el.clientHeight, span = 0.70, top = (0.45 - elev) / span * (H - 36);
    k.style.top = top + 'px';
    const r = el.getBoundingClientRect(); t.style.left = (r.left + r.width / 2) + 'px'; t.style.top = (r.top + top + 18) + 'px';
  }
  for (const n of ['__finger', '__anchor', '__thumb']) document.getElementById(n).style.display = show ? '' : 'none';
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('exchange')
    ap.add_argument('out')
    ap.add_argument('--gif', default=None)
    ap.add_argument('--server', default='http://127.0.0.1:8081')
    ap.add_argument('--fps', type=int, default=25)
    ap.add_argument('--gif-fps', type=int, default=8)
    ap.add_argument('--gif-width', type=int, default=520)
    ap.add_argument('--gif-max-kb', type=int, default=4096)
    ap.add_argument('--scale', type=float, default=1., help='device pixel ratio of the screenshots')
    ap.add_argument('--until', type=float, default=None, help='stop at this time (s); default: the whole exchange')
    a = ap.parse_args()
    ex = json.load(open(a.exchange))
    d_opp = abs(ex['meta']['fencers']['B']['origin'][2])
    arm = float(ex['meta']['input'].get('arm_model', 1))
    tr = {k: Track(v) for k, v in ex['tracks'].items()}
    T = max(tr['A'].t[-1], tr['B'].t[-1])
    if a.until:
        T = min(T, a.until)
    tempos = ex['tempos']

    def active_at(t):                              # as playbackFrame: the first tempo that contains t
        tp = next((p for p in tempos if p['t_start'] <= t <= (p['t_end'] or 0)), None)
        return tp['active'] if tp else None

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
                                    '--ignore-gpu-blocklist'])
        pages = []
        for fpv in (True, False):
            pg = b.new_page(viewport={'width': VW, 'height': VH}, device_scale_factor=a.scale, is_mobile=True, has_touch=True)
            pg.goto(a.server.rstrip('/') + '/play-record-mobile')
            pg.wait_for_function('() => window.__playRecord && window.__playRecord.load')
            pg.wait_for_timeout(1500)
            on = pg.evaluate("() => /ON/.test(document.getElementById('fpvBtn').textContent)")
            if on != fpv:
                pg.click('#fpvBtn')
            pg.evaluate('(j) => { window.__playRecord.load(j); window.__playRecord.X.playing = false; }', ex)
            pg.wait_for_timeout(1200)
            pages.append(pg)
        W2 = int(VW * a.scale)
        H2 = int(VH * a.scale)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        fw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (2 * W2 + 8, H2 + 40))
        gif, gstep = [], max(1, round(a.fps / a.gif_fps))
        last = 'A'
        n = int(T * a.fps)
        u = .5 * min(VW, VH)
        for i in range(n + 1):
            t = i / a.fps
            who = active_at(t) or last
            last = who
            r = tr[who].at(t)
            th, tq = to_own_frame(who, r['th'], r['tq'], d_opp)
            off = finger_input(th, tq, arm)
            fx, fy = ANCHOR[0] + off[0] / MOB_PAN * u, ANCHOR[1] + off[2] / MOB_DEPTH * u
            shots = []
            for pg in pages:
                pg.evaluate('(t) => { const X = window.__playRecord.X; X.playing = false; X.playT = t; }', t)
                pg.evaluate(OVERLAY_JS, [fx, fy, ANCHOR[0], ANCHOR[1], float(off[1]), True])
                pg.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')
                buf = pg.screenshot(type='jpeg', quality=90)
                shots.append(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR))
            frame = np.full((H2 + 40, 2 * W2 + 8, 3), (24, 22, 20), np.uint8)
            frame[40:, :W2] = cv2.resize(shots[0], (W2, H2))
            frame[40:, W2 + 8:] = cv2.resize(shots[1], (W2, H2))
            col = (255, 200, 90) if who == 'A' else (90, 90, 235)
            cv2.putText(frame, f"FPV ({'blue' if who == 'A' else 'red'}'s phone)", (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                        .62, col, 1, cv2.LINE_AA)
            cv2.putText(frame, 'third person', (W2 + 20, 27), cv2.FONT_HERSHEY_SIMPLEX, .62, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(frame, f'{t:5.1f} s', (2 * W2 - 70, 27), cv2.FONT_HERSHEY_SIMPLEX, .62, (230, 230, 230), 1, cv2.LINE_AA)
            fw.write(frame)
            if a.gif and i % gstep == 0:
                gif.append(frame)
            if i % 50 == 0:
                print(f'{t:.1f}/{T:.1f} s', flush=True)
        fw.release()
        b.close()
    print('wrote', a.out, n + 1, 'frames')
    if a.gif:
        from PIL import Image
        h = round(gif[0].shape[0] * a.gif_width / gif[0].shape[1] / 2) * 2
        ims = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (a.gif_width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
               .quantize(colors=128, method=Image.Quantize.FASTOCTREE) for f in gif]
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
