#!/usr/bin/env python3
"""Annotated side-by-side videos: ROI re-detection OFF vs ON, on the same frames.

    python analysis/roi_demo.py synthetic                      # rendered walk-away 1 m -> 4.2 m (tests/test_roi.py)
    python analysis/roi_demo.py session recordings/session_20261127_170748 [--sword sword_1] [--len 150]

Left: the tracker without ROI re-detection, right: with it (both rigid filter + adaptive confidences). Drawn on the
left camera image: decoded tags (green outlines + ids), ROI search windows (yellow = found tags there, with the
recovered tags outlined in yellow; grey = searched, nothing found) with their upscale factor, the sword line, and a
magnified inset around the sword. The bar says whether a cube was MEASURED this frame (tags decoded) or the pose is
only predicted, plus running counts. For a session, the clip is the --len frames where ROI gains the most measured
frames for --sword. Output: export/roi_demo/<name>.mp4 (H.264).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from shinai.camera import Calibration, Source  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402

OUT = os.path.join(ROOT, 'export', 'roi_demo')


def panel(tr, f1, f2, msg, title, counts, zoom_uv, W=960):
    """One side: annotated left image + a magnified inset of the RAW image around zoom_uv (the same spot on both
    sides) with only the tag outlines drawn: green = decoded by the normal full-image detector, yellow = recovered by
    ROI re-detection."""
    vis = tr.draw(f1, f2)
    w0 = f1.shape[1]
    v = vis[:, :w0].copy()                                    # left camera only
    h = msg['head']
    if zoom_uv is not None:
        r = 70
        x0 = int(np.clip(zoom_uv[0] - r, 0, w0 - 2 * r))
        y0 = int(np.clip(zoom_uv[1] - r, 0, v.shape[0] - 2 * r))
        S = int(v.shape[0] * 0.45)
        k = S / (2 * r)
        ins = cv2.resize(f1[y0:y0 + 2 * r, x0:x0 + 2 * r], (S, S), interpolation=cv2.INTER_NEAREST)
        roi_ids = {i for rr in tr.last_roi if rr['eye'] == 0 for i in rr['found']}
        for i, c in tr.last_dets[0].items():
            q = ((c - [x0, y0]) * k).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(ins, [q], True, (0, 255, 255) if i in roi_ids else (0, 220, 0), 2)
        cv2.rectangle(v, (x0, y0), (x0 + 2 * r, y0 + 2 * r), (255, 255, 255), 2)
        v[-S - 10:-10, -S - 10:-10] = ins
        cv2.rectangle(v, (w0 - S - 10, v.shape[0] - S - 10), (w0 - 10, v.shape[0] - 10), (255, 255, 255), 2)
        cv2.putText(v, 'zoom x%.1f  green: normal detection  yellow: ROI' % k, (w0 - S - 10, v.shape[0] - S - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    v = cv2.resize(v, (W, int(v.shape[0] * W / v.shape[1])), interpolation=cv2.INTER_AREA)
    measured = bool(h['base_seen'] or h['tip_seen'])
    bar = np.zeros((96, W, 3), np.uint8)
    col = (80, 220, 80) if measured else (60, 60, 230)
    cv2.putText(bar, title, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    st = ('MEASURED (%d tags%s)' % (h['n_tags'], ', %d from ROI' % h['roi_tags'] if h.get('roi_tags') else '')
          if measured else ('predicted only' if h['source'] != 'lost' else 'lost'))
    cv2.putText(bar, st, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2)
    cv2.putText(bar, 'measured %d / %d frames' % counts, (W - 330, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (220, 220, 220), 2)
    return np.vstack([bar, v])


def project(tr, p_world):
    Wi = np.linalg.inv(tr.world.T)
    pc = Wi[:3, :3] @ np.asarray(p_world, float) + Wi[:3, 3]
    if pc[2] < 0.1:
        return None
    return cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), tr.cal.K[0], tr.cal.D[0])[0].reshape(2)


def encode(tmp, out):
    if shutil.which('ffmpeg'):
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '23', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', out], check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, out)
    print('wrote', os.path.relpath(out, ROOT))


def synthetic():
    from synth import look_at, render, swing
    cal = Calibration(os.path.join(ROOT, 'calibration', 'stereo.json'))
    m = Model()
    s = m.swords[0]
    T_wc = look_at(np.array([0.45, -1.0, 0.35]), np.array([0.45, 0.0, 0.35]))
    Tcw = np.linalg.inv(T_wc)
    wp = os.path.join(OUT, '_world.json')
    with open(wp, 'w') as fh:
        json.dump({'rig': 'synthetic', 'T_world_cam1': T_wc.tolist()}, fh)
    trs = [Tracker(m, cal, world=wp, rigid=True, contours=False, roi=r) for r in (False, True)]
    tmp = os.path.join(OUT, '_synthetic.avi')
    wr = None
    cnt = [0, 0]
    N = 110
    for k in range(N):
        t = k / 30.0
        T = swing(0.15)
        T[:3, 3] += np.array([0.0, t, 0.0])                   # walks away at 1 m/s
        Tc = Tcw @ T
        bodies = [(s.base, Tc), (s.tip, Tc @ s.T_base_tip)]
        f1 = render(cal, bodies, 0, rng=np.random.default_rng(k))
        f2 = render(cal, bodies, 1, rng=np.random.default_rng(k + 100))
        msgs = [tr.process(f1, f2, t)[0] for tr in trs]
        zoom = project(trs[0], T_wc[:3, :3] @ Tc[:3, 3] + T_wc[:3, 3])          # the true base cube
        pans = []
        for j, (tr, name) in enumerate(zip(trs, ('ROI OFF', 'ROI ON'))):
            cnt[j] += int(msgs[j]['head']['base_seen'] or msgs[j]['head']['tip_seen'])
            pans.append(panel(tr, f1, f2, msgs[j], f'{name}   distance {1.0 + t:.2f} m', (cnt[j], k + 1), zoom))
        frame = np.hstack(pans)
        if wr is None:
            wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), 15, frame.shape[1::-1])
        wr.write(frame)
    wr.release()
    os.remove(wp)
    encode(tmp, os.path.join(OUT, 'synthetic_walkaway_roi_off_vs_on.mp4'))


def session(d, sword, L):
    cal = Calibration(os.path.join(ROOT, 'calibration', 'stereo.json'))
    m = Model()
    spec = f"video:{os.path.join(d, 'raw.avi')},sbs"

    def trackers():
        return [Tracker(m, cal, world='camera', rigid=True, roi=r) for r in (False, True)]
    # pass 1: where does ROI gain the most measured frames for this sword?
    trs = trackers()
    src = Source(spec)
    gain = []
    while True:
        r = src.read()
        if r is None:
            break
        g = []
        for tr in trs:
            msg = next(x for x in tr.process(*r) if x['head']['sword'] == sword)
            g.append(int(msg['head']['base_seen'] or msg['head']['tip_seen']))
        gain.append(g[1] - g[0])
    src.close()
    gain = np.array(gain)
    if len(gain) <= L:
        start = 0
    else:
        cs = np.convolve(gain, np.ones(L), 'valid')
        start = int(np.argmax(cs))
    print(f'{os.path.basename(d)} {sword}: ROI gains {int(gain.sum())} measured frames overall; clip frames '
          f'{start}-{start + L} (+{int(gain[start:start + L].sum())})')
    # pass 2: render that window (trackers run from the start so their state is identical to pass 1)
    trs = trackers()
    src = Source(spec)
    tmp = os.path.join(OUT, '_session.avi')
    wr = None
    cnt = [0, 0]
    k = -1
    zoom = None
    while True:
        r = src.read()
        k += 1
        if r is None or k >= start + L:
            break
        f1, f2, t = r
        msgs = [next(x for x in tr.process(f1, f2, t) if x['head']['sword'] == sword) for tr in trs]
        if k < start:
            continue
        h = msgs[1]['head']
        if h['valid'] or h['source'] in ('ghost', 'predicted'):
            zoom = project(trs[1], msgs[1]['p1'])                             # best estimate: the ROI-on tracker
        pans = []
        for j, (tr, name) in enumerate(zip(trs, ('ROI OFF', 'ROI ON'))):
            cnt[j] += int(msgs[j]['head']['base_seen'] or msgs[j]['head']['tip_seen'])
            pans.append(panel(tr, f1, f2, msgs[j], f'{name}   {sword}   frame {k}', (cnt[j], k - start + 1), zoom))
        frame = np.hstack(pans)
        if wr is None:
            wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), 10, frame.shape[1::-1])
        wr.write(frame)
    src.close()
    wr.release()
    encode(tmp, os.path.join(OUT, f'{os.path.basename(d)}_{sword}_roi_off_vs_on.mp4'))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['synthetic', 'session'])
    ap.add_argument('dir', nargs='?')
    ap.add_argument('--sword', default='sword_1')
    ap.add_argument('--len', type=int, default=150)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.mode == 'synthetic':
        synthetic()
    else:
        session(a.dir, a.sword, a.len)


if __name__ == '__main__':
    main()
