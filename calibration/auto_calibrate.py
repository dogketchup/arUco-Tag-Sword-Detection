#!/usr/bin/env python3
"""Automatic stereo calibration: move the corner rig around in front of the camera, pairs are kept on their own.

    python calibration/auto_calibrate.py            # or: make calibrate
    python calibration/auto_calibrate.py --pairs 30 --max-time 300

A pair is kept when, in BOTH eyes, at least --min-tags rig tags are found (>= 4 shared), the image is sharp
(rig corners moved < 1.5 px since the previous frame: you are holding still) and the rig is somewhere NEW:
different image region (3 x 3 grid), different distance (near / mid / far by tag size) or turned > 15 deg from
every pair kept so far. The window shows the coverage grid; fill it, including the corners and far away.

When --pairs are kept (or Q is pressed with >= 8), it runs calibration/stereo_refine.py on them, checks the
result, and only if it is sane (baseline 40-80 mm, epipolar error < 1 px) installs it as calibration/stereo.json
and .yaml. The previous calibration is kept as stereo_<time>.json/.yaml, and the saved world frame
(calibration/world.json) is moved aside because a new camera means a new camera pose.
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.model import load_rig_body  # noqa: E402
from shinai.pose import make_detector  # noqa: E402

RIG = os.path.join(ROOT, 'ArucoPrintModels', 'Camera Calibration and Target 1', 'rig(2).json')



def _resolve_device(arg):
    import sys as _sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from shinai.camera import resolve_device
    return resolve_device(str(arg), 'sbs')


class PairCollector:
    """Keeps stereo pairs of the calibration rig on its own (the rules in the module docstring). Shared by this
    script's OpenCV window and the web UI's Calibration tab (shinai/web/calib.py)."""

    def __init__(self, frames_dir, rig_path=RIG, pairs=25, min_tags=5, still_px=3.0):
        self.frames_dir = frames_dir
        os.makedirs(frames_dir, exist_ok=True)
        self.rig = load_rig_body(rig_path, 'rig')
        self.det = make_detector('DICT_ARUCO_ORIGINAL')
        self.pairs, self.min_tags, self.still_px = pairs, min_tags, still_px
        self.kept = []             # (grid cell, distance bin, image-space orientation of the rig's corner spread)
        self.grid = np.zeros((3, 3), int)
        self.dist_bins = np.zeros(3, int)
        self.prev = None
        self.status, self.why = 'searching', ''
        self.last = ({}, {})       # this frame's rig tags per eye, for drawing

    @property
    def done(self):
        return len(self.kept) >= self.pairs

    def _rig_tags(self, img):
        return {i: c for i, c in self.det(img).items() if i in self.rig.ids}

    def _place(self, L, d1, shared):
        pts = np.concatenate([d1[i] for i in sorted(shared)])
        c = pts.mean(0)
        cell = (min(int(c[1] / L.shape[0] * 3), 2), min(int(c[0] / L.shape[1] * 3), 2))
        side = float(np.mean([np.linalg.norm(d1[i][0] - d1[i][1]) for i in shared]))
        dbin = 0 if side > 60 else (1 if side > 35 else 2)                   # near / mid / far
        # rig orientation: the normal of the rig is not available without intrinsics, so use the homography-free
        # proxy: the image-space orientation of the tag corner spread
        v = pts - c
        evals, evecs = np.linalg.eigh(v.T @ v)
        return pts, cell, dbin, np.r_[evecs[:, 1], evals[0] / max(evals[1], 1e-9)]

    def _keep(self, L, R, cell, dbin, orient, copy_from=None):
        n = len(self.kept)
        lp, rp = (os.path.join(self.frames_dir, f'{e}_{n:03d}.png') for e in ('left', 'right'))
        if copy_from:
            shutil.copy(copy_from[0], lp)
            shutil.copy(copy_from[1], rp)
        else:
            cv2.imwrite(lp, L)
            cv2.imwrite(rp, R)
        self.kept.append((cell, dbin, orient))
        self.grid[cell] += 1
        self.dist_bins[dbin] += 1
        return n

    def resume(self, folder):
        """Count the pairs of a previous stereo_frames_<time> folder (copied in)."""
        for l in sorted(glob.glob(os.path.join(folder, 'left_*.png'))):
            r = l.replace('left_', 'right_')
            if not os.path.exists(r):
                continue
            Li, Ri = cv2.imread(l), cv2.imread(r)
            d1, d2 = self._rig_tags(Li), self._rig_tags(Ri)
            shared = set(d1) & set(d2)
            if len(shared) < 4:
                continue
            _, cell, dbin, orient = self._place(Li, d1, shared)
            self._keep(Li, Ri, cell, dbin, orient, copy_from=(l, r))
        return len(self.kept)

    def step(self, L, R):
        """One stereo frame. Returns (status, why); status 'KEPT' when this pair was kept."""
        d1, d2 = self._rig_tags(L), self._rig_tags(R)
        self.last = (d1, d2)
        shared = set(d1) & set(d2)
        status, why = 'searching', ''
        if len(d1) >= self.min_tags and len(d2) >= self.min_tags and len(shared) >= 4:
            pts, cell, dbin, orient = self._place(L, d1, shared)
            prev = self.prev
            still = prev is not None and prev.shape == pts.shape and \
                float(np.max(np.linalg.norm(pts - prev, axis=1))) < self.still_px
            self.prev = pts
            new_place = all(not (k[0] == cell and k[1] == dbin) for k in self.kept)
            same = [k for k in self.kept if k[0] == cell and k[1] == dbin]
            new_turn = len(same) < 3 and all(abs(math.degrees(math.acos(min(1.0, abs(float(orient[:2] @ k[2][:2])))))) > 15
                                             or abs(orient[2] - k[2][2]) > 0.4 for k in same)
            if not still:
                status = 'hold still'
            elif new_place or new_turn:
                n = self._keep(L, R, cell, dbin, orient)
                status, why = 'KEPT', f'pair {n + 1}: {"new place" if new_place else "new angle"}'
                print(f'  kept pair {n + 1}/{self.pairs}  cell {cell} {"near mid far".split()[dbin]}  '
                      f'({len(d1)}/{len(d2)} tags)', flush=True)
                self.prev = None
            else:
                status = 'seen here already: move or turn the rig'
        else:
            self.prev = None
        self.status, self.why = status, why
        return status, why

    def draw(self, L, R, width=1600, hint='(Q: finish now)'):
        """The coverage view: rig tags in both eyes, the 3 x 3 grid over the left eye (red = still needed), status bar."""
        eye_w = L.shape[1]
        s = width / (2 * eye_w)
        vis = np.hstack([cv2.resize(L, None, fx=s, fy=s), cv2.resize(R, None, fx=s, fy=s)])
        for eye, dd in enumerate(self.last):
            for c in dd.values():
                cv2.polylines(vis, [((c + [eye * eye_w, 0]) * s).astype(np.int32)], True, (0, 255, 0), 1)
        gh, gw = vis.shape[0] // 3, (vis.shape[1] // 2) // 3
        for r in range(3):
            for cc in range(3):
                g = self.grid[r, cc]
                col = (0, 160, 0) if g >= 2 else ((0, 200, 255) if g == 1 else (0, 0, 200))
                cv2.rectangle(vis, (cc * gw + 2, r * gh + 2), ((cc + 1) * gw - 2, (r + 1) * gh - 2), col, 2)
                cv2.putText(vis, str(g), (cc * gw + 8, r * gh + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        bar = np.zeros((40, vis.shape[1], 3), np.uint8)
        db = self.dist_bins
        cv2.putText(bar, f'{len(self.kept)}/{self.pairs} pairs   near {db[0]} mid {db[1]} far {db[2]}   '
                         f'{self.status} {self.why}   {hint}', (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if self.status == 'KEPT' else (0, 220, 255), 2)
        return np.vstack([bar, vis])


def solve_and_install(frames_dir, out_dir, stamp, k3=False, install=True, log=print):
    """Run stereo_refine.py on the kept pairs; install the result as out_dir/stereo.json + .yaml only if it is sane
    (baseline 40-80 mm, epipolar error < 1 px). The previous calibration is kept as stereo_before_<stamp>.*, and the
    saved world frame (world.json) is moved aside because a new camera means a new camera pose.
    log(line) gets stereo_refine.py's output. Returns {ok, sane, installed, baseline_mm, rotation_deg, epipolar_px,
    json, message}."""
    out_json = os.path.join(out_dir, f'stereo_{stamp}_new.json')
    out_yaml = os.path.join(out_dir, f'stereo_{stamp}_new.yaml')
    proc = subprocess.Popen([sys.executable, '-u', os.path.join(ROOT, 'calibration', 'stereo_refine.py'),
                             '--left', os.path.join(frames_dir, 'left_*.png'),
                             '--right', os.path.join(frames_dir, 'right_*.png'),
                             '--out', out_json, '--yaml', out_yaml] + (['--k3'] if k3 else []),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        log(line.rstrip())
    if proc.wait():
        return {'ok': False, 'sane': False, 'installed': False, 'message': 'stereo_refine.py failed (see the log)'}
    with open(out_json) as fh:
        res = json.load(fh)
    base, epi = res['baseline_mm'], res['epipolar_sampson_px']['mean']
    sane = 40 <= base <= 80 and epi < 1.0
    out = {'ok': True, 'sane': sane, 'installed': False, 'baseline_mm': round(base, 2),
           'rotation_deg': round(res['rotation_deg'], 3), 'epipolar_px': round(epi, 3), 'json': out_json}
    log(f'result: baseline {base:.2f} mm, rotation {res["rotation_deg"]:.2f} deg, epipolar {epi:.3f} px -> '
        f'{"OK" if sane else "SUSPICIOUS"}')
    if not sane or not install:
        out['message'] = f'not installed. Result in {os.path.relpath(out_json, ROOT)}' + \
            ('' if sane else ' (check the frames / recapture)')
        log(out['message'])
        return out
    cur = os.path.join(out_dir, 'stereo.json')
    if os.path.exists(cur):
        shutil.move(cur, os.path.join(out_dir, f'stereo_before_{stamp}.json'))
        if os.path.exists(os.path.join(out_dir, 'stereo.yaml')):
            shutil.move(os.path.join(out_dir, 'stereo.yaml'), os.path.join(out_dir, f'stereo_before_{stamp}.yaml'))
    shutil.move(out_json, cur)
    shutil.move(out_yaml, os.path.join(out_dir, 'stereo.yaml'))
    world = os.path.join(out_dir, 'world.json')
    if os.path.exists(world):
        shutil.move(world, os.path.join(out_dir, f'world_before_{stamp}.json'))
    out.update(installed=True, json=cur,
               message=f'installed calibration/stereo.json + .yaml (previous kept as stereo_before_{stamp}.*); '
                       f'world frame reset - show the rig to lock it again. Re-run capture/solve_cube.py if the cube '
                       f'geometry should use this camera.')
    log(out['message'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--size', default='3200x1200', help='full side-by-side frame size')
    ap.add_argument('--pairs', type=int, default=25)
    ap.add_argument('--min-tags', type=int, default=5)
    ap.add_argument('--max-time', type=float, default=600, help='give up capturing after this many seconds')
    ap.add_argument('--rig', default=RIG)
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--out', default=os.path.join(ROOT, 'calibration'))
    ap.add_argument('--still-px', type=float, default=3.0, help='max rig corner motion between frames to count as held still')
    ap.add_argument('--resume', help='a previous stereo_frames_<time> folder: its pairs are copied in and count')
    ap.add_argument('--k3', action='store_true', help='pass --k3 to stereo_refine.py (3rd radial distortion term)')
    ap.add_argument('--no-install', action='store_true', help='solve but do not replace calibration/stereo.json')
    a = ap.parse_args()
    a.device = _resolve_device(a.device)             # 'auto' = the 3D USB Camera by USB id, or N, or vid:pid

    W, H = (int(v) for v in a.size.lower().split('x'))
    stamp = time.strftime('%Y%m%d_%H%M%S')
    frames_dir = os.path.join(a.out, f'stereo_frames_{stamp}')
    col = PairCollector(frames_dir, a.rig, a.pairs, a.min_tags, a.still_px)
    cap = cv2.VideoCapture(a.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        sys.exit(f'cannot open /dev/video{a.device}')
    for _ in range(10):
        cap.read()
    t0 = time.time()
    if a.resume:
        print(f'resumed {col.resume(a.resume)} pairs from {a.resume}')
    print(f'auto calibration: move the rig around (corners of the image, near and far, tilted). Keeping {a.pairs} pairs.')
    print(f'frames -> {frames_dir}')
    while not col.done and time.time() - t0 < a.max_time:
        ok, f = cap.read()
        if not ok:
            sys.exit('camera read failed')
        eye_w = f.shape[1] // 2
        L, R = f[:, :eye_w], f[:, eye_w:]
        col.step(L, R)
        if not a.headless:
            cv2.imshow('auto calibration: fill the grid (red = still needed)', col.draw(L, R))
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                break
    cap.release()
    cv2.destroyAllWindows()
    n = len(col.kept)
    print(f'{n} pairs kept in {time.time() - t0:.0f} s; grid\n{col.grid}\nnear/mid/far {col.dist_bins.tolist()}')
    if n < 8:
        sys.exit(f'only {n} pairs: need at least 8 (frames kept in {frames_dir})')
    res = solve_and_install(frames_dir, a.out, stamp, k3=a.k3, install=not a.no_install)
    if not res['ok']:
        sys.exit(res['message'])


if __name__ == '__main__':
    main()
