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
    os.makedirs(frames_dir, exist_ok=True)
    rig = load_rig_body(a.rig, 'rig')
    det = make_detector('DICT_ARUCO_ORIGINAL')
    cap = cv2.VideoCapture(a.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        sys.exit(f'cannot open /dev/video{a.device}')
    for _ in range(10):
        cap.read()

    kept = []                      # (grid cell, distance bin, normal vector of the rig in the left camera)
    grid = np.zeros((3, 3), int)
    dist_bins = np.zeros(3, int)
    prev = None
    t0 = time.time()
    if a.resume:
        for l in sorted(glob.glob(os.path.join(a.resume, 'left_*.png'))):
            r = l.replace('left_', 'right_')
            if not os.path.exists(r):
                continue
            Li, Ri = cv2.imread(l), cv2.imread(r)
            d1 = {i: c for i, c in det(Li).items() if i in rig.ids}
            d2 = {i: c for i, c in det(Ri).items() if i in rig.ids}
            shared = set(d1) & set(d2)
            if len(shared) < 4:
                continue
            pts = np.concatenate([d1[i] for i in sorted(shared)])
            c = pts.mean(0)
            cell = (min(int(c[1] / Li.shape[0] * 3), 2), min(int(c[0] / Li.shape[1] * 3), 2))
            side = float(np.mean([np.linalg.norm(d1[i][0] - d1[i][1]) for i in shared]))
            dbin = 0 if side > 60 else (1 if side > 35 else 2)
            v = pts - c
            evals, evecs = np.linalg.eigh(v.T @ v)
            n = len(kept)
            shutil.copy(l, os.path.join(frames_dir, f'left_{n:03d}.png'))
            shutil.copy(r, os.path.join(frames_dir, f'right_{n:03d}.png'))
            kept.append((cell, dbin, np.r_[evecs[:, 1], evals[0] / max(evals[1], 1e-9)]))
            grid[cell] += 1
            dist_bins[dbin] += 1
        print(f'resumed {len(kept)} pairs from {a.resume}')
    print(f'auto calibration: move the rig around (corners of the image, near and far, tilted). Keeping {a.pairs} pairs.')
    print(f'frames -> {frames_dir}')
    quit_early = False
    while len(kept) < a.pairs and time.time() - t0 < a.max_time:
        ok, f = cap.read()
        if not ok:
            sys.exit('camera read failed')
        eye_w = f.shape[1] // 2
        L, R = f[:, :eye_w], f[:, eye_w:]
        d1 = {i: c for i, c in det(L).items() if i in rig.ids}
        d2 = {i: c for i, c in det(R).items() if i in rig.ids}
        shared = set(d1) & set(d2)
        status, why = 'searching', ''
        if len(d1) >= a.min_tags and len(d2) >= a.min_tags and len(shared) >= 4:
            pts = np.concatenate([d1[i] for i in sorted(shared)])
            still = prev is not None and prev.shape == pts.shape and float(np.max(np.linalg.norm(pts - prev, axis=1))) < a.still_px
            prev = pts
            c = pts.mean(0)
            cell = (min(int(c[1] / L.shape[0] * 3), 2), min(int(c[0] / L.shape[1] * 3), 2))
            side = float(np.mean([np.linalg.norm(d1[i][0] - d1[i][1]) for i in shared]))
            dbin = 0 if side > 60 else (1 if side > 35 else 2)               # near / mid / far
            # rig orientation: normal of the best-fit plane through the image of the rig is not available without
            # intrinsics, so use the homography-free proxy: the image-space orientation of the tag corner spread
            v = pts - c
            evals, evecs = np.linalg.eigh(v.T @ v)
            orient = np.r_[evecs[:, 1], evals[0] / max(evals[1], 1e-9)]
            new_place = all(not (k[0] == cell and k[1] == dbin) for k in kept)
            same = [k for k in kept if k[0] == cell and k[1] == dbin]
            new_turn = len(same) < 3 and all(abs(math.degrees(math.acos(min(1.0, abs(float(orient[:2] @ k[2][:2])))))) > 15
                                             or abs(orient[2] - k[2][2]) > 0.4 for k in same)
            if not still:
                status, why = 'hold still', ''
            elif new_place or new_turn:
                n = len(kept)
                cv2.imwrite(os.path.join(frames_dir, f'left_{n:03d}.png'), L)
                cv2.imwrite(os.path.join(frames_dir, f'right_{n:03d}.png'), R)
                kept.append((cell, dbin, orient))
                grid[cell] += 1
                dist_bins[dbin] += 1
                status, why = 'KEPT', f'pair {n + 1}: {"new place" if new_place else "new angle"}'
                print(f'  kept pair {n + 1}/{a.pairs}  cell {cell} {"near mid far".split()[dbin]}  ({len(d1)}/{len(d2)} tags)')
                prev = None
            else:
                status, why = 'seen here already: move or turn the rig', ''
        else:
            prev = None
        if not a.headless:
            vis = cv2.resize(f, (1600, int(1600 * f.shape[0] / f.shape[1])))
            s = vis.shape[1] / f.shape[1]
            for eye, dd in ((0, d1), (1, d2)):
                for i, c in dd.items():
                    cv2.polylines(vis, [((c + [eye * eye_w, 0]) * s).astype(np.int32)], True, (0, 255, 0), 1)
            gh, gw = vis.shape[0] // 3, (vis.shape[1] // 2) // 3          # coverage grid over the left eye
            for r in range(3):
                for cc in range(3):
                    col = (0, 160, 0) if grid[r, cc] >= 2 else ((0, 200, 255) if grid[r, cc] == 1 else (0, 0, 200))
                    cv2.rectangle(vis, (cc * gw + 2, r * gh + 2), ((cc + 1) * gw - 2, (r + 1) * gh - 2), col, 2)
                    cv2.putText(vis, str(grid[r, cc]), (cc * gw + 8, r * gh + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            bar = np.zeros((40, vis.shape[1], 3), np.uint8)
            cv2.putText(bar, f'{len(kept)}/{a.pairs} pairs   near {dist_bins[0]} mid {dist_bins[1]} far {dist_bins[2]}   '
                             f'{status} {why}   (Q: finish now)', (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if status == 'KEPT' else (0, 220, 255), 2)
            cv2.imshow('auto calibration: fill the grid (red = still needed)', np.vstack([bar, vis]))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                quit_early = True
                break
    cap.release()
    cv2.destroyAllWindows()
    n = len(kept)
    print(f'{n} pairs kept in {time.time() - t0:.0f} s; grid\n{grid}\nnear/mid/far {dist_bins.tolist()}')
    if n < 8:
        sys.exit(f'only {n} pairs: need at least 8 (frames kept in {frames_dir})')

    out_json = os.path.join(a.out, f'stereo_{stamp}_new.json')
    out_yaml = os.path.join(a.out, f'stereo_{stamp}_new.yaml')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'calibration', 'stereo_refine.py'),
                        '--left', os.path.join(frames_dir, 'left_*.png'), '--right', os.path.join(frames_dir, 'right_*.png'),
                        '--out', out_json, '--yaml', out_yaml] + (['--k3'] if a.k3 else []))
    if r.returncode:
        sys.exit('stereo_refine.py failed')
    with open(out_json) as fh:
        res = json.load(fh)
    base, epi = res['baseline_mm'], res['epipolar_sampson_px']['mean']
    sane = 40 <= base <= 80 and epi < 1.0
    print(f'result: baseline {base:.2f} mm, rotation {res["rotation_deg"]:.2f} deg, epipolar {epi:.3f} px -> {"OK" if sane else "SUSPICIOUS"}')
    if not sane or a.no_install:
        print(f'not installed. Result in {out_json}' + ('' if sane else ' (check the frames / recapture)'))
        return
    cur = os.path.join(a.out, 'stereo.json')
    if os.path.exists(cur):
        shutil.move(cur, os.path.join(a.out, f'stereo_before_{stamp}.json'))
        if os.path.exists(os.path.join(a.out, 'stereo.yaml')):
            shutil.move(os.path.join(a.out, 'stereo.yaml'), os.path.join(a.out, f'stereo_before_{stamp}.yaml'))
    shutil.move(out_json, cur)
    shutil.move(out_yaml, os.path.join(a.out, 'stereo.yaml'))
    world = os.path.join(a.out, 'world.json')
    if os.path.exists(world):
        shutil.move(world, os.path.join(a.out, f'world_before_{stamp}.json'))
    print(f'installed calibration/stereo.json + .yaml (previous kept as stereo_before_{stamp}.*); world frame reset - '
          f'show the rig on the next run. Re-run capture/solve_cube.py if the cube geometry should use this camera.')


if __name__ == '__main__':
    main()
