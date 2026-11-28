#!/usr/bin/env python3
"""Calibrate ANY camera (phone, webcam, action cam) using the shinai's measured base cube as the target.

    python calibration/calibrate_from_sword.py VIDEO [VIDEO ...] --out calibration/myphone.json [--sword sword_2]

The base cube's 16 tag corners are known 3D points once the cube was measured (capture/solve_cube.py), so the
cube works like a 3D checkerboard: every frame that shows 2+ of its plates gives 8-16 known 3D points and their
pixels. cv2.calibrateCamera (non-planar target, so it needs a starting guess: several focal lengths are tried)
solves the focal length, principal point and radial distortion k1, k2. All videos must have the same size and
orientation (portrait and landscape clips need separate runs). Output = calibrate.py's calibration.json format,
usable as `python -m shinai track --source video:clip.mov --calib OUT` or by analysis/sword_analysis.py.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.model import Model  # noqa: E402
from shinai.pose import make_detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--sword', default='sword_2', help='which sword is in the videos (its base cube must be measured)')
    ap.add_argument('--every', type=int, default=2, help='use every Nth frame')
    ap.add_argument('--min-plates', type=int, default=2)
    a = ap.parse_args()
    sword = next(s for s in Model().swords if s.name == a.sword)
    body = sword.base
    plate_of = {}
    for k, ids in enumerate(sorted(body.ids)[i:i + 4] for i in range(0, len(body.ids), 4)):
        for i in ids:
            plate_of[i] = k
    det = make_detector()
    obj, img, size = [], [], None
    for v in a.videos:
        cap = cv2.VideoCapture(v)
        k = -1
        while True:
            ok, f = cap.read()
            if not ok:
                break
            k += 1
            if k % a.every:
                continue
            if size is None:
                size = (f.shape[1], f.shape[0])
            elif size != (f.shape[1], f.shape[0]):
                sys.exit(f'{v}: frame size {f.shape[1]}x{f.shape[0]} differs from {size} (run portrait/landscape separately)')
            d = det(f)
            ids = [i for i in d if i in body.ids]
            if len({plate_of[i] for i in ids}) >= a.min_plates and len(ids) >= 5:
                obj.append(body.points(ids).astype(np.float32))
                img.append(np.concatenate([d[i] for i in ids]).astype(np.float32))
        print(f'{os.path.basename(v)}: {len(obj)} usable cube views so far')
    if len(obj) < 15:
        sys.exit(f'only {len(obj)} views with {a.min_plates}+ plates: film the cube turned 45 deg to the camera, all over the frame')
    w, h = size
    best = None
    for f0 in (0.4, 0.6, 0.9, 1.3):                     # starting focal guesses, as fractions of the long side
        f0 *= max(w, h)
        K0 = np.array([[f0, 0, w / 2], [0, f0, h / 2], [0, 0, 1.0]])
        try:
            rms, K, D, _, _ = cv2.calibrateCamera(obj, img, size, K0, None, flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO
                                                  | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
        except cv2.error:
            continue
        if best is None or rms < best[0]:
            best = (rms, K, D)
    rms, K, D = best
    fov = (math.degrees(2 * math.atan(w / 2 / K[0, 0])), math.degrees(2 * math.atan(h / 2 / K[1, 1])))
    out = {'format': 'meshcalibrate-calibration/1', 'camera': f'self-calibrated from {a.sword} base cube', 'image_size': [w, h],
           'K': K.round(6).tolist(), 'dist': [round(float(v), 7) for v in D.ravel()], 'rms_px': round(float(rms), 4),
           'views': len(obj), 'videos': a.videos, 'fov_deg': [round(fov[0], 2), round(fov[1], 2)]}
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1)
    print(f'{len(obj)} views, {w}x{h}: rms {rms:.3f} px, f {K[0, 0]:.1f}, centre ({K[0, 2]:.1f}, {K[1, 2]:.1f}), '
          f'k1 {D.ravel()[0]:+.4f} k2 {D.ravel()[1]:+.4f}, FOV {fov[0]:.1f} x {fov[1]:.1f} deg -> {a.out}')


if __name__ == '__main__':
    main()
