"""Render a synthetic side-by-side stereo video of sword_1 swinging (+ ground truth CSV), for parity tests.

    python tests/make_synth_video.py OUT.avi [--frames 60]
"""
import argparse, csv, os, sys
import cv2
import numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'), os.path.dirname(os.path.abspath(__file__))]
from shinai.camera import Calibration  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.pose import T_from_rt  # noqa: E402
from synth import look_at, render, swing  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--frames', type=int, default=60)
a = ap.parse_args()
cal = Calibration(os.path.join(os.path.dirname(__file__), '..', 'calibration', 'stereo.json'))
s = Model().swords[0]
Tcw = np.linalg.inv(look_at(np.array([0.45, -1.15, 0.55]), np.array([0.45, 0.0, 0.35])))
w, h = cal.size[0]
vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'MJPG'), 30, (2 * w, h))
with open(os.path.splitext(a.out)[0] + '_truth.csv', 'w', newline='') as fh:
    wr = csv.writer(fh)
    wr.writerow(['frame', 'p1_x', 'p1_y', 'p1_z', 'p2_x', 'p2_y', 'p2_z'])   # camera-1 frame
    for k in range(a.frames):
        Tb = Tcw @ swing(k / 30)
        Tt = Tb @ T_from_rt([0, 0, 0], s.tip_in_base)
        B = [(s.base, Tb), (s.tip, Tt)]
        vw.write(np.hstack([render(cal, B, 0), render(cal, B, 1)]))
        wr.writerow([k, *Tb[:3, 3].round(6), *Tt[:3, 3].round(6)])
vw.release()
print('wrote', a.out)
