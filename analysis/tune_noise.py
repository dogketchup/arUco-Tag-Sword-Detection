#!/usr/bin/env python3
"""Tune the detection-based measurement noise so the Kalman filter is CONSISTENT on real footage.

    python analysis/tune_noise.py [--passes 3] [--max-frames 500] SOURCE@CALIB [SOURCE@CALIB ...]

A filter is consistent when its measurement noise matches reality. Test: the normalised innovation squared
    NIS = y^T S^-1 y,   y = measurement - prediction,   S = H P H^T + R
of a 3-number measurement follows chi-square(3) (median 2.37) if R (and the prediction P) are right. Too-small R
(over-confident) gives big NIS; too-big R (timid) gives small NIS. Per detection family (stereo / mono / tags +
contours / contours only) this runs the tracker (rigid filter), takes the median position NIS of the accepted cube
measurements, and rescales that family's k by sqrt(median / 2.37); same for the orientation (ROT_K). A few passes
converge (the prediction P depends on R too). Prints the per-family / per-distance table and the final constants to
paste into shinai/tracker.py (NOISE_K, ROT_K).
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import shinai.tracker as T  # noqa: E402
from shinai.camera import Calibration, Source  # noqa: E402
from shinai.model import Model  # noqa: E402

MED_CHI2_3 = 2.366


def run(spec, calib, max_frames, shaft_lines=True):
    cal = Calibration(calib)
    tr = T.Tracker(Model(), cal, world='camera', rigid=True, shaft_lines=shaft_lines)
    out = []
    src = Source(spec)
    n = 0
    while n < max_frames:
        r = src.read()
        if r is None:
            break
        for m in tr.process(*r):
            for x in m['head'].get('meas', []):
                if x.get('k') == 'cube' and x.get('used') and x.get('nis') is not None:
                    out.append(x)
        n += 1
    src.close()
    return out


def table(rows):
    print(f"{'family':9s} {'n':>5s} {'NIS med':>8s} {'NIS mean':>8s} {'rot NIS med':>11s}   by distance (median NIS: <1 m | 1-2 m | >2 m)")
    stats = {}
    for fam in ('stereo', 'mono', 'contour+', 'contour'):
        r = [x for x in rows if x['family'] == fam]
        if len(r) < 10:
            continue
        nis = np.array([x['nis'] for x in r])
        rn = np.array([x['nis_r'] for x in r if x.get('nis_r') is not None and x.get('rot_used')])
        d = np.array([x['dist_m'] for x in r])
        bins = [np.median(nis[(d >= a) & (d < b)]) if np.sum((d >= a) & (d < b)) >= 5 else np.nan
                for a, b in ((0, 1), (1, 2), (2, 99))]
        stats[fam] = (np.median(nis), np.median(rn) if len(rn) >= 10 else None)
        print(f"{fam:9s} {len(r):5d} {np.median(nis):8.2f} {np.mean(nis):8.2f} "
              f"{(np.median(rn) if len(rn) >= 10 else float('nan')):11.2f}   " + ' | '.join(f'{b:5.2f}' for b in bins))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sources', nargs='+', help='SOURCE@CALIB, e.g. video:clip.mov@calibration/iphone15pro_landscape.json')
    ap.add_argument('--passes', type=int, default=3)
    ap.add_argument('--max-frames', type=int, default=500)
    a = ap.parse_args()
    for p in range(a.passes + 1):
        rows = []
        for sc in a.sources:
            spec, calib = sc.rsplit('@', 1)
            rows += run(spec, calib, a.max_frames)
        print(f'\n== pass {p}: NOISE_K {T.NOISE_K}  ROT_K {T.ROT_K}')
        stats = table(rows)
        if p == a.passes:
            break
        for fam, (med, rmed) in stats.items():               # rescale towards median NIS = chi2(3) median
            T.NOISE_K[fam] = round(float(np.clip(T.NOISE_K[fam] * np.sqrt(med / MED_CHI2_3), 0.2, 10)), 3)
            if rmed is not None:
                T.ROT_K[fam] = round(float(np.clip(T.ROT_K[fam] * np.sqrt(rmed / MED_CHI2_3), 0.2, 10)), 3)
    print(f'\npaste into shinai/tracker.py:\nNOISE_K = {T.NOISE_K}\nROT_K = {T.ROT_K}')


if __name__ == '__main__':
    main()
