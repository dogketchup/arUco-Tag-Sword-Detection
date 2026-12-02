#!/usr/bin/env python3
"""Track the two-sword sparring takes of a raw-take dataset through the native pipeline (pass 1 of the fight
keyframe pipeline; analysis/fight_keyframes.py builds keyframes, interpolation, the interaction dataset and the
MuJoCo rendering from its output).

    python analysis/fight_track.py data/datasets/shinai_takes_20261129 [--takes 132904,133104] [--jobs 3]

Each take (`takes/<id>/video.mp4`: 1600x600 side-by-side stereo at ~119 fps, recorded with `make record-fast`,
the camera worn by one fencer) is run through Tracker.from_flags({}) = the `make up` set-up (Kalman, rigid-body
filter, ROI re-detection, shaft lines, contours) with the dataset's own calibration, in the camera's upright frame.
Output: data/fights/<dataset>/<take>/poses.csv - one row per sword per frame (shinai.stream CSV_FIELDS + base_seen,
measured, capture time from frames.csv).
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'data', 'fights')


def track_take(take_dir, cal_path, out_dir):
    import cv2
    cv2.setNumThreads(2)
    from shinai.camera import Calibration, Source
    from shinai.model import Model
    from shinai.stream import CSV_FIELDS, to_row
    from shinai.tracker import Tracker

    cal = Calibration(cal_path)
    tr = Tracker.from_flags(Model(), cal, {}, world='camera')
    src = Source(f'video:{os.path.join(take_dir, "video.mp4")},sbs')
    cap_t = []
    fcsv = os.path.join(take_dir, 'frames.csv')
    if os.path.exists(fcsv):
        rows = list(csv.reader(open(fcsv)))
        hdr = rows[0]
        col = next((i for i, h in enumerate(hdr) if h.strip().lower() in ('t', 'time', 'capture_t', 'unix_t')), None)
        start = 1 if col is not None else 0
        col = 1 if col is None and len(hdr) > 1 else (col or 0)
        for r in rows[start:]:
            try:
                cap_t.append(float(r[col]))
            except (ValueError, IndexError):
                pass
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, 'poses.csv.part')
    n_meas = {}
    t0 = time.time()
    with open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(CSV_FIELDS + ['base_seen', 'measured', 'cap_t'])
        while True:
            r = src.read()
            if r is None:
                break
            f1, f2, t = r
            k = tr.frame
            for m in tr.process(f1, f2, t):
                h = m['head']
                meas = int(bool(h.get('base_seen') or h.get('tip_seen')))
                n_meas[h['sword']] = n_meas.get(h['sword'], 0) + meas
                w.writerow(to_row(m) + [int(bool(h.get('base_seen'))), meas,
                                        f'{cap_t[k]:.6f}' if k < len(cap_t) else ''])
    src.close()
    os.replace(tmp, os.path.join(out_dir, 'poses.csv'))
    info = {'take': os.path.basename(take_dir), 'frames': tr.frame, 'measured_frames': n_meas,
            'calibration': os.path.relpath(cal_path, ROOT), 'flags': tr.flags(), 'world': 'camera_upright',
            'seconds': round(time.time() - t0, 1)}
    json.dump(info, open(os.path.join(out_dir, 'track.json'), 'w'), indent=1)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--takes', help='comma list of take ids (or their suffixes); default: every take')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--calib', help="stereo calibration (default: the dataset's calibration/stereo.json; for the 11-29 takes use calibration/stereo.json - the dataset ships the other camera unit's)")
    a = ap.parse_args()
    ds = os.path.abspath(a.dataset)
    cal = os.path.abspath(a.calib) if a.calib else os.path.join(ds, 'calibration', 'stereo.json')
    takes = sorted(glob.glob(os.path.join(ds, 'takes', '*')))
    if a.takes:
        want = a.takes.split(',')
        takes = [d for d in takes if any(os.path.basename(d).endswith(x) for x in want)]
    jobs = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for d in takes:
            out = os.path.join(OUT, os.path.basename(ds), os.path.basename(d))
            if os.path.exists(os.path.join(out, 'poses.csv')) and not a.force:
                print(f'{os.path.relpath(out, ROOT)}: already tracked (--force redoes it)')
                continue
            jobs.append(ex.submit(track_take, d, cal, out))
        for j in jobs:
            info = j.result()
            print(f"{info['take']}: {info['frames']} frames in {info['seconds']} s, measured {info['measured_frames']}",
                  flush=True)


if __name__ == '__main__':
    main()
