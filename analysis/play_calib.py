#!/usr/bin/env python3
"""Offline analysis of a /play-calibrate recording (prompt 270): what the browser measured, checked against the footage.

    python analysis/play_calib.py <session_id> [--sessions data/game/sessions]

Reads the uploaded session (session.json: meta.calibration = the wizard's steps + results, frames[].px = every tag's
corners in full-resolution pixels; feed.webm = the camera footage) and writes <session>/analysis/:
- calib.json: the browser's results (distance scale / field of view, raw noise, the Kalman grid's best) next to an
  independent focal length from the tag squares of all steps (calibration/auto_sword.py self_calibrate: each tag is
  a small planar target), and the depth scale that implies (browser focal / self-calibrated focal: > 1 = the browser
  puts the sword that much farther away);
- camera_selfcal.json: that focal length as a single-camera calibration (meshcalibrate-calibration/1), usable as
  `--calib` for analysis/sword_analysis.py on the same feed.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'calibration'))
from auto_sword import self_calibrate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session')
    ap.add_argument('--sessions', default=os.path.join(ROOT, 'data', 'game', 'sessions'))
    a = ap.parse_args()
    d = os.path.join(a.sessions, a.session)
    s = json.load(open(os.path.join(d, 'session.json')))
    meta, frames = s['meta'], s['frames']
    cal = meta.get('calibration')
    if not cal:
        print('note: no meta.calibration (not a /play-calibrate run, or it was stopped early): footage checks only')
    cam = meta['camera']
    W = cam['width'] // (2 if cam.get('mode') == 'sbs' else 1)
    H = cam['height']
    obs = []
    for f in frames:
        px = (f.get('px') or [None])[0]
        for m in px or []:
            obs.append((f.get('fn'), m['id'], np.array(m['c'], float)))
    K, D, how = self_calibrate(obs, (W, H))
    f_self = float(K[0, 0])
    Kb = np.array(cam['intrinsics_eye0'], float).reshape(3, 3)
    res = cal.get('results', {}) if cal else {}
    fov_page = (res.get('distance') or {}).get('fov_deg') or cam.get('fov_deg')
    f_page = (W / 2) / math.tan(math.radians(fov_page) / 2) if fov_page else Kb[0, 0] * W / cam['proc_width']
    out = {'session': a.session, 'camera': cam.get('label'), 'image_size': [W, H], 'tag_observations': len(obs),
           'browser': {'fov_deg': fov_page, 'focal_px': round(f_page, 1), 'results': res, 'steps': (cal or {}).get('steps')},
           'self_calibration': {'how': how, 'focal_px': round(f_self, 1), 'k1': round(float(D[0]), 4),
                                'fov_deg': round(2 * math.degrees(math.atan(W / 2 / f_self)), 2)},
           'depth_scale_browser_over_selfcal': round(f_page / f_self, 3)}
    od = os.path.join(d, 'analysis')
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, 'calib.json'), 'w'), indent=1)
    json.dump({'format': 'meshcalibrate-calibration/1',
               'camera': f"{cam.get('label', 'camera')} (self-calibrated from the tag squares of /play-calibrate {a.session})",
               'image_size': [W, H], 'K': np.round(K, 6).tolist(), 'dist': np.round(D, 6).tolist(),
               'source': os.path.join(d, 'session.json')}, open(os.path.join(od, 'camera_selfcal.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
    print('->', od)


if __name__ == '__main__':
    main()
