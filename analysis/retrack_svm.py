#!/usr/bin/env python3
"""Re-track an SVM capture's recording with the CURRENT tracker, keeping its labels (after a tracker fix, old
captures don't need to be redone).

    python analysis/retrack_svm.py data/svm/guards_20261129_011824.csv
    make svm-retrack CSV=data/svm/guards_20261129_011824.csv

The capture's session recording (raw.avi + frames.csv timestamps) is run through the tracker with the flags the
capture used (meta tracker_flags, upright camera frame, --place if the capture was fpv). The labels, phases, prompts
and reps of the original CSV are joined by frame number. The fencer frame is rebuilt the way the capture tool builds
it: each completed Langort hold resets the reference to that hold's median hilt. Writes
data/svm/retracked/guards_<time>.csv + .json (same columns; train with
python analysis/train_guard_svm.py data/svm/retracked/*.csv).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'capture'))
import svm_guards as sg  # noqa: E402
from shinai.camera import Calibration, Source  # noqa: E402
from shinai.guard_features import FEATURES, FencerFrame  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.stream import CSV_FIELDS, to_row  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'svm', 'retracked'))
    a = ap.parse_args()
    meta = json.load(open(a.csv[:-4] + '.json'))
    sess = meta['session_dir']
    sess = sess if os.path.isabs(sess) else os.path.join(ROOT, sess)
    smeta = json.load(open(os.path.join(sess, 'meta.json')))
    flags = meta.get('tracker_flags') or {}
    orig = list(csv.DictReader(open(a.csv)))
    lab_rows = [r for r in orig if r['label']]
    sword = max({r['sword'] for r in lab_rows}, key=lambda s: sum(r['sword'] == s for r in lab_rows))
    by_frame = {int(r['frame']): r for r in orig if r['sword'] == sword}

    calib = smeta.get('calibration') or os.path.join(ROOT, 'calibration', 'stereo.json')
    calib = calib if os.path.isabs(calib) else os.path.join(ROOT, calib)
    cal = Calibration(calib)
    model = Model()
    tr = Tracker(model, cal, world='camera', rigid=flags.get('rigid', True), contours=flags.get('contours', True),
                 shaft_lines=flags.get('shaft_lines', True), roi=flags.get('roi', True),
                 noise=flags.get('noise', 'adaptive'))
    fid = None
    place = None
    for line in open(os.path.join(sess, 'stream.jsonl')):           # the capture's frame name (fpv: @place(...))
        m = json.loads(line)
        if 'head' in m:
            fid = m['head'].get('frame_id', '')
            break
    if fid and '@place(' in fid:
        place = [float(v) for v in fid.split('@place(')[1].rstrip(')').split(',')]
        x, y, z, yaw = place
        c, sn = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        tr.world.T = np.array([[c, -sn, 0, x], [sn, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]]) @ tr.world.T
        tr.world.name = fid
    raw = next((q for q in (os.path.join(sess, 'raw.avi'), os.path.join(sess, 'raw.mp4')) if os.path.exists(q)),
               os.path.join(sess, 'raw.avi'))                  # raw.mp4: a packaged dataset (package_dataset.py)
    src = Source(f'video:{raw}' + (',sbs' if cal.stereo else ''))
    frame_fr = FencerFrame(view='auto')
    os.makedirs(a.out, exist_ok=True)
    base = os.path.basename(a.csv)
    if base.startswith('labels'):                                  # a dataset capture: captures/<id>/labels.csv
        base = f'guards_{os.path.basename(os.path.dirname(os.path.abspath(a.csv)))}.csv'
    out = os.path.join(a.out, base)
    fh = open(out, 'w', newline='')
    w = csv.writer(fh)
    w.writerow(CSV_FIELDS + sg.EXTRA_FIELDS)
    hold_hilts, hold_dirs, hold_spines, cur_hold, n, n_lab = [], [], [], None, 0, 0
    mirror = {}
    t0 = time.time()
    while True:
        r = src.read()
        if r is None:
            break
        f1, f2, t = r
        k = tr.frame
        for m in tr.process(f1, f2, t):
            if m['head']['sword'] != sword:
                continue
            mirror = m['head'].get('mirror', mirror)
            o = by_frame.get(k)
            label = o['label'] if o else ''
            hold = (label, o['rep']) if o and label not in ('', 'transition', 'cut_check') else None
            if cur_hold and hold != cur_hold:                      # a hold ended: Langort resets the reference
                if cur_hold[0] == 'langort' and len(hold_hilts) >= 3:
                    frame_fr.set_reference(hold_hilts, frame_fr.view_of(m), hold_dirs, hold_spines)
                hold_hilts, hold_dirs, hold_spines = [], [], []
            cur_hold = hold
            h = m['head']
            measured = bool(h['base_seen'] or h['tip_seen'])
            if measured:
                frame_fr.observe(m)
                if hold:
                    hold_hilts.append(np.asarray(m['p1'], float))
                    dd = np.asarray(m['p2'], float) - np.asarray(m['p1'], float)
                    hold_dirs.append(dd / max(np.linalg.norm(dd), 1e-9))
                    hold_spines.append(np.asarray(h.get('spine', [0, 0, 1]), float))
            view, srcf, f = frame_fr.features(m)
            wv = (h.get('kf') or {}).get('w')
            ok = sg.rule_ok(label, f['elev_deg'], sg.toward_of(f), f['hilt_x'] if srcf == 'langort' else None,
                            level_known=not (view == 'fpv' and srcf != 'langort')) if hold else ''
            w.writerow(to_row(m) + [int(measured), round(f['tip_speed'], 4), round(f['base_speed'], 4),
                                    round(float(np.linalg.norm(wv)) if wv is not None else 0.0, 4),
                                    round(f['elev_deg'], 2), round(sg.toward_of(f), 3), label,
                                    o['phase'] if o else '', o['prompt'] if o else '', o['rep'] if o else '',
                                    int(ok) if ok != '' else '', view, srcf] + [round(float(f[q]), 4) for q in FEATURES])
            n += 1
            n_lab += bool(hold and measured)
        if k % 200 == 0:
            print(f'frame {k}  {k / max(time.time() - t0, 1e-6):.1f} fps', flush=True)
    src.close()
    fh.close()
    sha = subprocess.check_output(['git', 'rev-parse', '--short=7', 'HEAD'], cwd=ROOT, text=True).strip()
    meta2 = dict(meta, retracked_from=os.path.relpath(a.csv, ROOT), retracked_at_commit=sha,
                 csv=os.path.relpath(out, ROOT), rows=n, mirror=mirror)
    with open(out[:-4] + '.json', 'w') as fh:
        json.dump(meta2, fh, indent=1)
    print(f'wrote {os.path.relpath(out, ROOT)}: {n} rows, {n_lab} measured labelled; tip mirror fixes {mirror}')


if __name__ == '__main__':
    main()
