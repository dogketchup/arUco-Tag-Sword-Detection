#!/usr/bin/env python3
"""Pictures of the captured poses: one still per hold, from the session recording, plus a contact sheet.

    python analysis/svm_snapshots.py                         # the latest data/svm/guards_*.csv
    python analysis/svm_snapshots.py data/svm/guards_20261129_011824.csv [--raw]
    make svm-snapshots

For each guard and rep, the measured labelled frame closest to the middle of the hold is taken from the session's
combined.avi (annotated camera + MuJoCo; --raw: the left camera image of raw.avi). Written to
data/svm/guards_<time>_frames/<label>_rep<k>.jpg and contact_sheet.jpg (rows = guards, columns = reps), each
captioned with the label, the cube seen, the sanity rule and the pose plausibility (shinai/guard_features.py).
Needs the recording finalised (make down after the capture).
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from shinai.guard_features import plausible_row  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?')
    ap.add_argument('--raw', action='store_true', help='left camera image from raw.avi instead of combined.avi')
    ap.add_argument('--width', type=int, default=640, help='contact sheet cell width')
    a = ap.parse_args()
    path = a.csv or max(glob.glob(os.path.join(ROOT, 'data', 'svm', 'guards_*.csv')), key=os.path.getmtime)
    meta = json.load(open(path[:-4] + '.json'))
    sess = meta.get('session_dir')
    if not sess:
        sys.exit(f'{path}: no session_dir in the metadata (captured without a recording)')
    sess = sess if os.path.isabs(sess) else os.path.join(ROOT, sess)
    names = ('raw.avi', 'raw.mp4') if a.raw else ('combined.avi', 'preview.mp4')   # local capture / dataset
    video = next((os.path.join(sess, n) for n in names if os.path.exists(os.path.join(sess, n))),
                 os.path.join(sess, names[0]))
    if not os.path.exists(video):
        sys.exit(f'{video} missing (stop the capture with make down so the recording is finalised)')
    rows = [r for r in csv.DictReader(open(path)) if r['measured'] == '1' and r['label'] not in ('', 'transition',
                                                                                                'cut_check')]
    holds = {}
    for r in rows:
        holds.setdefault((r['label'], r['rep']), []).append(r)
    out = path[:-4] + '_frames'
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(video)
    guards = list(meta['guards'])
    reps = sorted({k[1] for k in holds}, key=int)
    cells = {}
    for (g, rep), rr in holds.items():
        rr.sort(key=lambda r: float(r['t']))
        r = rr[len(rr) // 2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r['frame']))
        ok, img = cap.read()
        if not ok:
            continue
        if a.raw:
            img = img[:, :img.shape[1] // 2]
        ok_pose, why = plausible_row(r)
        n_ok = sum(plausible_row(x)[0] for x in rr)
        cap_txt = [f'{g}  rep {rep}  frame {r["frame"]}',
                   f'{r["source"]}  rule {"ok" if r["rule_ok"] == "1" else "WARN"}  '
                   f'pose {"ok" if ok_pose else "IMPLAUSIBLE: " + why}  ({n_ok}/{len(rr)} frames ok)']
        bar = np.zeros((70, img.shape[1], 3), np.uint8)
        for k, txt in enumerate(cap_txt):
            col = (255, 255, 255) if k == 0 else ((90, 230, 90) if ok_pose and r['rule_ok'] == '1' else (80, 140, 255))
            cv2.putText(bar, txt, (10, 28 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        img = np.vstack([bar, img])
        cv2.imwrite(os.path.join(out, f'{g}_rep{rep}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cells[(g, rep)] = img
    cap.release()
    if not cells:
        sys.exit('no frames extracted')
    h0, w0 = next(iter(cells.values())).shape[:2]
    cw = a.width
    ch = int(h0 * cw / w0)
    sheet = np.full((ch * len(guards), cw * len(reps), 3), 30, np.uint8)
    for i, g in enumerate(guards):
        for j, rep in enumerate(reps):
            if (g, rep) in cells:
                sheet[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw] = cv2.resize(cells[(g, rep)], (cw, ch),
                                                                             interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out, 'contact_sheet.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'wrote {len(cells)} stills + contact_sheet.jpg to {os.path.relpath(out, ROOT)}')


if __name__ == '__main__':
    main()
