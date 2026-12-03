#!/usr/bin/env python3
"""The WEARER's own hands in the sparring footage (both eyes) from MediaPipe's hand landmarker (offline; runs in the
TOOLS venv: `uv pip install mediapipe` there; `make fights-hands`). 2-D only: analysis/fight_wearer_hands.py (main
venv) triangulates them and fuses them into the wearer's sword.

    <tools venv>/bin/python analysis/fight_hands_detect.py data/datasets/shinai_takes_20261129 [--takes 133104]
        [--rate 20] [--jobs 3]

Model: data/models/hand_landmarker.task (MediaPipe Hand Landmarker, float16, Apache-2.0, 7.8 MB:
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task).
Per frame at --rate Hz, each eye separately (IMAGE mode, up to MAX_HANDS hands, the opponent's may be found too;
the fusion keeps the near, large ones). Output data/fights/<dataset>/<take>/wearer_hands.csv: frame, t (capture
time, as poses.csv), eye (0 left / 1 right), hand, handed (Left / Right as MediaPipe labels it), score, the 21
landmarks in pixels of that eye (lmK_u, lmK_v).
"""
import argparse
import csv
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'fights')
MODEL = os.path.join(ROOT, 'data', 'models', 'hand_landmarker.task')
MAX_HANDS = 4
MIN_CONF = 0.4
FIELDS = ['frame', 't', 'eye', 'hand', 'handed', 'score'] + [f'lm{k}_{c}' for k in range(21) for c in 'uv']


def detect_take(take_dir, out_dir, rate, limit=0):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_hands=MAX_HANDS,
        min_hand_detection_confidence=MIN_CONF, min_hand_presence_confidence=MIN_CONF))
    cap_t = {}
    for r in csv.DictReader(open(os.path.join(out_dir, 'poses.csv'))):
        if r['cap_t']:
            cap_t.setdefault(int(r['frame']), float(r['cap_t']))
    cap = cv2.VideoCapture(os.path.join(take_dir, 'video.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 119.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    step = max(1, int(round(fps / rate)))
    want = list(range(0, n, step))
    if limit:
        want = [want[i] for i in np.linspace(0, len(want) - 1, min(limit, len(want))).round().astype(int)]
    want_s = set(want)
    rows, t0, k, hands_frames = [], time.time(), 0, 0
    last = want[-1] if want else -1
    while k <= last:
        if k not in want_s:
            if not cap.grab():
                break
            k += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        found = 0
        for eye in (0, 1):
            rgb = np.ascontiguousarray(cv2.cvtColor(img[:, eye * eye_w:(eye + 1) * eye_w], cv2.COLOR_BGR2RGB))
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            for h, (pts, hd) in enumerate(zip(res.hand_landmarks, res.handedness)):
                uv = [(p.x * eye_w, p.y * rgb.shape[0]) for p in pts]
                rows.append([k, f'{cap_t.get(k, k / fps):.6f}', eye, h, hd[0].category_name, round(hd[0].score, 3)] +
                            [round(c, 1) for p in uv for c in p])
                found += eye == 0
        hands_frames += found > 0
        k += 1
    cap.release()
    with open(os.path.join(out_dir, 'wearer_hands.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        w.writerows(rows)
    info = {'take': os.path.basename(take_dir), 'frames': len(want), 'frames_with_hands_left': hands_frames,
            'detections': len(rows), 'rate_hz': round(fps / step, 2), 'seconds': round(time.time() - t0, 1)}
    json.dump(info, open(os.path.join(out_dir, 'wearer_hands.json'), 'w'), indent=1)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--takes')
    ap.add_argument('--rate', type=float, default=20.0)
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    ds = os.path.abspath(a.dataset)
    jobs = []
    for td in sorted(glob.glob(os.path.join(ds, 'takes', '*'))):
        if a.takes and not any(os.path.basename(td).endswith(x) for x in a.takes.split(',')):
            continue
        od = os.path.join(OUT, os.path.basename(ds), os.path.basename(td))
        if not os.path.exists(os.path.join(od, 'poses.csv')):
            continue
        if os.path.exists(os.path.join(od, 'wearer_hands.csv')) and not a.force and not a.limit:
            print('done already:', os.path.basename(td))
            continue
        jobs.append((td, od))
    with ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for info in ex.map(detect_take, *zip(*jobs), [a.rate] * len(jobs), [a.limit] * len(jobs)) if jobs else []:
            print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
