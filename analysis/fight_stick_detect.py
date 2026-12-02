#!/usr/bin/env python3
"""The OPPONENT's shinai in the sparring footage from an open-vocabulary detector + segmenter (offline; runs in the
TOOLS venv with torch: `make tools-venv`, then `make fights-stick`). 2-D only: analysis/fight_stick.py (main venv)
turns it into 3-D and fuses it into the opponent's sword.

    <tools venv>/bin/python analysis/fight_stick_detect.py data/datasets/shinai_takes_20261129 \
        [--takes 133104] [--rate 10] [--jobs 3] [--setup]

Models (Ultralytics, AGPL-3.0, kept in data/models/, never in git):
  YOLO-World v2 (yolov8s-worldv2) with the prompts CLASSES ("hockey stick", "stick", ...) baked in once by --setup
  (needs CLIP the first time) -> data/models/yolow_stick.pt; MobileSAM -> data/models/mobile_sam.pt.

Per take, the frames of opponent_pose.csv (analysis/fight_pose.py) where the opponent's wrists are seen, at --rate Hz,
LEFT eye only (the stereo baseline is 6 cm: at 2 m a 2-D line error of 1 deg already swamps the second eye's
information, so the 3-D comes from the hands + the sword's length instead, in fight_stick.py):
1. YOLO-World boxes (conf >= MIN_CONF; thin sticks score low; if none is near the hands, a second look at a
   crop of +-CROP shoulder widths around the hands, upscaled to IMGSZ) -> the box nearest the opponent's wrists (a wrist
   inside it, or within NEAR x shoulder width); boxes touching the bottom edge (the WEARER's own shinai enters from
   below) only if a wrist is inside;
2. MobileSAM, prompted with that box + the opponent's wrists, nose, shoulders and hips as NEGATIVE points (the box
   often holds the whole person), 3 candidate masks -> the most elongated one no thicker than MAX_THICK;
3. a robust line (cv2.fitLine, Huber) through the mask pixels -> centre, direction, the two ends along it,
   thickness and elongation (length / thickness >= MIN_ELONG = stick-like); the TIP is the end farther from the
   wrists (sign of the direction).
Output data/fights/<dataset>/<take>/opponent_stick.csv (+ .json stats, review_stick.jpg: a contact sheet of the
detections: the stick's ORIENTED box drawn from the line and thickness - an annotation only, nothing downstream
uses it; --review-only redraws it from the CSV without the models). Box / mask / line are in left-eye pixels of the video (eye width = video width / 2).
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'fights')
MODELS = os.path.join(ROOT, 'data', 'models')
WORLD_BASE = 'yolov8s-worldv2.pt'
WORLD = os.path.join(MODELS, 'yolow_stick.pt')
SAM_W = os.path.join(MODELS, 'mobile_sam.pt')
CLASSES = ['hockey stick', 'stick', 'bamboo sword', 'sword', 'baseball bat']
MIN_CONF = 0.03         # YOLO-World confidence (thin objects score low; the hands-distance rule does the rest)
NEAR = 0.6              # x shoulder width (px): how far from the nearest wrist a box may be
KP_CONF = 0.5
MIN_ELONG = 4.0         # mask length / thickness
MAX_THICK = 40.0        # px (800-px eye): the opponent's shinai at fighting distance is ~10-25 px thick; the
                        # wearer's own (near the camera) and a person's body are much thicker
NEG_KP = ('nose', 'l_shoulder', 'r_shoulder', 'l_hip', 'r_hip')   # SAM negative points: the opponent's body
IMGSZ = 640
CROP = 4.0              # x shoulder width: half-size of the zoomed second look around the hands (no box at first)
WRISTS = ('l_wrist', 'r_wrist')

FIELDS = ['frame', 't', 'found', 'cls', 'conf', 'n_boxes', 'box_x1', 'box_y1', 'box_x2', 'box_y2', 'cx', 'cy', 'dx', 'dy',
          'tip_u', 'tip_v', 'butt_u', 'butt_v', 'length_px', 'thick_px', 'area_px', 'sam_score', 'reason']


def setup():
    """Bake the prompts into a YOLO-World model (CLIP is needed only here) and fetch MobileSAM."""
    from ultralytics import SAM, YOLOWorld
    os.makedirs(MODELS, exist_ok=True)
    m = YOLOWorld(os.path.join(MODELS, WORLD_BASE) if os.path.exists(os.path.join(MODELS, WORLD_BASE)) else WORLD_BASE)
    m.set_classes(CLASSES)
    m.save(WORLD)
    SAM(SAM_W if os.path.exists(SAM_W) else 'mobile_sam.pt')
    for f in (WORLD_BASE, 'mobile_sam.pt'):                 # Ultralytics downloads into the cwd
        if os.path.exists(f) and not os.path.exists(os.path.join(MODELS, f)):
            os.replace(f, os.path.join(MODELS, f))
    print('ok:', WORLD, SAM_W)


def wrists_of(row):
    out = []
    for k in WRISTS:
        if row.get(f'{k}_c') not in ('', None) and float(row[f'{k}_c']) >= KP_CONF:
            out.append((float(row[f'{k}_u']), float(row[f'{k}_v'])))
    return np.array(out).reshape(-1, 2)


def negatives_of(row):
    out = list(map(tuple, wrists_of(row)))
    for k in NEG_KP:
        if row.get(f'{k}_c') not in ('', None) and float(row[f'{k}_c']) >= KP_CONF:
            out.append((float(row[f'{k}_u']), float(row[f'{k}_v'])))
    return np.array(out).reshape(-1, 2)


def shoulder_px(row):
    try:
        if min(float(row['l_shoulder_c']), float(row['r_shoulder_c'])) >= KP_CONF:
            return max(20.0, float(np.hypot(float(row['l_shoulder_u']) - float(row['r_shoulder_u']),
                                            float(row['l_shoulder_v']) - float(row['r_shoulder_v']))))
    except (KeyError, ValueError):
        pass
    return 60.0


def box_dist(b, P):
    """Distance from the points P to the box b (0 inside), the minimum over P."""
    dx = np.maximum(np.maximum(b[0] - P[:, 0], 0), P[:, 0] - b[2])
    dy = np.maximum(np.maximum(b[1] - P[:, 1], 0), P[:, 1] - b[3])
    return float(np.min(np.hypot(dx, dy)))


def pick_box(boxes, confs, W, scale, H):
    best, best_s = None, 0.0
    for b, c in zip(boxes, confs):
        d = box_dist(b, W)
        if d > NEAR * scale:
            continue
        if b[3] >= H - 2 and d > 0:                          # touches the bottom: the wearer's own shinai
            continue
        s = c * (1.0 - 0.5 * d / (NEAR * scale))
        if s > best_s:
            best, best_s = (b, c), s
    return best


def run_world(world, img):
    res = world.predict(img, imgsz=IMGSZ, conf=MIN_CONF, verbose=False)[0]
    if not len(res.boxes):
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    return (res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int))


def fit_line(mask, W):
    """Mask -> centre, unit direction (towards the TIP = away from the wrists), tip, butt, length, thickness."""
    import cv2
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return None
    P = np.stack([xs, ys], 1).astype(np.float32)
    if len(P) > 4000:
        P = P[np.random.default_rng(0).choice(len(P), 4000, replace=False)]
    dx, dy, cx, cy = cv2.fitLine(P, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    d = np.array([dx, dy], float)
    c = np.array([cx, cy], float)
    s = (P - c) @ d
    perp = (P - c) @ np.array([-d[1], d[0]])
    a, b = c + d * np.percentile(s, 1), c + d * np.percentile(s, 99)
    length = float(np.linalg.norm(b - a))
    thick = float(2.0 * np.percentile(np.abs(perp), 90))
    wm = W.mean(0)
    if np.linalg.norm(a - wm) > np.linalg.norm(b - wm):        # tip = the end away from the hands
        a, b = b, a
    d = (b - a) / max(length, 1e-9)
    return c, d, b, a, length, max(thick, 1.0), int(mask.sum())


def detect_take(take_dir, out_dir, rate, limit=0, review_n=12):
    import cv2
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    from ultralytics import YOLOWorld
    from ultralytics.models.sam import Predictor as SAMPredictor
    world = YOLOWorld(WORLD)
    sam = SAMPredictor(overrides=dict(model=SAM_W, imgsz=1024, verbose=False, save=False))
    pose_csv = os.path.join(out_dir, 'opponent_pose.csv')
    if not os.path.exists(pose_csv):
        return {'take': os.path.basename(take_dir), 'error': 'no opponent_pose.csv (make fights-pose first)'}
    rows = {int(r['frame']): r for r in csv.DictReader(open(pose_csv)) if r['mode'] != 'none'}
    cap = cv2.VideoCapture(os.path.join(take_dir, 'video.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 119.0
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    step = max(1, int(round(fps / rate)))
    want = []
    for f in sorted(f for f in rows if len(wrists_of(rows[f]))):          # pose frames with the wrists seen
        if not want or f - want[-1] >= step:
            want.append(f)
    if limit:
        want = want[::max(1, len(want) // limit)][:limit]
    stats = {'frames': len(want), 'found': 0, 'no_box': 0, 'not_stick': 0}
    review = []
    tmp = os.path.join(out_dir, 'opponent_stick.csv.part')
    t0 = time.time()
    with open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for f in want:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            L = np.ascontiguousarray(img[:, :eye_w])
            H = L.shape[0]
            r = rows[f]
            W = wrists_of(r)
            base = [f, r['t']]
            sp = shoulder_px(r)
            boxes, confs, clss = run_world(world, L)
            pick = pick_box(boxes, confs, W, sp, H)
            zoom = 0
            if pick is None:                                         # second look: zoom in on the hands
                cx, cy = W.mean(0)
                h = CROP * sp
                x0, y0 = int(max(0, cx - h)), int(max(0, cy - h))
                x1, y1 = int(min(L.shape[1], cx + h)), int(min(H, cy + h))
                if x1 - x0 > 32 and y1 - y0 > 32:
                    b2, c2, k2 = run_world(world, L[y0:y1, x0:x1])
                    b2 = b2 + [x0, y0, x0, y0]
                    pick = pick_box(b2, c2, W, sp, H)
                    if pick is not None:
                        boxes, confs, clss, zoom = b2, c2, k2, 1
            stats['zoomed'] = stats.get('zoomed', 0) + zoom
            if pick is None:
                stats['no_box'] += 1
                w.writerow(base + [0, '', '', len(boxes)] + [''] * (len(FIELDS) - 7) + ['no box near the hands'])
                continue
            b, c = pick
            j = int(np.flatnonzero((boxes == b).all(1))[0])
            Ng = negatives_of(r)
            sam.set_image(L)
            sr = sam(bboxes=[b.tolist()], points=[Ng.tolist()], labels=[[0] * len(Ng)], multimask_output=True)[0]
            sam.reset_image()
            best, why = None, 'no mask'
            if sr.masks is not None:
                scores = sr.boxes.conf.cpu().numpy() if sr.boxes is not None and len(sr.boxes) else np.zeros(len(sr.masks))
                for mi, m in enumerate(sr.masks.data.cpu().numpy() > 0.5):
                    fl = fit_line(m, W)
                    if fl is None:
                        continue
                    el = fl[4] / fl[5]
                    if fl[5] > MAX_THICK:
                        why = f'mask too thick ({fl[5]:.0f} px)'
                    elif el < MIN_ELONG:
                        why = f'mask not stick-like (elongation {el:.1f})'
                    elif best is None or el > best[0]:
                        best = (el, fl, m, float(scores[mi]) if mi < len(scores) else np.nan)
            if best is None:
                stats['not_stick'] += 1
                w.writerow(base + [0, CLASSES[clss[j]], round(float(c), 3), len(boxes)] + [round(float(x), 1) for x in b]
                           + [''] * (len(FIELDS) - 11) + [why])
                continue
            _, fl, mask, sc = best
            cc, d, tip, butt, length, thick, area = fl
            stats['found'] += 1
            w.writerow(base + [1, CLASSES[clss[j]], round(float(c), 3), len(boxes)] + [round(float(x), 1) for x in b]
                       + [round(float(x), 2) for x in (*cc, *d)] + [round(float(x), 1) for x in (*tip, *butt)]
                       + [round(length, 1), round(thick, 1), area, '' if not np.isfinite(sc) else round(sc, 3), ''])
            if len(review) < 400:
                review.append((f, L, b, mask, tip, butt, W, CLASSES[clss[j]], float(c), thick))
    cap.release()
    os.replace(tmp, os.path.join(out_dir, 'opponent_stick.csv'))
    if review:
        write_review(review, review_n, os.path.join(out_dir, 'review_stick.jpg'))
    info = {'take': os.path.basename(take_dir), 'rate_hz': round(fps / step, 2), **stats,
            'seconds': round(time.time() - t0, 1), 'classes': CLASSES, 'models': [os.path.relpath(WORLD, ROOT),
                                                                                os.path.relpath(SAM_W, ROOT)]}
    json.dump(info, open(os.path.join(out_dir, 'opponent_stick.json'), 'w'), indent=1)
    return info


def obb_corners(tip, butt, thick):
    """The ORIENTED box of the stick (annotation only): along butt -> tip, thick wide (4 x 2 corners)."""
    tip, butt = np.asarray(tip, float), np.asarray(butt, float)
    d = tip - butt
    d = d / max(np.linalg.norm(d), 1e-9)
    nrm = np.array([-d[1], d[0]]) * thick / 2
    return np.array([butt + nrm, tip + nrm, tip - nrm, butt - nrm])


def write_review(review, n, path):
    """A contact sheet: n detections spread over the take (YOLO-World box thin grey, ORIENTED box of the stick
    yellow, SAM mask green when there is one, line magenta, tip dot, the opponent's wrists cyan)."""
    import cv2
    pick = [review[i] for i in np.linspace(0, len(review) - 1, min(n, len(review))).round().astype(int)]
    tiles = []
    for f, L, b, mask, tip, butt, W, cls, conf, thick in pick:
        im = L.copy()
        if mask is not None:
            im[mask] = (0.5 * im[mask] + 0.5 * np.array([60, 220, 60])).astype(np.uint8)
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (170, 170, 170), 1)
        cv2.polylines(im, [obb_corners(tip, butt, thick).round().astype(np.int32)], True, (0, 220, 255), 2)
        cv2.line(im, tuple(int(x) for x in butt), tuple(int(x) for x in tip), (255, 0, 255), 2)
        cv2.circle(im, tuple(int(x) for x in tip), 6, (255, 0, 255), -1)
        for p in W:
            cv2.circle(im, tuple(int(x) for x in p), 5, (255, 200, 0), 2)
        cv2.putText(im, f'frame {f}  {cls} {conf:.2f}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def review_from_csv(take_dir, out_dir, n=12):
    """Redraw review_stick.jpg from opponent_stick.csv + the video (no models; the mask is not stored)."""
    import csv as _csv
    import cv2
    p = os.path.join(out_dir, 'opponent_stick.csv')
    if not os.path.exists(p):
        return None
    rows = [r for r in _csv.DictReader(open(p)) if r['found'] == '1']
    if not rows:
        return 0
    pose = {int(r['frame']): r for r in _csv.DictReader(open(os.path.join(out_dir, 'opponent_pose.csv')))}
    rows = [rows[i] for i in np.linspace(0, len(rows) - 1, min(n, len(rows))).round().astype(int)]
    cap = cv2.VideoCapture(os.path.join(take_dir, 'video.mp4'))
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    review = []
    for r in rows:
        f = int(r['frame'])
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        g = lambda *k: [float(r[x]) for x in k]                     # noqa: E731
        review.append((f, np.ascontiguousarray(img[:, :eye_w]), g('box_x1', 'box_y1', 'box_x2', 'box_y2'), None,
                       g('tip_u', 'tip_v'), g('butt_u', 'butt_v'), wrists_of(pose[f]) if f in pose else np.zeros((0, 2)),
                       r['cls'], float(r['conf']), float(r['thick_px'])))
    cap.release()
    if review:
        write_review(review, n, os.path.join(out_dir, 'review_stick.jpg'))
    return len(review)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', nargs='?')
    ap.add_argument('--takes')
    ap.add_argument('--rate', type=float, default=10.0)
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--setup', action='store_true', help='bake the prompts into YOLO-World, fetch MobileSAM')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--review-only', action='store_true',
                    help='only redraw review_stick.jpg from opponent_stick.csv (no models; runs in the main venv)')
    ap.add_argument('--limit', type=int, default=0, help='at most this many frames per take, spread out (a quick test)')
    a = ap.parse_args()
    if a.setup:
        setup()
        if not a.dataset:
            return
    if a.review_only:
        ds = os.path.abspath(a.dataset)
        for td in sorted(glob.glob(os.path.join(ds, 'takes', '*'))):
            if a.takes and not any(os.path.basename(td).endswith(k) for k in a.takes.split(',')):
                continue
            print(os.path.basename(td), review_from_csv(td, os.path.join(OUT, os.path.basename(ds), os.path.basename(td))))
        return
    if not (os.path.exists(WORLD) and os.path.exists(SAM_W)):
        sys.exit(f'models missing: run with --setup first ({WORLD}, {SAM_W})')
    ds = os.path.abspath(a.dataset)
    takes = sorted(glob.glob(os.path.join(ds, 'takes', '*', 'video.mp4')))
    if a.takes:
        keys = a.takes.split(',')
        takes = [t for t in takes if any(os.path.basename(os.path.dirname(t)).endswith(k) for k in keys)]
    jobs = []
    for v in takes:
        td = os.path.dirname(v)
        od = os.path.join(OUT, os.path.basename(ds), os.path.basename(td))
        if not a.force and os.path.exists(os.path.join(od, 'opponent_stick.csv')):
            print('done already:', os.path.basename(td))
            continue
        jobs.append((td, od))
    with ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for info in ex.map(detect_take, *zip(*jobs), [a.rate] * len(jobs), [a.limit] * len(jobs)) if jobs else []:
            print(json.dumps(info))


if __name__ == '__main__':
    main()
