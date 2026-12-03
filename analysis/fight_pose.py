#!/usr/bin/env python3
"""The OPPONENT's body pose in the sparring takes from a YOLOv8-pose model on both eyes (offline; for building the
synthetic opponent and the opponent's body, not for live capture).

    python analysis/fight_pose.py data/datasets/shinai_takes_20261129 [--takes 133104] [--rate 20] [--jobs 3]

Model: data/models/yolov8n-pose.onnx (COCO 17 keypoints; an ONNX export of Ultralytics YOLOv8n-pose, run with
OpenCV's DNN module - no torch). Fetch it with --download (from the Hugging Face mirror Xenova/yolov8n-pose,
13.5 MB, sha256 checked). The weights are AGPL-3.0 (Ultralytics): keep them out of the repo (data/ is ignored).

Per take, every frame at --rate Hz (of the ~119 fps video):
1. both eyes (letterboxed to 640x640) -> people (score >= MIN_SCORE, NMS);
2. the OPPONENT = the largest person whose HEAD is visible (nose / eyes / ears) - the wearer's own arms and hands
   are in view too, but never with a head;
3. stereo: the right-eye person whose keypoints lie on the same rectified rows (median |dv| <= MAX_DV px, positive
   disparity) -> keypoints triangulated (shinai.pose.triangulate, the dataset's calibration scaled to the video);
   the person's depth = the median depth of the shoulders / hips, used only if it agrees (STEREO_AGREE) with the
   body-length depth; a keypoint whose own stereo depth is > KP_DZ off it is placed on its ray at the torso depth
   (elbows and wrists: on their rays at the upper-arm / forearm length from the shoulder / elbow, on the near
   side - the opponent's hands are well in front of the body in a thrust or bind). Otherwise 'mono': depth = the nearer of shoulder width (SHOULDER_M) and torso length
   (TORSO_M) cues. NOTE: use the calibration of the camera unit that shot the takes (--calib calibration/stereo.json for
   the 11-29 takes; their dataset ships the other unit's): with the wrong one stereo fails (rows -6 px, negative
   disparities) and ~99 % falls back to 'mono'; with the right one ~60 % is stereo;
4. -> the upright camera frame (as poses.csv).
Output data/fights/<dataset>/<take>/opponent_pose.csv: frame, t (capture time), mode (stereo | mono | none), score,
depth, per keypoint pixel (left eye) + confidence + 3-D, and the derived HANDS (mean of the visible wrists = the
hilt: both hands are on the grip), HEAD, SHOULDER and HIP midpoints. fight_keyframes.py uses it for the opponent's
body (body_source 'pose'), fight_synth.py to put the synthetic opponent's hands where the person's hands are.

--overlay (no model): per take pose_overlay.mp4 (left eye at the pose rate with the skeleton drawn: left limbs blue,
right orange, the wrist-to-wrist hands line magenta, mode + depth) and review_pose.jpg (a contact sheet).
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'data', 'fights')
MODEL = os.path.join(ROOT, 'data', 'models', 'yolov8n-pose.onnx')
MODEL_URL = 'https://huggingface.co/Xenova/yolov8n-pose/resolve/main/onnx/model.onnx'
MODEL_SHA256 = '04f6d2416266f2aba6c5ba8b26de33ed9eba3279f972ac02e33f9f1366547586'

KP = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist',
      'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
HEAD_KP, SHOULDER_KP, HIP_KP, WRIST_KP = [0, 1, 2, 3, 4], [5, 6], [11, 12], [9, 10]
IN = 640
MIN_SCORE = 0.35
KP_CONF = 0.5           # keypoint confidence to use it
MIN_H = 80              # px (left eye, 800 x 600): smaller people are ignored
MAX_DV = 8.0            # px: stereo rows must agree
KP_DZ = 0.6             # m: a keypoint's own depth this far from the torso depth is not trusted
HAND_FWD = 0.25         # m: hands this much nearer than the torso when the shoulder is not seen
UPPER_ARM_M, FOREARM_M = 0.30, 0.27   # m, shoulder-elbow and elbow-wrist (an elbow or wrist is placed on its ray
                                      # this far from the joint before it, on the near side: arms reach forward)
ARMS = [(5, 7, 9), (6, 8, 10)]
ARM_KP = {7, 8, 9, 10}
SHOULDER_M = 0.38       # m, shoulder width (mono depth)
TORSO_M = 0.48          # m, shoulder midpoint to hip midpoint (mono depth)
STEREO_AGREE = 0.35     # stereo depth is used only within this fraction of the mono depth
DEPTH_RANGE = (0.3, 5.0)


def download(path=MODEL):
    import urllib.request
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.part'
    urllib.request.urlretrieve(MODEL_URL, tmp)
    h = hashlib.sha256(open(tmp, 'rb').read()).hexdigest()
    if h != MODEL_SHA256:
        os.remove(tmp)
        sys.exit(f'{MODEL_URL}: sha256 {h} does not match {MODEL_SHA256}')
    os.replace(tmp, path)


class PoseNet:
    def __init__(self, path=MODEL):
        import cv2
        if not os.path.exists(path):
            sys.exit(f'{os.path.relpath(path, ROOT)} missing: run with --download')
        self.cv2 = cv2
        self.net = cv2.dnn.readNetFromONNX(path)

    def __call__(self, img):
        """BGR image -> list of (score, box x0 y0 x1 y1, kps 17 x 3 [u, v, conf]) in image pixels."""
        cv2 = self.cv2
        h, w = img.shape[:2]
        r = IN / max(h, w)
        nw, nh = int(round(w * r)), int(round(h * r))
        px, py = (IN - nw) // 2, (IN - nh) // 2
        canvas = np.full((IN, IN, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        self.net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (IN, IN), swapRB=True))
        o = self.net.forward()[0].T                                     # 8400 x 56
        o = o[o[:, 4] >= MIN_SCORE]
        if not len(o):
            return []
        cx, cy, bw, bh = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), o[:, 4].tolist(), MIN_SCORE, 0.5)
        out = []
        for i in np.array(keep).reshape(-1):
            k = o[i, 5:].reshape(17, 3).copy()
            k[:, 0] = (k[:, 0] - px) / r
            k[:, 1] = (k[:, 1] - py) / r
            b = boxes[i]
            box = np.array([(b[0] - px) / r, (b[1] - py) / r, (b[0] + b[2] - px) / r, (b[1] + b[3] - py) / r])
            out.append((float(o[i, 4]), box, k))
        return out


def pick_opponent(dets):
    """The largest person with a visible head (the wearer's own arms have none)."""
    best, area = None, 0.0
    for d in dets:
        s, b, k = d
        if k[HEAD_KP, 2].max() < KP_CONF or b[3] - b[1] < MIN_H:
            continue
        a = (b[2] - b[0]) * (b[3] - b[1]) * s
        if a > area:
            best, area = d, a
    return best


def rectified_v(cal, eye, uv):
    import cv2
    K, D = cal.K[eye], cal.D[eye]
    R, P = (cal.R1, cal.P1) if eye == 0 else (cal.R2, cal.P2)
    return cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), K, D, R=R, P=P).reshape(-1, 2)


def ray_at_depth(cal, uv, z):
    """Left-eye pixels -> camera-1 points at depth z (metres)."""
    import cv2
    n = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), cal.K[0], cal.D[0]).reshape(-1, 2)
    z = np.broadcast_to(np.asarray(z, float), (len(n),))
    return np.stack([n[:, 0] * z, n[:, 1] * z, z], 1)


def mono_depth(cal, kl):
    """Depth from body lengths in the left eye: shoulder width and torso length; a fencer standing side-on
    foreshortens them (-> too far), so the NEARER of the two cues is taken."""
    ok = kl[:, 2] >= KP_CONF
    f = cal.K[0][0, 0]
    zs = []
    if ok[SHOULDER_KP].all():
        w = np.linalg.norm(kl[5, :2] - kl[6, :2])
        if w > 8:
            zs.append(f * SHOULDER_M / w)
    if ok[SHOULDER_KP].all() and ok[HIP_KP].all():
        h = np.linalg.norm(kl[SHOULDER_KP, :2].mean(0) - kl[HIP_KP, :2].mean(0))
        if h > 8:
            zs.append(f * TORSO_M / h)
    return min(zs) if zs else np.nan


def person_3d(cal, left, right):
    """Left (and maybe right) detection -> (mode, depth, 17 x 3 camera-1 points or nan). Stereo is used only when
    it agrees with the body-length depth (the takes' calibration does not rectify the 1600x600 mode well)."""
    from shinai.pose import triangulate
    _, _, kl = left
    P = np.full((17, 3), np.nan)
    okl = kl[:, 2] >= KP_CONF
    mode, z_t = 'none', np.nan
    z_m = mono_depth(cal, kl)
    if right is not None:
        kr = right[2]
        both = okl & (kr[:, 2] >= KP_CONF)
        if both.sum() >= 3:
            X = triangulate(cal, kl[both, :2].astype(np.float64), kr[both, :2].astype(np.float64))
            Z = np.full(17, np.nan)
            Z[both] = X[:, 2]
            P[both] = X
            torso = [j for j in SHOULDER_KP + HIP_KP if both[j] and DEPTH_RANGE[0] < Z[j] < DEPTH_RANGE[1]]
            if torso:
                z_s = float(np.median(Z[torso]))
                if np.isfinite(z_m) and abs(z_s - z_m) <= STEREO_AGREE * z_m:
                    z_t, mode = z_s, 'stereo'
            if mode == 'none':
                P[:] = np.nan                                       # stereo rejected: no per-keypoint depths
    if mode == 'none' and np.isfinite(z_m):
        z_t, mode = float(z_m), 'mono'
    if mode == 'none' or not DEPTH_RANGE[0] < z_t < DEPTH_RANGE[1]:
        return 'none', np.nan, P * np.nan
    for j in range(17):
        if not okl[j]:
            P[j] = np.nan
            continue
        if j in ARM_KP:
            continue                                                # placed along the arm chain below
        if np.isnan(P[j, 2]) or abs(P[j, 2] - z_t) > KP_DZ:
            P[j] = ray_at_depth(cal, kl[j:j + 1, :2], z_t)[0]
    for sh, el, wr in ARMS:                                         # shoulder -> elbow -> wrist, bone lengths kept
        if mode == 'stereo' and all(np.isfinite(P[k, 2]) and abs(P[k, 2] - z_t) <= KP_DZ for k in (el, wr)
                                    if okl[k]):
            continue                                                # trusted stereo arm
        prev, prev_len = P[sh], 0.0
        for k, bone in ((el, UPPER_ARM_M), (wr, FOREARM_M)):
            if not okl[k]:
                prev_len += bone                                    # skip a missing elbow: reach both bones
                continue
            if not np.isfinite(prev[0]):
                P[k] = ray_at_depth(cal, kl[k:k + 1, :2], z_t - (HAND_FWD if k == wr else HAND_FWD / 2))[0]
            else:
                P[k] = on_ray_at_distance(ray_at_depth(cal, kl[k:k + 1, :2], 1.0)[0], prev, bone + prev_len)
            prev, prev_len = P[k], 0.0
    return mode, z_t, P


def on_ray_at_distance(ray, c, d):
    """The point on the camera ray (through the origin, direction `ray`) at distance d from c, the one NEARER the
    camera (a fencer's hands are in front of the body); the closest point on the ray if none is that far."""
    u = ray / np.linalg.norm(ray)
    b = u @ c
    disc = b * b - (c @ c - d * d)
    s = b - np.sqrt(disc) if disc >= 0 else b
    if s <= 0.05:
        s = b + np.sqrt(max(disc, 0.0))
    return u * max(s, 0.05)


def match_right(cal, left, rights):
    """The right-eye person on the same rectified rows as the left one (positive disparity)."""
    kl = left[2]
    okl = kl[:, 2] >= KP_CONF
    vl = rectified_v(cal, 0, kl[:, :2])
    best, best_dv = None, MAX_DV
    for d in rights:
        kr = d[2]
        both = okl & (kr[:, 2] >= KP_CONF)
        if both.sum() < 3:
            continue
        vr = rectified_v(cal, 1, kr[:, :2])
        dv = float(np.median(np.abs(vl[both, 1] - vr[both, 1])))
        disp = float(np.median(vl[both, 0] - vr[both, 0]))
        if dv <= best_dv and disp > 0:
            best, best_dv = d, dv
    return best


def mean_of(P, idx):
    ok = [j for j in idx if np.isfinite(P[j, 0])]
    return (np.mean(P[ok], 0), len(ok)) if ok else (np.full(3, np.nan), 0)


FIELDS = ['frame', 't', 'mode', 'score', 'depth_m', 'n_left', 'n_right'] + \
    [f'{k}_{c}' for k in KP for c in ('u', 'v', 'c', 'x', 'y', 'z')] + \
    [f'{p}_{c}' for p in ('hands', 'head', 'shoulders', 'hips') for c in ('x', 'y', 'z')] + ['hands_n']


def pose_take(take_dir, cal_path, out_dir, rate):
    import cv2
    cv2.setNumThreads(2)
    from shinai.camera import Calibration
    from shinai.tracker import T_UPRIGHT_CAM
    net = PoseNet()
    cap = cv2.VideoCapture(os.path.join(take_dir, 'video.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 119.0
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    cal = Calibration(cal_path)
    if eye_w and eye_w != cal.size[0][0]:
        cal = cal.scaled(eye_w / cal.size[0][0])
    cap_t = {}
    pcsv = os.path.join(out_dir, 'poses.csv')
    if os.path.exists(pcsv):
        for r in csv.DictReader(open(pcsv)):
            if r['cap_t']:
                cap_t.setdefault(int(r['frame']), float(r['cap_t']))
    step = max(1, int(round(fps / rate)))
    Rup, tup = T_UPRIGHT_CAM[:3, :3], T_UPRIGHT_CAM[:3, 3]
    tmp = os.path.join(out_dir, 'opponent_pose.csv.part')
    os.makedirs(out_dir, exist_ok=True)
    stats = {'frames': 0, 'stereo': 0, 'mono': 0, 'none': 0, 'hands': 0}
    t0 = time.time()
    with open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        k = -1
        while True:
            ok = cap.grab()
            if not ok:
                break
            k += 1
            if k % step:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            L, R = img[:, :eye_w], img[:, eye_w:]
            dl = net(L)
            left = pick_opponent(dl)
            row = [k, f'{cap_t.get(k, k / fps):.6f}']
            stats['frames'] += 1
            if left is None:
                stats['none'] += 1
                w.writerow(row + ['none', '', '', len(dl), ''] + [''] * (len(FIELDS) - 7))
                continue
            dr = net(R)
            right = match_right(cal, left, [d for d in dr if d[2][HEAD_KP, 2].max() >= KP_CONF])
            mode, z, P = person_3d(cal, left, right)
            stats[mode] += 1
            Pu = P @ Rup.T + tup                                       # camera-1 -> upright camera frame
            kl = left[2]
            fmt = lambda v, d=4: '' if not np.isfinite(v) else round(float(v), d)   # noqa: E731
            row += [mode, round(left[0], 3), fmt(z, 3), len(dl), len(dr)]
            for j in range(17):
                row += [round(float(kl[j, 0]), 1), round(float(kl[j, 1]), 1), round(float(kl[j, 2]), 3)] + \
                       [fmt(v) for v in Pu[j]]
            hands, nh = mean_of(Pu, WRIST_KP)
            stats['hands'] += int(nh > 0)
            for idx in (None, HEAD_KP, SHOULDER_KP, HIP_KP):
                v = hands if idx is None else mean_of(Pu, idx)[0]
                row += [fmt(x) for x in v]
            row += [nh]
            w.writerow(row)
    cap.release()
    os.replace(tmp, os.path.join(out_dir, 'opponent_pose.csv'))
    info = {'take': os.path.basename(take_dir), 'rate_hz': round(fps / step, 2), **stats,
            'seconds': round(time.time() - t0, 1), 'model': os.path.relpath(MODEL, ROOT)}
    json.dump(info, open(os.path.join(out_dir, 'opponent_pose.json'), 'w'), indent=1)
    return info


def load_pose(take_dir):
    """opponent_pose.csv -> dict of arrays (t, mode, hands, head, shoulders, hips: n x 3 with nan), or None."""
    p = os.path.join(take_dir, 'opponent_pose.csv')
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    f = lambda r, k: float(r[k]) if r[k] != '' else np.nan          # noqa: E731
    out = {'t': np.array([float(r['t']) for r in rows]), 'mode': np.array([r['mode'] for r in rows])}
    for part in ('hands', 'head', 'shoulders', 'hips'):
        out[part] = np.array([[f(r, f'{part}_{c}') for c in 'xyz'] for r in rows]).reshape(-1, 3)
    return out


# ---------------------------------------------------------------------------------------------------- overlay
SKELETON = [('l_shoulder', 'r_shoulder'), ('l_shoulder', 'l_elbow'), ('l_elbow', 'l_wrist'), ('r_shoulder', 'r_elbow'),
            ('r_elbow', 'r_wrist'), ('l_shoulder', 'l_hip'), ('r_shoulder', 'r_hip'), ('l_hip', 'r_hip'),
            ('l_hip', 'l_knee'), ('l_knee', 'l_ankle'), ('r_hip', 'r_knee'), ('r_knee', 'r_ankle'),
            ('nose', 'l_eye'), ('nose', 'r_eye'), ('l_eye', 'l_ear'), ('r_eye', 'r_ear'), ('l_wrist', 'r_wrist')]
SIDE_BGR = {'l': (255, 160, 40), 'r': (40, 160, 255), 'c': (230, 230, 230)}     # left limbs blue, right orange
MODE_BGR = {'stereo': (80, 220, 80), 'mono': (0, 200, 255), 'none': (120, 120, 120)}


def _kp(row, k):
    try:
        u, v, c = float(row[k + '_u']), float(row[k + '_v']), float(row[k + '_c'])
    except (KeyError, ValueError):
        return None
    return (u, v) if c >= KP_CONF and np.isfinite(u) and np.isfinite(v) else None


def draw_skeleton(img, row, scale=1.0, label=True):
    """The opponent's COCO skeleton (left-eye pixels of opponent_pose.csv) on img: limbs coloured by side (left
    blue, right orange), the wrist-to-wrist HANDS LINE (= the handle, fight_stick.py) magenta, keypoints with
    confidence < KP_CONF left out; + the mode (stereo / mono) and the depth."""
    import cv2
    th = max(1, int(round(2 * scale)))
    for a, b in SKELETON:
        pa, pb = _kp(row, a), _kp(row, b)
        if pa is None or pb is None:
            continue
        col = (255, 0, 255) if (a, b) == ('l_wrist', 'r_wrist') else SIDE_BGR[a[0] if a[0] in 'lr' and b[0] == a[0] else 'c']
        cv2.line(img, (int(pa[0] * scale), int(pa[1] * scale)), (int(pb[0] * scale), int(pb[1] * scale)), col, th + 1,
                 cv2.LINE_AA)
    for k in KP:
        p = _kp(row, k)
        if p is not None:
            cv2.circle(img, (int(p[0] * scale), int(p[1] * scale)), th + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(p[0] * scale), int(p[1] * scale)), th + 2, (0, 0, 0), 1, cv2.LINE_AA)
    if label:
        mode = row.get('mode', 'none')
        d = row.get('depth_m', '')
        txt = f"{mode}" + (f"  {float(d):.2f} m" if d not in ('', None) and mode != 'none' else '')
        cv2.putText(img, txt, (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, MODE_BGR.get(mode, (255, 255, 255)),
                    2, cv2.LINE_AA)
    return img


def overlay_take(take_dir, out_dir, ffmpeg, sheet_n=12, force=False):
    """pose_overlay.mp4 (the left eye at the pose rate, ~20 fps = real time, with the skeleton drawn; from the first
    frame where a sword was seen) and
    review_pose.jpg (a contact sheet of sheet_n posed frames spread over the take) from opponent_pose.csv."""
    import subprocess
    import tempfile
    import cv2
    pc = os.path.join(out_dir, 'opponent_pose.csv')
    mp4 = os.path.join(out_dir, 'pose_overlay.mp4')
    if not os.path.exists(pc) or (os.path.exists(mp4) and not force and
                                  os.path.getmtime(mp4) > os.path.getmtime(pc)):
        return None
    rows = {int(r['frame']): r for r in csv.DictReader(open(pc))}
    # start at the first sight of a sword (either one's tags measured with a valid pose: the bout, not the set-up)
    first = None
    for r in csv.DictReader(open(os.path.join(out_dir, 'poses.csv'))):
        if r['valid'] == '1' and r['measured'] == '1':
            first = int(r['frame'])
            break
    if first is not None:
        rows = {f: r for f, r in rows.items() if f >= first}
    posed = sorted(f for f, r in rows.items() if r['mode'] != 'none')
    pick = set(np.array(posed)[np.linspace(0, len(posed) - 1, min(sheet_n, len(posed))).round().astype(int)]) if posed else set()
    cap = cv2.VideoCapture(os.path.join(take_dir, 'video.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 119.0
    eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    eye_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = sorted(rows)
    rate = len(frames) / max((frames[-1] - frames[0]) / fps, 1e-6) if len(frames) > 1 else 20.0
    tmp = tempfile.NamedTemporaryFile(suffix='.avi', dir=out_dir, delete=False).name
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), rate, (eye_w, eye_h))
    tiles, want = [], set(frames)
    k = frames[0] if frames else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    last = frames[-1] if frames else -1
    while k <= last:
        if k not in want:
            if not cap.grab():
                break
            k += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        left = np.ascontiguousarray(img[:, :eye_w])
        draw_skeleton(left, rows[k])
        cv2.putText(left, f'{os.path.basename(take_dir)}  t={float(rows[k]["t"]):6.2f}s  opponent pose (YOLOv8n-pose)',
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(left)
        if k in pick:
            tiles.append(cv2.resize(left, (480, int(480 * eye_h / eye_w))))
        k += 1
    cap.release()
    vw.release()
    subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '28', '-preset', 'veryfast',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4], check=True)
    os.remove(tmp)
    if tiles:
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(os.path.join(out_dir, 'review_pose.jpg'),
                    np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {'take': os.path.basename(take_dir), 'frames': len(frames), 'posed': len(posed), 'fps': round(rate, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--takes', help='comma list of take ids (or suffixes)')
    ap.add_argument('--rate', type=float, default=20.0, help='Hz of video frames to run (default 20)')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--download', action='store_true', help=f'fetch the model into {os.path.relpath(MODEL, ROOT)}')
    ap.add_argument('--calib', help="stereo calibration (default: the dataset's calibration/stereo.json; for the 11-29 takes use calibration/stereo.json - the dataset ships the other camera unit's)")
    ap.add_argument('--overlay', action='store_true',
                    help='only draw the skeletons: pose_overlay.mp4 + review_pose.jpg per take (no model needed)')
    a = ap.parse_args()
    if a.overlay:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import fight_keyframes as fk
        ds = os.path.abspath(a.dataset)
        for d in sorted(glob.glob(os.path.join(ds, 'takes', '*'))):
            if a.takes and not any(os.path.basename(d).endswith(x) for x in a.takes.split(',')):
                continue
            print(overlay_take(d, os.path.join(OUT, os.path.basename(ds), os.path.basename(d)), fk.ffmpeg_exe(),
                               force=a.force), flush=True)
        return
    if a.download or not os.path.exists(MODEL):
        if not a.download:
            sys.exit(f'{os.path.relpath(MODEL, ROOT)} missing: run with --download')
        download()
    ds = os.path.abspath(a.dataset)
    cal = os.path.abspath(a.calib) if a.calib else os.path.join(ds, 'calibration', 'stereo.json')
    takes = sorted(glob.glob(os.path.join(ds, 'takes', '*')))
    if a.takes:
        takes = [d for d in takes if any(os.path.basename(d).endswith(x) for x in a.takes.split(','))]
    jobs = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for d in takes:
            out = os.path.join(OUT, os.path.basename(ds), os.path.basename(d))
            if not os.path.exists(os.path.join(out, 'poses.csv')):
                continue                                            # not a tracked fight take
            if os.path.exists(os.path.join(out, 'opponent_pose.csv')) and not a.force:
                print(f'{os.path.relpath(out, ROOT)}: already done (--force redoes it)')
                continue
            jobs.append(ex.submit(pose_take, d, cal, out, a.rate))
        for j in jobs:
            i = j.result()
            print(f"{i['take']}: {i['frames']} frames at {i['rate_hz']} Hz in {i['seconds']} s: stereo {i['stereo']}, "
                  f"mono {i['mono']}, none {i['none']}, hands {i['hands']}", flush=True)


if __name__ == '__main__':
    main()
