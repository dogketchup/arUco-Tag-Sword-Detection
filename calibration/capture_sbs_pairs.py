#!/usr/bin/env python3
"""Capture left/right pairs from a single-device side-by-side (SBS) stereo camera.

The "3D USB Camera" (32e4:2b10) shows up as ONE V4L2 device that streams both eyes in one
frame (e.g. 3200x1200 = two 1600x1200 images). MeshCalibrate's stereo_calibrate.py --webcam
expects two devices, so this script splits each frame into left_XXX.png / right_XXX.png that
stereo_calibrate.py --left/--right can read.

    python capture_sbs_pairs.py --device 2 --size 3200x1200 --out stereo_frames            # interactive: SPACE keeps, Q quits
    python capture_sbs_pairs.py --device 2 --size 3200x1200 --out stereo_frames --auto 20  # headless: keep 20 pairs
"""
import argparse
import os
import time

import cv2


def open_sbs(device, size):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    w, h = size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if not cap.isOpened():
        raise SystemExit(f'cannot open /dev/video{device}')
    return cap


def split(frame):
    w = frame.shape[1] // 2
    return frame[:, :w], frame[:, w:]



def _resolve_device(arg):
    import sys as _sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from shinai.camera import resolve_device
    return resolve_device(str(arg), 'sbs')

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--device', default='auto')
    ap.add_argument('--size', default='3200x1200', help='full SBS frame size (both eyes)')
    ap.add_argument('--out', default='stereo_frames')
    ap.add_argument('--auto', type=int, default=0, help='keep N pairs without a window')
    ap.add_argument('--interval', type=float, default=0.5, help='seconds between auto captures')
    ap.add_argument('--swap', action='store_true', help='right half is camera 1')
    a = ap.parse_args()
    a.device = _resolve_device(a.device)             # 'auto' = the 3D USB Camera by USB id, or N, or vid:pid
    size = tuple(int(v) for v in a.size.lower().split('x'))
    os.makedirs(a.out, exist_ok=True)
    cap = open_sbs(a.device, size)
    for _ in range(10):          # let auto-exposure settle
        cap.read()
    n = 0
    last = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit('camera read failed')
        left, right = split(frame)
        if a.swap:
            left, right = right, left
        keep = False
        if a.auto:
            keep = time.time() - last >= a.interval
        else:
            vis = cv2.resize(frame, (1600, int(1600 * frame.shape[0] / frame.shape[1])))
            cv2.putText(vis, f'SPACE keep ({n} kept)  Q done', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow('capture_sbs_pairs', vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                break
            keep = k == 32
        if keep:
            cv2.imwrite(os.path.join(a.out, f'left_{n:03d}.png'), left)
            cv2.imwrite(os.path.join(a.out, f'right_{n:03d}.png'), right)
            n += 1
            last = time.time()
            print(f'kept pair {n}')
            if a.auto and n >= a.auto:
                break
    cap.release()
    cv2.destroyAllWindows()
    print(f'{n} pairs in {a.out}/')


if __name__ == '__main__':
    main()
