#!/usr/bin/env python3
"""Record the stereo camera to video (for sword turnarounds, replays and offline tracking).

    python capture/record.py                         # preview; R starts/stops a take, Q quits
    python capture/record.py --name sword1_turnaround --duration 40      # starts recording at once, stops after 40 s
    python capture/record.py --raw --name take1 --duration 30            # ffmpeg only (video.mkv): no preview, no Python
    python capture/record.py --raw --size auto --fps 125 --name fast     # the largest mode that does 125 fps (make record-fast)

Each take is written to recordings/<name>_<time>/:
    video.avi     side-by-side stereo (left | right): the camera's own MJPEG frames, copied without re-encoding
    frames.csv    frame index, capture time (unix s), tag ids seen in each eye (preview mode)
    meta.json     device, size, fps, calibration used, plate coverage summary

Preview mode detects tags in the background and shows a COVERAGE panel: for every sword, which plates
have been seen and which neighbouring plates were seen in the same frame. The assembly solve needs each
plate seen together with its neighbours, so turn the sword slowly until every pair is ticked.

Replay any take through the tracker:
    python -m shinai track --source "video:recordings/<take>/video.avi,sbs" --show
"""
import argparse
import csv
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.model import Model  # noqa: E402
from shinai.pose import make_detector  # noqa: E402


class Coverage:
    """Which plates (faces) of each cube were seen, and which pairs were seen in the same frame."""

    def __init__(self, model):
        self.plate_of = {}          # tag id -> (cube name, face label)
        self.cubes = []
        for s in model.swords:
            for cube_name, cube in (('base', s.base), ('tip', s.tip)):
                faces = []
                for tid in sorted(cube.ids):
                    f = s.tag_files.get(tid, '?')
                    label = os.path.basename(os.path.dirname(f))
                    self.plate_of[tid] = (f'{s.name}/{cube_name}', label)
                    if label not in faces:
                        faces.append(label)
                self.cubes.append((f'{s.name}/{cube_name}', faces))
        self.seen = {}               # (cube, face) -> frames
        self.pairs = {}              # (cube, faceA, faceB) -> frames
        self.both_cubes = {}         # sword -> frames with base AND tip seen
        self.lock = threading.Lock()

    def add(self, ids):
        per = {}
        for i in ids:
            if i in self.plate_of:
                c, f = self.plate_of[i]
                per.setdefault(c, set()).add(f)
        with self.lock:
            for c, fs in per.items():
                for f in fs:
                    self.seen[(c, f)] = self.seen.get((c, f), 0) + 1
                fs = sorted(fs)
                for a in range(len(fs)):
                    for b in range(a + 1, len(fs)):
                        k = (c, fs[a], fs[b])
                        self.pairs[k] = self.pairs.get(k, 0) + 1
            for c in per:
                sw, part = c.split('/')
                if part == 'base' and f'{sw}/tip' in per:
                    self.both_cubes[sw] = self.both_cubes.get(sw, 0) + 1

    def lines(self):
        out = []
        with self.lock:
            for cube, faces in self.cubes:
                marks = ' '.join(f"{f.split('_')[1] if '_' in f else f}:{'#' if self.seen.get((cube, f), 0) >= 5 else ('+' if self.seen.get((cube, f)) else '.')}"
                                 for f in faces)
                n = len(faces)
                side = [(faces[k], faces[(k + 1) % 4]) for k in range(4)] if n >= 4 else []
                got = sum(1 for a, b in side if self.pairs.get((cube, *sorted((a, b))), 0) >= 3)
                out.append(f'{cube:14s} plates {marks}   neighbour pairs {got}/{len(side)}')
            for sw, n in self.both_cubes.items():
                out.append(f'{sw}: base+tip in same frame x{n}')
        return out

    def summary(self):
        with self.lock:
            return {'plates_seen_frames': {f'{c}:{f}': n for (c, f), n in self.seen.items()},
                    'pairs_seen_frames': {f'{c}:{a}+{b}': n for (c, a, b), n in self.pairs.items()},
                    'base_and_tip_frames': dict(self.both_cubes)}


class Recorder:
    """Writes the camera's own MJPEG frames into video.avi without re-encoding (ffmpeg -c:v copy),
    so the take keeps the full 60 fps and the original image quality. Without ffmpeg it decodes and
    re-encodes with OpenCV (slower: ~30-40 fps at 3200x1200)."""

    def __init__(self, out_root, name, size, fps, calib, device):
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.dir = os.path.join(out_root, f'{name}_{stamp}' if name else stamp)
        os.makedirs(self.dir, exist_ok=True)
        self.size, self.fps = size, fps
        path = os.path.join(self.dir, 'video.avi')
        self.ff = None
        self.writer = None
        if shutil.which('ffmpeg'):
            self.ff = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'mjpeg', '-framerate', str(fps),
                                        '-i', '-', '-c:v', 'copy', path], stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), fps, size)
            self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        self.q = queue.Queue(maxsize=600)        # ~10 s of buffer at 60 fps (~300 kB per frame)
        self.rows = []
        self.n = 0
        self.dropped = 0
        self.t0 = time.time()
        self.meta = {'device': device, 'size': list(size), 'fps_requested': fps, 'calibration': calib,
                     'writer': 'ffmpeg -c:v copy (camera MJPEG, no re-encode)' if self.ff else 'opencv MJPG re-encode',
                     'layout': 'side-by-side: left half = camera 1, right half = camera 2', 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while True:
            jpg = self.q.get()
            if jpg is None:
                return
            if self.ff:
                self.ff.stdin.write(jpg.tobytes())
            else:
                self.writer.write(cv2.imdecode(jpg, cv2.IMREAD_COLOR))

    def add(self, jpg, t):
        try:
            self.q.put_nowait(jpg)
            self.rows.append([self.n, f'{t:.6f}'])
            self.n += 1
        except queue.Full:
            self.dropped += 1

    def close(self, coverage=None, dets=None):
        self.q.put(None)
        self.th.join()
        if self.ff:
            self.ff.stdin.close()
            self.ff.wait()
        else:
            self.writer.release()
        ts = [float(r[1]) for r in self.rows]
        dur = ts[-1] - ts[0] if len(ts) > 1 else 0.0
        with open(os.path.join(self.dir, 'frames.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['frame', 't_unix', 'left_ids', 'right_ids'])
            for r in self.rows:
                d = (dets or {}).get(r[0], ('', ''))
                w.writerow(r + list(d))
        self.meta.update({'frames': self.n, 'dropped_by_recorder': self.dropped, 'duration_s': round(dur, 2),
                          'fps_recorded': round((self.n - 1) / dur, 2) if dur > 0 else 0})
        if coverage:
            self.meta['coverage'] = coverage.summary()
        with open(os.path.join(self.dir, 'meta.json'), 'w') as fh:
            json.dump(self.meta, fh, indent=1)
        return self.dir


def mjpeg_modes(device):
    """[(w, h, [fps, ...])] of the camera's MJPEG modes (v4l2-ctl --list-formats-ext)."""
    try:
        out = subprocess.run(['v4l2-ctl', '-d', f'/dev/video{device}', '--list-formats-ext'], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    modes, fmt, cur = [], None, None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith('[') and "'" in s:
            fmt = s.split("'")[1]
        elif s.startswith('Size:') and fmt == 'MJPG':
            w, h = (int(v) for v in s.split()[-1].split('x'))
            cur = (w, h, [])
            modes.append(cur)
        elif s.startswith('Interval:') and fmt == 'MJPG' and cur is not None and '(' in s:
            cur[2].append(float(s.split('(')[1].split()[0]))
    return modes


def pick_mode(device, fps):
    """The largest MJPEG size that runs at >= fps (else the fastest mode, with a warning). -> ((w, h), fps)"""
    modes = mjpeg_modes(device)
    if not modes:
        sys.exit(f'cannot list the modes of /dev/video{device} (v4l2-ctl missing, or camera busy/unplugged); '
                 'pass --size WxH')
    for w, h, rates in modes:
        print(f'  mode {w}x{h}: {", ".join(f"{r:g}" for r in sorted(rates, reverse=True))} fps')
    ok = [(w * h, (w, h), max(r for r in rates if r >= fps - 0.5))
          for w, h, rates in modes if any(r >= fps - 0.5 for r in rates)]
    if ok:
        _, size, rate = max(ok)
        return size, rate
    w, h, rates = max(modes, key=lambda m: max(m[2] or [0]))
    print(f'WARNING: no mode reaches {fps} fps; fastest is {w}x{h} at {max(rates):g} fps')
    return (w, h), max(rates)


# Smallest tag side (px) that still decodes in a half-size 120 fps eye (7x7 cells, ~3 px per cell). Measured on the
# raw125 takes: decoded tags were >= 21 px (p5; median 34); the opponent's tags at sparring distance were mostly
# smaller and decoded in only 5% of frames.
FAST_MIN_TAG_PX = 20


def probe_mode(device, fps, seconds=1.5):
    """--size probe: look at the scene for `seconds` at full resolution and choose the mode.

    The 120 fps modes halve the image (800x600 per eye). If the SMALLEST tag seen (p10 of tag sides, so the far
    sword counts) would still be >= FAST_MIN_TAG_PX at half size, the fast mode gains frames for free; otherwise
    (far / opponent tags, or no tags at all) full resolution at 60 fps keeps them decodable. -> ((w, h), fps)"""
    modes = mjpeg_modes(device)
    if not modes:
        sys.exit(f'cannot list the modes of /dev/video{device} (camera busy or unplugged); pass --size WxH')
    full = max(modes, key=lambda m: m[0] * m[1])
    full_size, full_fps = (full[0], full[1]), max(full[2])
    fast_size, fast_fps = pick_mode(device, fps)
    if fast_size == full_size:
        return full_size, full_fps
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, full_size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, full_size[1])
    cap.set(cv2.CAP_PROP_FPS, full_fps)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL))
    sides, frames, t0, n = [], 0, time.time(), 0
    print(f'probing the scene for {seconds:g} s at {full_size[0]}x{full_size[1]} (hold the swords where you will fence) ...',
          flush=True)
    while time.time() - t0 < seconds:
        ok, f = cap.read()
        if not ok:
            break
        n += 1
        if n % 3:
            continue
        frames += 1
        c, ids, _ = det.detectMarkers(f[:, :f.shape[1] // 2])
        for q in (c if ids is not None else []):
            q = q.reshape(4, 2)
            sides.append(float(np.mean(np.linalg.norm(q - np.roll(q, 1, 0), axis=1))))
    cap.release()
    time.sleep(0.3)                                    # let the device go before ffmpeg opens it
    scale = fast_size[0] / full_size[0]
    if not sides:
        print(f'  no tags seen in {frames} frames -> {full_size[0]}x{full_size[1]} @ {full_fps:g} fps (safe choice)')
        return full_size, full_fps
    small = float(np.percentile(sides, 10))
    at_fast = small * scale
    pick = at_fast >= FAST_MIN_TAG_PX
    print(f'  {len(sides)} tags in {frames} frames; smallest (p10) {small:.0f} px -> {at_fast:.0f} px at '
          f'{fast_size[0]}x{fast_size[1]} (needs >= {FAST_MIN_TAG_PX})')
    if pick:
        print(f'  -> FAST {fast_size[0]}x{fast_size[1]} @ {fast_fps:g} fps (tags big enough at half size)')
        return fast_size, fast_fps
    print(f'  -> FULL {full_size[0]}x{full_size[1]} @ {full_fps:g} fps (far / small tags would not decode at half '
          'size; RAW_MODE=fast forces 120 fps)')
    return full_size, full_fps


def dejitter(stamps, win=61):
    """Even capture times from bursty wall-clock arrival stamps.

    USB delivers the 3D USB Camera's 120 fps frames in bursts and the stamps tick in ~10 ms steps: a 119 fps take
    had 19% of frames 0 ms after the previous one and others 20 ms (players show two frames then stall; the
    filter sees dt = 0 / 21 ms). The camera's own clock is regular, so frame k is at t0 + k/f (f = the mean rate)
    plus the running median of the arrival lag (keeps real drops / stalls longer than ~0.25 s)."""
    t = np.asarray(stamps, float)
    if len(t) < 3 or t[-1] <= t[0]:
        return t
    f = (len(t) - 1) / (t[-1] - t[0])
    ideal = t[0] + np.arange(len(t)) / f
    r = t - ideal
    h = win // 2
    pad = np.pad(r, h, mode='edge')
    med = np.array([np.median(pad[k:k + win]) for k in range(len(t))])
    out = ideal + med
    return np.maximum.accumulate(out + np.arange(len(t)) * 1e-6) - np.arange(len(t)) * 1e-6


def retime(d, wall=None):
    """frames.csv (frame, t = de-jittered time, t_wall = arrival stamp) and video.mkv remuxed (stream copy) with
    evenly spaced timestamps at the measured rate, so it plays smoothly. Also fixes takes recorded before this."""
    fcsv, video = os.path.join(d, 'frames.csv'), os.path.join(d, 'video.mkv')
    if wall is None:
        with open(fcsv, newline='') as fh:
            rows = list(csv.DictReader(fh))
        wall = [float(r.get('t_wall') or r['t']) for r in rows]
    t = dejitter(wall)
    with open(fcsv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['frame', 't', 't_wall'])
        for k, (a, b) in enumerate(zip(t, wall)):
            w.writerow([k, f'{a:.6f}', f'{b:.6f}'])
    if len(t) > 2 and os.path.exists(video) and shutil.which('ffmpeg'):
        f = (len(t) - 1) / (t[-1] - t[0])
        tmp = video[:-4] + '.retime.mkv'
        r = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', video, '-c:v', 'copy',
                            '-bsf:v', f'setts=ts=N/({f:.6f}*TB)', tmp])
        if r.returncode == 0 and os.path.getsize(tmp) > 0.95 * os.path.getsize(video):
            os.replace(tmp, video)
        elif os.path.exists(tmp):
            os.remove(tmp)
            print('warning: remux with even timestamps failed; video.mkv keeps the arrival stamps', file=sys.stderr)
    jit = np.diff(t) * 1000
    print(f'{d}: {len(t)} frames re-timed, interval {jit.min():.1f}-{jit.max():.1f} ms '
          f'(arrival stamps {np.diff(wall).min() * 1000:.0f}-{np.diff(wall).max() * 1000:.0f} ms)')
    return t


def record_raw(a, size):
    """ffmpeg stream copy of the camera's MJPEG: exact frames, no re-encoding, no preview, no detection or
    annotation - for annotating / tracking later. Every frame is stamped with its capture (wall clock) time; after
    the take frames.csv (frame, t) is written from those stamps, which the tracker's video source uses."""
    if not shutil.which('ffmpeg'):
        sys.exit('ffmpeg not found (sudo apt install ffmpeg) - or drop --raw')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    d = os.path.join(a.out, f'{a.name}_{stamp}' if a.name else stamp)
    os.makedirs(d, exist_ok=True)
    video = os.path.join(d, 'video.mkv')
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-f', 'v4l2', '-input_format', 'mjpeg',
           '-video_size', f'{size[0]}x{size[1]}', '-framerate', f'{a.fps:g}', '-use_wallclock_as_timestamps', '1',
           '-thread_queue_size', '1024', '-i', f'/dev/video{a.device}',
           '-c:v', 'copy'] + (['-t', str(a.duration)] if a.duration else []) + [video]
    print('recording (Ctrl+C to stop):', ' '.join(cmd))
    t0 = time.time()
    try:
        subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        pass
    stamps = []
    if os.path.exists(video) and shutil.which('ffprobe'):
        out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time',
                              '-of', 'csv=p=0', video], capture_output=True, text=True).stdout
        stamps = [float(x) for x in out.split() if x.strip() not in ('', 'N/A')]
    if stamps:
        base = stamps[0] if stamps[0] < 1e8 else 0.0          # wall clock stamps are unix times; else relative
        stamps = [s - base + (t0 if base else 0.0) for s in stamps]
    dt = np.diff(stamps) if len(stamps) > 1 else np.array([])
    # mean rate: wall-clock stamps are ms-quantised, so the median interval of a 119 fps stream reads 10 ms (100 fps)
    fps_meas = round(float(len(dt) / (stamps[-1] - stamps[0])), 2) if len(dt) and stamps[-1] > stamps[0] else None
    if stamps:
        retime(d, stamps)
    meta = {'device': a.device, 'size': list(size), 'fps_requested': a.fps, 'fps_measured': fps_meas,
            'frames': len(stamps), 'max_gap_ms': round(float(dt.max()) * 1000, 1) if len(dt) else None,
            'calibration': a.calib, 'mode': 'ffmpeg -c:v copy (raw MJPEG, no detection / inference / annotation)',
            'layout': 'side-by-side: left half = camera 1, right half = camera 2', 'duration_s': round(time.time() - t0, 2)}
    with open(os.path.join(d, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    print(f'wrote {d}: {len(stamps)} frames, measured {fps_meas} fps (requested {a.fps:g}), '
          f'longest gap {meta["max_gap_ms"]} ms')
    if list(size) != [3200, 1200]:
        print(f'note: {size[0]}x{size[1]} is not the calibrated size (3200x1200) - tracking this take later needs a '
              f'calibration at this size (make calibrate SIZE={size[0]}x{size[1]})')



def _resolve_device(arg):
    import sys as _sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from shinai.camera import resolve_device
    return resolve_device(str(arg), 'sbs')

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--size', default='3200x1200', help="full side-by-side frame size (match the calibration); 'auto' = "
                    "the largest MJPEG mode that runs at --fps; 'probe' = look at the tags for 1.5 s and choose that "
                    'fast mode or full resolution (make record-fast)')
    ap.add_argument('--fps', type=float, default=60)
    ap.add_argument('--out', default=os.path.join(ROOT, 'recordings'))
    ap.add_argument('--name', default='', help='take name, e.g. sword1_turnaround')
    ap.add_argument('--duration', type=float, default=0, help='seconds; with it the take starts at once (no keypress)')
    ap.add_argument('--calib', default='calibration/stereo.json', help='recorded in meta.json for later processing')
    ap.add_argument('--raw', action='store_true', help='ffmpeg stream copy (no preview, no re-encode)')
    ap.add_argument('--retime', nargs='+', metavar='TAKE_DIR', help='only re-time existing --raw takes (even frame '
                    'times in frames.csv + smooth-playing video.mkv) and exit')
    ap.add_argument('--no-detect', action='store_true', help='preview without tag detection')
    ap.add_argument('--headless', action='store_true', help='no window (use with --duration)')
    a = ap.parse_args()
    if a.retime:
        for d in a.retime:
            retime(d.rstrip("/"))
        return
    a.device = _resolve_device(a.device)             # 'auto' = the 3D USB Camera by USB id, or N, or vid:pid
    if a.size in ('auto', 'probe'):
        size, rate = (probe_mode if a.size == 'probe' else pick_mode)(a.device, a.fps)
        a.fps = rate
        print(f'using {size[0]}x{size[1]} at {rate:g} fps')
    else:
        size = tuple(int(v) for v in a.size.lower().split('x'))
    if a.raw:
        if not a.name:
            a.name = f'raw{a.fps:g}'
        return record_raw(a, size)

    cap = cv2.VideoCapture(a.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_FPS, a.fps)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)       # hand back the camera's JPEG bytes: decode only what we look at
    if not cap.isOpened():
        sys.exit(f'cannot open /dev/video{a.device}')
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))  # noqa: E501
    if got != size:
        print(f'warning: camera gives {got[0]}x{got[1]}, asked for {size[0]}x{size[1]}')
        size = got

    model = Model()
    cov = Coverage(model)
    detect = make_detector(model.dictionary)
    latest = {'frame': None, 'n': -1}
    result = {'ids': ([], []), 'corners': ({}, {}), 'n': -1}
    det_log = {}
    stop = threading.Event()

    def detector_loop():                       # full-resolution detection on the newest frame, as fast as it can
        last = -1
        while not stop.is_set():
            jpg, n = latest['frame'], latest['n']
            if jpg is None or n == last:
                time.sleep(0.003)
                continue
            last = n
            f = cv2.imdecode(jpg.reshape(-1), cv2.IMREAD_COLOR)
            if f is None:
                continue
            w = f.shape[1] // 2
            d1, d2 = detect(f[:, :w]), detect(f[:, w:])
            result.update(ids=(sorted(d1), sorted(d2)), corners=(d1, d2), n=n)
            cov.add(set(d1) | set(d2))
            if rec[0]:
                det_log[n - rec_start[0]] = (' '.join(map(str, sorted(d1))), ' '.join(map(str, sorted(d2))))

    rec = [None]
    rec_start = [0]
    det_thread = None
    if not a.no_detect:
        det_thread = threading.Thread(target=detector_loop, daemon=True)
        det_thread.start()

    # clickable buttons in the window's top bar: (x0, x1) in preview pixels, set while drawing
    WIN = 'record - click REC or press R, Q quits'
    buttons = {}
    action = []

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and y < 34:
            for name, (x0, x1) in buttons.items():
                if x0 <= x <= x1:
                    action.append(name)

    def start_take():
        rec[0] = Recorder(a.out, a.name, size, a.fps, a.calib, a.device)
        rec_start[0] = n_frame + 1
        det_log.clear()
        print(f'REC -> {rec[0].dir}')

    def stop_take():
        d = rec[0].close(cov, det_log)
        print(f'saved {rec[0].n} frames ({rec[0].meta["fps_recorded"]} fps, {rec[0].dropped} dropped) -> {d}')
        rec[0] = None

    n_frame = -1
    t_start = time.time()
    fps_t, fps_n, fps = time.time(), 0, 0.0
    if a.duration:
        start_take()
    print('Preview window: click REC (or press R in the window) to start/stop a take, QUIT (or Q) to exit'
          if not a.headless else f'recording {a.duration} s headless')
    if not a.headless:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, on_mouse)
    try:
        while True:
            ok, jpg = cap.read()
            if not ok:
                print('camera read failed')
                break
            jpg = jpg.reshape(-1)
            t = time.time()
            n_frame += 1
            latest['frame'], latest['n'] = jpg, n_frame
            if rec[0]:
                rec[0].add(jpg, t)
            fps_n += 1
            if t - fps_t > 1:
                fps, fps_n, fps_t = fps_n / (t - fps_t), 0, t
            if a.duration and rec[0] and t - rec[0].t0 >= a.duration:
                stop_take()
                break
            if a.headless:
                continue
            # keys and clicks are handled on EVERY frame; the image is only redrawn on every other one
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('r'), ord('R'), 32):
                action.append('rec')
            elif k in (ord('q'), ord('Q'), 27):
                action.append('quit')
            if 'quit' in action:
                break
            if 'rec' in action:
                stop_take() if rec[0] else start_take()
            action.clear()
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1 and n_frame > 30:   # window closed with [x]
                break
            if n_frame % 2:                     # preview at 30 Hz is plenty; keeps the 60 Hz capture loop free
                continue
            vis = cv2.imdecode(jpg, cv2.IMREAD_REDUCED_COLOR_2)       # half size: 1600x600 for 3200x1200
            s = vis.shape[1] / size[0]
            w = size[0] // 2
            for eye, dd in enumerate(result['corners']):
                for i, c in dd.items():
                    p = ((c + [eye * w, 0]) * s).astype(np.int32)
                    cv2.polylines(vis, [p], True, (0, 255, 0), 1)
                    cv2.putText(vis, str(i), tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            bar = np.zeros((34, vis.shape[1], 3), np.uint8)
            if rec[0]:
                buttons['rec'] = (6, 150)
                cv2.rectangle(bar, (6, 4), (150, 30), (40, 40, 200), -1)
                cv2.rectangle(bar, (16, 11), (28, 23), (255, 255, 255), -1)
                cv2.putText(bar, 'STOP', (38, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                status = f'RECORDING  {t - rec[0].t0:5.1f} s  {rec[0].n} frames  -> {os.path.basename(rec[0].dir)}'
                col = (60, 60, 255)
            else:
                buttons['rec'] = (6, 150)
                cv2.rectangle(bar, (6, 4), (150, 30), (60, 140, 60), -1)
                cv2.circle(bar, (22, 17), 7, (40, 40, 230), -1)
                cv2.putText(bar, 'REC', (38, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                status = 'not recording - click REC (or press R in this window)'
                col = (0, 220, 255)
            qx = vis.shape[1] - 96
            buttons['quit'] = (qx, qx + 90)
            cv2.rectangle(bar, (qx, 4), (qx + 90, 30), (70, 70, 70), -1)
            cv2.putText(bar, 'QUIT', (qx + 18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(bar, f'{fps:4.1f} fps   {status}', (165, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            if rec[0]:
                cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 0, 255), 4)   # red frame while recording
            vis = np.vstack([bar, vis])
            if not a.no_detect:
                lines = cov.lines() + [f'left: {result["ids"][0]}', f'right: {result["ids"][1]}']
                panel = np.zeros((18 * len(lines) + 10, vis.shape[1], 3), np.uint8)
                for k, ln in enumerate(lines):
                    cv2.putText(panel, ln, (8, 18 * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
                vis = np.vstack([vis, panel])
            cv2.imshow(WIN, vis)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if det_thread:
            det_thread.join(timeout=3)       # never exit while the detector is inside OpenCV (that aborted with
                                             # 'FATAL: exception not rethrown')
        if rec[0]:
            stop_take()
        cap.release()
        cv2.destroyAllWindows()
    if not a.no_detect:
        print('\ncoverage:')
        for ln in cov.lines():
            print('  ' + ln)
    print(f'session {time.time() - t_start:.0f} s')


if __name__ == '__main__':
    main()
