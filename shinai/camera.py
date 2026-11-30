"""Frame sources and camera calibration.

Sources return (frame1, frame2_or_None, timestamp). Kinds:
  sbs:N     one V4L2 device streaming both eyes side by side (e.g. the 3D USB Camera on /dev/video2)
  sbs:auto  the same, found by its USB id (STEREO_USB_ID, the 3D USB Camera) whatever /dev/videoN it got
  sbs:VID:PID, mono:VID:PID   a device found by USB vendor:product id (hex, as `lsusb` prints it)
  dual:A,B  two separate devices, one per eye
  mono:N    a single webcam (depth from PnP only)
  video:PATH[,sbs]   a recorded video (optionally side by side)
  images:LEFTGLOB[,RIGHTGLOB]  still images (testing)
Calibration: stereo.json from MeshCalibrate stereo_calibrate.py, or calibration.json from calibrate.py.
"""
import csv
import glob
import json
import os
import threading
import time

import cv2
import numpy as np


class Calibration:
    """Camera 1 is the reference frame. For stereo: x2 = R x1 + T (metres)."""

    def __init__(self, path):
        with open(path) as fh:
            d = json.load(fh)
        self.path = path
        if 'camera1' in d:
            self.stereo = True
            c1, c2 = d['camera1'], d['camera2']
            self.K = [np.array(c1['K'], float), np.array(c2['K'], float)]
            self.D = [np.array(c1['dist'], float), np.array(c2['dist'], float)]
            self.size = [tuple(c1['image_size']), tuple(c2['image_size'])]
            self.R = np.array(d['R'], float)
            self.T = np.array(d['T_m'], float)
            rect = d.get('rectification')
            if rect:
                self.R1, self.R2 = np.array(rect['R1']), np.array(rect['R2'])
                self.P1, self.P2 = np.array(rect['P1']), np.array(rect['P2'])
            else:
                self.R1, self.R2, self.P1, self.P2, *_ = cv2.stereoRectify(
                    self.K[0], self.D[0], self.K[1], self.D[1], self.size[0], self.R, self.T.reshape(3, 1))
            self.T21 = np.eye(4)
            self.T21[:3, :3], self.T21[:3, 3] = self.R, self.T
            self.baseline = float(np.linalg.norm(self.T))
        else:
            self.stereo = False
            k = d.get('intrinsics', d)
            self.K = [np.array(k['K'], float)]
            self.D = [np.array(k['dist'], float)]
            self.size = [tuple(k['image_size'])]
            self.T21 = None
            self.baseline = 0.0

    def undistorted(self, alpha=0.0):
        """The 'destretcher': (calibration of the straightened images, [map per eye]).

        Each eye is remapped to an ideal pinhole camera (no lens distortion) with the SAME axes, so poses, the
        world frame and the stereo extrinsics are unchanged; only K changes (cv2.getOptimalNewCameraMatrix) and
        the distortion becomes zero. alpha = 0 crops to valid pixels (slightly magnifies the centre), 1 keeps the
        whole field of view (black corners). Use: und = cv2.remap(img, *maps[eye], cv2.INTER_LINEAR)."""
        import copy
        new = copy.copy(self)
        new.K, new.D, maps = [], [], []
        for e in range(len(self.K)):
            size = tuple(self.size[e])
            K2, _ = cv2.getOptimalNewCameraMatrix(self.K[e], self.D[e], size, alpha, size)
            maps.append(cv2.initUndistortRectifyMap(self.K[e], self.D[e], None, K2, size, cv2.CV_16SC2))
            new.K.append(K2)
            new.D.append(np.zeros(5))
        if self.stereo:
            new.R1, new.R2, new.P1, new.P2, *_ = cv2.stereoRectify(new.K[0], new.D[0], new.K[1], new.D[1], tuple(self.size[0]),
                                                                  self.R, self.T.reshape(3, 1), alpha=0)
        new.path = f'{self.path} (undistorted, alpha={alpha})'
        new.undistort_alpha = alpha
        return new, maps

    def scaled(self, s):
        """The same calibration for a camera mode that scales the whole image by s (e.g. the 3D USB Camera's
        1600x600 @120 fps side-by-side mode = the 3200x1200 sensor binned by 0.5: same field of view, so the focal
        lengths and principal point scale; distortion and extrinsics do not). Checked on a 125 fps take: tag-corner
        epipolar error 0.63% of the width vs 0.65-0.69% at full size."""
        import copy
        new = copy.copy(self)
        new.K = [np.vstack([K[:2] * s, K[2:]]) for K in self.K]
        new.size = [(int(round(w * s)), int(round(h * s))) for w, h in self.size]
        if self.stereo:
            new.P1 = np.vstack([self.P1[:2] * s, self.P1[2:]])
            new.P2 = np.vstack([self.P2[:2] * s, self.P2[2:]])
        new.path = f'{self.path} (scaled x{s:g})'
        return new

    def rectify_maps(self):
        """Maps that undistort AND rectify the stereo pair: a scene point lands on the same row in both eyes."""
        size = tuple(self.size[0])
        return [cv2.initUndistortRectifyMap(self.K[0], self.D[0], self.R1, self.P1, size, cv2.CV_16SC2),
                cv2.initUndistortRectifyMap(self.K[1], self.D[1], self.R2, self.P2, size, cv2.CV_16SC2)]

    def summary(self):
        if self.stereo:
            return f'stereo, {self.size[0][0]}x{self.size[0][1]} per eye, baseline {self.baseline * 1000:.1f} mm'
        return f'mono, {self.size[0][0]}x{self.size[0][1]}'


def _open(dev, w=None, h=None, fps=None, mjpg=True):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2) if isinstance(dev, int) else cv2.VideoCapture(dev)
    if isinstance(dev, int):
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        if w:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f'cannot open camera/video {dev}')
    return cap


STEREO_USB_ID = '32e4:2b10'          # "3D USB Camera": both eyes side by side on one V4L2 device


def usb_video_devices():
    """[(N, 'vid:pid', name)] for every /dev/videoN capture node (V4L2 index 0; the other nodes of a UVC camera
    are metadata) that sits on a USB device. Linux only (sysfs)."""
    out = []
    for p in sorted(glob.glob('/sys/class/video4linux/video*'), key=lambda s: int(s.rsplit('video', 1)[1])):
        try:
            if open(os.path.join(p, 'index')).read().strip() != '0':
                continue
            usb = os.path.dirname(os.path.realpath(os.path.join(p, 'device')))     # the interface's parent = USB device
            vid = open(os.path.join(usb, 'idVendor')).read().strip()
            pid = open(os.path.join(usb, 'idProduct')).read().strip()
            name = open(os.path.join(p, 'name')).read().strip()
        except (OSError, ValueError):
            continue
        out.append((int(p.rsplit('video', 1)[1]), f'{vid}:{pid}'.lower(), name))
    return out


def resolve_device(arg, kind):
    """'2' -> 2; 'auto' (sbs only) -> the stereo camera's node; 'vid:pid' -> that USB camera's capture node."""
    if arg.isdigit():
        return int(arg)
    want = STEREO_USB_ID if arg == 'auto' and kind == 'sbs' else arg.lower()
    if want.count(':') != 1:
        raise ValueError(f'{kind}:{arg}: expected a device number, a USB id vid:pid' + (' or auto' if kind == 'sbs' else ''))
    devs = usb_video_devices()
    hits = [n for n, uid, _ in devs if uid == want]
    if not hits:
        seen = ', '.join(f'/dev/video{n} {uid} ({name})' for n, uid, name in devs) or 'none'
        raise SystemExit(f'no camera with USB id {want} is plugged in (video devices: {seen}). '
                         f'Plug it in, or pass the device number ({kind}:N).')
    if len(hits) > 1:
        print(f'[camera] {len(hits)} cameras with USB id {want}: using /dev/video{hits[0]}')
    print(f'[camera] USB {want} -> /dev/video{hits[0]}')
    return hits[0]


class _Threaded:
    """Grab in a thread so the tracker always gets the newest frame (no V4L2 queue lag)."""

    def __init__(self, read):
        self._read = read
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._last = -1
        self._stop = False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop:
            out = self._read()
            if out is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = out
                self._seq += 1

    def read(self, timeout=2.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if self._seq != self._last and self._frame is not None:
                    self._last = self._seq
                    return self._frame
            time.sleep(0.001)
        return None

    def close(self):
        self._stop = True
        self._t.join(timeout=2.0)      # never release the capture while the thread is inside read()


class Source:
    def __init__(self, spec, size=None, fps=None, swap=False, sim=None):
        """sim: a shinai.sim.SimRenderer. With it, a live camera that is switched off (pause) or can't be opened at
        start (unplugged) is replaced by the simulated demo; spec 'sim' is the simulation alone."""
        self.spec = spec
        kind, _, arg = spec.partition(':')
        self.sim = sim
        self.open_error = None
        if kind == 'sim':
            if sim is None:
                raise ValueError('--source sim needs a SimRenderer')
            self.kind, self.swap, self.live, self._files = 'sim', swap, True, None
            self._open_args = (kind, arg, None, None, fps)
            self._lock = threading.Lock()
            self.paused, self._caps, self._thr, self._rd = True, [], None, None
            self.open_error = 'simulation only (--source sim)'
            return
        w, h = (int(v) for v in size.lower().split('x')) if size else (None, None)
        self.kind = kind
        self.swap = swap
        self.live = kind in ('sbs', 'dual', 'mono')
        self._files = None
        self._open_args = (kind, arg, w, h, fps)
        self._lock = threading.Lock()
        self.paused = False
        if self.live:
            try:
                rd, self._caps = self._open_live()
            except (SystemExit, RuntimeError) as e:
                if sim is None:
                    raise
                self.open_error = str(e)                    # camera missing: start on the simulated demo
                print(f'[camera] {e}\n[camera] showing the SIMULATED DEMO until the camera is turned on')
                rd, self._caps, self.paused = None, [], True
        elif kind == 'video':
            path, _, flag = arg.partition(',')
            cap = _open(path)
            vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n = [0]
            # capture/record.py writes frames.csv beside the video: use the real capture times
            stamps = None
            fcsv = os.path.join(os.path.dirname(path), 'frames.csv')
            if os.path.exists(fcsv):
                with open(fcsv, newline='') as fh:
                    rows = list(csv.DictReader(fh))
                    key = 't_unix' if rows and 't_unix' in rows[0] else ('t' if rows and 't' in rows[0] else None)
                    stamps = [float(r[key]) for r in rows] if key else None   # capture/record.py: t_unix, --record: t

            def rd():
                ok, f = cap.read()
                if not ok:
                    return None
                n[0] += 1
                t = stamps[n[0] - 1] if stamps and n[0] <= len(stamps) else n[0] / vfps
                if flag == 'sbs':
                    m = f.shape[1] // 2
                    return f[:, :m], f[:, m:], t
                return f, None, t
            self._caps = [cap]
        elif kind == 'images':
            lg, _, rg = arg.partition(',')
            L = sorted(glob.glob(lg))
            R = sorted(glob.glob(rg)) if rg else [None] * len(L)
            self._files = list(zip(L, R))
            self._i = 0
            rd = None
            self._caps = []
        else:
            raise ValueError(f'unknown source {spec!r} (sbs:auto|N|VID:PID, dual:A,B, mono:N|VID:PID, video:PATH[,sbs], images:L[,R])')
        self._thr = _Threaded(rd) if self.live and rd is not None else None
        self._rd = rd

    def _open_live(self):
        """Open the camera(s) of a live source -> (read function, [VideoCapture])."""
        kind, arg, w, h, fps = self._open_args
        if kind == 'sbs':
            cap = _open(resolve_device(arg, kind), w, h, fps)

            def rd():
                ok, f = cap.read()
                if not ok:
                    return None
                m = f.shape[1] // 2
                return f[:, :m], f[:, m:], time.time()
            caps = [cap]
        elif kind == 'dual':
            a, b = (int(v) for v in arg.split(','))
            caps = [_open(a, w, h, fps), _open(b, w, h, fps)]

            def rd():
                for c in caps:
                    c.grab()
                t = time.time()
                f = [c.retrieve()[1] for c in caps]
                return (f[0], f[1], t) if all(x is not None for x in f) else None
        elif kind == 'mono':
            cap = _open(resolve_device(arg, kind), w, h, fps)

            def rd():
                ok, f = cap.read()
                return (f, None, time.time()) if ok else None
            caps = [cap]
        return rd, caps

    def read(self):
        if self._files is not None:
            if self._i >= len(self._files):
                return None
            l, r = self._files[self._i]
            self._i += 1
            out = (cv2.imread(l), cv2.imread(r) if r else None, self._i / 30.0)
        elif self.live:
            thr = self._thr
            if thr is None:                   # camera off / missing: the simulated demo, or idle
                if self.sim is not None:
                    out = self.sim.frame()
                else:
                    time.sleep(0.05)
                    return None
            else:
                out = thr.read()
        else:
            out = self._rd()
        if out is None:
            return None
        if self.swap and out[1] is not None:
            out = (out[1], out[0], out[2])
        return out

    def pause(self):
        """Switch a live camera off: stop grabbing and release the device (frees it, LED off)."""
        if not self.live:
            return
        with self._lock:
            if self.paused:
                return
            self.paused = True
            thr, self._thr = self._thr, None
            if thr:
                thr.close()
            for c in self._caps:
                c.release()
            self._caps = []

    @property
    def simulating(self):
        """True while the frames come from the simulated demo."""
        return bool(self.live and self.sim is not None and self._thr is None)

    def resume(self):
        """Re-open the camera after pause() (or after it was missing at start); raises RuntimeError if it cannot be
        opened."""
        if not self.live:
            return
        if self.kind == 'sim':
            raise RuntimeError('simulation only (--source sim): restart with a camera source')
        with self._lock:
            if not self.paused:
                return
            try:
                rd, self._caps = self._open_live()
            except SystemExit as e:           # resolve_device exits when the camera is unplugged
                raise RuntimeError(str(e)) from None
            self._rd = rd
            self._thr = _Threaded(rd)
            self.paused = False
            self.open_error = None

    def close(self):
        if self._thr:
            self._thr.close()
        for c in self._caps:
            c.release()
