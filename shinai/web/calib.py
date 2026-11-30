"""Stereo calibration from the web UI (Calibration tab): the same procedure as `make calibrate`
(calibration/auto_calibrate.py), run on the tracker's own camera frames.

While capturing, the tracker's frames go to auto_calibrate.PairCollector instead of the pose pipeline (Tracker.run's
intercept hook) and the web stream shows its coverage view. When enough pairs are kept (or Finish is pressed with
>= 8), calibration/stereo_refine.py solves them in a background thread; a sane result (baseline 40-80 mm, epipolar
error < 1 px) is installed as calibration/stereo.json + .yaml exactly like the CLI (previous kept as
stereo_before_<time>.*, world.json moved aside) and swapped into the running tracker (Tracker.set_calibration).
"""
import os
import sys
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAL_DIR = os.path.join(ROOT, 'calibration')
MIN_PAIRS = 8


def _auto_calibrate():
    d = os.path.join(ROOT, 'calibration')
    if d not in sys.path:
        sys.path.insert(0, d)
    import auto_calibrate
    return auto_calibrate


class CalibrationSession:
    def __init__(self, app, out_dir=CAL_DIR):
        self.app = app
        self.out_dir = out_dir
        self.lock = threading.Lock()
        self.state = 'idle'                  # idle | capturing | solving | done | failed
        self.col = None
        self.stamp = None
        self.t0 = None
        self.max_time = 600.0
        self.k3 = False
        self.install = True
        self.finish_req = False
        self.log = []
        self.result = None
        self.message = ''
        self._last_jpeg_t = 0.0

    # ------------------------------------------------------------------ control (HTTP thread)
    def can_run(self):
        src = self.app.source
        if src is None or not src.live:
            return False, 'needs a live camera (not a recording)'
        if getattr(src, 'simulating', False):
            return False, 'the camera is off or missing (simulated demo running): turn the camera on'
        if src.kind not in ('sbs', 'dual') or not self.app.tracker.raw_cal.stereo:
            return False, 'needs the stereo camera (sbs or dual source)'
        return True, ''

    def start(self, pairs=25, min_tags=5, max_time=600, k3=False, install=True):
        ok, why = self.can_run()
        if not ok:
            raise ValueError(why)
        with self.lock:
            if self.state in ('capturing', 'solving'):
                raise ValueError(f'calibration already {self.state}')
            if self.app.camera_off():
                raise ValueError('the camera is off: turn it on first')
            ac = _auto_calibrate()
            self.stamp = time.strftime('%Y%m%d_%H%M%S')
            frames = os.path.join(self.out_dir, f'stereo_frames_{self.stamp}')
            self.col = ac.PairCollector(frames, pairs=int(pairs), min_tags=int(min_tags))
            self.max_time, self.k3, self.install = float(max_time), bool(k3), bool(install)
            self.t0 = time.time()
            self.finish_req = False
            self.log = [f'frames -> {os.path.relpath(frames, ROOT)}',
                        f'move the rig around (corners of the image, near and far, tilted). Keeping {pairs} pairs.']
            self.result, self.message = None, ''
            self.state = 'capturing'

    def finish(self):
        with self.lock:
            if self.state != 'capturing':
                raise ValueError('not capturing')
            if len(self.col.kept) < MIN_PAIRS:
                raise ValueError(f'only {len(self.col.kept)} pairs: need at least {MIN_PAIRS}')
            self.finish_req = True

    def cancel(self):
        with self.lock:
            if self.state == 'solving':
                raise ValueError('solving: wait for it to finish')
            if self.state == 'capturing':
                self.message = f'cancelled; {len(self.col.kept)} pairs kept in {os.path.relpath(self.col.frames_dir, ROOT)}'
            self.state = 'idle'

    # ------------------------------------------------------------------ frames (tracker thread)
    def intercept(self, f1, f2, t):
        """Tracker.run hook: True while calibrating (the frame is not tracked)."""
        st = self.state
        if st == 'capturing':
            col = self.col
            col.step(f1, f2)
            self._show(col.draw(f1, f2, hint=''))
            n = len(col.kept)
            timed_out = time.time() - self.t0 > self.max_time
            if col.done or self.finish_req or timed_out:
                with self.lock:
                    if timed_out and n < MIN_PAIRS:
                        self.state, self.message = 'failed', f'time is up with only {n} pairs (need {MIN_PAIRS})'
                        return True
                    self.state = 'solving'
                self.log.append(f'{n} pairs kept in {time.time() - self.t0:.0f} s; near/mid/far '
                                f'{col.dist_bins.tolist()}; solving ...')
                threading.Thread(target=self._solve, daemon=True).start()
            return True
        if st == 'solving':
            img = cv2.resize(np.hstack([f1, f2]), (1280, 480))
            cv2.putText(img, 'solving the stereo calibration ...', (330, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (0, 220, 255), 2, cv2.LINE_AA)
            self._show(img)
            return True
        return False

    def _show(self, img):
        now = time.time()
        if now - self._last_jpeg_t < 1 / 15:
            return
        self._last_jpeg_t = now
        self.app.publish_frame(img)

    def _solve(self):
        ac = _auto_calibrate()
        try:
            res = ac.solve_and_install(self.col.frames_dir, self.out_dir, self.stamp, k3=self.k3,
                                       install=self.install, log=self._log)
        except Exception as e:                                       # noqa: BLE001 - reported in the UI
            res = {'ok': False, 'sane': False, 'installed': False, 'message': f'{type(e).__name__}: {e}'}
        if res.get('installed'):
            try:
                from ..camera import Calibration
                self.app.tracker.set_calibration(Calibration(os.path.join(self.out_dir, 'stereo.json')))
                res['message'] += ' Loaded into the running tracker.'
            except Exception as e:                                   # noqa: BLE001
                res['message'] += f' Could not load it into the running tracker ({e}): restart it.'
        with self.lock:
            self.result = {k: v for k, v in res.items() if k != 'json'}
            if res.get('json'):
                self.result['json'] = os.path.relpath(res['json'], ROOT)
            self.message = res.get('message', '')
            self.state = 'done' if res.get('ok') else 'failed'

    def _log(self, line):
        self.log.append(line)
        del self.log[:-200]

    # ------------------------------------------------------------------ status
    def status(self):
        ok, why = self.can_run()
        col = self.col
        d = {'state': self.state, 'available': ok, 'why': why, 'message': self.message, 'result': self.result,
             'log': self.log[-40:], 'min_pairs': MIN_PAIRS,
             'current': os.path.relpath(self.app.tracker.raw_cal.path, ROOT)
             if getattr(self.app.tracker.raw_cal, 'path', None) else None}
        if col is not None:
            d.update(pairs=len(col.kept), target=col.pairs, grid=col.grid.tolist(), dist=col.dist_bins.tolist(),
                     status=col.status, why_kept=col.why, frames=os.path.relpath(col.frames_dir, ROOT),
                     elapsed=round(time.time() - self.t0, 1) if self.state == 'capturing' else None,
                     max_time=self.max_time)
        return d
