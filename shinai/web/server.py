"""Web UI served from the tracker process (standard library only).

  /                 camera view (MJPEG) + three.js swords + judge / CSV controls
  /tutorial         the math: projection, homography, ArUco, PnP, stereo, Kabsch, Kalman
  /video.mjpg       annotated camera stream
  /events           Server-Sent Events: {"swords": [...messages], "judge": {...}, "csv": {...}, "fps": f}
  /api/model        sword geometry for the 3D view
  /api/status       recorder state
  POST /api/judge   {"action": "start"|"stop"|"label"|"discard", "label": ..., "note": ..., "judge": ...}
  POST /api/csv     {"action": "start"|"stop", "label": ...}
  POST /api/camera  {"on": true|false}   switch the live camera off (device released) / back on
  POST /api/accel   {"opencl": true|false}   hardware acceleration (OpenCL T-API for marker detection)
  POST /api/calib   {"action": "start"|"finish"|"cancel", "pairs", "min_tags", "max_time", "k3", "install"}
                    stereo calibration like `make calibrate` (shinai/web/calib.py)
  /play-sandbox, /api/play/...   play sandbox, the game prototype's player controller (shinai/web/play.py; /play
                    is a landing page for the modes); deliberately not linked
                    from the landing page
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from .. import accel
from . import play
from .calib import CalibrationSession
from ..recording import CsvRecorder, JudgeSession

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml',
         '.mp4': 'video/mp4', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png'}
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GALLERY_MANIFEST = os.path.join(ROOT, 'data', 'gallery', 'manifest.json')


class Gallery:
    """data/gallery/manifest.json (analysis/gallery_build.py, `make gallery`), re-read when it changes. Only the
    files the manifest lists are served under /media/ - nothing else in the repo."""

    def __init__(self, path=GALLERY_MANIFEST):
        self.path = path
        self._mtime = None
        self.manifest = None
        self.media = set()

    def load(self):
        try:
            mt = os.path.getmtime(self.path)
        except OSError:
            self.manifest, self.media, self._mtime = None, set(), None
            return None
        if mt != self._mtime:
            with open(self.path) as fh:
                m = json.load(fh)
            self.manifest, self.media, self._mtime = m, set(m.get('media', [])), mt
        return self.manifest

    def file(self, rel):
        """Repo-relative media path -> absolute path, or None if it is not in the manifest."""
        self.load()
        rel = os.path.normpath(rel).replace(os.sep, '/')
        if rel not in self.media or rel.startswith('..'):
            return None
        p = os.path.join(ROOT, rel)
        return p if os.path.isfile(p) else None


class WebApp:
    def __init__(self, tracker, model, port=8080, host='0.0.0.0', data_dir='data', jpeg_width=1280, jpeg_fps=15,
                 source=None):
        self.tracker = tracker
        self.source = source
        self.model = model
        self.port = port
        self.host = host
        self.jpeg_width = jpeg_width
        self.jpeg_dt = 1.0 / jpeg_fps
        self.csv = CsvRecorder(os.path.join(data_dir, 'svm'))
        self.judge = JudgeSession(os.path.join(data_dir, 'imitation'),
                                  extra_meta={'sides': {s.name: s.side for s in model.swords}})
        self._jpeg = None
        self._jpeg_t = 0.0
        self._frame_cv = threading.Condition()
        self._viewers = 0                           # open /video.mjpg streams
        self.calib = CalibrationSession(self)
        self.gallery = Gallery()
        self._msgs = []
        self._pose_cv = threading.Condition()
        self._pose_seq = 0

    # tracker hooks ------------------------------------------------------
    def wants_frame(self):
        """Only draw + encode the annotated frame when someone watches the stream and the JPEG is due."""
        return self._viewers > 0 and self.frames_flowing() and time.time() - self._jpeg_t >= self.jpeg_dt

    def simulating(self):
        return bool(self.source is not None and getattr(self.source, 'simulating', False))

    def frames_flowing(self):
        """Frames reach the tracker: the camera is on, or the simulated demo stands in for it."""
        return not self.camera_off() or self.simulating()

    def on_frame(self, vis):
        if not self.frames_flowing():
            return                                  # a late frame must not replace the "camera off" picture
        now = time.time()
        if now - self._jpeg_t < self.jpeg_dt:
            return
        s = self.jpeg_width / vis.shape[1]
        small = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else vis
        ok, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._frame_cv:
                self._jpeg = buf.tobytes()
                self._jpeg_t = now
                self._frame_cv.notify_all()

    def publish_frame(self, img):
        """Put an image on the MJPEG stream now (calibration view, "camera off" card)."""
        s = self.jpeg_width / img.shape[1]
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        ok, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._frame_cv:
                self._jpeg = buf.tobytes()
                self._frame_cv.notify_all()

    def on_poses(self, msgs):
        self.csv.write(msgs)
        self.judge.write(msgs)
        with self._pose_cv:
            self._msgs = msgs
            self._pose_seq += 1
            self._pose_cv.notify_all()

    def camera_off(self):
        return bool(self.source is not None and self.source.paused)

    def set_camera(self, on):
        src = self.source
        if src is None or not src.live:
            raise ValueError('the camera can only be switched for a live source (not a video / images)')
        if not on and self.calib.state in ('capturing', 'solving'):
            raise ValueError(f'calibration is {self.calib.state}: cancel it first')
        if on:
            src.resume()                            # RuntimeError if the camera cannot be opened
        else:
            src.pause()
            if self.simulating():
                return                              # the simulated demo takes over the stream
            img = np.zeros((480, 1280, 3), np.uint8)
            cv2.putText(img, 'camera off', (480, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (200, 200, 200), 2, cv2.LINE_AA)
            self.publish_frame(img)

    def _accel_status(self):
        now = time.time()                           # gpus() reads sysfs: cache it for the 4/s status pushes
        if now - getattr(self, '_accel_t', 0) > 5:
            self._accel_cache, self._accel_t = accel.status(), now
        return {**self._accel_cache, 'opencl': {**self._accel_cache['opencl'], 'on': accel.opencl_on()}}

    def status(self):
        return {'judge': self.judge.status(),
                'csv': {'active': self.csv.active, 'path': self.csv.path, 'rows': self.csv.rows, 'label': self.csv.label},
                'fps': round(self.tracker.fps, 1), 'world': self.tracker.world.name,
                'options': {'kalman': self.tracker.use_kalman, 'contours': self.tracker.contours,
                            'shaft_lines': self.tracker.shaft_lines, 'rigid': self.tracker.rigid,
                            'adaptive_noise': self.tracker.noise == 'adaptive', 'blur': self.tracker.blur,
                            'roi': self.tracker.roi},
                'flags': self.tracker.flags(),
                'world_locked': self.tracker.world.locked,
                'accel': self._accel_status(),
                'calib': self.calib.status(),
                'camera': {'live': bool(self.source is not None and self.source.live), 'on': not self.camera_off(),
                           'sim': self.simulating(), 'can_switch': bool(self.source is not None and self.source.live
                                                                        and self.source.kind != 'sim'),
                           'error': getattr(self.source, 'open_error', None)},
                'sim': self.source.sim.status() if self.simulating() else None}

    # server --------------------------------------------------------------
    def start(self):
        app = self

        class H(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def _send(self, code, body, ctype='application/json'):
                if isinstance(body, (dict, list)):
                    body = json.dumps(body).encode()
                elif isinstance(body, str):
                    body = body.encode()
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def _static(self, name):
                p = os.path.join(STATIC, name)
                if not os.path.isfile(p):
                    return self._send(404, {'error': 'not found'})
                with open(p, 'rb') as fh:
                    self._send(200, fh.read(), TYPES.get(os.path.splitext(p)[1], 'application/octet-stream'))

            def _file(self, p):
                """A media file with HTTP range support (browsers seek videos with Range requests)."""
                size = os.path.getsize(p)
                ctype = TYPES.get(os.path.splitext(p)[1].lower(), 'application/octet-stream')
                start, end, code = 0, size - 1, 200
                rng = self.headers.get('Range', '')
                if rng.startswith('bytes='):
                    a, _, b = rng[6:].split(',')[0].partition('-')
                    try:
                        if a:
                            start, end = int(a), (int(b) if b else size - 1)
                        elif b:
                            start, end = max(0, size - int(b)), size - 1
                    except ValueError:
                        start, end = 0, size - 1
                    end = min(end, size - 1)
                    if start > end or start >= size:
                        self.send_response(416)
                        self.send_header('Content-Range', f'bytes */{size}')
                        self.send_header('Content-Length', '0')
                        self.end_headers()
                        return
                    code = 206
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Content-Length', str(end - start + 1))
                self.send_header('Cache-Control', 'max-age=300')
                if code == 206:
                    self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                self.end_headers()
                try:
                    with open(p, 'rb') as fh:
                        fh.seek(start)
                        left = end - start + 1
                        while left > 0:
                            chunk = fh.read(min(1 << 16, left))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                path = self.path.split('?')[0]
                if path in ('/', '/index.html'):
                    return self._static('index.html')
                if path in ('/tutorial', '/tutorial/'):
                    return self._static('tutorial.html')
                if path in ('/gallery', '/gallery/'):
                    return self._static('gallery.html')
                if path == '/api/gallery':
                    m = app.gallery.load()
                    if m is None:
                        return self._send(200, {'empty': True, 'hint': 'make gallery (analysis/gallery_build.py)'})
                    return self._send(200, {k: v for k, v in m.items() if k != 'media'})
                if path.startswith('/media/'):
                    from urllib.parse import unquote
                    f = app.gallery.file(unquote(path[len('/media/'):]))
                    if f is None:
                        return self._send(404, {'error': 'not found'})
                    return self._file(f)
                if path.startswith('/gif/'):                  # a gallery video as a GIF download (gifs.py)
                    from urllib.parse import unquote
                    from . import gifs
                    rel = os.path.normpath(unquote(path[len('/gif/'):])).replace(os.sep, '/')
                    f = app.gallery.file(rel)
                    if f is None or not rel.lower().endswith(('.mp4', '.webm', '.mov', '.avi', '.mkv')):
                        return self._send(404, {'error': 'not a gallery video'})
                    try:
                        g = gifs.get_gif(ROOT, rel)
                    except Exception as e:
                        return self._send(500, {'error': f'gif failed: {e}'})
                    with open(g, 'rb') as fh:
                        data = fh.read()
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/gif')
                    self.send_header('Content-Length', str(len(data)))
                    self.send_header('Content-Disposition', f'attachment; filename="{gifs.gif_name(rel)}"')
                    self.send_header('Cache-Control', 'max-age=300')
                    self.end_headers()
                    try:
                        self.wfile.write(data)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                if path.startswith('/static/'):
                    name = os.path.normpath(path[len('/static/'):])
                    if name.startswith('..'):
                        return self._send(403, {'error': 'forbidden'})
                    return self._static(name)
                if path == '/api/model':
                    return self._send(200, app.model.to_dict())
                if path == '/api/status':
                    return self._send(200, app.status())
                if path == '/video.mjpg':
                    return self._mjpeg()
                if path == '/events':
                    return self._sse()
                if path.startswith('/play') or path.startswith('/api/play/'):     # player controller (not linked)
                    from urllib.parse import parse_qs
                    if play.handle_get(self, path, parse_qs(self.path.partition('?')[2])):
                        return
                self._send(404, {'error': 'not found'})

            def do_POST(self):
                n = int(self.headers.get('Content-Length', 0) or 0)
                if self.path.startswith('/api/play/'):
                    from urllib.parse import parse_qs
                    vpath, _, vq = self.path.partition('?')
                    if play.handle_video_post(self, vpath, parse_qs(vq), n):      # streams to disk
                        return
                    if n > play.MAX_UPLOAD:
                        return self._send(413, {'error': 'too large'})
                    if not play.handle_post(self, self.path, self.rfile.read(n)):
                        self._send(404, {'error': 'not found'})
                    return
                try:
                    body = json.loads(self.rfile.read(n) or b'{}')
                except ValueError:
                    return self._send(400, {'error': 'bad json'})
                act = body.get('action')
                try:
                    if self.path == '/api/judge':
                        j = app.judge
                        if act == 'start':
                            j.start(body.get('judge'))
                        elif act == 'stop':
                            j.stop()
                        elif act == 'label':
                            j.label(body.get('label'), body.get('note', ''))
                        elif act == 'discard':
                            j.discard()
                        else:
                            return self._send(400, {'error': 'action?'})
                    elif self.path == '/api/options':      # live pose-source toggles
                        tr = app.tracker
                        if 'kalman' in body:
                            tr.use_kalman = bool(body['kalman'])
                        if 'contours' in body:
                            tr.contours = bool(body['contours'])
                        if 'shaft_lines' in body:
                            tr.shaft_lines = bool(body['shaft_lines'])
                        if 'rigid' in body:
                            tr.rigid = bool(body['rigid'])
                        if 'adaptive_noise' in body:
                            tr.set_noise('adaptive' if body['adaptive_noise'] else 'fixed')
                        if 'roi' in body:
                            tr.roi = bool(body['roi'])
                        if 'blur' in body:
                            tr.blur = bool(body['blur']) and tr.rigid
                    elif self.path == '/api/accel':
                        if 'opencl' in body:
                            accel.set_opencl(bool(body['opencl']))   # ValueError (400) if no OpenCL runtime
                    elif self.path == '/api/calib':
                        c = app.calib
                        if act == 'start':
                            c.start(pairs=body.get('pairs', 25), min_tags=body.get('min_tags', 5),
                                    max_time=body.get('max_time', 600), k3=body.get('k3', False),
                                    install=body.get('install', True))
                        elif act == 'finish':
                            c.finish()
                        elif act == 'cancel':
                            c.cancel()
                        else:
                            return self._send(400, {'error': 'action?'})
                    elif self.path == '/api/camera':
                        app.set_camera(bool(body.get('on')))
                    elif self.path == '/api/csv':
                        if act == 'start':
                            app.csv.start(body.get('label', ''))
                        elif act == 'stop':
                            app.csv.stop()
                        else:
                            return self._send(400, {'error': 'action?'})
                    else:
                        return self._send(404, {'error': 'not found'})
                except ValueError as e:
                    return self._send(400, {'error': str(e)})
                except RuntimeError as e:             # camera could not be re-opened
                    return self._send(500, {'error': str(e)})
                self._send(200, app.status())

            def _mjpeg(self):
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                last = None
                with app._frame_cv:
                    app._viewers += 1
                try:
                    while True:
                        with app._frame_cv:
                            app._frame_cv.wait_for(lambda: app._jpeg is not None and app._jpeg is not last, timeout=5)
                            jpg = app._jpeg
                        if jpg is None or jpg is last:
                            continue
                        last = jpg
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                         + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with app._frame_cv:
                        app._viewers -= 1

            def _sse(self):
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                seq = -1
                last_status = 0.0
                try:
                    while True:
                        with app._pose_cv:
                            app._pose_cv.wait_for(lambda: app._pose_seq != seq, timeout=1.0)
                            seq = app._pose_seq
                            msgs = app._msgs
                        payload = {'swords': msgs}
                        if time.time() - last_status > 0.25:
                            payload.update(app.status())
                            last_status = time.time()
                        self.wfile.write(b'data: ' + json.dumps(payload, separators=(',', ':')).encode() + b'\n\n')
                        self.wfile.flush()
                        time.sleep(1 / 60)                # cap at ~60 events/s per client
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer((self.host, self.port), H)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
