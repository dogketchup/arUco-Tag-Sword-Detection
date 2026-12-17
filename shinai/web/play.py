"""Play sandbox (game prototype, player controller): routes for /play-sandbox. Not linked from the landing page.

  GET  /play                      the play landing page (static/play_home.html): links to the three modes below
  GET  /play-sandbox              the play-sandbox page (static/play.html): webcam -> ArUco tags -> avatar
  GET  /play-phone                the phone page: its own tag + IMU stream (shinai/web/phone.py)
  GET  /play-sandbox/opencv.js    a local copy of OpenCV.js if `make play-vendor` fetched one (else 404: the page
                                  falls back to the CDN)
  GET  /play-training             the imitation-policy training dashboard (static/play_training.html): data composition,
                                  loss curves, GPU / timing, benchmarks per run (analysis/policy_runs.py)
  GET  /api/play/training         data/game/policies/runs/index.json (every registered run's summary)
  GET  /play-pipeline             the pipeline tutorial, for dummies (static/play_pipeline.html; live numbers from
                                  /api/play/training, including its 'rl' block: bridge, robot seeds, PPO runs)
  GET  /play-results              imitation-seed benchmarks + RL results tables with an AI overview (static/play_results.html)
  GET  /api/play/robot/model.json | meshes.bin   the RL-SwordNet arm for the robot opponent (analysis/robot_export.py)
  GET  /play-calibrate            guided calibration (static/play_calib.js): distance scale, noise, Kalman tuning; recorded + uploaded
  GET  /play-record-data          the same page in exchange-recording mode (static/play_record.js): one player records
                                  both fencers tempo by tempo; exchanges -> POST /api/play/exchanges
  GET  /play-record-mobile        the same recording on a phone, no camera / tag: the phone's orientation sensor turns
                                  the sword, finger drags move the hands (static/play.js MOBILE)
  GET  /play-sandbox-mobile       the sandbox the same way (the post / the still mirror opponent, hits + popups)
  GET  /play-tutorial             a phone tutorial: turning / moving the sword, the post, the blade, the head, sensitivity,
                                  then a demo and a guided two-tempo exchange (static/play_tutorial.js; nothing saved)
  GET  /play-back-gallery         the same page as a playback gallery: demos, the server's exchanges and the ones saved in
                                  this browser, loaded into the keyframe animation (no camera needed)
  GET  /api/play/exchanges/<id>   one uploaded exchange (shinai-exchange-v1)
  GET  /api/play/exchanges-synth[/<id>]   the synthetic exchanges (analysis/synth_exchanges.py): list / one
  GET  /api/play/tag.png?id=0&dict=DICT_ARUCO_ORIGINAL&px=600
                                  a printable / on-screen tag (white quiet zone included)
  GET  /api/play/calibration      the stereo calibration (K, dist, R, T, image size per eye) for stereo mode
  GET  /api/play/sessions         uploaded sessions (meta only)
  POST /api/play/tag-detect       {"image": "data:image/...;base64,..."} -> the tags found in a photo / screenshot,
                                  tried against every predefined dictionary
  POST /api/play/sessions         a recorded session (JSON, optionally gzip: Content-Encoding: gzip) ->
                                  data/game/sessions/<id>/session.json (+ index.csv)
  GET  /api/play/sessions/<id>/video          bytes of the camera feed received so far (resume point)
  POST /api/play/sessions/<id>/video?offset=N one piece (<= 16 MB) of the recorded camera feed, appended at byte N
                                  (pieces keep each request under Cloudflare's 100 MB limit; a wrong offset -> 409
                                  with the server's size, so the client resumes)
  POST /api/play/sessions/<id>/video/done     {"size", "mime"} -> feed.<ext> complete (video.json)

The camera FEED is recorded too (MediaRecorder, webm), so the footage can be re-analysed offline: re-detected with
Python OpenCV, the webcam's intrinsics fitted from the tag views, the browser's poses checked
(analysis/play_session.py).

The browser does the tracking (OpenCV.js: ArucoDetector + solvePnP IPPE_SQUARE), records locally (IndexedDB) and
uploads finished sessions here. Game sessions are kept apart from the tracker's recordings, the judge episodes and the
SVM captures: a session's opponent (later) is simulated.
If PLAY_UPLOAD_TOKEN is set in the environment, uploads need the header X-Play-Token with that value.
"""
import base64
import glob
import csv
import gzip
import json
import os
import re
import time

import cv2
import numpy as np

from . import phone

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SESSIONS = os.path.join(ROOT, 'data', 'game', 'sessions')
EXCHANGES = os.path.join(ROOT, 'data', 'game', 'exchanges')
EXCHANGES_SYNTH = os.path.join(ROOT, 'data', 'game', 'exchanges_synth')     # analysis/synth_exchanges.py (read only here)
VENDOR_CV = os.path.join(ROOT, 'data', 'vendor', 'opencv-4.10.0.js')
CALIB = os.path.join(ROOT, 'calibration', 'stereo.json')
MAX_UPLOAD = 64 << 20          # bytes after decompression
MAX_IMAGE = 16 << 20
MAX_PIECE = 16 << 20           # one video piece
MAX_VIDEO = 4 << 30            # one feed
VIDEO_EXT = {'video/webm': 'webm', 'video/mp4': 'mp4', 'video/x-matroska': 'mkv'}
DICTS = ['DICT_ARUCO_ORIGINAL', 'DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250', 'DICT_4X4_1000', 'DICT_5X5_50',
         'DICT_5X5_100', 'DICT_5X5_250', 'DICT_5X5_1000', 'DICT_6X6_50', 'DICT_6X6_100', 'DICT_6X6_250',
         'DICT_6X6_1000', 'DICT_7X7_50', 'DICT_7X7_100', 'DICT_7X7_250', 'DICT_7X7_1000', 'DICT_ARUCO_MIP_36h12',
         'DICT_APRILTAG_16h5', 'DICT_APRILTAG_25h9', 'DICT_APRILTAG_36h10', 'DICT_APRILTAG_36h11']
DICT_SIZE = {'DICT_ARUCO_ORIGINAL': 1024, 'DICT_ARUCO_MIP_36h12': 250, 'DICT_APRILTAG_16h5': 30,
             'DICT_APRILTAG_25h9': 35, 'DICT_APRILTAG_36h10': 2320, 'DICT_APRILTAG_36h11': 587}
SESSION_ID = re.compile(r'^[A-Za-z0-9_-]{6,64}$')


def dictionary(name):
    if name not in DICTS:
        raise ValueError(f'unknown dictionary {name}')
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def tag_png(tag_id=0, dict_name='DICT_ARUCO_ORIGINAL', px=600):
    """The tag with a white quiet zone of one cell (needed for detection) as PNG bytes."""
    d = dictionary(dict_name)
    n = DICT_SIZE[dict_name] if dict_name in DICT_SIZE else int(re.search(r'_(\d+)$', dict_name).group(1))
    if not 0 <= tag_id < n:
        raise ValueError(f'{dict_name} has ids 0..{n - 1}')
    px = int(min(max(px, 100), 2000))
    cells = d.markerSize + 2
    inner = px * cells // (cells + 2)
    img = cv2.aruco.generateImageMarker(d, tag_id, inner)
    pad = (px - inner) // 2
    img = cv2.copyMakeBorder(img, pad, px - inner - pad, pad, px - inner - pad, cv2.BORDER_CONSTANT, value=255)
    ok, buf = cv2.imencode('.png', img)
    return buf.tobytes()


def detect_in_image(data_url):
    """A photo / screenshot of a tag -> every (dictionary, id) found, best first (most markers, then the project's
    own dictionary first)."""
    b64 = data_url.split(',', 1)[1] if data_url.startswith('data:') else data_url
    raw = base64.b64decode(b64)
    if len(raw) > MAX_IMAGE:
        raise ValueError('image too large (16 MB max)')
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError('not an image')
    s = 1600 / max(img.shape)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    found = []
    for name in DICTS:
        det = cv2.aruco.ArucoDetector(dictionary(name), cv2.aruco.DetectorParameters())
        corners, ids, _ = det.detectMarkers(img)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            c = c.reshape(4, 2)
            side = float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))
            found.append({'dict': name, 'id': int(i), 'side_px': round(side, 1),
                          'corners': np.round(c / (s if s < 1 else 1), 1).tolist()})
    # The same physical tag can decode in several related dictionaries (4X4_50 inside 4X4_1000, ...): keep the
    # smallest dictionary per (family, id, place); prefer the project's DICT_ARUCO_ORIGINAL.
    order = {n: k for k, n in enumerate(DICTS)}
    uniq = {}
    for f in found:
        key = (re.sub(r'_\d+$', '', f['dict']), f['id'], round(f['corners'][0][0] / 10), round(f['corners'][0][1] / 10))
        if key not in uniq or order[f['dict']] < order[uniq[key]['dict']]:
            uniq[key] = f
    out = sorted(uniq.values(), key=lambda f: (f['dict'] != 'DICT_ARUCO_ORIGINAL', -f['side_px']))
    return {'image_size': [int(img.shape[1] / (s if s < 1 else 1)), int(img.shape[0] / (s if s < 1 else 1))],
            'tags': out}


def calibration(path=CALIB):
    d = json.load(open(path))
    c1, c2 = d['camera1'], d['camera2']
    return {'file': os.path.relpath(path, ROOT), 'K1': c1['K'], 'D1': c1['dist'], 'K2': c2['K'], 'D2': c2['dist'],
            'R': d['R'], 'T': d['T_m'], 'size': c1['image_size']}


def save_session(raw, encoding='', token_header=''):
    want = os.environ.get('PLAY_UPLOAD_TOKEN', '')
    if want and token_header != want:
        raise PermissionError('upload token required (X-Play-Token)')
    if encoding == 'gzip':
        raw = gzip.decompress(raw)
    if len(raw) > MAX_UPLOAD:
        raise ValueError('session too large')
    s = json.loads(raw)
    sid = str(s.get('meta', {}).get('session_id', ''))
    if not SESSION_ID.match(sid):
        raise ValueError('meta.session_id missing or malformed')
    frames = s.get('frames')
    if not isinstance(frames, list):
        raise ValueError('frames missing')
    d = os.path.join(SESSIONS, sid)
    os.makedirs(d, exist_ok=True)
    s['meta']['received'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    s['meta']['synthetic_opponent'] = bool(s['meta'].get('synthetic_opponent', False))
    with open(os.path.join(d, 'session.json'), 'w') as fh:
        json.dump(s, fh, separators=(',', ':'))
    m = s['meta']
    dur = (frames[-1].get('t', 0) - frames[0].get('t', 0)) if frames else 0
    row = {'session_id': sid, 'received': m['received'], 'player': m.get('player', ''), 'frames': len(frames),
           'seconds': round(dur, 2), 'seen_share': round(sum(bool(f.get('seen')) for f in frames) / max(len(frames), 1), 3),
           'camera_mode': m.get('camera', {}).get('mode', ''), 'tag': f"{m.get('tag', {}).get('dict', '')}:{m.get('tag', {}).get('ids') or m.get('tag', {}).get('id', '')}",
           'app_version': m.get('app_version', '')}
    idx = os.path.join(SESSIONS, 'index.csv')
    rows = [r for r in list_sessions() if r.get('session_id') != sid]     # a re-upload replaces its row
    with open(idx + '.part', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerows([{k: r.get(k, '') for k in row} for r in rows] + [row])
    os.replace(idx + '.part', idx)
    return row


def save_exchange(raw, encoding='', token_header=''):
    """A recorded exchange (shinai-exchange-v1, /play-record-data) -> data/game/exchanges/<id>.json + index.csv."""
    want = os.environ.get('PLAY_UPLOAD_TOKEN', '')
    if want and token_header != want:
        raise PermissionError('upload token required (X-Play-Token)')
    if encoding == 'gzip':
        raw = gzip.decompress(raw)
    if len(raw) > MAX_UPLOAD:
        raise ValueError('exchange too large')
    x = json.loads(raw)
    if x.get('format') != 'shinai-exchange-v1':
        raise ValueError('not a shinai-exchange-v1 file')
    eid = str(x.get('meta', {}).get('exchange_id', ''))
    if not SESSION_ID.match(eid):
        raise ValueError('meta.exchange_id missing or malformed')
    if not isinstance(x.get('tracks', {}).get('A'), list) or not isinstance(x.get('tempos'), list):
        raise ValueError('tracks / tempos missing')
    os.makedirs(EXCHANGES, exist_ok=True)
    x['meta']['received'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    with open(os.path.join(EXCHANGES, eid + '.json'), 'w') as fh:
        json.dump(x, fh, separators=(',', ':'))
    o = x.get('outcome') or {}
    row = {'exchange_id': eid, 'created': x['meta'].get('created', ''), 'received': x['meta']['received'],
           'player': x['meta'].get('player', ''),
           'example': int(bool(x['meta'].get('example'))), 'tempos': len(x['tempos']),
           'labels': ' / '.join(f"{t.get('active')}:{t.get('label')}" for t in x['tempos']),
           'outcome': o.get('type', ''), 'winner': o.get('by', ''), 'app_version': x.get('app_version', '')}
    idx = os.path.join(EXCHANGES, 'index.csv')
    rows = [r for r in list_exchanges() if r.get('exchange_id') != eid]
    with open(idx + '.part', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerows([{k: r.get(k, '') for k in row} for r in rows] + [row])
    os.replace(idx + '.part', idx)
    return row


def list_synth():
    """The synthetic exchanges (meta + intent + labels only), for the gallery."""
    out = []
    for f in sorted(glob.glob(os.path.join(EXCHANGES_SYNTH, '*.json'))):
        if f.endswith('synth_report.json'):
            continue
        try:
            x = json.load(open(f))
        except (OSError, ValueError):
            continue
        o = x.get('outcome') or {}
        out.append({'exchange_id': x['meta']['exchange_id'], 'intent': x['meta'].get('intent', {}),
                    'labels': ' / '.join(f"{t.get('active')}:{t.get('label')}" for t in x.get('tempos', [])),
                    'outcome': o.get('type', ''), 'winner': o.get('by', '')})
    return out


def list_exchanges():
    idx = os.path.join(EXCHANGES, 'index.csv')
    return list(csv.DictReader(open(idx))) if os.path.exists(idx) else []


def list_sessions():
    idx = os.path.join(SESSIONS, 'index.csv')
    if not os.path.exists(idx):
        return []
    return list(csv.DictReader(open(idx)))


def _session_dir(sid):
    if not SESSION_ID.match(sid or ''):
        raise ValueError('bad session id')
    return os.path.join(SESSIONS, sid)


def _feed(sid):
    """The partial / complete feed file of a session (feed.part while uploading)."""
    d = _session_dir(sid)
    for name in ('feed.part',) + tuple(f'feed.{e}' for e in VIDEO_EXT.values()):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return os.path.join(d, 'feed.part')


def video_status(sid):
    p = _feed(sid)
    meta = os.path.join(_session_dir(sid), 'video.json')
    return {'size': os.path.getsize(p) if os.path.exists(p) else 0, 'complete': not p.endswith('.part'),
            'video': json.load(open(meta)) if os.path.exists(meta) else None}


def video_piece(sid, offset, rfile, n, token_header=''):
    """Append n bytes from rfile at offset (must equal the current size). Streams to disk."""
    want = os.environ.get('PLAY_UPLOAD_TOKEN', '')
    if want and token_header != want:
        raise PermissionError('upload token required (X-Play-Token)')
    if n > MAX_PIECE:
        raise ValueError('piece too large (16 MB max)')
    p = _feed(sid)
    if not p.endswith('.part'):
        raise FileExistsError('feed already complete')
    size = os.path.getsize(p) if os.path.exists(p) else 0
    if offset != size:
        return {'size': size, 'conflict': True}
    if size + n > MAX_VIDEO:
        raise ValueError('feed too large')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    left = n
    with open(p, 'ab') as fh:
        while left > 0:
            chunk = rfile.read(min(1 << 20, left))
            if not chunk:
                break
            fh.write(chunk)
            left -= len(chunk)
    if left:
        with open(p, 'r+b') as fh:                       # short body: roll back to the old size
            fh.truncate(size)
        raise ValueError('incomplete piece')
    return {'size': size + n}


def video_done(sid, body, token_header=''):
    want = os.environ.get('PLAY_UPLOAD_TOKEN', '')
    if want and token_header != want:
        raise PermissionError('upload token required (X-Play-Token)')
    p = _feed(sid)
    size = os.path.getsize(p) if os.path.exists(p) else 0
    if int(body.get('size', -1)) != size:
        return {'size': size, 'conflict': True}
    mime = str(body.get('mime', 'video/webm')).split(';')[0]
    ext = VIDEO_EXT.get(mime, 'webm')
    final = os.path.join(_session_dir(sid), f'feed.{ext}')
    if p.endswith('.part'):
        os.replace(p, final)
    info = {'file': os.path.basename(final), 'size': size, 'mime': body.get('mime', ''),
            'received': time.strftime('%Y-%m-%dT%H:%M:%S')}
    json.dump(info, open(os.path.join(_session_dir(sid), 'video.json'), 'w'), indent=1)
    return {'size': size, 'complete': True, 'file': info['file']}


VIDEO_RE = re.compile(r'^/api/play/sessions/([A-Za-z0-9_-]{6,64})/video(/done)?$')


# ---- SWORD PROFILES for the browser (prompt 258): every sword of every model file (shinai/config/*.json: swords.json,
# and the ones calibration/auto_sword.py writes, e.g. shoto.json) as a FIXED 3-D tag layout the page loads instead of
# learning a flat plate. The plate frame P is chosen so that the page's mapping (controllerPose: the sword = Q_M (plate
# x Q_UPRIGHT^-1) Q_M^-1 Q_NEUTRAL, Q_M = 180 deg about the camera's z) shows the PHYSICAL sword's orientation: the
# sword held in the middle guard facing the camera reads as the game's middle guard, its turns as the same turns.
# P's origin = the reference tag's centre (a base-cube tag: the hands; stereo mode triangulates that tag's centre).
def _rx(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


R_Q_UPRIGHT = np.diag([1.0, -1.0, -1.0])                 # play.js Q_UPRIGHT (180 deg about x): a tag upright facing the camera
R_Q_M = np.diag([-1.0, -1.0, 1.0])                       # play.js Q_M: camera -> avatar
R_Q_NEUTRAL = _rx(-np.degrees(np.arccos(0.6 / np.hypot(0.6, 1.0))))   # play.js Q_NEUTRAL: avatar up -> (0, 0.6, -1)
R_S_G = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # the game sword (y = blade) in the sword frame (z = blade)
R_S_P = R_S_G @ R_Q_NEUTRAL.T @ R_Q_M @ R_Q_UPRIGHT       # the plate frame in the sword frame


def _tag_frame(c):
    """A tag's pose from its 4 corners (TL, TR, BR, BL; the page's cornerLocal): R (columns x, y, z), centre."""
    c = np.asarray(c, float)
    x = (c[1] - c[0]) + (c[2] - c[3])
    y = (c[0] - c[3]) + (c[1] - c[2])
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1), c.mean(0)


def _quat(R):                                             # rotation matrix -> [x, y, z, w]
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    if w > 1e-6:
        return [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    r = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k]))
    q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / (2 * r)]
    q[i], q[j], q[k] = r / 2, (R[j, i] + R[i, j]) / (2 * r), (R[k, i] + R[i, k]) / (2 * r)
    return q


def sword_profiles():
    from ..model import Model
    out, seen = [], set()
    files = sorted(glob.glob(os.path.join(ROOT, 'shinai', 'config', '*.json')))
    for f in files:
        try:
            with open(f) as fh:
                raw = json.load(fh)
            if 'swords' not in raw:
                continue
            m = Model(f)
        except Exception as e:                           # a model whose plate files are missing: skip it
            print(f'[play] sword profile {os.path.basename(f)}: {e}')
            continue
        for s in m.swords:
            if s.name in seen:
                continue
            seen.add(s.name)
            corners = {i: c for i, c in s.base.corners.items()}
            Tt = s.T_base_tip
            corners.update({i: (Tt[:3, :3] @ c.T).T + Tt[:3, 3] for i, c in s.tip.corners.items()})
            ref = min(s.base.ids)
            _, origin = _tag_frame(corners[ref])
            rel = {}
            for i, c in sorted(corners.items()):
                R, ctr = _tag_frame(c)
                rel[str(i)] = {'q': [round(v, 6) for v in _quat(R_S_P.T @ R)],
                               't': [round(float(v), 5) for v in R_S_P.T @ (ctr - origin)],
                               'size_m': round(float(np.linalg.norm(c[1] - c[0])), 5)}
            sizes = [float(np.linalg.norm(c[1] - c[0])) for c in corners.values()]
            ad = raw.get('auto_detect') or {}
            out.append({'name': s.name, 'file': os.path.relpath(f, ROOT), 'dictionary': m.dictionary,
                        'tag_mm': round(1000 * float(np.median(sizes)), 2), 'length_m': round(s.length, 4),
                        'ids': sorted(int(i) for i in corners), 'base_ids': sorted(s.base.ids), 'tip_ids': sorted(s.tip.ids),
                        'ref': ref, 'rel': rel, 'auto_detected': bool(ad), 'tag_mm_measured': ad.get('tag_mm_measured', True)})
    return out


def handle_get(h, path, query):
    """h: the request handler (with _send / _static / _file). Returns True if the path was ours."""
    try:
        return _handle_get(h, path, query)
    except Exception as e:                                    # never drop the connection on a bug
        h._send(500, {'error': f'{type(e).__name__}: {e}'})
        return True


def _handle_get(h, path, query):
    if phone.handle_get(h, path):                       # /play-phone, /api/play/phones (+ the IMU WebSockets)
        return True
    if path in ('/play', '/play/'):                     # the play landing page: links to the modes
        h._static('play_home.html')
        return True
    if path in ('/play-record-data', '/play-record-data/', '/play-record-mobile', '/play-record-mobile/',
                '/play-back-gallery', '/play-back-gallery/'):
        h._static('play.html')
        return True
    if path == '/api/play/exchanges-synth':
        h._send(200, {'exchanges': list_synth()})
        return True
    m = re.match(r'^/api/play/exchanges(-synth)?/([A-Za-z0-9_-]{6,64})$', path)
    if m:
        f = os.path.join(EXCHANGES_SYNTH if m.group(1) else EXCHANGES, m.group(2) + '.json')
        if not os.path.exists(f):
            h._send(404, {'error': 'no such exchange'})
        else:
            with open(f, 'rb') as fh:
                h._send(200, fh.read())
        return True
    if path == '/api/play/exchanges':
        h._send(200, {'exchanges': list_exchanges()})
        return True
    if path in ('/play-sandbox', '/play-sandbox/', '/play-sandbox-mobile', '/play-sandbox-mobile/', '/play-tutorial', '/play-tutorial/',
                '/play-calibrate', '/play-calibrate/'):
        h._static('play.html')
        return True
    if path in ('/play-sandbox/opencv.js', '/play/opencv.js'):
        if os.path.exists(VENDOR_CV):
            h._file(VENDOR_CV)
        else:
            h._send(404, {'error': 'no local opencv.js (make play-vendor); the page uses the CDN'})
        return True
    if path == '/api/play/tag.png':
        try:
            png = tag_png(int(query.get('id', ['0'])[0]), query.get('dict', ['DICT_ARUCO_ORIGINAL'])[0],
                          int(query.get('px', ['600'])[0]))
        except (ValueError, TypeError) as e:
            h._send(400, {'error': str(e)})
            return True
        h._send(200, png, 'image/png')
        return True
    if path == '/api/play/training':                     # (prompt 301) analysis/policy_runs.py index
        f = os.path.join(ROOT, 'data', 'game', 'policies', 'runs', 'index.json')
        if not os.path.exists(f):
            h._send(404, {'error': 'no training runs: python analysis/policy_runs.py add ...'})
        else:
            with open(f, 'rb') as fh:
                h._send(200, fh.read())
        return True
    m = re.match(r'^/api/play/training/video/([A-Za-z0-9_.-]+)/(free_bout\.mp4|poster\.jpg|prompted\.mp4|prompted_poster\.jpg)$', path)
    if m:                                                # (prompt 304) a run's free-bout render (policy_runs.py video)
        f = os.path.join(ROOT, 'data', 'game', 'policies', 'runs', m.group(1), m.group(2))
        if '..' in m.group(1) or not os.path.isfile(f):
            h._send(404, {'error': 'no video for this run'})
        else:
            h._file(f)
        return True
    m = re.match(r'^/api/play/training/rlvideo/([A-Za-z0-9_.-]+)/((?:self|static|replay_[A-Za-z0-9_]+)\.(?:mp4|jpg))$', path)
    if m:                                                # (prompt 319) robot PPO bout render (policy/rl/render.py)
        f = os.path.join(ROOT, 'data', 'game', 'rl', 'runs', m.group(1), 'videos', m.group(2))
        if '..' in m.group(1) or not os.path.isfile(f):
            h._send(404, {'error': 'no robot video for this run'})
        else:
            h._file(f)
        return True
    if path in ('/play-training', '/play-training/'):
        h._static('play_training.html')
        return True
    if path in ('/play-results', '/play-results/'):          # (prompt 346) imitation + RL results tables
        h._static('play_results.html')
        return True
    if path in ('/play-pipeline', '/play-pipeline/'):        # (prompt 311) the pipeline tutorial
        h._static('play_pipeline.html')
        return True
    if path in ('/api/play/robot/model.json', '/api/play/robot/meshes.bin'):   # (prompt 298) analysis/robot_export.py
        f = os.path.join(ROOT, 'data', 'game', 'robot', 'robot_model.json' if path.endswith('.json') else 'robot_meshes.bin')
        if not os.path.exists(f):
            h._send(404, {'error': 'no robot export: python analysis/robot_export.py (tools venv)'})
        else:
            with open(f, 'rb') as fh:
                h._send(200, fh.read(), 'application/json' if path.endswith('.json') else 'application/octet-stream')
        return True
    if path == '/api/play/profiles':                     # sword profiles: fixed tag layouts (see sword_profiles)
        h._send(200, {'profiles': sword_profiles()})
        return True
    if path == '/api/play/calibration':
        try:
            h._send(200, calibration())
        except (OSError, KeyError, ValueError) as e:
            h._send(404, {'error': f'no stereo calibration: {e}'})
        return True
    if path == '/api/play/sessions':
        h._send(200, {'sessions': list_sessions()})
        return True
    m = VIDEO_RE.match(path)
    if m and not m.group(2):
        h._send(200, video_status(m.group(1)))
        return True
    return False


def handle_video_post(h, path, query, n):
    """Video pieces stream from the socket to disk (never all in memory). Returns True if the path was ours."""
    m = VIDEO_RE.match(path)
    if not m:
        return False
    try:
        tok = h.headers.get('X-Play-Token', '')
        if m.group(2):
            body = json.loads(h.rfile.read(min(n, 1 << 16)) or b'{}')
            r = video_done(m.group(1), body, tok)
        else:
            r = video_piece(m.group(1), int(query.get('offset', ['-1'])[0]), h.rfile, n, tok)
        h._send(409 if r.get('conflict') else 200, r)
    except PermissionError as e:
        h._send(403, {'error': str(e)})
    except FileExistsError as e:
        h._send(409, {'error': str(e), **video_status(m.group(1))})
    except (ValueError, OSError) as e:
        h._send(400, {'error': str(e)})
    except Exception as e:
        h._send(500, {'error': f'{type(e).__name__}: {e}'})
    return True


def handle_post(h, path, raw):
    try:
        return _handle_post(h, path, raw)
    except Exception as e:
        h._send(500, {'error': f'{type(e).__name__}: {e}'})
        return True


def _handle_post(h, path, raw):
    if phone.handle_post(h, path, raw):
        return True
    if path == '/api/play/exchanges':
        try:
            row = save_exchange(raw, h.headers.get('Content-Encoding', ''), h.headers.get('X-Play-Token', ''))
        except PermissionError as e:
            h._send(403, {'error': str(e)})
            return True
        except (ValueError, OSError, EOFError) as e:
            h._send(400, {'error': str(e)})
            return True
        h._send(200, {'saved': row})
        return True
    if path == '/api/play/tag-detect':
        try:
            body = json.loads(raw or b'{}')
            h._send(200, detect_in_image(body.get('image', '')))
        except (ValueError, KeyError, TypeError) as e:
            h._send(400, {'error': str(e)})
        return True
    if path == '/api/play/sessions':
        try:
            row = save_session(raw, h.headers.get('Content-Encoding', ''), h.headers.get('X-Play-Token', ''))
        except PermissionError as e:
            h._send(403, {'error': str(e)})
            return True
        except (ValueError, OSError, EOFError) as e:
            h._send(400, {'error': str(e)})
            return True
        h._send(200, {'saved': row})
        return True
    return False
