"""Phone as a tracked tag + IMU (/play-phone): a tag id per phone, its IMU streamed over WebSocket and relayed.

  GET  /play-phone                       the phone page (static/play_phone.html): shows the phone's tag full screen and
                                         streams its gyro / orientation (needs https: the tunnel URL)
  POST /api/play/phones                  {phone_id?, name?, size_mm?} -> {phone_id, tag_id, dict, size_mm}: a tag id is
                                         assigned (DICT_ARUCO_ORIGINAL 200-249, away from the panels' ids) and kept
                                         for that phone_id (data/game/phones/phones.json)
  GET  /api/play/phones                  the phones streaming now (last sample < 60 s): tag ids, rate, size
  WS   /api/play/phones/<phone_id>/imu   phone -> server: {"s": [{t, w: [x, y, z] rad/s, a: [x, y, z] m/s^2, q: [x, y, z, w]}]}
                                         in the SCREEN frame of the shown tag (x right, y up, z out of the screen =
                                         the tag's frame); logged to data/game/phones/<phone_id>/<date>.jsonl
  WS   /api/play/phones/<phone_id>/sub   server -> play page: the same messages + rt (server receive time), relayed;
                                         play page -> phone: {"cmd": "dim", "level": 25-100} (the tag brightness the
                                         camera wants) and {"cmd": "ping", "id", "t"} (latency test: the phone answers
                                         {"pong": id, "t"} on its IMU socket, relayed back) and {"cmd": "rtc", "type":
                                         "offer" | "ice"} (WebRTC signalling; the phone answers {"rtc": "answer" |
                                         "ice"} on its socket, relayed), forwarded to the phone.
  WebRTC direct link: once signalled, the phone and the play page talk over a DATA CHANNEL (unordered, no retransmits:
  UDP-like) peer to peer on the local network (no STUN / TURN servers: host candidates only), bypassing this relay.
  Through the tunnel the relay added ~220 ms (session 20261206123230); the IMU socket stays for logging and fallback.

Browsers cannot send UDP: a WebSocket is the fast path (one TCP connection, no per-sample HTTP request). The fusion
with the camera happens in the play page's Kalman filter (static/play.js kalmanPose): the gyro is a measurement of
the angular velocity, and it carries the orientation through short losses of the tag.
"""
import base64
import hashlib
import json
import os
import re
import secrets
import socket
import struct
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PHONES_DIR = os.path.join(ROOT, 'data', 'game', 'phones')
REGISTRY = os.path.join(PHONES_DIR, 'phones.json')
DICT = 'DICT_ARUCO_ORIGINAL'
TAG_IDS = range(200, 250)
DEFAULT_SIZE_MM = 50.0
WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
ID_RE = re.compile(r'^[a-z0-9]{8,32}$')

_lock = threading.Lock()
_phones = {}            # phone_id -> {tag_id, name, size_mm, created, last_seen, n, rate_hz, subs: set}


def _load():
    try:
        with open(REGISTRY) as fh:
            for pid, p in json.load(fh).items():
                _phones.setdefault(pid, {**p, 'last_seen': 0.0, 'n': 0, 'rate_hz': 0.0, 'subs': set(), 'streaming': False})
    except (OSError, ValueError):
        pass


def _save():
    os.makedirs(PHONES_DIR, exist_ok=True)
    keep = ('tag_id', 'name', 'size_mm', 'created')
    tmp = REGISTRY + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump({pid: {k: p[k] for k in keep if k in p} for pid, p in _phones.items()}, fh, indent=1)
    os.replace(tmp, REGISTRY)


_load()


def register(body):
    """{phone_id?, name?, size_mm?} -> the phone's tag. A known phone_id keeps its tag id."""
    pid = str(body.get('phone_id') or '')
    with _lock:
        if not ID_RE.match(pid) or pid not in _phones:
            used = {p['tag_id'] for p in _phones.values()}
            free = [i for i in TAG_IDS if i not in used]
            if not free:                              # every id taken: reuse the one idle the longest
                old = min(_phones, key=lambda k: _phones[k].get('last_seen', 0))
                free = [_phones.pop(old)['tag_id']]
            pid = secrets.token_hex(8)
            _phones[pid] = {'tag_id': free[0], 'name': '', 'size_mm': DEFAULT_SIZE_MM, 'created': time.time(),
                            'last_seen': 0.0, 'n': 0, 'rate_hz': 0.0, 'subs': set(), 'streaming': False}
        p = _phones[pid]
        if body.get('name') is not None:
            p['name'] = str(body['name'])[:40]
        try:
            mm = float(body.get('size_mm'))
            if 5 <= mm <= 300:
                p['size_mm'] = round(mm, 2)
        except (TypeError, ValueError):
            pass
        _save()
        return {'phone_id': pid, 'tag_id': p['tag_id'], 'dict': DICT, 'size_mm': p['size_mm'], 'name': p['name']}


def active(max_age=60.0):
    now = time.time()
    with _lock:
        return [{'phone_id': pid, 'tag_id': p['tag_id'], 'dict': DICT, 'name': p['name'], 'size_mm': p['size_mm'],
                 'rate_hz': round(p['rate_hz'], 1), 'age_s': round(now - p['last_seen'], 2), 'streaming': p['streaming'],
                 'subscribers': len(p['subs'])}
                for pid, p in _phones.items() if now - p['last_seen'] < max_age]


# ------------------------------------------------------------------------------------------------ WebSocket (RFC 6455)
class WS:
    def __init__(self, h):
        self.h, self.wlock, self.open = h, threading.Lock(), True

    def recv(self):
        """-> text payload (str), or None when the connection closes."""
        buf = b''
        while True:
            hdr = self.h.rfile.read(2)
            if len(hdr) < 2:
                return None
            fin, op = hdr[0] & 0x80, hdr[0] & 0x0F
            n = hdr[1] & 0x7F
            if n == 126:
                n = struct.unpack('>H', self.h.rfile.read(2))[0]
            elif n == 127:
                n = struct.unpack('>Q', self.h.rfile.read(8))[0]
            if n > 1 << 20:
                return None
            mask = self.h.rfile.read(4) if hdr[1] & 0x80 else b'\0\0\0\0'
            data = bytearray(self.h.rfile.read(n))
            for i in range(len(data)):
                data[i] ^= mask[i % 4]
            if op == 8:
                self._frame(8, b'')
                return None
            if op == 9:
                self._frame(10, bytes(data))
                continue
            if op == 10:
                continue
            buf += bytes(data)
            if fin:
                return buf.decode('utf-8', 'replace')

    def _frame(self, op, payload):
        n = len(payload)
        head = bytes([0x80 | op]) + (bytes([n]) if n < 126 else bytes([126]) + struct.pack('>H', n) if n < 1 << 16
                                     else bytes([127]) + struct.pack('>Q', n))
        with self.wlock:
            self.h.wfile.write(head + payload)
            self.h.wfile.flush()

    def send(self, text):
        try:
            self._frame(1, text.encode())
            return True
        except OSError:
            self.open = False
            return False


def _handshake(h):
    key = h.headers.get('Sec-WebSocket-Key')
    if not key or 'websocket' not in (h.headers.get('Upgrade') or '').lower():
        h._send(400, {'error': 'WebSocket upgrade expected'})
        return None
    acc = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
    h.send_response(101, 'Switching Protocols')
    h.send_header('Upgrade', 'websocket')
    h.send_header('Connection', 'Upgrade')
    h.send_header('Sec-WebSocket-Accept', acc)
    h.end_headers()
    h.wfile.flush()
    h.close_connection = True
    try:                                              # small frames go out at once: no Nagle batching behind
        h.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # unacked data (a ping waited ~0.2 s)
    except OSError:
        pass
    return WS(h)


def _phone_stream(h, pid):
    ws = _handshake(h)
    if not ws:
        return
    with _lock:
        p = _phones[pid]
        p['streaming'] = True
        p['ws'] = ws                                     # for commands from the play page (tag brightness)
    log_dir = os.path.join(PHONES_DIR, pid)
    os.makedirs(log_dir, exist_ok=True)
    log = open(os.path.join(log_dir, time.strftime('%Y%m%d') + '.jsonl'), 'a')
    t_rate, n_rate = time.time(), 0
    try:
        while True:
            msg = ws.recv()
            if msg is None:
                break
            now = time.time()
            try:
                d = json.loads(msg)
                k = len(d.get('s') or [])
            except ValueError:
                continue
            d['rt'] = round(now, 4)
            if 'pong' in d:                               # the server <-> phone leg of the latency test
                with _lock:
                    sent = p.get('pings', {}).pop(d.get('pong'), None)
                    if len(p.get('pings', {})) > 50:
                        p['pings'].clear()
                if sent is not None:
                    d['phone_rtt_ms'] = round((now - sent) * 1000, 1)
            out = json.dumps(d, separators=(',', ':'))
            log.write(out + '\n')
            n_rate += k
            with _lock:
                p['last_seen'] = now
                p['n'] += k
                if now - t_rate >= 1.0:
                    p['rate_hz'] = n_rate / (now - t_rate)
                    t_rate, n_rate = now, 0
                subs = list(p['subs'])
            for s in subs:
                if not s.send(out):
                    with _lock:
                        p['subs'].discard(s)
    finally:
        log.close()
        with _lock:
            p['streaming'] = False
            if p.get('ws') is ws:
                p['ws'] = None


def _subscribe(h, pid):
    ws = _handshake(h)
    if not ws:
        return
    with _lock:
        _phones[pid]['subs'].add(ws)
        meta = {'hello': True, 'phone_id': pid, 'tag_id': _phones[pid]['tag_id'], 'size_mm': _phones[pid]['size_mm']}
    ws.send(json.dumps(meta))
    try:
        while True:                                   # the page listens; it may send a command for the phone
            msg = ws.recv()
            if msg is None:
                break
            try:
                d = json.loads(msg)
            except ValueError:
                continue
            if isinstance(d, dict) and d.get('cmd') in ('dim', 'ping', 'rtc'):
                with _lock:
                    target = _phones[pid].get('ws')
                if not target:
                    continue
                if d['cmd'] == 'rtc':                     # WebRTC signalling (offer / ICE), passed through as is
                    if d.get('type') in ('offer', 'ice') and len(msg) < 20000:
                        target.send(msg)
                elif d['cmd'] == 'dim':
                    lvl = max(25, min(100, int(float(d.get('level', 70)))))
                    target.send(json.dumps({'cmd': 'dim', 'level': lvl}))
                else:                                 # latency test: the phone echoes it on its IMU socket
                    with _lock:
                        _phones[pid].setdefault('pings', {})[d.get('id')] = time.time()
                    target.send(json.dumps({'cmd': 'ping', 'id': d.get('id'), 't': d.get('t')}))
    finally:
        with _lock:
            _phones[pid]['subs'].discard(ws)


WS_PATH = re.compile(r'^/api/play/phones/([a-z0-9]{8,32})/(imu|sub)$')


def handle_get(h, path):
    """True if the path was ours (play.handle_get calls this first)."""
    if path in ('/play-phone', '/play-phone/'):
        h._static('play_phone.html')
        return True
    if path == '/api/play/phones':
        h._send(200, {'phones': active()})
        return True
    m = WS_PATH.match(path)
    if m:
        pid, kind = m.groups()
        with _lock:
            known = pid in _phones
        if not known:
            h._send(404, {'error': 'unknown phone: register with POST /api/play/phones'})
        elif kind == 'imu':
            _phone_stream(h, pid)
        else:
            _subscribe(h, pid)
        return True
    return False


def handle_post(h, path, raw):
    if path != '/api/play/phones':
        return False
    try:
        body = json.loads(raw or b'{}')
    except ValueError:
        h._send(400, {'error': 'JSON body expected'})
        return True
    h._send(200, register(body if isinstance(body, dict) else {}))
    return True
