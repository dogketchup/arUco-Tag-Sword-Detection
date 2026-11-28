"""Sword pose stream: message format, UDP sender/receiver, CSV row layout.

One message per sword per frame (JSON, UTF-8, one datagram):
{
  "head": {"t": <unix s>, "frame": <int>, "sword": "sword_1", "side": "left",
           "valid": true,                    # false = no recent measurement (coasting or lost)
           "source": "stereo"|"mono"|"mono2"|"predicted"|"lost",
           "base_seen": bool, "tip_seen": bool,   # which cube was measured this frame; the other end is
                                                  # extrapolated along the blade (length_mm) from the one seen
           "n_tags": int, "rms_px": float,
           "spine": [x,y,z],                 # unit vector toward the false edge / spine (face with the smallest ids)
           "frame_id": "world"|"camera1"},
  "p1": [x,y,z],   # point 1 = base (forte) cube centre, metres
  "p2": [x,y,z],   # point 2 = tip cube centre, metres
  "v1": [x,y,z],   # Kalman velocity of point 1, m/s
  "v2": [x,y,z]    # Kalman velocity of point 2, m/s
}
Plus (Python tracker, unless --no-points) one points datagram per frame, for visualisation:
{"type": "points", "t", "frame", "frame_id", "T_world_cam1": 4x4,
 "stereo": [{"id", "body", "xyz": [[x,y,z] x4]}],   # tag corners triangulated from both eyes (measurement)
 "fitted": [{"id", "body", "xyz": [[x,y,z] x4]}]}   # tag corners where each body's fitted pose puts them
Receivers tell them apart by the "type" key (sword messages have "head" instead).
"""
import json
import socket

CSV_FIELDS = ['t', 'frame', 'sword', 'side', 'valid', 'source', 'tip_seen', 'n_tags',
              'p1_x', 'p1_y', 'p1_z', 'p2_x', 'p2_y', 'p2_z',
              'v1_x', 'v1_y', 'v1_z', 'v2_x', 'v2_y', 'v2_z',
              'spine_x', 'spine_y', 'spine_z']


def to_row(msg):
    h = msg['head']
    row = [h['t'], h['frame'], h['sword'], h.get('side', ''), int(h['valid']), h['source'],
           int(h.get('tip_seen', False)), h.get('n_tags', 0)]
    for k in ('p1', 'p2', 'v1', 'v2'):
        row += [round(float(v), 6) for v in msg[k]]
    row += [round(float(v), 6) for v in h.get('spine', [0, 0, 0])]
    return row


def parse_destinations(spec):
    """'127.0.0.1:5005,127.0.0.1:5006' -> [('127.0.0.1', 5005), ('127.0.0.1', 5006)]"""
    out = []
    for part in (spec or '').split(','):
        part = part.strip()
        if part:
            host, _, port = part.rpartition(':')
            out.append((host or '127.0.0.1', int(port)))
    return out


class UdpSender:
    """Sends every message (one JSON datagram each) to one or more host:port destinations, so the MuJoCo
    viewer (5005) and the ROS 2 bridge (5006) can both listen."""

    def __init__(self, host='127.0.0.1', port=5005, destinations=None):
        self.addrs = destinations or [(host, port)]
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def __call__(self, msgs):
        for m in msgs:
            data = json.dumps(m, separators=(',', ':')).encode()
            for addr in self.addrs:
                try:
                    self.sock.sendto(data, addr)
                except OSError:
                    pass


class UdpReceiver:
    def __init__(self, port=5005, host='0.0.0.0'):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.setblocking(False)

    def poll(self):
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except (BlockingIOError, OSError):
                return out
            try:
                out.append(json.loads(data))
            except ValueError:
                pass
