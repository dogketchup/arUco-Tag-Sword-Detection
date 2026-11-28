"""The C++ tracker must match the Python tracker (and ground truth) on the same synthetic stereo video.
Skipped if cpp/build/shinai_track has not been built."""
import csv
import json
import os
import socket
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
BIN = os.path.join(ROOT, 'cpp', 'build', 'shinai_track')
sys.path.insert(0, ROOT)


@pytest.mark.skipif(not os.path.exists(BIN), reason='C++ tracker not built (cmake -S cpp -B cpp/build && cmake --build cpp/build)')
def test_cpp_matches_python(tmp_path):
    from shinai.camera import Calibration, Source
    from shinai.model import Model
    from shinai.tracker import Tracker
    vid = str(tmp_path / 'synth.avi')
    subprocess.run([sys.executable, os.path.join(ROOT, 'tests', 'make_synth_video.py'), vid, '--frames', '45'], check=True,
                   stdout=subprocess.DEVNULL)
    truth = list(csv.DictReader(open(str(tmp_path / 'synth_truth.csv'))))

    py = []
    Tracker(Model(), Calibration(os.path.join(ROOT, 'calibration', 'stereo.json')), world='camera_raw').run(
        Source(f'video:{vid},sbs'), callback=lambda m: py.append(m[0]))

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('127.0.0.1', 0))
    sock.settimeout(5)
    port = sock.getsockname()[1]
    proc = subprocess.Popen([BIN, '--source', f'video:{vid},sbs', '--world', 'camera_raw', '--udp', f'127.0.0.1:{port}'],
                            stdout=subprocess.DEVNULL)
    cc = []
    try:
        while len(cc) < len(py):
            m = json.loads(sock.recv(65536))
            if m['head']['sword'] == 'sword_1':
                cc.append(m)
    except socket.timeout:
        pass
    proc.wait(timeout=30)

    def errs(ms):
        e1, e2 = [], []
        for m in ms:
            if m['head']['valid']:
                t = truth[m['head']['frame']]
                e1.append(np.linalg.norm(np.array(m['p1']) - [float(t[k]) for k in ('p1_x', 'p1_y', 'p1_z')]) * 1000)
                e2.append(np.linalg.norm(np.array(m['p2']) - [float(t[k]) for k in ('p2_x', 'p2_y', 'p2_z')]) * 1000)
        return np.array(e1), np.array(e2)

    p1, p2 = errs(py)
    c1, c2 = errs(cc)
    print(f'python p1 {np.median(p1):.1f} p2 {np.median(p2):.1f} mm | c++ p1 {np.median(c1):.1f} p2 {np.median(c2):.1f} mm')
    assert len(cc) == len(py)
    assert len(c1) >= 0.9 * len(p1)
    assert np.median(c1) < 8 and np.median(c2) < 25
    assert abs(np.median(c1) - np.median(p1)) < 3 and abs(np.median(c2) - np.median(p2)) < 8
