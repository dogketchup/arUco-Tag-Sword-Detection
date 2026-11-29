"""capture/svm_guards.py state machine: swing check, auto-labelled holds, dropouts, velocity check."""
import csv
import io
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'capture'))
import svm_guards as sg  # noqa: E402


def msg(t, elev_deg, v=0.0, seen=True, valid=True, sword='sword_2', p1=(0.0, 1.5, 1.2)):
    e = math.radians(elev_deg)
    d = np.array([0.0, -math.cos(e), math.sin(e)])               # pointing toward the camera, elevated
    p1 = np.array(p1)
    return {'head': {'t': t, 'frame': int(t * 8), 'sword': sword, 'side': 'right', 'valid': valid,
                     'source': 'mono' if seen else 'ghost', 'base_seen': seen, 'tip_seen': False, 'n_tags': 2,
                     'spine': [1, 0, 0], 'kf': {'w': [0.0, 0.0, 0.0]}},
            'p1': p1.tolist(), 'p2': (p1 + 0.81 * d).tolist(), 'v1': [0, 0, 0], 'v2': [v, 0, 0]}


def run(cap, t0, t1, elev, fps=8, **kw):
    t = t0
    while t < t1:
        cap.feed(msg(t, elev, **kw))
        t += 1.0 / fps
    return t


def test_holds_are_labelled_in_order():
    buf = io.StringIO()
    w = csv.writer(buf)
    said = []
    cap = sg.GuardCapture(['pflug', 'alber'], reps=1, hold=2.0, settle=1.0, skip_check=True, writer=w,
                          say=said.append)
    assert said == ['pflug']
    t = run(cap, 0.0, 3.6, 30)                                  # settle 1 s + hold 2 s
    assert cap.holds['pflug'] == 1 and cap.phase == 'done'
    t = run(cap, t, t + 1.5, 30, v=2.0)                          # move to the next guard
    assert cap.current[1] == 'alber'
    t = run(cap, t, t + 1.5, -40)
    t = run(cap, t, t + 0.6, -40, seen=False, valid=False)      # dropout inside the hold: pauses, no reset
    run(cap, t, t + 2.5, -40)
    assert cap.holds['alber'] == 1
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    labels = [r[-5] for r in rows]
    assert labels.count('pflug') >= 15 and labels.count('alber') >= 15 and 'transition' in labels
    assert cap.rule_misses == {'pflug': 0, 'alber': 0}           # elevations match the sanity rules
    assert cap.summary()['tip_speed_at_rest_mps']['median'] == 0.0


def test_velocity_check():
    cap = sg.GuardCapture(['ochs'], reps=1, skip_check=False)
    t, x = 0.0, 0.0
    for k in range(4):                                         # 4 cuts: tip moves 2.5 m/s for 0.4 s
        for _ in range(4):
            m = msg(t, 0)
            m['p2'] = [x, 0.7, 1.2]
            m['v2'] = [2.5, 0, 0]
            cap.feed(m)
            t += 0.1
            x += 0.25
        for _ in range(6):
            m = msg(t, 0)
            m['p2'] = [x, 0.7, 1.2]
            cap.feed(m)
            t += 0.1
    assert cap.check_result and cap.check_result['passed'], cap.check.result()
    assert cap.phase in ('prompt', 'settle')                     # holding still after the check = settling


def test_velocity_check_fails_when_velocity_missing():
    vc = sg.VelocityCheck()
    t, x = 0.0, 0.0
    for _ in range(40):                                        # positions move but the Kalman velocity is 0
        m = msg(t, 0)
        m['p2'] = [x, 0.7, 1.2]
        vc.feed(m, t)
        t += 0.1
        x += 0.25
    r = vc.result()
    assert not r['passed'] and r['cuts'] == 0


def test_sides():
    assert sg.split_guard('ochs_left') == ('ochs', 'left') and sg.split_guard('langort') == ('langort', '')
    assert sg.guard_info('pflug_right')[0] == 'PFLUG RIGHT' and sg.known_guard('alber_left')
    assert not sg.known_guard('kick_left')
    said = []
    cap = sg.GuardCapture(sg.DEFAULT_GUARDS, reps=1, skip_check=True, say=said.append)
    assert said == ['vom tag right'] and len(cap.plan) == 8
