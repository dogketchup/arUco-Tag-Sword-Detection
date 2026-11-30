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
    w.writerow(sg.CSV_FIELDS + sg.EXTRA_FIELDS)
    said = []
    cap = sg.GuardCapture(['pflug', 'alber'], reps=1, hold=2.0, settle=1.0, skip_check=True, writer=w,
                          say=said.append)
    assert said == ['pflug']
    t = run(cap, 0.0, 0.5, 30, v=1.0)                           # move into the guard
    t = run(cap, t, t + 3.6, 30)                                # settle 1 s + hold 2 s
    assert cap.holds['pflug'] == 1 and cap.phase == 'done'
    t = run(cap, t, t + 1.5, 30)                                 # still in Pflug after GOOD: must NOT count
    assert cap.current[1] == 'alber' and cap.holds['alber'] == 0 and cap.phase == 'prompt'
    t = run(cap, t, t + 0.5, -40, v=2.0)                         # move to the next guard
    t = run(cap, t, t + 1.5, -40)
    t = run(cap, t, t + 0.6, -40, seen=False, valid=False)      # dropout inside the hold: pauses, no reset
    run(cap, t, t + 2.5, -40)
    assert cap.holds['alber'] == 1
    rows = list(csv.DictReader(io.StringIO(buf.getvalue())))
    labels = [r['label'] for r in rows]
    assert {r['view'] for r in rows} == {'opponent'}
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
    assert said == ['langort'] and len(cap.plan) == 8           # Langort first: it sets the reference


# ---- fpv vs opponent: the same guard gives the same fencer-frame features from either camera
from shinai.guard_features import FencerFrame  # noqa: E402


def pose_msg(p1, p2, frame_id, spine=(0, 0, 1)):
    return {'head': {'t': 0.0, 'frame': 0, 'sword': 'sword_1', 'valid': True, 'base_seen': True, 'tip_seen': False,
                     'frame_id': frame_id, 'spine': list(spine), 'kf': {'w': [0, 0, 0]}},
            'p1': list(p1), 'p2': list(p2), 'v1': [0, 0, 0], 'v2': [0, 0, 0]}


def fencer_to_stream_fpv(q, head=np.array([0.0, 0.0, 1.5])):
    return head + q                                   # placed at the origin, yaw 0: fencer axes = stream axes


def fencer_to_stream_opp(q, body=np.array([0.0, 3.0, 1.1])):
    return body + np.array([-q[0], -q[1], q[2]])      # fencer 3 m in front of the camera, facing it (mirrored)


def test_views_agree():
    # a right Ochs in fencer axes: hilt right of the head, point forward and down, relative to the Langort hilt
    langort = np.array([0.0, 0.45, -0.45])
    hilt = langort + np.array([0.20, -0.25, 0.40])
    tip = hilt + 0.81 * np.array([-0.25, 0.85, -0.30]) / np.linalg.norm([-0.25, 0.85, -0.30])
    out = {}
    for view, to_stream, fid in (('fpv', fencer_to_stream_fpv, 'camera_upright@place(0,0,1.5,0)'),
                                 ('opponent', fencer_to_stream_opp, 'camera_upright')):
        fr = FencerFrame()
        ref = to_stream(langort)
        fr.set_reference([ref, ref, ref], view)
        v, src, f = fr.features(pose_msg(to_stream(hilt), to_stream(tip), fid))
        assert v == view and src == 'langort'
        out[view] = f
    for k in ('elev_deg', 'yaw_deg', 'hilt_x', 'hilt_y', 'hilt_z', 'tip_x', 'tip_z'):
        assert abs(out['fpv'][k] - out['opponent'][k]) < 1e-6, k
    assert out['fpv']['hilt_x'] > 0.15                   # hilt on the fencer's RIGHT in both views


def test_opponent_fpv_camera_is_opponent_view():
    # fencer 2's FPV camera (placed 2.5 m away, facing back) sees fencer 1's sword: that is an opponent view
    fr = FencerFrame()
    m = pose_msg([0.2, 0.4, 1.2], [0.2, 1.2, 1.2], 'camera_upright@place(0,2.5,1.5,180)')
    assert fr.view_of(m) == 'opponent'
    m2 = pose_msg([0.2, 2.1, 1.2], [0.2, 1.3, 1.2], 'camera_upright@place(0,2.5,1.5,180)')
    assert fr.view_of(m2) == 'fpv'                       # its own sword, within reach of the camera
    v, src, f = fr.features(m2)
    assert abs(f['yaw_deg']) < 1e-6 and abs(f['elev_deg']) < 1e-6   # pointing straight at the opponent


# ---- cuts (velocity-labelled) and the full fpv / opponent pipeline
import subprocess  # noqa: E402
import json  # noqa: E402
import synth_guards  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_cuts_and_guards_both_views():
    for view in ('fpv', 'opponent'):
        text, cap = synth_guards.session(view, reps=1, seed=1)
        assert cap.finished
        assert all(v == 1 for v in cap.holds.values()), cap.holds
        assert cap.reference and cap.reference['view'] == view
        assert sum(cap.rule_misses.values()) == 0, cap.rule_misses   # poses and cut directions pass the sanity rules
        rows = list(csv.DictReader(io.StringIO(text)))
        assert {r['view'] for r in rows if r['label']} == {view}
        cut_rows = [r for r in rows if r['label'] == 'oberhau_right']
        assert 3 <= len(cut_rows) <= 12 and max(float(r['tip_speed']) for r in cut_rows) > 1.5


def test_train_cross_view(tmp_path):
    for view, seed in (('fpv', 2), ('opponent', 3)):
        text, _ = synth_guards.session(view, reps=2, seed=seed, guards=sg.DEFAULT_GUARDS)   # guards only (no cuts)
        (tmp_path / f'guards_{view}.csv').write_text(text)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, os.path.join(root, 'analysis', 'train_guard_svm.py'),
                    str(tmp_path / 'guards_fpv.csv'), str(tmp_path / 'guards_opponent.csv'), '--out', str(tmp_path)],
                   check=True, capture_output=True)
    rep = json.loads((tmp_path / 'guard_svm_report.json').read_text())
    assert set(rep['labels']) >= set(synth_guards.GUARD_POSE)
    assert not any(k.startswith('tip_v') or k.endswith('speed') for k in rep['features'])   # pose only
    for k in ('fpv->opponent', 'opponent->fpv'):
        assert rep['cross_view'][k]['accuracy'] > 0.85, (k, rep['cross_view'][k]['accuracy'])


def test_slow_swing_and_cut():
    """0.3 m/s is enough: the swing check passes and a slow cut is labelled."""
    cap = sg.GuardCapture(['oberhau_right'], reps=1)
    t, z = 0.0, 1.6
    for k in range(4):                                         # 4 slow swings, 0.4 m/s for 0.8 s (32 cm)
        for _ in range(8):
            m = msg(t, 0)
            m['p2'] = [0.0, 0.7, z]
            m['v2'] = [0, 0, -0.4 if k % 2 == 0 else 0.4]
            cap.feed(m)
            t += 0.1
            z += -0.04 if k % 2 == 0 else 0.04
        for _ in range(6):
            m = msg(t, 0)
            m['p2'] = [0.0, 0.7, z]
            cap.feed(m)
            t += 0.1
    assert cap.check_result and cap.check_result['passed'], cap.check.result()
    # the slow cut: ready (still), then the tip comes down and across at ~0.4 m/s
    while cap.phase != 'armed':
        cap.feed(msg(t, 30, p1=(0.0, 1.5, 1.2)))
        t += 0.1
    x, z = 0.0, 0.0
    for _ in range(8):
        m = msg(t, 30, p1=(0.0, 1.5, 1.2))
        m['p2'] = [m['p2'][0] - x, m['p2'][1], m['p2'][2] - z]
        m['v2'] = [0.25, 0, -0.35]                         # down and sideways, ~0.43 m/s
        cap.feed(m)
        t, x, z = t + 0.1, x + 0.025, z + 0.035
    for _ in range(5):
        m = msg(t, 30, p1=(0.0, 1.5, 1.2))
        m['p2'] = [m['p2'][0] - x, m['p2'][1], m['p2'][2] - z]
        cap.feed(m)
        t += 0.1
    assert cap.holds['oberhau_right'] == 1 and 0.3 < cap.last_cut['peak'] < 0.5


def test_sparse_detections_still_hold():
    """Small tags in dim light: detections in bursts with 1-1.5 s gaps and the odd noisy velocity. Gaps pause the
    timer, a single noisy frame is not a move, so the hold still completes."""
    cap = sg.GuardCapture(['ochs_right'], reps=1, hold=3.0, settle=1.0, skip_check=True)
    t = 0.0
    for k in range(4):                                       # move into the guard
        cap.feed(msg(t, -10 + 5 * k, v=1.0))
        t += 0.2
    rng = np.random.default_rng(0)
    for k in range(60):                                      # ~12 s: bursts of 3 detections, then a gap
        seen = k % 5 < 3
        v = 0.5 if k == 17 else 0.02                         # one noisy velocity spike
        cap.feed(msg(t, -10, v=v, seen=seen, valid=seen))
        t += 0.2 if seen else 0.6
        if cap.holds['ochs_right']:
            break
    assert cap.holds['ochs_right'] == 1, (cap.phase, cap.hold_t, cap.hold_n)


def test_tilted_worn_camera_matches_opponent(tmp_path):
    """A worn camera looking 35 deg down: once the Langort hold sets level, its features match the opponent view
    (a model trained on one works on the other)."""
    for view, seed, twist in (('fpv_tilted', 4, 0.0), ('opponent', 5, 70.0)):   # and a different sword (tag twist)
        text, cap = synth_guards.session(view, reps=2, seed=seed, guards=sg.DEFAULT_GUARDS, twist_deg=twist)
        assert cap.reference and cap.reference['axes'] is not None
        assert sum(cap.rule_misses.values()) <= 3, cap.rule_misses
        (tmp_path / f'guards_{view}.csv').write_text(text)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, os.path.join(root, 'analysis', 'train_guard_svm.py'),
                    str(tmp_path / 'guards_fpv_tilted.csv'), str(tmp_path / 'guards_opponent.csv'), '--out',
                    str(tmp_path)], check=True, capture_output=True)
    rep = json.loads((tmp_path / 'guard_svm_report.json').read_text())
    for k in ('fpv->opponent', 'opponent->fpv'):
        assert rep['cross_view'][k]['accuracy'] > 0.85, (k, rep['cross_view'][k]['accuracy'])


def test_tracker_from_flags_matches_native_pipeline():
    """The SVM re-tracker (analysis/retrack_svm.py) sets the tracker up from the capture's flags exactly like the
    native pipeline: every flag round-trips through Tracker.flags() -> Tracker.from_flags()."""
    from shinai.camera import Calibration
    from shinai.model import Model
    from shinai.tracker import Tracker
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    cal = Calibration(os.path.join(root, 'calibration', 'stereo.json'))
    native = Tracker(Model(), cal, world='camera', use_kalman=False, rigid=True, contours=False, shaft_lines=False,
                     roi=True, noise='fixed', blur=True, exposure_ms=4.0, texture=True)
    again = Tracker.from_flags(Model(), cal, native.flags(), world='camera')
    assert again.flags() == native.flags()
    assert Tracker.from_flags(Model(), cal, {}, world='camera').flags()['rigid']          # missing -> make-up defaults
    native.place(0.0, 2.5, 1.5, 180)
    again.place(0.0, 2.5, 1.5, 180)
    assert np.allclose(native.world.T, again.world.T) and np.allclose(native.world.T[:3, 3], [0, 2.5, 1.5])
