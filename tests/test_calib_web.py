"""Web UI stereo calibration: the pair collector (shared with `make calibrate`), the tracker's intercept hook and
Tracker.set_calibration (hot swap). The solve itself (stereo_refine.py) is not run here: it takes ~30 s."""
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__)), os.path.join(ROOT, 'calibration')]

from shinai.camera import Calibration  # noqa: E402
from shinai.model import Model, load_rig_body  # noqa: E402
from shinai.pose import T_from_rt  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402
from shinai.web.calib import CalibrationSession  # noqa: E402
from synth import look_at, render, swing  # noqa: E402
import auto_calibrate as ac  # noqa: E402

CAL = Calibration(os.path.join(ROOT, 'calibration', 'stereo.json'))
RIG = load_rig_body(ac.RIG, 'rig')
CENTRE = np.array([0.046, 0.046, 0.046])


def rig_pair(d, off=(0.0, 0.0), tilt=(0.0, 0.0, 0.0)):
    dirn = np.array([1.0, 1.0, 1.0]) + np.asarray(tilt)
    dirn /= np.linalg.norm(dirn)
    eye = CENTRE + d * dirn
    fwd = -dirn
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    T = np.linalg.inv(look_at(eye, CENTRE + d * (off[0] * right + off[1] * up)))
    return render(CAL, [(RIG, T)], 0), render(CAL, [(RIG, T)], 1)


def test_pair_collector_rules(tmp_path):
    col = ac.PairCollector(str(tmp_path / 'f'), pairs=3)
    L, R = rig_pair(0.5)
    assert col.step(L, R)[0] == 'hold still'                     # first sighting: not yet known to be still
    assert col.step(L, R)[0] == 'KEPT'                           # held still somewhere new
    assert col.step(L, R)[0] == 'hold still'                     # (reset after a keep)
    assert col.step(L, R)[0].startswith('seen here already')     # same place, same angle
    L2, R2 = rig_pair(0.5, off=(0.4, 0.25))                      # somewhere else in the image
    col.step(L2, R2)
    assert col.step(L2, R2)[0] == 'KEPT'
    assert len(col.kept) == 2 and col.grid.sum() == 2
    assert sorted(os.listdir(col.frames_dir)) == ['left_000.png', 'left_001.png', 'right_000.png', 'right_001.png']
    assert col.draw(L, R).shape[1] == 1600
    blank = np.full_like(L, 170)
    assert col.step(blank, blank)[0] == 'searching'


class _Src:
    live, kind, paused = True, 'sbs', False


class _App:
    def __init__(self, tracker):
        self.source, self.tracker, self.frames = _Src(), tracker, 0

    def camera_off(self):
        return False

    def publish_frame(self, img):
        self.frames += 1


def _sword_frames(n):
    s = Model().swords[0]
    Tcw = np.linalg.inv(look_at(np.array([0.45, -1.15, 0.55]), np.array([0.45, 0.0, 0.35])))
    for k in range(n):
        Tb = Tcw @ swing(k / 30)
        B = [(s.base, Tb), (s.tip, Tb @ T_from_rt([0, 0, 0], s.tip_in_base))]
        yield render(CAL, B, 0), render(CAL, B, 1), k / 30, Tb


class _FrameSource:
    live = False

    def __init__(self, frames):
        self.frames = list(frames)

    def read(self):
        return self.frames.pop(0)[:3] if self.frames else None

    def close(self):
        pass


def test_intercept_takes_frames_and_set_calibration_keeps_tracking(tmp_path):
    tr = Tracker(Model(), CAL, world='camera_raw', rigid=True)
    sess = CalibrationSession(_App(tr), out_dir=str(tmp_path))
    frames = list(_sword_frames(12))
    sess.start(pairs=25)
    got = []
    tr.run(_FrameSource(frames[:6]), callback=got.append, intercept=sess.intercept)
    assert got == [] and sess.app.frames >= 1                    # every frame went to the calibration view
    assert sess.status()['state'] == 'capturing'
    sess.cancel()
    assert sess.status()['state'] == 'idle' and 'cancelled' in sess.status()['message']
    tr.set_calibration(Calibration(os.path.join(ROOT, 'calibration', 'stereo.json')))
    tr.run(_FrameSource(frames[6:]), callback=got.append, intercept=sess.intercept)
    assert len(got) == 6                                         # tracking again, with the swapped calibration
    last = got[-1][0]
    assert last['head']['valid'] and np.linalg.norm(np.asarray(last['p1']) - frames[-1][3][:3, 3]) < 0.02


def test_unavailable_for_recordings(tmp_path):
    tr = Tracker(Model(), CAL, world='camera_raw')
    app = _App(tr)
    app.source = type('S', (), {'live': False, 'kind': 'video', 'paused': False})()
    sess = CalibrationSession(app, out_dir=str(tmp_path))
    ok, why = sess.can_run()
    assert not ok and 'live camera' in why
    try:
        sess.start()
        raise AssertionError('start should refuse')
    except ValueError:
        pass
