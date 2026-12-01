"""Simulated demo (shinai/sim.py): the animation cycles every SVM guard, the rendered stereo pairs track for real,
and a Source with a simulator stands in for a missing / switched-off camera, flagging the messages."""
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'capture')]

from shinai.camera import Calibration, Source  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.sim import GUARD_POSE, GUARDS, GuardAnimation, SimRenderer  # noqa: E402
from shinai.tracker import Tracker  # noqa: E402
import svm_guards as sg  # noqa: E402

CAL = Calibration(os.path.join(ROOT, 'calibration', 'sim_stereo.json'))   # fixed synthetic camera


def test_animation_cycles_the_svm_guards():
    assert GUARDS == sg.DEFAULT_GUARDS and set(GUARD_POSE) == set(GUARDS)
    an = GuardAnimation()
    seen = []
    for k in range(int(an.period * 4)):
        h, d, spine, g, phase, _ = an.at(k / 4)
        assert abs(np.linalg.norm(d) - 1) < 1e-9 and abs(d @ spine) < 1e-9
        if phase == 'hold' and (not seen or seen[-1] != g):
            seen.append(g)
    assert seen == GUARDS                                     # each guard held once per loop, in capture order


def test_every_guard_tracks_on_rendered_frames():
    m = Model()
    sim = SimRenderer(m, CAL)
    tr = Tracker(m, CAL, world='camera', rigid=True, roi=True, shaft_lines=True)
    an = sim.anim
    for i, g in enumerate(GUARDS):
        t0 = i * (an.hold + an.move) + 0.5
        ok = 0
        for k in range(6):                                    # 6 frames into the hold
            L, R = sim.render(t0 + k / 15)
            msg = next(x for x in tr.process(L, R, t0 + k / 15) if x['head']['sword'] == sim.sword.name)
            ok += msg['head']['valid']
        assert sim.status()['guard'] == g and ok >= 5, (g, ok)


def test_source_falls_back_to_the_simulation():
    m = Model()
    sim = SimRenderer(m, CAL, fps=1000)
    src = Source('sbs:32e4:ffff', '3200x1200', sim=sim)       # no such camera
    assert src.paused and src.simulating and 'no camera' in src.open_error
    f1, f2, t = src.read()
    assert f1.shape == (1200, 1600, 3) and f2.shape == f1.shape
    try:
        src.resume()
        raise AssertionError('resume must fail without the camera')
    except RuntimeError:
        pass
    assert src.simulating
    only = Source('sim', sim=sim)
    assert only.simulating and only.read() is not None
    try:
        only.resume()
        raise AssertionError('--source sim has no camera to resume')
    except RuntimeError:
        pass
    # the tracker flags simulated frames
    tr = Tracker(m, CAL, world='camera', rigid=True)
    n = [0]

    class Limited:
        live, simulating = False, True

        def read(self):
            n[0] += 1
            return only.read() if n[0] <= 3 else None

        def close(self):
            pass
    msgs = []
    tr.run(Limited(), callback=msgs.extend)
    assert msgs and all(x['head']['flags']['sim'] for x in msgs)
