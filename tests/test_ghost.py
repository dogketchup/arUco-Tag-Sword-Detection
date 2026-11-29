"""Ghost (shinai/ghost.py): the rigid filter's motion model as a fallback - rigid, damped, still swords stay still."""
import numpy as np

from shinai.ghost import GhostSword, coast_path, ghost_alpha


def test_still_sword_stays_put():
    g = GhostSword()
    g.seed([0, 0, 1], [0, 0.8, 1], [0, 0, 0], [0, 0, 0], [0, 0, 1], t=10.0)
    p1, p2, v1, v2, _ = g.state(12.0)
    assert np.allclose(p1, [0, 0, 1]) and np.allclose(p2, [0, 0.8, 1]) and np.allclose(v2, 0)


def test_cut_keeps_length_continues_and_stops():
    g = GhostSword()
    g.seed([0, 0, 1], [0, 0.8, 1], [0, 0, 0], [0, 0, -8], [0, 0, 1], t=0.0)   # downward cut, tip 8 m/s
    for t in (0, 0.05, 0.2, 1, 5):
        p1, p2 = g.state(t)[:2]
        assert abs(np.linalg.norm(p2 - p1) - 0.8) < 1e-9
    z = [g.state(t)[1][2] for t in (0, 0.05, 0.2, 1)]
    assert z[0] > z[1] > z[2] >= z[3] - 1e-6                    # the tip carries on down, then rests
    assert np.linalg.norm(g.state(5.0)[3]) < 1e-3


def test_glitch_velocity_is_capped_and_floor_respected():
    g = GhostSword(floor_z=0.0)
    g.seed([0, 0, 0.3], [0, 0.8, 0.3], [0, 0, -500], [0, 0, -500], [0, 0, 1], t=0.0)
    p1, p2, *_ = g.state(3.0)
    assert np.linalg.norm(p1 - [0, 0, 0.3]) < 2.6 and min(p1[2], p2[2]) >= -1e-9


def test_alpha_and_path():
    assert ghost_alpha(20) > ghost_alpha(300) > ghost_alpha(5000)
    msg = {'head': {'spine': [0, 0, 1], 'source': 'ghost', 'kf': {'w': [0, 0, 5.0]}},
           'p1': [0, 0, 1], 'p2': [0, 0.8, 1], 'v1': [0, 0, 0], 'v2': [0, 0, 0]}
    path = coast_path(msg)
    assert len(path) == 12 and abs(np.linalg.norm(path[-1][1] - path[-1][0]) - 0.8) < 1e-9
