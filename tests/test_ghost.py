"""Ghost sword physics (shinai/ghost.py): rigid, damped, capped, and still swords stay still."""
import numpy as np

from shinai.ghost import GhostSword


def test_still_sword_stays_put():
    g = GhostSword()
    g.seed([0, 0, 1], [0, 0.8, 1], [0, 0, 0], [0, 0, 0], [0, 0, 1], t=10.0)
    p1, p2, v1, v2, _ = g.state(12.0)
    assert np.allclose(p1, [0, 0, 1]) and np.allclose(p2, [0, 0.8, 1]) and np.allclose(v2, 0)


def test_cut_keeps_length_continues_and_stops():
    g = GhostSword()
    g.seed([0, 0, 1], [0, 0.8, 1], [0, 0, 0], [0, 0, -8], [0, 0, 1], t=0.0)   # downward cut, tip 8 m/s
    lengths = [np.linalg.norm(np.subtract(*g.state(t)[1::-1])) for t in (0, 0.05, 0.2, 1, 5)]
    assert np.allclose(lengths, 0.8)
    z = [g.state(t)[1][2] for t in (0, 0.05, 0.2, 1)]
    assert z[0] > z[1] > z[2] >= z[3] - 1e-6                    # the tip carries on down, then rests
    p1, p2, _, v2, _ = g.state(5.0)
    assert np.linalg.norm(v2) < 1e-3
    swing = np.degrees(np.arccos(np.clip((p2 - p1) @ [0, 1, 0] / 0.8, -1, 1)))
    assert swing <= 90 + 1e-6                                     # capped swing


def test_glitch_velocity_is_capped_and_floor_respected():
    g = GhostSword(floor_z=0.0)
    g.seed([0, 0, 0.3], [0, 0.8, 0.3], [0, 0, -500], [0, 0, -500], [0, 0, 1], t=0.0)
    p1, p2, *_ = g.state(3.0)
    assert np.linalg.norm(p1 - [0, 0, 0.3]) <= 0.5 + 1e-6 and min(p1[2], p2[2]) >= -1e-9
