"""analysis/fight_synth.py: stop detection, the synthetic opponent's geometry and the anchor rule."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_synth as fs  # noqa: E402


def _wearer(speed_of_t, n=240, fps=120.0):
    """The wearer's blade moving sideways (x) at speed_of_t(t); seen every frame."""
    t = np.arange(n) / fps
    x = np.cumsum(speed_of_t(t)) / fps
    p1 = np.stack([x, np.full(n, 0.4), np.full(n, -0.3)], 1)
    p2 = p1 + [0, 0.3, 0.8]
    s = {'t': t, 'p1': p1, 'p2': p2, 'spine': np.tile([1.0, 0, 0], (n, 1))}
    return s, np.ones(n, bool)


def test_an_abrupt_stop_is_found_and_steady_motion_is_not():
    s, seen = _wearer(lambda t: np.where(t < 1.0, 3.0, 0.1))           # 3 m/s -> 0.1 m/s at t = 1 s
    stops = fs.find_stops(s, seen)
    assert len(stops) == 1 and abs(stops[0]['t'] - 1.0) < 0.03
    assert stops[0]['v_pre'][0] > 2.5 and abs(stops[0]['v_post'][0]) < 0.5 and stops[0]['kind'] == 'stop'
    s, seen = _wearer(lambda t: np.full_like(t, 3.0))
    assert fs.find_stops(s, seen) == []
    s, seen = _wearer(lambda t: np.maximum(3.0 - 3.0 * t, 0.0))         # slowing over a whole second: no stop
    assert fs.find_stops(s, seen) == []


def test_a_held_guard_knocked_sideways_is_an_impact_and_the_tempo_is_not_an_attack():
    s, seen = _wearer(lambda t: np.where(t < 1.0, 0.1, 1.5))           # still, then knocked to 1.5 m/s sideways
    stops = fs.find_stops(s, seen)
    assert len(stops) == 1 and abs(stops[0]['t'] - 1.0) < 0.03
    assert stops[0]['kind'] == 'deflection' and stops[0]['dv'] > fs.DV_MIN
    assert np.linalg.norm(stops[0]['v_pre']) < fs.ATTACK_V                # opp_attack: a held guard never attacks
    s, seen = _wearer(lambda t: np.where(t < 1.0, 0.1, 0.6))           # a small push: below DV_MIN
    assert fs.find_stops(s, seen) == []


def test_the_opponent_blade_crosses_the_contact_from_the_minus_n_side():
    O = fs.Opponent(L=0.81, handle_half=0.15, anchor=np.array([0.0, 1.3, -0.35]))
    c = np.array([0.1, 0.8, 0.1])
    n = np.array([1.0, 0, 0])                                            # the wearer's blade was pushed toward +x
    p, co = O.contact_pose(c, n)
    p1 = p['hands'] + p['dir'] * O.hh
    p2 = p1 + p['dir'] * O.L
    u = np.clip((co - p1) @ p['dir'] / O.L, 0, 1)
    assert np.linalg.norm(p1 + p['dir'] * O.L * u - co) < 1e-9          # the blade passes through the contact
    assert abs(u - fs.S_OPP) < 1e-9 and (co - c) @ n < 0                  # at S_OPP, on the -n side
    back = O.swung(p, n, 0.5)                                            # before the contact: further toward -n
    assert (back['dir'] - p['dir']) @ n < 0
    assert np.isclose(np.linalg.norm(back['dir']), 1.0)
    assert np.linalg.norm(p2 - p1) - 0.81 < 1e-9


def test_covered_guards_and_the_threat_rule():
    assert set(fs.COVERED) == {'ochs_right', 'ochs_left', 'pflug_right', 'pflug_left', 'langort'}
    assert not {'vom_tag_right', 'vom_tag_left', 'alber'} & set(fs.COVERED)
    O = fs.Opponent(L=0.81, handle_half=0.15, anchor=np.array([0.0, 1.3, -0.35]))
    # the opponent faces -y: its right is the wearer's left (-x)
    assert O.threat_guard(np.array([-0.3, 0.8, 0.3])) == 'ochs_right'
    assert O.threat_guard(np.array([0.3, 0.8, -0.7])) == 'pflug_left'
    assert O.threat_guard(np.array([0.0, 0.8, -0.3])) == 'langort'
    for g in ('langort', 'ochs_left', 'pflug_right'):                    # idle guards stay on its side
        p = O.guard(g)
        assert p['hands'][1] > 0.9


def test_keys_interpolate_with_their_kind_and_keep_the_length():
    O = fs.Opponent(L=0.81, handle_half=0.15)
    a, b = O.guard('langort'), O.guard('ochs_right')
    keys = [{**a, 't': 0.0, 'kind': 'synth_guard'}, {**b, 't': 1.0, 'kind': 'synth_strike'}]
    ts = np.array([-0.5, 0.0, 0.5, 1.0, 1.5])
    q = fs.interpolate_keys(keys, ts, O.hh, O.L)
    assert list(q['kind']) == ['none', 'synth_strike', 'synth_strike', 'synth_strike', 'none']
    L = np.linalg.norm(q['p2'][1:4] - q['p1'][1:4], axis=1)
    assert np.allclose(L, 0.81)


def test_the_anchor_ignores_measurements_at_the_action_itself():
    class WF:
        level = staticmethod(lambda v: np.asarray(v, float))
    o = {'t': np.array([0.0, 2.0, 2.2]), 'p1': np.array([[0, 1.0, 0], [0, 0.6, 0], [0, 0.7, 0]])}
    seen = np.ones(3, bool)
    default = np.array([0, 1.3, -0.35])
    a, src = fs.opponent_anchor(o, seen, 2.1, WF, default)               # 2.0 / 2.2 are too close: 0.0 is 2.1 s away
    assert src == 'default' and np.allclose(a, default)
    a, src = fs.opponent_anchor(o, seen, 1.2, WF, default)               # nearest allowed: t = 2.0 (0.8 s away)
    assert src == 'measured_near' and np.allclose(a, [0, 0.6, 0])
