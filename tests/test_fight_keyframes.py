"""analysis/fight_keyframes.py: keyframe thinning, interpolation across gaps, and the hit / parry rules."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_keyframes as fk  # noqa: E402


def _sword(t, p1, p2, seen):
    n = len(t)
    return {'frame': np.arange(n), 't': t, 'valid': np.ones(n, bool), 'measured': seen,
            'source': ['stereo'] * n, 'n_tags': np.full(n, 4.0), 'p1': p1, 'p2': p2,
            'spine': np.tile([1.0, 0, 0], (n, 1)), 'side': 'left'}


def test_keyframes_thin_a_straight_move_and_split_at_gaps():
    t = np.arange(240) / 120.0
    p1 = np.stack([t * 0.5, np.full_like(t, 1.0), np.zeros_like(t)], 1)        # constant velocity
    p2 = p1 + [0, 0, 0.8]
    seen = np.ones(240, bool)
    seen[100:160] = False                                                       # 0.5 s unseen -> 2 segments
    keys, L = fk.keyframes(_sword(t, p1, p2, seen))
    assert abs(L - 0.8) < 1e-6
    assert [k['kind'] for k in keys] == ['start', 'end', 'start', 'end']      # a line needs only its ends
    assert keys[1]['i'] == 99 and keys[2]['i'] == 160


def test_keyframes_keep_a_corner():
    t = np.arange(200) / 120.0
    x = np.where(t < t[100], t, 2 * t[100] - t)                                 # out and back
    p1 = np.stack([x, np.ones_like(t), np.zeros_like(t)], 1)
    keys, _ = fk.keyframes(_sword(t, p1, p1 + [0, 0, 0.8], np.ones(200, bool)))
    assert any(abs(k['i'] - 100) <= 1 for k in keys)


def test_interpolation_slerps_direction_and_bridges_only_short_gaps():
    t = np.array([0.0, 1.0, 1.2, 3.0])
    p1 = np.zeros((4, 3))
    d0, d1 = np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
    p2 = np.stack([d0, d1, d1, d1]) * 0.8
    s = _sword(t, p1, p2, np.ones(4, bool))
    keys = [{'i': 0, 'segment': 0, 'kind': 'start'}, {'i': 1, 'segment': 0, 'kind': 'end'},
            {'i': 2, 'segment': 1, 'kind': 'start'}, {'i': 3, 'segment': 2, 'kind': 'start'}]
    ip = fk.interpolate(s, keys, np.array([0.5, 1.1, 2.0]))
    mid = ip['dir'][0]
    assert np.allclose(mid, (d0 + d1) / np.linalg.norm(d0 + d1), atol=1e-6)    # slerp half-way = 45 deg
    assert abs(np.linalg.norm(ip['p2'][0] - ip['p1'][0]) - 0.8) < 1e-6         # length kept
    assert ip['kind'][0] == 'interp' and ip['kind'][1] == 'bridge'             # 0.2 s gap bridged
    assert ip['kind'][2] == 'none'                                              # 1.8 s gap: not invented


def _two(ts, tip_y_of_t):
    """sword_1 (wearer) thrusting forward to the opponent; sword_2 (opponent) held away."""
    n = len(ts)
    y = tip_y_of_t(ts)
    ip = {'sword_1': {'p1': np.stack([np.zeros(n), y - 0.8, np.full(n, -0.3)], 1),
                      'p2': np.stack([np.zeros(n), y, np.full(n, -0.3)], 1), 'kind': np.array(['key'] * n, object)},
          'sword_2': {'p1': np.tile([0.6, 1.2, -0.6], (n, 1)), 'p2': np.tile([0.9, 1.2, 0.0], (n, 1)),
                      'kind': np.array(['key'] * n, object)}}
    opp = {'head': np.array([0, 1.6, 0.0]), 'torso_top': np.array([0, 1.6, -0.25]),
           'torso_bot': np.array([0, 1.6, -0.75]), 'source': 'hands'}
    bodies = {'wearer': [fk.WEARER] * n, 'opponent': [opp] * n}
    return ip, bodies


def test_a_thrust_into_the_opponent_is_a_hit_for_sword_1():
    ts = np.arange(0, 1.0, 1 / fk.RATE)
    ip, bodies = _two(ts, lambda t: 0.9 + 1.5 * t)                              # tip reaches y=1.43 (torso surface)
    roles = {'sword_1': 'wearer', 'sword_2': 'opponent'}
    blade = {'contact': np.zeros(len(ts), bool)}
    hits = fk.detect_hits(ts, ip, roles, bodies, blade)
    assert len(hits) == 1
    h = hits[0]
    assert h['winner'] == 'sword_1' and h['loser'] == 'sword_2' and h['part'] == 'torso'
    assert h['confidence'] == 'high'


def test_a_parried_thrust_is_not_a_hit():
    ts = np.arange(0, 1.0, 1 / fk.RATE)
    ip, bodies = _two(ts, lambda t: 0.9 + 1.5 * t)
    roles = {'sword_1': 'wearer', 'sword_2': 'opponent'}
    contact = np.zeros(len(ts), bool)
    i_hit = fk.detect_hits(ts, ip, roles, bodies, {'contact': contact})[0]['i']
    contact[i_hit - 3] = True                                                   # blades met just before
    assert fk.detect_hits(ts, ip, roles, bodies, {'contact': contact}) == []


def test_slow_contact_is_not_a_hit():
    ts = np.arange(0, 3.0, 1 / fk.RATE)
    ip, bodies = _two(ts, lambda t: 1.3 + 0.05 * t)                             # creeping, 0.05 m/s
    assert fk.detect_hits(ts, ip, {'sword_1': 'wearer', 'sword_2': 'opponent'}, bodies,
                          {'contact': np.zeros(len(ts), bool)}) == []
