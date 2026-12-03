"""analysis/fight_wearer_hands.py: gating to the ghost's hilt, and the inverse-variance fusion with the bridge."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_wearer_hands as fwh  # noqa: E402

GRIP = {'s_med': -0.1}
D = np.array([0.0, 1.0, 0.0])


def test_the_gate_picks_the_sword_hand_and_drops_far_hands():
    sword = {'palm': np.array([0.0, -0.1, 0.5]), 'size': 70}          # its hilt = palm + 0.1 * D = (0, 0, 0.5)
    free = {'palm': np.array([0.4, -0.3, 0.4]), 'size': 120}          # bigger, but the other hand
    ref = np.array([0.02, 0.0, 0.5])
    assert np.allclose(fwh.hands_hilt([sword, free], D, GRIP, ref=ref), [0, 0, 0.5])
    assert fwh.hands_hilt([free], D, GRIP, ref=ref) is None


def _ip(n, kinds):
    t = np.arange(n) / 60.0
    p1 = np.c_[t, np.zeros(n), np.full(n, 0.5)]
    return {'p1': p1.copy(), 'p2': p1 + D, 'dir': np.tile(D, (n, 1)), 'spine': np.tile([0, 0, 1.0], (n, 1)),
            'kind': np.array(kinds, dtype=object), 'gap': np.zeros(n)}


def test_beyond_the_bridge_the_hands_fill_and_inside_it_the_bridge_keeps_priority():
    n = 120
    kinds = ['key'] * 20 + ['none'] * 60 + ['key'] * 40
    ip = _ip(n, kinds)
    ip['p1'][20:80] = np.nan
    ip['p2'][20:80] = np.nan
    ip['dir'][20:80] = np.nan
    steps = [None] * n
    truth = np.array([50 / 60.0, 0.0, 0.5])
    steps[50] = [{'palm': truth + 0.1 * D * -1, 'size': 80}]          # hilt = palm - s_med * D = truth
    table = {'hands_gated': {1.0: (100, 0.1)}, 'bridge': {0.05: (100, 0.004), 0.35: (100, 0.04), 2.0: (100, 0.11)}}
    out, src, info = fwh.fill(ip, np.arange(n) / 60.0, steps, GRIP, table, 0.35)
    assert out['kind'][50] == 'hands' and np.allclose(out['p1'][50], truth, atol=1e-6)
    assert info['steps_hands'] == 1
    # inside a short bridge, right after the tags: the bridge is far more precise -> it stays the bridge
    kinds = ['key'] * 20 + ['bridge'] * 10 + ['key'] * 90
    ip = _ip(n, kinds)
    steps = [None] * n
    steps[21] = [{'palm': ip['p1'][21] + np.array([0.05, 0.0, 0.0]) + 0.1 * D * -1, 'size': 80}]
    out, src, info = fwh.fill(ip, np.arange(n) / 60.0, steps, GRIP, table, 0.35)
    assert out['kind'][21] == 'bridge' and src[21] == 'bridge+hands'
    assert np.linalg.norm(out['p1'][21] - ip['p1'][21]) < 0.005


def test_momentum_carries_the_velocity_through_a_bridge():
    n = 60
    t = np.arange(n) / 60.0
    truth = np.c_[np.sin(3 * t), np.zeros(n), np.full(n, 0.5)]            # a curved swing
    kinds = ['key'] * 20 + ['bridge'] * 20 + ['key'] * 20
    ip = _ip(n, kinds)
    ip['p1'] = truth.copy()
    ip['p1'][20:40] = truth[19] + (truth[40] - truth[19]) * ((np.arange(20, 40) - 19) / 21)[:, None]   # linear
    ip['p2'] = ip['p1'] + D
    out, info = fwh.momentum(ip, t, np.full(n, np.inf))
    assert np.allclose(out['p1'][:20], ip['p1'][:20]) and np.allclose(out['p1'][40:], ip['p1'][40:])  # tags kept
    err_lin = np.linalg.norm(ip['p1'][20:40] - truth[20:40], axis=1).max()
    err_mom = np.linalg.norm(out['p1'][20:40] - truth[20:40], axis=1).max()
    assert err_mom < 0.5 * err_lin


def test_a_cue_fills_an_empty_step_and_is_weighted_against_an_existing_estimate():
    n = 30
    ip = _ip(n, ['key'] * 10 + ['none'] * 10 + ['key'] * 10)
    ip['p1'][10:20] = np.nan
    P, Dd = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    P[15], Dd[15] = [0.3, 0.0, 0.5], D
    out, n_new, n_fused, sig = fwh.fill_cue(ip, np.arange(n) / 60.0, P, Dd, lambda tau: 0.05, 'blade',
                                            np.full(n, np.inf))
    assert n_new == 1 and out['kind'][15] == 'blade' and np.allclose(out['p1'][15], P[15]) and sig[15] == 0.05
    ip2 = _ip(n, ['key'] * 10 + ['hands'] * 10 + ['key'] * 10)
    cur = np.full(n, np.inf)
    cur[15] = 0.05                                                         # equal sigmas -> halfway
    P[15] = ip2['p1'][15] + [0.1, 0, 0]
    out, n_new, n_fused, sig = fwh.fill_cue(ip2, np.arange(n) / 60.0, P, Dd, lambda tau: 0.05, 'blade', cur)
    assert n_fused == 1 and np.allclose(out['p1'][15], ip2['p1'][15] + [0.05, 0, 0])
