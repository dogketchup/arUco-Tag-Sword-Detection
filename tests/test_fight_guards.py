"""Guard segmentation and next-guard models (analysis/fight_guards.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis'))
import fight_guards as fg  # noqa: E402

L = ['langort', 'ochs_right', 'vom_tag_right']


def test_segments_need_min_hold():
    n = int(fg.MIN_HOLD * fg.RATE)
    lab = ['langort'] * n + [fg.MOVING] * 5 + ['ochs_right'] * (n - 1) + [fg.MOVING] * 3 + ['vom_tag_right'] * (n + 4)
    segs = fg.segments(lab)
    assert [s[0] for s in segs] == ['langort', 'vom_tag_right']        # the short ochs run is not a hold
    assert segs[0][1:] == (0, n)


def _t(a, b, take='x'):
    return {'take': take, 'from': a, 'to': b, 'hold_s': 0.5, 'opp_dist_m': 1.5, 'opp_measured': 0, 'opp_guard': 'unknown'}


def test_markov_learns_a_deterministic_cycle():
    T = [_t('langort', 'ochs_right'), _t('ochs_right', 'vom_tag_right'), _t('vom_tag_right', 'langort')] * 10
    m = fg.Markov(L).fit(T)
    for t in T[:3]:
        assert L[int(np.argmax(m.proba(t)))] == t['to']
        assert abs(m.proba(t).sum() - 1) < 1e-9
    assert fg.score(m, T)[0] == 1.0 and fg.score(fg.Stay(L).fit(T), T)[0] == 0.0


def test_evaluate_leave_one_take_out():
    T = [_t('langort', 'ochs_right', take=k) for k in 'abc'] * 4
    ev = fg.evaluate(T, L)
    assert ev['markov']['accuracy'] == 1.0 and ev['prior']['accuracy'] == 1.0 and ev['stay']['accuracy'] == 0.0
