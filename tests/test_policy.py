"""Imitation policy: features, mirroring, windows, closed-loop runner safety, model shape / residual (torch optional)."""
import numpy as np
import pytest

from policy.features import ACT_DIM, H, OBS_DIM, RATE, W, closest, make_samples, mirror, step_features, windows
from policy.runtime import Runner
from shinai.recording import segment_closest


def _sw(p1, p2, v=(0, 0, 0)):
    return {'p1': np.array(p1, float), 'p2': np.array(p2, float), 'v1': np.array(v, float), 'v2': np.array(v, float)}


BODY = {'head': np.array([0, 2.0, 0]), 'torso': np.array([0, 2.0])}
META = {'w': W, 'h': H, 'blade_len': 0.8, 'bounds_lo': [-1, -1, -2] * 2, 'bounds_hi': [1, 2, 1] * 2,
        'max_speed_hilt': 5.0, 'max_speed_tip': 15.0, 'guard': [0, 0.4, -0.4, 0, 1.1, 0.0]}


def test_closest_matches_recording():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b, c, d = rng.normal(size=(4, 3))
        assert closest(a, b, c, d) == pytest.approx(segment_closest(a, b, c, d)[0], abs=1e-9)


def test_features_and_mirror():
    own, other = _sw([0.1, 0.4, -0.4], [0.2, 1.2, 0.0]), _sw([-0.1, 1.5, -0.3], [0.1, 0.8, 0.1])
    f = step_features(own, other, BODY)
    assert f.shape == (OBS_DIM,) and f[24] == 1 and 0 <= f[30] <= 1
    g = step_features(own, None, BODY)
    assert g[24] == 0 and g[30] == 1 and not g[12:24].any()
    o, a = mirror(f[None], np.ones((1, ACT_DIM), np.float32))
    fm = step_features(*[{k: v * [-1, 1, 1] for k, v in s.items()} for s in (own, other)],
                       {'head': BODY['head'] * [-1, 1, 1], 'torso': BODY['torso'] * [-1, 1]})
    assert np.allclose(o[0], fm, atol=1e-6) and a[0, 0] == -1 and a[0, 3] == -1


def test_windows_need_full_history_and_future():
    T = 60
    ok = np.ones(T, bool)
    ok[30] = False
    take = {'own_ok': ok, 'obs': np.zeros((T, OBS_DIM), np.float32), 'p': np.arange(T * 6, dtype=float).reshape(T, 6)}
    idx = windows(take)
    assert all(not (i - W + 1 <= 30 <= i + H) for i in idx) and len(idx)
    o, a = make_samples(take, idx[:3])
    assert o.shape == (3, W, OBS_DIM) and a.shape == (3, H, 6)
    assert np.allclose(a[0, 0], 6)            # p[i+1] - p[i]


def test_runner_safety_and_ensembling():
    # a "policy" that asks for a 1 m jump every step: speed limit, workspace and blade length must hold it
    r = Runner(lambda x: np.full((1, H, 6), 1.0, np.float32), META)
    prev = r.p.copy()
    for _ in range(30):
        s = r.step(None)
        assert np.linalg.norm(s['p1'] - prev[:3]) <= META['max_speed_hilt'] / RATE + 1e-9
        assert np.linalg.norm(s['p2'] - s['p1']) == pytest.approx(0.8)
        assert (s['p1'] >= np.array(META['bounds_lo'][:3]) - 1e-9).all()
        assert (s['p1'] <= np.array(META['bounds_hi'][:3]) + 1e-9).all()
        prev = r.p.copy()
    # a still policy stays still
    r = Runner(lambda x: np.zeros((1, H, 6), np.float32), META)
    for _ in range(20):
        s = r.step(_sw([0, 1.5, 0], [0, 0.9, 0]))
    assert np.allclose(s['v1'], 0) and np.allclose(s['p1'], META['guard'][:3])


def test_model_residual_over_constant_velocity():
    torch = pytest.importorskip('torch')
    from policy.model import Policy
    m = Policy().eval()
    torch.nn.init.zeros_(m.net[-1].weight)
    torch.nn.init.zeros_(m.net[-1].bias)
    obs = torch.zeros(2, W, OBS_DIM)
    obs[:, -1, 6:9] = torch.tensor([1.0, 0, 0])      # hilt moving +x at 1 m/s
    out = m(obs)
    assert out.shape == (2, H, ACT_DIM)
    assert out[0, -1, 0].item() == pytest.approx(H / RATE, rel=1e-5)


def test_device_prompt(monkeypatch):
    from policy import devices
    opts = [('cuda:0', 'NVIDIA RTX 3070 Ti'), ('cpu', 'CPU')]
    monkeypatch.setattr(devices, 'torch_devices', lambda: opts)
    monkeypatch.setattr(devices, 'system_gpus', lambda: [('cuda', 'RTX 3070 Ti'), ('xpu', 'Intel Arc Pro B60')])
    monkeypatch.delenv('POLICY_DEVICE', raising=False)
    monkeypatch.setattr(devices.sys.stdin, 'isatty', lambda: True, raising=False)
    answers = iter(['9', 'xpu:0'])
    got = devices.ask('torch', inp=lambda p: next(answers), out=lambda *a: None)
    assert got == 'xpu:0'                                   # the B60, listed although this torch build is CUDA
    assert devices.ask('torch', inp=lambda p: '', out=lambda *a: None) == 'cuda:0'
    monkeypatch.setenv('POLICY_DEVICE', 'cpu')
    assert devices.ask('torch') == 'cpu'
    monkeypatch.delenv('POLICY_DEVICE')
    monkeypatch.setattr(devices.sys.stdin, 'isatty', lambda: False, raising=False)
    assert devices.ask('torch') == 'cuda:0'                 # no terminal: automatic


def test_runner_replans_every_k_steps():
    calls = []

    def infer(x):
        calls.append(1)
        return np.zeros((1, H, 6), np.float32)
    r = Runner(infer, META, replan=4)
    for _ in range(12):
        r.step(None, BODY)
    assert len(calls) == 3
    calls.clear()
    r = Runner(infer, META, replan=0)                       # temporal ensembling: every step
    for _ in range(12):
        r.step(None, BODY)
    assert len(calls) == 12


def test_duel_frames_are_mirrored():
    from policy.duel import Fencer
    b = Fencer('B', None, D=1.32, turned=True)
    p = np.array([0.2, 0.5, -0.1])
    w = b.to_world(p)
    assert np.allclose(w, [-0.2, 1.32 - 0.5, -0.1]) and np.allclose(b.to_local(w), p)
