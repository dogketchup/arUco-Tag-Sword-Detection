"""Observation / action layout of the imitation policy (numpy only: shared by training, evaluation and the server).

Frame: the dataset's `camera_upright` frame (metres; x right, y forward, z up) with the POLICY's head at the origin.
In the sparring takes that is the camera wearer; when deployed, the stereo camera stands where the policy fencer's
head would be (tripod at head height, facing the human), so the live tracker's stream is already in this frame.

Per time step (60 Hz) one feature vector of OBS_DIM values:
    self  sword: hilt p1, tip p2, v1, v2                       12
    other sword: p1, p2, v1, v2 (zeros when unseen), seen flag  13
    other body : head xyz, torso-top xy                          5
    blade-blade: closest distance (clipped to 1 m), contact      2
The policy sees a WINDOW of the last W steps and predicts an action CHUNK: the self hilt and tip offsets from the
current pose for the next H steps (H x 6).
"""
import numpy as np

RATE = 60.0
W = 8                 # steps of history (0.13 s)
H = 12                # steps predicted (0.2 s)
OBS_DIM = 32
ACT_DIM = 6
SELF_KINDS = ('key', 'interp', 'bridge', 'hands', 'blade')
OPP_MEASURED = ('key', 'interp', 'bridge')
CONTACT_M = 0.04
HANDLE_HALF = 0.125
OPP_BEHIND_HANDS = 0.35

# indices of x components (mirror augmentation flips them)
X_IDX = [0, 3, 6, 9, 12, 15, 18, 21, 25]


def closest(p1, p2, q1, q2):
    """Closest distance between segments p1-p2 and q1-q2 (same as shinai.recording.segment_closest)."""
    d1, d2, r = p2 - p1, q2 - q1, p1 - q1
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 or e < 1e-12:
        return float(np.linalg.norm(r))
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
    u = (b * s + f) / e
    if u < 0:
        u, s = 0.0, np.clip(-c / a, 0, 1)
    elif u > 1:
        u, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm(p1 + d1 * s - (q1 + d2 * u)))


def step_features(own, other, body):
    """own / other: dict p1, p2, v1, v2 (3-vectors) or None (other unseen); body: dict head (3), torso (2)."""
    f = np.zeros(OBS_DIM, np.float32)
    f[0:12] = np.concatenate([own['p1'], own['p2'], own['v1'], own['v2']])
    if other is not None:
        f[12:24] = np.concatenate([other['p1'], other['p2'], other['v1'], other['v2']])
        f[24] = 1.0
        d = closest(np.asarray(own['p1']), np.asarray(own['p2']), np.asarray(other['p1']), np.asarray(other['p2']))
        f[30], f[31] = min(d, 1.0), float(d < CONTACT_M)
    else:
        f[30] = 1.0
    f[25:28] = body['head']
    f[28:30] = body['torso'][:2]
    return f


def mirror(obs, act):
    """Left/right mirror (x -> -x): obs [..., OBS_DIM], act [..., 6]."""
    obs, act = obs.copy(), act.copy()
    obs[..., X_IDX] *= -1
    act[..., [0, 3]] *= -1
    return obs, act


class BodyFromHands:
    """At deployment the opponent's body is not tracked: place it like fight_keyframes does for unseen bodies,
    OPP_BEHIND_HANDS behind their hands (camera -> hands direction), median over 2 s, at the policy's head height."""

    def __init__(self, seconds=2.0):
        self.n = int(seconds * RATE)
        self.buf = []

    def __call__(self, other):
        if other is not None:
            d = np.asarray(other['p2']) - np.asarray(other['p1'])
            hands = np.asarray(other['p1']) - d / (np.linalg.norm(d) + 1e-9) * HANDLE_HALF
            hor = np.array([hands[0], hands[1], 0.0])
            chest = hands + hor / (np.linalg.norm(hor) + 1e-9) * OPP_BEHIND_HANDS
            self.buf = (self.buf + [chest[:2]])[-self.n:]
        x, y = np.median(self.buf, axis=0) if self.buf else (0.0, 1.6)
        return {'head': np.array([x, y, 0.0]), 'torso': np.array([x, y])}


# --------------------------------------------------------------------------------------- dataset -> samples
def _vec(r, pre, keys=('p1', 'p2', 'v1', 'v2')):
    try:
        return {k: np.array([float(r[f'{pre}_{k}_{a}']) for a in 'xyz']) for k in keys}
    except (ValueError, KeyError):
        return None


def load_takes(csv_path, synth_opponent=True):
    """fight_dataset[_synth].csv -> {take: dict(obs [T, OBS_DIM], own_ok [T], p [T, 6] (hilt, tip))}.
    The policy imitates the WEARER (the only fencer seen most of the time); the opponent's sword enters the
    observation where measured, and where synthesised (fight_synth.py, `synth_*` kinds) if synth_opponent."""
    import csv
    rows = {}
    for r in csv.DictReader(open(csv_path)):
        rows.setdefault(r['take'], []).append(r)
    out = {}
    for take, R in rows.items():
        R.sort(key=lambda r: float(r['t']))
        me = 'sword_1' if R[0]['sword_1_holder'] == 'wearer' else 'sword_2'
        op = 'sword_2' if me == 'sword_1' else 'sword_1'
        T = len(R)
        obs = np.zeros((T, OBS_DIM), np.float32)
        own_ok = np.zeros(T, bool)
        p = np.full((T, 6), np.nan, np.float32)
        opp_kind = []
        for i, r in enumerate(R):
            own = _vec(r, me) if r[f'{me}_kind'] in SELF_KINDS else None
            k = r[f'{op}_kind']
            ok_opp = k in OPP_MEASURED or (synth_opponent and k.startswith('synth'))
            other = _vec(r, op) if ok_opp else None
            opp_kind.append(k if other is not None else 'none')
            try:
                body = {'head': np.array([float(r[f'opponent_head_{a}']) for a in 'xyz']),
                        'torso': np.array([float(r['opponent_torso_x']), float(r['opponent_torso_y'])])}
            except ValueError:
                body = {'head': np.array([0.0, 1.6, 0.0]), 'torso': np.array([0.0, 1.6])}
            if own is None:
                continue
            own_ok[i] = True
            p[i] = np.concatenate([own['p1'], own['p2']])
            obs[i] = step_features(own, other, body)
        out[take] = {'obs': obs, 'own_ok': own_ok, 'p': p, 't': np.array([float(r['t']) for r in R]),
                     'opp_kind': np.array(opp_kind)}
    return out


def windows(take, w=W, h=H):
    """Sample indices i whose history i-w+1..i and future i+1..i+h all have the own sword."""
    ok = take['own_ok']
    c = np.concatenate([[0], np.cumsum(ok)])
    idx = [i for i in range(w - 1, len(ok) - h) if c[i + h + 1] - c[i - w + 1] == w + h]
    return np.array(idx, int)


def make_samples(take, idx, w=W, h=H):
    """-> obs [N, w, OBS_DIM], act [N, h, 6] (offsets of hilt / tip from the current step)."""
    obs = np.stack([take['obs'][i - w + 1:i + 1] for i in idx]).astype(np.float32)
    act = np.stack([take['p'][i + 1:i + h + 1] - take['p'][i] for i in idx]).astype(np.float32)
    return obs, act
