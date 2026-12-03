"""The OPPONENT's sword ORIENTATION from vision, fused into the synthetic opponent (analysis/fight_synth.py).

Two cues, both in the LEFT eye (the stereo baseline is 6 cm: at fighting distance the second eye adds ~13 px of
disparity, so a 3-D angle from two 2-D lines would be mostly noise):

1. HANDS LINE (analysis/fight_pose.py, YOLOv8-pose, 20 Hz): both hands are on the grip, so the image line through
   the two wrists is the image of the handle. The line and the camera centre span a PLANE that the sword lies in
   (sign-free: the wrists cannot tell which way the blade points). Used when the wrists are >= HANDS_MIN_SEP px
   apart.
2. STICK (analysis/fight_stick_detect.py: YOLO-World box near the hands -> MobileSAM mask -> robust line, 10 Hz):
   the shinai itself: a much sharper plane (the mask's line, not two wrists), optionally the SIGN (STICK_SIGN: the
   tip = the mask end away from the hands; off by default, see there) and the tip's pixel. A stick line lying
   along the WEARER's own tag-tracked blade (projected into the image: within WEARER_DEG and WEARER_PX), or
   reaching the bottom edge (BOTTOM_PX), is the wearer's sword crossing in front, and is dropped.

Fusion (only where the opponent's sword was NOT measured by its tags; measured poses always win), per 60 Hz step
with an observation within GAP_HANDS / GAP_STICK s; the HANDS LINE first, the stick where there is none. Checked
against the tag-measured opponent sword (6 takes): the hands line takes the synthetic direction from 29.4 to 24.5
deg (median, 403 steps). The stick's image line is far sharper (7.6 vs 37.6 deg in 2-D) but on the steps it covers
it did not beat the hands line in 3-D (32 vs 24 deg; 74 steps from only ~10 detections, all in blade crossings
where the tags themselves are shaky): both cues fix only the angle IN the image, the tilt toward / away from the
camera stays synthetic, and that is most of the remaining error.
   'plane' : the synthetic direction rotated (minimally) into the observed plane (with STICK_SIGN, flipped to the
             stick's sign). The tilt toward / away from the camera stays the synthetic one.
   'ray'   : (stick only) the tip on its pixel's ray at the sword's length from the (synthetic / pose) hands: two
             solutions, the one nearer the synthetic direction; if the ray passes too far, its nearest point.
then a FILTER over the direction so it blends in and out: by default a constant-velocity Kalman filter + RTS smoother
(kalman_smooth: every step is an observation weighted by its source, KF_SIGMA; the tag-measured direction anchors
it, so the filtered blade joins the measured one without a jump); 'gauss' = the earlier Gaussian (SMOOTH s). The
hands (position) are not changed. (The tag-measured swords themselves come from the tracker's rigid-body Kalman
filter, shinai/tracker.py.)

validate(): at every step where the opponent's sword WAS measured (tags, key / interp) and a cue was observed,
the angle between the measured blade and the synthetic / each candidate direction, and the 2-D angle between the
measured blade's image and each cue's line. fight_synth.py picks the mode (STICK_MODE) and reports these.
"""
import csv
import math
import os

import numpy as np

HANDS_MIN_SEP = 12.0    # px between the wrists (800-px eye)
KP_CONF = 0.5
GAP_HANDS = 0.06        # s: the pose is sampled at 20 Hz
GAP_STICK = 0.11        # s: the stick at 10 Hz
MIN_PROJ = 0.3          # the synthetic direction must keep this much of itself in the plane (else: skip)
WEARER_DEG = 12.0       # a stick line this parallel to ...
WEARER_PX = 30.0        # ... and this close to the wearer's projected blade is the wearer's sword
SMOOTH = 0.05           # s, Gaussian sigma over the fused direction (FILTER = 'gauss')
FILTER = 'kalman'       # 'kalman': constant-velocity Kalman filter + RTS smoother over the fused direction (below) |
                        # 'gauss': the Gaussian above
KF_Q = 2000.0           # 1/s^3: white-noise acceleration density of the unit direction (a cut turns the blade at
                        # ~10-20 rad/s within ~0.1 s, i.e. ~150 rad/s^2; q ~ a^2 * dt)
KF_SIGMA = {'tags': 0.05, 'stick': 0.25, 'hands_line': 0.30, '': 0.50}   # per-component sigma of an observed unit
                        # direction, by source ('' = the synthetic rule only); tags = the measured opponent sword, used
                        # as anchors so the filtered blade joins the measured one smoothly (measured steps are kept)
STICK_SIGN = False      # take the blade's SIGN from the stick (tip = mask end away from the hands)? Off: on the 10
                        # detections that coincide with a tag-measured opponent sword the LINE was right (7/10 within
                        # 4 deg) but the tip end was flipped 3 times (the wearer's sword continuing the same line in a
                        # bind), so the stick, like the hands line, only gives the plane; the sign stays synthetic
BOTTOM_PX = 15          # a stick reaching this close to the bottom edge is the wearer's own (it enters from below)


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def angle_deg(a, b):
    return math.degrees(math.acos(float(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def line_angle_deg(a, b):
    """Angle between two 2-D lines (sign-free), 0..90."""
    c = abs(float(np.dot(unit(a), unit(b))))
    return math.degrees(math.acos(min(1.0, c)))


class Camera:
    """Left eye of the calibration, scaled to the video's eye width; the upright camera frame of poses.csv."""

    def __init__(self, cal_path, eye_w):
        from shinai.camera import Calibration
        from shinai.tracker import T_UPRIGHT_CAM
        cal = Calibration(cal_path)
        if eye_w and eye_w != cal.size[0][0]:
            cal = cal.scaled(eye_w / cal.size[0][0])
        self.K, self.D = cal.K[0], cal.D[0]
        self.h = cal.size[0][1]
        self.R, self.c = T_UPRIGHT_CAM[:3, :3], T_UPRIGHT_CAM[:3, 3]     # upright = R @ cam + c

    def rays(self, uv):
        import cv2
        n = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), self.K, self.D).reshape(-1, 2)
        return unit(np.c_[n, np.ones(len(n))] @ self.R.T)

    def plane(self, a, b):
        """Normal of the plane through the camera centre and the image line a-b."""
        r = self.rays([a, b])
        return unit(np.cross(r[0], r[1]))

    def project(self, X):
        import cv2
        cam = (np.asarray(X, float).reshape(-1, 3) - self.c) @ self.R
        ok = cam[:, 2] > 0.05
        uv = np.full((len(cam), 2), np.nan)
        if ok.any():
            uv[ok] = cv2.projectPoints(cam[ok], np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)
        return uv


def _f(r, k):
    return float(r[k]) if r.get(k, '') not in ('', None) else np.nan


def load(take_dir, video, cal_path):
    """-> dict with the camera and the hands / stick observations of a take, or None (no pose / stick data)."""
    pose_csv = os.path.join(take_dir, 'opponent_pose.csv')
    stick_csv = os.path.join(take_dir, 'opponent_stick.csv')
    if not os.path.exists(pose_csv) and not os.path.exists(stick_csv):
        return None
    eye_w = 0
    if video and os.path.exists(video):
        import cv2
        cap = cv2.VideoCapture(video)
        eye_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
        cap.release()
    cam = Camera(cal_path, eye_w)
    out = {'cam': cam, 'hands': {'t': np.zeros(0)}, 'stick': {'t': np.zeros(0)}}
    if os.path.exists(pose_csv):
        T, N, A = [], [], []
        for r in csv.DictReader(open(pose_csv)):
            if r['mode'] == 'none' or min(_f(r, 'l_wrist_c'), _f(r, 'r_wrist_c')) < KP_CONF:
                continue
            a = np.array([_f(r, 'l_wrist_u'), _f(r, 'l_wrist_v')])
            b = np.array([_f(r, 'r_wrist_u'), _f(r, 'r_wrist_v')])
            if np.linalg.norm(a - b) < HANDS_MIN_SEP:
                continue
            T.append(float(r['t']))
            N.append(cam.plane(a, b))
            A.append((a, b))
        out['hands'] = {'t': np.array(T), 'n': np.array(N).reshape(-1, 3), 'uv': np.array(A).reshape(-1, 2, 2)}
    if os.path.exists(stick_csv):
        T, N, D2, TIP, BUTT = [], [], [], [], []
        for r in csv.DictReader(open(stick_csv)):
            if r['found'] != '1':
                continue
            tip = np.array([_f(r, 'tip_u'), _f(r, 'tip_v')])
            butt = np.array([_f(r, 'butt_u'), _f(r, 'butt_v')])
            T.append(float(r['t']))
            N.append(cam.plane(butt, tip))
            D2.append(unit(tip - butt))
            TIP.append(tip)
            BUTT.append(butt)
        out['stick'] = {'t': np.array(T), 'n': np.array(N).reshape(-1, 3), 'd2': np.array(D2).reshape(-1, 2),
                        'tip': np.array(TIP).reshape(-1, 2), 'butt': np.array(BUTT).reshape(-1, 2)}
    return out


def nearest(t_obs, t, gap):
    """Index of the observation nearest each t (or -1 when further than gap)."""
    if not len(t_obs):
        return np.full(len(t), -1)
    j = np.clip(np.searchsorted(t_obs, t), 1, len(t_obs) - 1) if len(t_obs) > 1 else np.zeros(len(t), int)
    if len(t_obs) > 1:
        j = np.where(np.abs(t_obs[j - 1] - t) <= np.abs(t_obs[j] - t), j - 1, j)
    return np.where(np.abs(t_obs[j] - t) <= gap, j, -1)


def into_plane(d, n):
    """d rotated minimally into the plane with normal n, or None if too little of it is in the plane."""
    p = d - n * np.dot(d, n)
    return None if np.linalg.norm(p) < MIN_PROJ else unit(p)


def signed(d, d2, hands, cam):
    """d flipped so its image points along the stick's d2 (tip direction)."""
    uv = cam.project([hands, hands + 0.3 * d])
    if not np.isfinite(uv).all():
        return d
    return d if np.dot(uv[1] - uv[0], d2) >= 0 else -d


def tip_ray(cam, tip_uv, hands, R, prior):
    """The sword direction with the tip on the pixel's ray at distance R from the hands (the nearer of the two
    solutions to the prior)."""
    r = cam.rays([tip_uv])[0]
    oc = cam.c - hands
    b = float(np.dot(r, oc))
    disc = b * b - (float(np.dot(oc, oc)) - R * R)
    if disc < 0:
        lam = [max(-b, 0.0)]
    else:
        lam = [x for x in (-b - math.sqrt(disc), -b + math.sqrt(disc)) if x > 0] or [max(-b, 0.0)]
    cands = [unit(cam.c + l_ * r - hands) for l_ in lam]
    return max(cands, key=lambda d: float(np.dot(d, prior)))


def wearer_crossing(cam, stick_tip, stick_butt, wp1, wp2):
    """The stick line lies along the wearer's projected blade (= it is the wearer's sword)."""
    if not (np.isfinite(wp1).all() and np.isfinite(wp2).all()):
        return False
    uv = cam.project([wp1, wp2])
    if not np.isfinite(uv).all():
        return False
    dw, ds = uv[1] - uv[0], stick_tip - stick_butt
    if np.linalg.norm(dw) < 5 or line_angle_deg(dw, ds) > WEARER_DEG:
        return False
    nrm = unit(np.array([-dw[1], dw[0]]))
    mid = 0.5 * (stick_tip + stick_butt)
    return abs(float(np.dot(mid - uv[0], nrm))) <= WEARER_PX


def candidates(vis, ts, syn_dir, hands, R, wearer):
    """Per step: the hands-line plane direction, the stick plane (signed) and the stick ray directions (nan where
    not observed), and the stick rejections."""
    cam = vis['cam']
    n = len(ts)
    out = {k: np.full((n, 3), np.nan) for k in ('hands_line', 'stick_plane', 'stick_ray')}
    jh = nearest(vis['hands']['t'], ts, GAP_HANDS)
    js = nearest(vis['stick']['t'], ts, GAP_STICK)
    rejected = set()
    for i in range(n):
        d0 = syn_dir[i]
        if not np.isfinite(d0).all():
            continue
        if jh[i] >= 0:
            d = into_plane(d0, vis['hands']['n'][jh[i]])
            if d is not None:
                out['hands_line'][i] = d
        if js[i] >= 0:
            S = vis['stick']
            j = js[i]
            if (max(S['tip'][j][1], S['butt'][j][1]) >= cam.h - BOTTOM_PX or
                    wearer_crossing(cam, S['tip'][j], S['butt'][j], wearer['p1'][i], wearer['p2'][i])):
                rejected.add(j)
                continue
            d = into_plane(d0, S['n'][j])
            if d is not None:
                out['stick_plane'][i] = signed(d, S['d2'][j], hands[i], cam) if STICK_SIGN else d
            out['stick_ray'][i] = tip_ray(cam, S['tip'][j], hands[i], R, d0)
    return out, {'stick_rejected_as_wearer_sword': len(rejected)}


def gauss_smooth(D, sigma):
    if sigma <= 0:
        return D
    k = np.arange(-3 * int(math.ceil(sigma)), 3 * int(math.ceil(sigma)) + 1)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    ok = np.isfinite(D).all(1)
    Z = np.where(ok[:, None], D, 0.0)
    num = np.stack([np.convolve(Z[:, c], w, 'same') for c in range(3)], 1)
    den = np.convolve(ok.astype(float), w, 'same')[:, None]
    out = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
    out[~ok] = np.nan
    return unit(out)


def kalman_smooth(Z, sig, dt, q=KF_Q):
    """Constant-velocity Kalman filter (state per axis: value, rate; white-noise acceleration q) over the rows of
    Z (n, k; nan rows = no observation, sig (n,) = the observation sigma), forward, then the Rauch-Tung-Striebel
    smoother backward (offline: each step sees the past AND the future, no lag). The axes share H, R and Q, so they
    share one 2x2 covariance. -> (n, k) smoothed values (nan before the first / after the last observation)."""
    Z = np.asarray(Z, float)
    n, k = Z.shape
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    ok = np.isfinite(Z).all(1) & np.isfinite(sig)
    out = np.full((n, k), np.nan)
    if not ok.any():
        return out
    i0, i1 = np.flatnonzero(ok)[[0, -1]]
    m = i1 - i0 + 1
    xf, Pf, xp, Pp = np.zeros((m, 2, k)), np.zeros((m, 2, 2)), np.zeros((m, 2, k)), np.zeros((m, 2, 2))
    x = np.vstack([Z[i0], np.zeros(k)])
    P = np.diag([sig[i0] ** 2, 25.0])
    for j in range(m):
        i = i0 + j
        if j:
            x, P = F @ x, F @ P @ F.T + Q
        xp[j], Pp[j] = x, P
        if ok[i]:
            S = P[0, 0] + sig[i] ** 2
            K = P[:, 0] / S
            x = x + np.outer(K, Z[i] - x[0])
            P = P - np.outer(K, P[0, :])
        xf[j], Pf[j] = x, P
    xs = xf.copy()
    for j in range(m - 2, -1, -1):
        C = Pf[j] @ F.T @ np.linalg.inv(Pp[j + 1])
        xs[j] = xf[j] + C @ (xs[j + 1] - xp[j + 1])
    out[i0:i1 + 1] = xs[:, 0]
    return out


def smooth_dir(D, src, rate, anchors=None, method=None):
    """The fused direction per step -> smoothed unit directions, per run of finite steps. Kalman: each step's
    direction is an observation with KF_SIGMA[its source]; `anchors` (n, 3; nan = none) are extra observations
    (the tag-measured direction) with KF_SIGMA['tags']."""
    method = method or FILTER
    if method != 'kalman':
        return gauss_smooth(D, SMOOTH * rate)
    Z = D.copy()
    sig = np.array([KF_SIGMA.get(s, KF_SIGMA['']) for s in src], float)
    if anchors is not None:
        a = np.isfinite(anchors).all(1)
        Z[a], sig[a] = anchors[a], KF_SIGMA['tags']
    out = np.full_like(D, np.nan)
    ok = np.isfinite(Z).all(1)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        out[a:b] = kalman_smooth(Z[a:b], sig[a:b], 1.0 / rate)
    out[~np.isfinite(D).all(1)] = np.nan
    return unit(out)


def fuse(syn, ts, vis, hh, L, measured, wearer, mode='plane', rate=60.0, real_dir=None):
    """syn (interpolate_keys output, upright camera frame) -> a copy with the vision-corrected directions where the
    opponent was not measured; + per-step source ('stick' | 'hands_line' | '') and counts."""
    out = {k: v.copy() for k, v in syn.items()}
    D0 = syn['dir']
    hands = syn['p1'] - D0 * hh
    cand, info = candidates(vis, ts, D0, hands, hh + L, wearer)
    stick = cand['stick_ray' if mode == 'ray' else 'stick_plane']
    use_h = np.isfinite(cand['hands_line']).all(1) & ~measured          # the hands line first (validated) ...
    use_s = np.isfinite(stick).all(1) & ~measured & ~use_h              # ... the stick where there is none
    D = D0.copy()
    D[use_s] = stick[use_s]
    D[use_h] = cand['hands_line'][use_h]
    src = np.array([''] * len(ts), dtype=object)
    src[use_s], src[use_h] = 'stick', 'hands_line'
    anchors = np.where(measured[:, None], real_dir, np.nan) if real_dir is not None else None
    Ds = smooth_dir(D, src, rate, anchors)
    # for validation only: the vision-fused direction on EVERY step (measured ones too, as if they had not been),
    # without the tag anchors, through each filter
    Dv = D0.copy()
    Dv[np.isfinite(stick).all(1)] = stick[np.isfinite(stick).all(1)]
    hv = np.isfinite(cand['hands_line']).all(1)
    Dv[hv] = cand['hands_line'][hv]
    sv = np.array([''] * len(ts), dtype=object)
    sv[np.isfinite(stick).all(1)], sv[hv] = 'stick', 'hands_line'
    cand['fused_kalman'] = smooth_dir(Dv, sv, rate, method='kalman')
    cand['fused_gauss'] = smooth_dir(Dv, sv, rate, method='gauss')
    cand['fused_raw'] = Dv
    fix = np.isfinite(D0).all(1) & ~measured & np.isfinite(Ds).all(1)
    Dn = np.where(fix[:, None], Ds, D0)
    out['dir'] = Dn
    out['p1'] = np.where(fix[:, None], hands + Dn * hh, syn['p1'])
    out['p2'] = np.where(fix[:, None], out['p1'] + Dn * L, syn['p2'])
    sp = syn['spine'] - Dn * np.sum(syn['spine'] * Dn, 1, keepdims=True)
    out['spine'] = np.where(fix[:, None], unit(sp), syn['spine'])
    if real_dir is not None:          # the jump where the blade passes between measured and filled-in steps
        merged = np.where(measured[:, None], real_dir, Dn)
        for name, Dx in (('filtered', merged), ('gauss', np.where(measured[:, None], real_dir,
                                                                   np.where(fix[:, None], gauss_smooth(D, SMOOTH * rate), D0)))):
            b = np.flatnonzero(np.diff(measured.astype(int)) != 0)
            j = [angle_deg(Dx[i], Dx[i + 1]) for i in b if np.isfinite(Dx[i]).all() and np.isfinite(Dx[i + 1]).all()]
            info[f'boundary_jump_deg_{name}'] = j
    info.update(mode=mode, filter=FILTER, steps_stick=int(use_s.sum()), steps_hands_line=int(use_h.sum()),
                steps_synthetic=int((np.isfinite(D0).all(1) & ~measured).sum()))
    return out, src, cand, info


def validate(vis, ts, syn_dir, cand, real, real_ok):
    """Against the tag-measured opponent sword: 3-D angle of the synthetic / each candidate direction, and the 2-D
    angle between the measured blade's image and each cue's line (hands: sign-free; stick: signed)."""
    cam = vis['cam']
    res = {}
    for name in ('synthetic', 'hands_line', 'stick_plane', 'stick_ray', 'fused_raw', 'fused_gauss', 'fused_kalman'):
        if name != 'synthetic' and name not in cand:
            continue
        D = syn_dir if name == 'synthetic' else cand[name]
        ok = real_ok & np.isfinite(D).all(1) & np.isfinite(real['dir']).all(1)
        if name == 'synthetic' or name.startswith('fused'):     # on the same steps as any cue
            ok &= np.isfinite(cand['hands_line']).all(1) | np.isfinite(cand['stick_plane']).all(1)
        res[name] = [angle_deg(D[i], real['dir'][i]) for i in np.flatnonzero(ok)]
    # the same comparison restricted to the steps with a (kept) stick: is the stick better than what it replaces?
    st = real_ok & np.isfinite(cand['stick_plane']).all(1) & np.isfinite(real['dir']).all(1)
    for name, D in (('synthetic', syn_dir), ('hands_line', cand['hands_line'])):
        okd = st & np.isfinite(D).all(1)
        res[f'{name}_on_stick_steps'] = [angle_deg(D[i], real['dir'][i]) for i in np.flatnonzero(okd)]
    # 2-D: the cues themselves against the measured blade's image
    signed_errs = []
    for cue, gap in (('hands', GAP_HANDS), ('stick', GAP_STICK)):
        O = vis[cue]
        j = nearest(O['t'], ts, gap)
        errs = []
        for i in np.flatnonzero(real_ok & (j >= 0)):
            uv = cam.project([real['p1'][i], real['p2'][i]])
            if not np.isfinite(uv).all():
                continue
            dr = uv[1] - uv[0]
            if cue == 'hands':
                a, b = O['uv'][j[i]]
                errs.append(line_angle_deg(dr, b - a))
            else:
                errs.append(line_angle_deg(dr, O['d2'][j[i]]))
                signed_errs.append(angle_deg(np.r_[dr, 0], np.r_[O['d2'][j[i]], 0]))
        res[f'{cue}_2d_line_vs_measured'] = errs
    res['stick_2d_signed_vs_measured'] = signed_errs
    return res


def summarize(errs):
    """{name: [angles]} -> {name: {n, median_deg, p75_deg}}."""
    return {k: {'n': len(v), 'median_deg': round(float(np.median(v)), 1) if v else None,
                'p75_deg': round(float(np.percentile(v, 75)), 1) if v else None} for k, v in errs.items()}
