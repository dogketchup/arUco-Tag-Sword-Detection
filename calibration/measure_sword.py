#!/usr/bin/env python3
"""Measure the distance (and full rigid transform) between a sword's base cube and tip cube from video.

    python calibration/measure_sword.py SOURCE [SOURCE ...] --calib CAL --sword sword_2 [--write]

SOURCE is a tracker source spec: video:path.avi,sbs (stereo side by side) or video:clip.mov (mono). Every frame
in which BOTH cubes are found gives one direct measurement of the tip cube's pose in the base cube frame:

    T_base_tip(k) = T_cam_base(k)^-1  T_cam_tip(k)                     (the camera cancels out)

Those are averaged robustly (median translation, chordal-mean rotation, outliers > 4 MAD dropped), then refined by
a bundle adjustment over all frames: unknowns = each frame's base pose (6 per frame) + ONE shared T_base_tip (6);
residuals = reprojection errors of every tag corner of both cubes in every eye (soft-L1 robust loss). The
covariance of T_base_tip comes from the Jacobian at the solution, and split halves (odd / even frames) are solved
separately as a consistency check. Results: centre-to-centre length, axial and sideways offset, tilt and twist of
the tip cube. --write stores length_mm and T_base_tip_mm in shinai/config/swords.json (and re-exports the C++ YAML).
The math is written up in docs/RIGID_BODY_FILTER.md (part 2).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.camera import Calibration, Source  # noqa: E402
from shinai.model import DEFAULT_CONFIG, Model, export_yaml  # noqa: E402
from shinai.pose import T_from_rt, estimate, make_detector, rt_from_T  # noqa: E402


def collect(sources, cal, sword, every, max_err_px, max_frames):
    det = make_detector()
    frames = []
    for spec in sources:
        src = Source(spec)
        n = used = 0
        pb_prev = pt_prev = None
        while True:
            r = src.read()
            if r is None or (max_frames and n >= max_frames):
                break
            n += 1
            if n % every:
                continue
            f1, f2, _ = r
            d1 = det(f1)
            d2 = det(f2) if (f2 is not None and cal.stereo) else {}
            pb = estimate(sword.base, d1, d2, cal, pb_prev, max_err_px)
            pt = estimate(sword.tip, d1, d2, cal, pt_prev, max_err_px)
            pb_prev, pt_prev = (pb.T if pb else None), (pt.T if pt else None)
            if not (pb and pt):
                continue
            obs = []                                       # (eye, body 0=base/1=tip, 3D corners in body, 2D)
            for eye, d in ((0, d1), (1, d2)):
                for b, body in ((0, sword.base), (1, sword.tip)):
                    for i in sorted(set(d) & body.ids):
                        obs.append((eye, b, body.corners[i], np.asarray(d[i], float).reshape(4, 2)))
            frames.append({'Tb': pb.T, 'Tt': pt.T, 'obs': obs, 'mode': (pb.mode, pt.mode),
                           'src': spec, 'n': n, 'rms': max(pb.rms_px, pt.rms_px)})
            used += 1
        print(f'{spec}: {n} frames read, {used} with BOTH cubes')
        src.close()
    return frames


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(sum(Rs))
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def robust_init(frames):
    Tbt = np.array([np.linalg.inv(f['Tb']) @ f['Tt'] for f in frames])
    t = Tbt[:, :3, 3]
    med = np.median(t, 0)
    dev = np.linalg.norm(t - med, axis=1)
    mad = np.median(dev) * 1.4826 + 1e-4
    keep = dev < 4 * mad
    T = np.eye(4)
    T[:3, :3] = chordal_mean(list(Tbt[keep, :3, :3]))
    T[:3, 3] = np.median(t[keep], 0)
    return T, keep, Tbt


def project(cal, eye, X_cam1):
    X = X_cam1 if eye == 0 else (cal.T21[:3, :3] @ X_cam1.T).T + cal.T21[:3, 3]
    return cv2.projectPoints(X, np.zeros(3), np.zeros(3), cal.K[eye], cal.D[eye])[0].reshape(-1, 2)


def bundle_adjust(frames, cal, T0):
    N = len(frames)
    x0 = np.concatenate([np.concatenate(rt_from_T(f['Tb'])) for f in frames] + [np.concatenate(rt_from_T(T0))])
    sizes = [sum(4 for _ in f['obs']) * 2 for f in frames]
    starts = np.cumsum([0] + sizes)

    def fun(x):
        Tbt = T_from_rt(x[6 * N:6 * N + 3], x[6 * N + 3:])
        out = []
        for k, f in enumerate(frames):
            Tb = T_from_rt(x[6 * k:6 * k + 3], x[6 * k + 3:6 * k + 6])
            Tt = Tb @ Tbt
            for eye, b, X, uv in f['obs']:
                T = Tb if b == 0 else Tt
                Xc = (T[:3, :3] @ X.T).T + T[:3, 3]
                out.append((project(cal, eye, Xc) - uv).ravel())
        return np.concatenate(out)

    m = int(starts[-1])
    S = lil_matrix((m, 6 * N + 6), dtype=int)
    for k in range(N):
        S[starts[k]:starts[k + 1], 6 * k:6 * k + 6] = 1
        S[starts[k]:starts[k + 1], 6 * N:] = 1          # (only tip rows really depend on it; harmless superset)
    r0 = fun(x0)
    res = least_squares(fun, x0, jac_sparsity=S, loss='soft_l1', f_scale=1.5, x_scale='jac', max_nfev=60)
    J = res.jac.toarray() if hasattr(res.jac, 'toarray') else res.jac
    dof = max(len(res.fun) - len(x0), 1)
    s2 = float(np.sum(res.fun ** 2) / dof)
    try:
        cov = np.linalg.inv(J.T @ J)[6 * N:, 6 * N:] * s2
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.nan)
    T = T_from_rt(res.x[6 * N:6 * N + 3], res.x[6 * N + 3:])
    return T, cov, float(np.sqrt(np.mean(r0 ** 2))), float(np.sqrt(np.mean(res.fun ** 2))), res


def describe(T):
    t = T[:3, 3] * 1000
    R = T[:3, :3]
    tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))                 # tip z vs base z
    # twist about the blade: angle of the tip's y (spine) around base z, after removing the tilt
    y = R[:, 1] - R[:, 1] @ np.array([0, 0, 1.0]) * np.array([0, 0, 1.0])
    twist = np.degrees(np.arctan2(-y[0], y[1]))
    return {'length_mm': float(np.linalg.norm(t)), 'axial_mm': float(t[2]), 'sideways_mm': float(np.hypot(t[0], t[1])),
            'offset_xy_mm': [float(t[0]), float(t[1])], 'tilt_deg': float(tilt), 'twist_deg': float(twist)}


def length_sigma(T, cov):
    """1-sigma of |t| from the 6x6 covariance of (rvec, t): only the t block matters for the length."""
    t = T[:3, 3]
    g = t / np.linalg.norm(t)
    return float(np.sqrt(max(g @ cov[3:, 3:] @ g, 0))) * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sources', nargs='+', help='video:path[,sbs]')
    ap.add_argument('--calib', default=os.path.join(ROOT, 'calibration', 'stereo.json'))
    ap.add_argument('--sword', required=True)
    ap.add_argument('--every', type=int, default=2, help='use every Nth frame')
    ap.add_argument('--max-err-px', type=float, default=3.0)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--max-ba-frames', type=int, default=150, help='frames used in the bundle adjustment (evenly spaced)')
    ap.add_argument('--write', action='store_true', help='store the result in swords.json (+ export the C++ YAML)')
    ap.add_argument('--out', help='also write the full report as JSON here')
    a = ap.parse_args()

    model = Model()
    sword = next(s for s in model.swords if s.name == a.sword)
    cal = Calibration(a.calib)
    print(f'{sword.name}: current model length {sword.length * 1000:.1f} mm | calibration {a.calib} ({cal.summary()})')
    frames = collect(a.sources, cal, sword, a.every, a.max_err_px, a.max_frames)
    if len(frames) < 5:
        sys.exit(f'only {len(frames)} frames show both cubes: film the WHOLE sword (both cubes in view, 0.5-1.5 m '
                 f'away), turning it slowly so different faces show')
    T0, keep, Tbt = robust_init(frames)
    per_frame = np.linalg.norm(Tbt[:, :3, 3], axis=1) * 1000
    print(f'\nper-frame closure (T_base^-1 T_tip), {len(frames)} frames: length median {np.median(per_frame):.1f} mm, '
          f'MAD {np.median(np.abs(per_frame - np.median(per_frame))) * 1.4826:.1f} mm, {int((~keep).sum())} outliers dropped')
    modes = {}
    for f in frames:
        modes[f['mode']] = modes.get(f['mode'], 0) + 1
    print('  pose modes (base, tip):', ', '.join(f'{k[0]}/{k[1]} {v}' for k, v in sorted(modes.items(), key=lambda kv: -kv[1])))
    good = [f for f, k in zip(frames, keep) if k]
    if len(good) > a.max_ba_frames:
        idx = np.linspace(0, len(good) - 1, a.max_ba_frames).round().astype(int)
        good = [good[i] for i in idx]
    t0 = time.time()
    T, cov, rms0, rms1, _ = bundle_adjust(good, cal, T0)
    print(f'bundle adjustment: {len(good)} frames, reprojection rms {rms0:.2f} -> {rms1:.2f} px ({time.time() - t0:.0f} s)')
    halves = []
    for h in (good[0::2], good[1::2]):
        Th, _, _, _, _ = bundle_adjust(h, cal, T)
        halves.append(describe(Th)['length_mm'])
    d = describe(T)
    sig = length_sigma(T, cov)
    print(f'\n== {sword.name}: base-cube centre -> tip-cube centre ==')
    print(f"  length        {d['length_mm']:.1f} mm  (+/- {sig:.1f} mm 1-sigma from the BA; split halves "
          f"{halves[0]:.1f} / {halves[1]:.1f} mm)")
    print(f"  along blade   {d['axial_mm']:.1f} mm, sideways {d['sideways_mm']:.1f} mm (x {d['offset_xy_mm'][0]:.1f}, "
          f"y {d['offset_xy_mm'][1]:.1f})")
    print(f"  tip cube      tilted {d['tilt_deg']:.1f} deg from the blade axis, twisted {d['twist_deg']:.1f} deg about it")
    print(f"  model now     {sword.length * 1000:.1f} mm (straight, no twist)  ->  change {d['length_mm'] - sword.length * 1000:+.1f} mm")
    report = {'sword': sword.name, 'sources': a.sources, 'calib': a.calib, 'frames_both': len(frames),
              'frames_ba': len(good), 'rms_px': [round(rms0, 3), round(rms1, 3)], **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()},
              'length_sigma_mm': round(sig, 2), 'split_halves_mm': [round(h, 1) for h in halves],
              'T_base_tip_mm': [[round(float(v), 5) for v in row] for row in np.c_[T[:3, :3], T[:3, 3] * 1000].tolist()] + [[0, 0, 0, 1]],
              'measured': time.strftime('%Y-%m-%d %H:%M:%S')}
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(report, fh, indent=1)
    if a.write:
        with open(DEFAULT_CONFIG) as fh:
            cfg = json.load(fh)
        sc = next(s for s in cfg['swords'] if s['name'] == sword.name)
        sc['length_mm'] = round(d['length_mm'], 1)
        sc['T_base_tip_mm'] = report['T_base_tip_mm']
        sc['length_note'] = (f"MEASURED by calibration/measure_sword.py {report['measured']}: {len(frames)} frames with both "
                             f"cubes from {', '.join(os.path.relpath(s.split(':', 1)[1].split(',')[0], ROOT) for s in a.sources)} "
                             f"({os.path.basename(a.calib)}); BA rms {rms1:.2f} px, +/- {sig:.1f} mm, halves "
                             f"{halves[0]:.1f}/{halves[1]:.1f} mm")
        with open(DEFAULT_CONFIG, 'w') as fh:
            json.dump(cfg, fh, indent=1)
        export_yaml(Model(), os.path.join(ROOT, 'cpp', 'config', 'model.yaml'))
        print(f'\nwrote {sword.name} length_mm + T_base_tip_mm to {os.path.relpath(DEFAULT_CONFIG, ROOT)} (and cpp/config/model.yaml)')


if __name__ == '__main__':
    main()
