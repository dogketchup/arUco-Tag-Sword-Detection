"""Translucent uncertainty shapes for every measurement the Kalman update step was offered this frame.

Each tracker message carries head.meas = [...] (shinai/tracker.py). This turns them into renderer-agnostic shapes
(MuJoCo geoms in both the live viewer and the offscreen renderer):

  cube pose from decoded tags   ellipsoid of 2 sigma at the measured cube centre (stereo: cyan, mono: blue), stretched
                                along the camera's line of sight (depth is what a camera measures worst)
                                + a short whisker along the measured blade axis (its orientation; dashed-thin when
                                  the orientation was NOT fused, e.g. a rejected flip or an unmeasured tip mount)
  cube pose from box contours   same, orange (undecoded tag outlines: trusted least)
  shaft line (RANSAC)           a thin translucent slab: the plane through the camera that contains the blade,
                                2 sigma thick, spanning the blade (yellow-green) - it only pins the blade sideways
  motion blur (velocity)        a pink arrow at the blade point: the measured sideways velocity (x 0.08 s), with a
                                translucent band of +-2 sigma along it (blur length / exposure * Z / f)
  rejected by the gate          the same shape, faint red
"""
import numpy as np

COL = {'stereo': (0.2, 0.9, 1.0), 'mono': (0.35, 0.55, 1.0), 'contour': (1.0, 0.6, 0.1), 'line': (0.7, 1.0, 0.3),
       'blur': (1.0, 0.45, 0.85), 'rejected': (1.0, 0.2, 0.2)}
LEGEND = ('update-step measurements (2-sigma): cyan = stereo tags, blue = mono tags, orange = box contours, '
          'green slab = shaft line, red = rejected by the gate')


def _basis(x, n):
    x = np.asarray(x, float)
    x = x / (np.linalg.norm(x) + 1e-12)
    n = np.asarray(n, float)
    n = n - x * (n @ x)
    n = n / (np.linalg.norm(n) + 1e-12)
    return np.stack([x, np.cross(n, x), n], 1)


def shapes(msg):
    """[(kind, size, pos, 3x3 mat, rgba)] with kind in 'sphere', 'box', 'capsule' (capsule: size = (width, a, b))."""
    out = []
    for m in (msg.get('head') or {}).get('meas') or []:
        if m.get('k') == 'cube':
            mode = m.get('mode', '')
            col = COL['contour'] if 'contour' in mode and m.get('n_tags', 1) == 0 else \
                COL['contour'] if mode == 'contour' else COL['stereo'] if mode.startswith('stereo') else COL['mono']
            if 'contour' in mode and mode != 'contour':
                col = tuple(0.5 * np.array(col) + 0.5 * np.array(COL['contour']))   # tags + outlines: blend
            a = 0.22
            if not m.get('used', True):
                col, a = COL['rejected'], 0.15
            p = np.asarray(m['p'], float)
            if m.get('sig_lat_mm') is not None and m.get('los') is not None:
                lat = float(np.clip(2 * m['sig_lat_mm'] / 1000, 0.003, 0.1))
                dep = float(np.clip(2 * m['sig_depth_mm'] / 1000, 0.003, 0.3))
                l = np.asarray(m['los'], float)
                h = np.array([1.0, 0, 0]) if abs(l[0]) < 0.9 else np.array([0, 1.0, 0])
                R = _basis(np.cross(l, h), l)                  # columns x, y, z = line of sight
                out.append(('ellipsoid', [lat, lat, dep], p, R, (*col, a)))
            else:
                r = float(np.clip(2 * m['sig_mm'] / 1000, 0.004, 0.1))
                out.append(('sphere', [r, 0, 0], p, np.eye(3), (*col, a)))
            z = np.asarray(m.get('z', [0, 0, 1]), float)
            rot = m.get('rot_used', False)
            out.append(('capsule', (0.004 if rot else 0.0015, p, p + z * 0.15), None, None,
                        (*(col if rot else COL['rejected']), 0.6 if rot else 0.35)))
        elif m.get('k') == 'blur':
            p = np.asarray(m['p'], float)
            n = np.asarray(m['n'], float)
            v, sg = float(m['v']), float(m['sig'])
            col, a = (COL['blur'], 0.75) if m.get('used', True) else (COL['rejected'], 0.3)
            out.append(('capsule', (0.012, p + n * (v - 2 * sg) * 0.08, p + n * (v + 2 * sg) * 0.08), None, None, (*col, 0.15)))
            out.append(('capsule', (0.004, p, p + n * v * 0.08), None, None, (*col, a)))
        elif m.get('k') == 'line':
            a_, b_ = np.asarray(m['a'], float), np.asarray(m['b'], float)
            L = float(np.linalg.norm(b_ - a_))
            if L < 0.05:
                continue
            c = (a_ + b_) / 2
            R = _basis(b_ - a_, m['n'])
            thick = float(np.clip(2 * np.mean(m['sig_mm']) / 1000, 0.003, 0.08))
            col, a = (COL['line'], 0.18) if m.get('used', True) else (COL['rejected'], 0.12)
            out.append(('box', [L / 2 + 0.05, 0.07, thick], c, R, (*col, a)))
    return out
