"""Viewpoint-independent guard features: the same numbers whether the sword is seen first-person (FPV) or by a
camera facing the fencer (an external camera, or the opponent's FPV camera).

Every pose is mapped into the FENCER FRAME of the sword's owner:
    x = the fencer's right,  y = forward (toward the opponent / camera),  z = up,
    origin = a per-session REFERENCE hilt position (the median hilt position of the Langort hold, or a fallback).

The view is detected per message (view='auto'):
  fpv       the stream comes from a camera worn by this sword's fencer: frame_id carries '@place(x,y,z,yaw)'
            (make fpv) and the hilt is within FPV_REACH of that camera. Forward = the camera's heading (yaw), the
            fencer's right = the camera's right, as seen.
  opponent  any other camera: the fencer faces it. Forward = horizontal direction from the fencer (reference) to
            the camera; the fencer's right is then the camera's LEFT (mirrored) - the cross product does that.
Both views share one feature set, so one SVM can be trained on either and applied to the other.

Reference (origin) and its fallback, by priority:
  'langort'   set_reference() with the hilt positions held in Langort (the capture tool prompts Langort first)
  'running'   opponent view: median of the recent measured hilt positions (roughly the fencer's centre)
  'head'      fpv view: the camera (head) position + DEFAULT_FPV_OFFSET (a typical Langort hilt, in fencer axes)
Position features are only comparable across views once a 'langort' reference is set; ref_source is recorded.
"""
import math
import re
from collections import deque

import numpy as np

FPV_REACH = 1.3                                    # m: hilt this close to a placed camera = the wearer's own sword
DEFAULT_FPV_OFFSET = np.array([0.0, 0.45, -0.45])  # Langort hilt relative to the head, fencer axes (x right, y fwd)
FEATURES = ['elev_deg', 'yaw_deg', 'roll_deg', 'hilt_x', 'hilt_y', 'hilt_z', 'tip_x', 'tip_y', 'tip_z',
            'tip_speed', 'base_speed', 'w', 'tip_vx', 'tip_vy', 'tip_vz',   # tip_v*: tip velocity in fencer axes (cuts)
            'dir_x', 'dir_y', 'dir_z', 'spn_x', 'spn_y', 'spn_z']           # blade / spine unit vectors, fencer axes
# What the SVM uses: orientation as unit vectors (yaw and roll angles wrap at +-180 deg, e.g. a blade up and back
# reads -165 or +166 deg; the angles stay in the CSV for people and the sanity rules).
# Guards are static poses, so the SVM uses pose only; the velocity features stay in the CSV (VELOCITY_FEATURES,
# for cuts later).
# The edge (spine) direction is left out by default: between sessions / swords / views it differed by inconsistent
# angles (+40 deg in one guard, -120 in another, 2026-11-29 captures) - genuine grip variation or the least
# reliable thing a small cube measures - and dropping it raised cross-view accuracy. SPINE_FEATURES (--spine) adds it.
SVM_FEATURES = ['dir_x', 'dir_y', 'dir_z', 'hilt_x', 'hilt_y', 'hilt_z', 'tip_x', 'tip_y', 'tip_z']
SPINE_FEATURES = ['spn_x', 'spn_y', 'spn_z']
VELOCITY_FEATURES = ['tip_speed', 'base_speed', 'w', 'tip_vx', 'tip_vy', 'tip_vz']
_PLACE = re.compile(r'@place\(([^)]*)\)')


def parse_place(frame_id):
    """'camera_upright@place(0,2.5,1.5,180)' -> (camera position, yaw_deg), or None."""
    m = _PLACE.search(frame_id or '')
    if not m:
        return None
    x, y, z, yaw = (float(v) for v in m.group(1).split(','))
    return np.array([x, y, z]), yaw


def blade_roll(d, s):
    """Roll (rad) of the spine s about the blade d, from 'up across the blade' (forward if the blade is vertical);
    returns (roll, that up vector)."""
    d = np.asarray(d, float) / max(np.linalg.norm(d), 1e-9)
    up = np.array([0, 0, 1.0]) - d[2] * d
    if np.linalg.norm(up) < 0.2:
        up = np.array([0, 1.0, 0]) - d[1] * d
    up /= np.linalg.norm(up)
    return math.atan2(np.cross(d, up) @ s, up @ s), up


def heading(yaw_deg):
    a = math.radians(yaw_deg)
    return np.array([-math.sin(a), math.cos(a), 0.0])        # +y rotated by yaw about z


class FencerFrame:
    def __init__(self, view='auto', running_n=200):
        assert view in ('auto', 'fpv', 'opponent')
        self.view_arg = view
        self.ref = None                 # reference hilt position in the stream's frame
        self.ref_axes = None            # fencer axes (rows: right, forward, up) from the Langort blade, if given
        self.roll_ref = None            # rad: the Langort spine's roll about the blade (removes the sword's tag twist)
        self.ref_view = None
        self.ref_source = None
        self.recent = deque(maxlen=running_n)

    # ---- view and axes
    def view_of(self, m):
        if self.view_arg != 'auto':
            return self.view_arg
        pl = parse_place(m['head'].get('frame_id'))
        if pl is None:
            return 'opponent'
        cam, _ = pl
        p1 = np.asarray(m['p1'], float)
        return 'fpv' if np.linalg.norm((p1 - cam)[:2]) < FPV_REACH else 'opponent'

    def camera(self, m):
        pl = parse_place(m['head'].get('frame_id'))
        return (pl[0], pl[1]) if pl else (np.zeros(3), 0.0)  # upright camera frame: camera at the origin, yaw 0

    def set_reference(self, hilts, view, dirs=None, spines=None):
        """The fencer's Langort hilt positions (stream frame) -> the session's origin. dirs: the Langort blade
        directions -> the fencer axes too: forward = the Langort blade, LEVEL by definition (a worn camera looks down
        at the hands, so its 'up' is tilted: a level Langort reads ~35 deg up; this removes that), up = the camera's
        up made perpendicular to it (assumes the camera is not rolled), right = forward x up."""
        self.ref = np.median(np.asarray(hilts, float), axis=0)
        self.ref_view = view
        self.ref_source = 'langort'
        self.ref_axes = None
        if dirs is not None and len(dirs) >= 3:
            f = np.median(np.asarray(dirs, float), axis=0)
            f[2] = f[2] if view == 'fpv' else 0.0     # opponent view: the static camera is level, keep gravity
            f /= max(np.linalg.norm(f), 1e-9)
            up = np.array([0, 0, 1.0]) - f[2] * f
            if np.linalg.norm(up) > 0.3:
                up /= np.linalg.norm(up)
                self.ref_axes = np.stack([np.cross(f, up), f, up])
        # Edge roll: each sword's cube is mounted at its own twist about the blade, so the measured spine of two
        # swords in the same guard differs by a constant rotation about the blade. In Langort the edge is held the
        # same way every time: its roll becomes zero, for every sword.
        self.roll_ref = None
        if dirs is not None and spines is not None and len(dirs) >= 3 and len(dirs) == len(spines):
            R = self.ref_axes if self.ref_axes is not None else np.eye(3)
            rolls = [blade_roll(R @ np.asarray(d, float), R @ np.asarray(s, float))[0] for d, s in zip(dirs, spines)]
            self.roll_ref = math.atan2(np.mean(np.sin(rolls)), np.mean(np.cos(rolls)))

    def axes_origin(self, m, view):
        cam, yaw = self.camera(m)
        if self.ref_axes is not None and self.ref is not None and self.ref_view == view:
            return self.ref_axes, self.ref, 'langort'
        if view == 'fpv':
            fwd = heading(yaw)
            if self.ref is not None and self.ref_view == 'fpv':
                origin, src = self.ref, 'langort'
            else:
                right = np.cross(fwd, [0, 0, 1.0])
                o = DEFAULT_FPV_OFFSET
                origin, src = cam + o[0] * right + o[1] * fwd + np.array([0, 0, o[2]]), 'head'
        else:
            if self.ref is not None and self.ref_view == 'opponent':
                origin, src = self.ref, 'langort'
            elif self.recent:
                origin, src = np.median(np.array(self.recent), axis=0), 'running'
            else:
                origin, src = np.asarray(m['p1'], float), 'none'
            f = cam - origin
            f[2] = 0.0
            n = np.linalg.norm(f)
            fwd = f / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])
        right = np.cross(fwd, [0, 0, 1.0])
        R = np.stack([right, fwd, [0, 0, 1.0]])               # rows: fencer axes in stream coordinates
        return R, origin, src

    # ---- features
    def observe(self, m):
        """Feed every message: keeps the running hilt median (opponent fallback reference)."""
        h = m['head']
        if h.get('valid') and (h.get('base_seen') or h.get('tip_seen')):
            self.recent.append(np.asarray(m['p1'], float))

    def features(self, m):
        """-> (view, ref_source, {feature: value}) in the fencer frame."""
        view = self.view_of(m)
        R, origin, src = self.axes_origin(m, view)
        p1, p2 = np.asarray(m['p1'], float), np.asarray(m['p2'], float)
        d = R @ (p2 - p1)
        n = np.linalg.norm(d)
        d = d / n if n > 1e-9 else np.array([0, 1.0, 0])
        elev = math.degrees(math.asin(max(-1.0, min(1.0, d[2]))))
        yaw = math.degrees(math.atan2(d[0], d[1]))            # 0 = straight forward, + = toward the fencer's right
        s = R @ np.asarray(m['head'].get('spine', [0, 0, 1]), float)
        if self.roll_ref is not None and src == 'langort':     # undo the sword's twist: Langort's edge roll = 0
            th = -self.roll_ref
            s = s * math.cos(th) + np.cross(d, s) * math.sin(th) + d * (d @ s) * (1 - math.cos(th))
        roll_r, up = blade_roll(d, s)
        roll = math.degrees(roll_r)                            # 0 = spine (back edge) up / as in Langort
        hilt = R @ (p1 - origin)
        tip = R @ (p2 - origin)
        wv = (m['head'].get('kf') or {}).get('w')
        f = {'elev_deg': elev, 'yaw_deg': yaw, 'roll_deg': roll,
             'hilt_x': hilt[0], 'hilt_y': hilt[1], 'hilt_z': hilt[2], 'tip_x': tip[0], 'tip_y': tip[1], 'tip_z': tip[2],
             'tip_speed': float(np.linalg.norm(m['v2'])), 'base_speed': float(np.linalg.norm(m['v1'])),
             'w': float(np.linalg.norm(wv)) if wv is not None else 0.0}
        tv = R @ np.asarray(m['v2'], float)
        f.update(tip_vx=tv[0], tip_vy=tv[1], tip_vz=tv[2], dir_x=d[0], dir_y=d[1], dir_z=d[2])
        sn = s - (s @ d) * d                                   # spine across the blade, unit
        sn = sn / np.linalg.norm(sn) if np.linalg.norm(sn) > 1e-6 else up
        f.update(spn_x=sn[0], spn_y=sn[1], spn_z=sn[2])
        return view, src, f


# ---- physical plausibility (catches mirrored single-cube poses)
# Langort is already arms-extended, so the hands (hilt) can't be much further forward than its reference hilt, and
# can't be further than arm's reach from it. A single small cube seen by one eye has a two-fold orientation
# ambiguity; when only the TIP cube is seen (blade pointing at the camera: Langort, Pflug, Ochs) the hilt is
# extrapolated along that orientation, and the mirrored solution puts it in front of the fencer, next to the lens.
MAX_HILT_FORWARD = 0.35     # m in front of the Langort hilt
MAX_HILT_REACH = 1.10       # m from the Langort hilt (Vom Tag above / behind the head is ~0.8 m)


def plausible(f, ref_source):
    """(ok, reason) for fencer-frame features f. Without a Langort reference nothing can be checked (ok)."""
    if ref_source != 'langort':
        return True, ''
    hilt = np.array([f['hilt_x'], f['hilt_y'], f['hilt_z']], float)
    if hilt[1] > MAX_HILT_FORWARD:
        return False, f'hilt {100 * hilt[1]:.0f} cm in front of Langort'
    if np.linalg.norm(hilt) > MAX_HILT_REACH:
        return False, f'hilt {100 * np.linalg.norm(hilt):.0f} cm from Langort'
    return True, ''


def plausible_row(row):
    """plausible() for a capture CSV row (f_* columns, strings)."""
    return plausible({k: float(row['f_' + k]) for k in ('hilt_x', 'hilt_y', 'hilt_z')}, row.get('ref_source'))
