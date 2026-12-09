#!/usr/bin/env python3
"""Cut & guard analysis of a single-camera sword video (e.g. iPhone footage).

    python analysis/sword_analysis.py recordings/iphone_20261128/IMG_7606.MOV \
        --calib calibration/iphone15pro_portrait.json [--sword sword_2]

Pipeline per clip
  1. track: every frame through the normal tracker (measured cube geometry, the clip's calibration, mono PnP +
     contour tracking + Kalman filter). Frame = upright CAMERA frame: x right, y forward (away from the camera),
     z up; the phone is assumed held upright and still-ish (handheld POV: angles are relative to the phone).
  2. analyse:
     blade direction u = (tip - base)/|tip - base|; elevation = asin(u_z), heading = atan2(u_x, u_y) (0 = straight
     ahead); tip speed |v2| from the Kalman filter.
     CUTS   = tip speed above 1.5 m/s (extended while above 0.6 m/s), 0.1-1.5 s long. Classified by the tip's path
              (start -> end displacement d): mostly down & centred = vertical (men / shomen); down & sideways =
              diagonal (kesa) L/R; sideways = horizontal (do / yoko) L/R; up = rising (kiriage); forward = thrust
              (tsuki). Left/right are as seen from the camera (= your left/right when the phone is at your chest).
     GUARDS = tip speed below 0.6 m/s for 0.4 s or more, classified by the median blade angle:
              elevation >= 55 deg: jodan (hands above the camera) or hasso (hands at/below it);
              20-55 deg: high chudan (seigan); -15..20 deg pointing forward: chudan; below -15 deg forward: gedan;
              blade pointing sideways/back: side guard (waki). These are heuristics on a phone-relative frame.
  3. visualise: <out>/<clip>_overlay.mp4 (sword line, tip trail, live label), <clip>_timeline.png,
     <clip>_trajectory.png, <clip>_events.json, <clip>_frames.csv
"""
import argparse
import csv
import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from shinai.camera import Calibration, Source  # noqa: E402
from shinai.model import Model  # noqa: E402
from shinai.tracker import T_UPRIGHT_CAM, Tracker  # noqa: E402

# reference categorical palette (fixed order; color follows the category, never its rank)
SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
CUT_TYPES = ['vertical (men)', 'diagonal (kesa) L', 'diagonal (kesa) R', 'horizontal (do) L', 'horizontal (do) R',
             'rising (kiriage)', 'thrust (tsuki)', 'withdraw (hiki)']
GUARD_TYPES = ['jodan', 'hasso', 'high chudan (seigan)', 'chudan', 'gedan', 'side (waki)']
CUT_COLOR = {c: SLOTS[i] for i, c in enumerate(CUT_TYPES)}
GUARD_COLOR = {g: SLOTS[i] for i, g in enumerate(GUARD_TYPES)}
HI, LO = 1.5, 0.6            # m/s: cut on / off thresholds
GUARD_MAX_SPEED, GUARD_MIN_S = 0.6, 0.4
# (prompt 257) another model file (e.g. shinai/config/shoto.json from calibration/auto_sword.py); the speed thresholds
# above are for a full sword (tip cube ~0.85 m from the hilt): a shorter one turns its tip cube slower for the same
# swing, so they scale with its length (set in main)
MODEL_PATH = None
REF_LENGTH = 0.85
# 'pov': the camera is held at the fencer's chest looking forward (iPhone clips); 'facing': the camera faces the fencer
# (a webcam on the desk): the fencer's forward is TOWARD the camera and their right is the camera's left, so the cut /
# guard rules run on positions turned 180 deg about the vertical (the drawn overlay keeps the camera frame)
VIEW = 'pov'
CUT_MIN_PATH = 0.15           # m: the tip's path in a cut (scaled with the sword's length like the speeds)


def track(video, calib, sword_name, q, kalman=True, contours=True, shaft_lines=False, rigid=False, blur=False,
          exposure_ms=None, noise='adaptive', roi=False, continuity=True):
    model = Model(MODEL_PATH) if MODEL_PATH else Model()
    cal = Calibration(calib)
    tr = Tracker(model, cal, world='camera', q=q, use_kalman=kalman, contours=contours, shaft_lines=shaft_lines, rigid=rigid,
                 blur=blur, exposure_ms=exposure_ms, noise=noise, roi=roi, continuity=continuity)
    rows, points, lines = [], [], []

    def cb(msgs):
        m = next(x for x in msgs if x['head']['sword'] == sword_name)
        rows.append(m)
        points.append(tr.last_points)
        lines.append([(c, p.tolist()) for c, p in tr.last_lines])
    n = tr.run(Source(f'video:{video}'), callback=cb)
    return rows, cal, n, points, lines


GAP_SOURCES = ('predicted', 'ghost', 'lost')


def _slerp(a, b, s):
    """Unit vectors a -> b, fraction s, along the great circle."""
    w = math.acos(max(-1.0, min(1.0, float(a @ b))))
    if w < 1e-6:
        return a
    return (math.sin((1 - s) * w) * a + math.sin(s * w) * b) / math.sin(w)


def inbetween(rows, max_gap=0.5):
    """(prompt 265) Fill tracking gaps of at most max_gap seconds between two measured frames: the hilt moves on a
    straight line and the blade turns on the shortest arc (slerp) from the pose before to the pose after, instead
    of the filter's prediction (which coasts on the last velocity and overshoots) or nothing. Speeds in and around
    the gap are re-derived from the filled positions. Source 'slerp'. Returns the number of frames filled."""
    meas = [k for k, r in enumerate(rows) if r['head']['valid'] and r['head']['source'] not in GAP_SOURCES]
    filled = 0
    for i, j in zip(meas, meas[1:]):
        if j - i < 2:
            continue
        ti, tj = rows[i]['head']['t'], rows[j]['head']['t']
        if tj - ti > max_gap:
            continue
        a1, a2 = np.array(rows[i]['p1'], float), np.array(rows[i]['p2'], float)
        b1, b2 = np.array(rows[j]['p1'], float), np.array(rows[j]['p2'], float)
        La, Lb = np.linalg.norm(a2 - a1), np.linalg.norm(b2 - b1)
        if La < 1e-6 or Lb < 1e-6:
            continue
        ua, ub = (a2 - a1) / La, (b2 - b1) / Lb
        for k in range(i + 1, j):
            r = rows[k] = dict(rows[k], head=dict(rows[k]['head']))
            sf = (r['head']['t'] - ti) / (tj - ti)
            h1 = a1 + sf * (b1 - a1)
            r['p1'] = h1.tolist()
            r['p2'] = (h1 + _slerp(ua, ub, sf) * (La + sf * (Lb - La))).tolist()
            r['head']['valid'] = True
            r['head']['source'] = 'slerp'
            filled += 1
        for k in range(max(i, 1), min(j + 1, len(rows) - 1)):       # velocities from the filled path
            if k == i or k == j:
                continue
            dt = rows[k + 1]['head']['t'] - rows[k - 1]['head']['t']
            if dt > 0:
                for key, pk in (('v1', 'p1'), ('v2', 'p2')):
                    rows[k][key] = ((np.array(rows[k + 1][pk]) - np.array(rows[k - 1][pk])) / dt).tolist()
    return filled


def render_slowmo_mujoco(video, out_path, rows, points, A, events, cal, slow=0.25, height=960):
    """Side-by-side slow-motion video: camera footage (sword line + tip trail + label) | MuJoCo from the camera's
    own pose and field of view (should mirror the footage) | MuJoCo orbit view. Played back at `slow` x speed."""
    from shinai.record_all import _MjOffscreen
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = cal.size[0]
    view_w = int(round(height * W / H / 2) * 2)
    fovy = float(np.degrees(2 * np.arctan(H / (2 * cal.K[0][1, 1]))))
    mj = _MjOffscreen(Model(MODEL_PATH) if MODEL_PATH else Model(), 2 * view_w, height, fovy_deg=fovy)
    label_at = {k: ev for ev in events for k in range(ev['start_frame'], ev['end_frame'] + 1)}
    Ti = np.linalg.inv(T_UPRIGHT_CAM)
    K, D = cal.K[0], cal.D[0]
    writer, trail, k = None, [], -1
    while True:
        ok, img = cap.read()
        if not ok or k + 1 >= len(rows):
            break
        k += 1
        r = rows[k]
        if A['valid'][k]:
            pc = (Ti[:3, :3] @ np.array([r['p1'], r['p2']]).T).T + Ti[:3, 3]
            if np.all(pc[:, 2] > 0.05):
                px = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
                trail.append((k, px[1]))
                cv2.line(img, tuple(px[0].astype(int)), tuple(px[1].astype(int)), (255, 140, 40), 5)
                cv2.circle(img, tuple(px[1].astype(int)), 10, (40, 40, 230), -1)
        trail = [(kk, p) for kk, p in trail if k - kk < 20]
        for (k0, a), (k1, b) in zip(trail, trail[1:]):
            if k1 - k0 <= 2:
                cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (40, 40, 230), 3)
        sim = mj.render([r], points[k] or {'T_world_cam1': T_UPRIGHT_CAM.tolist(), 'frame_id': 'camera_upright'})
        gi = mj.ghost_info.get(r['head']['sword'])
        if gi is not None:                                    # ghost: dashed pale-blue blade + predicted tip path
            g1, g2, age, path, _ = gi
            pc = (Ti[:3, :3] @ np.array([g1, g2] + [q2 for _, q2 in path]).T).T + Ti[:3, 3]
            if np.all(pc[:, 2] > 0.05):
                px = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2).astype(int)
                for u in np.linspace(0, 1, 12)[::2]:
                    a_, b_ = px[0] + (px[1] - px[0]) * u, px[0] + (px[1] - px[0]) * min(u + 1 / 11, 1)
                    cv2.line(img, tuple(a_.astype(int)), tuple(b_.astype(int)), (255, 215, 170), 4)
                for q in px[2:]:
                    cv2.circle(img, tuple(q), 5, (255, 215, 170), -1)
                cv2.putText(img, f'GHOST {age:.2f}s', tuple(px[1] + [12, -12]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 215, 170), 2)
        cam = cv2.resize(img, (view_w, height), interpolation=cv2.INTER_AREA)
        frame = np.hstack([cam, sim])
        bar = np.zeros((70, frame.shape[1], 3), np.uint8)
        ev = label_at.get(k)
        txt = (f"CUT  {ev['type']}  peak {ev['peak_tip_speed_mps']} m/s" if ev and ev['kind'] == 'cut' else
               f"GUARD  {ev['type']}  blade {ev['elevation_deg']:+.0f} deg" if ev else
               (('GHOST (Kalman prediction)' if gi is not None else 'not tracked') if not A['valid'][k] else f"tip {A['speed'][k]:.1f} m/s  blade {A['elev'][k]:+.0f} deg"))
        cv2.putText(bar, f"{os.path.basename(video)}  t {A['t'][k]:6.2f} s  ({slow:g}x speed)   {txt}   [{r['head']['source']}]",
                    (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        frame = np.vstack([bar, frame])
        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps * slow, frame.shape[1::-1])
        writer.write(frame)
    if writer:
        writer.release()


def blade_angles(p1, p2):
    u = p2 - p1
    L = np.linalg.norm(u, axis=1, keepdims=True)
    u = u / np.maximum(L, 1e-9)
    elev = np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))
    head = np.degrees(np.arctan2(u[:, 0], u[:, 1]))
    return u, elev, head


def segments(mask, min_len):
    out, start = [], None
    for k, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = k
        elif not v and start is not None:
            if k - start >= min_len:
                out.append((start, k - 1))
            start = None
    return out


def classify_cut(d):
    n = np.linalg.norm(d)
    if n < CUT_MIN_PATH:
        return None                                      # too small to be a cut
    dx, dy, dz = d / n
    if dz < -0.6:
        if abs(dx) < 0.35:
            return 'vertical (men)'
        return 'diagonal (kesa) ' + ('R' if dx > 0 else 'L')
    if dz > 0.6:
        return 'rising (kiriage)'
    if abs(dx) >= abs(dy):
        return 'horizontal (do) ' + ('R' if dx > 0 else 'L')
    return 'thrust (tsuki)' if dy > 0 else 'withdraw (hiki)'


def classify_guard(elev, head, p1z, uy):
    if elev >= 55:
        return 'jodan' if p1z > 0.10 else 'hasso'
    if elev >= 20:
        return 'high chudan (seigan)'
    if uy < 0.3:
        return 'side (waki)'
    if elev >= -15:
        return 'chudan'
    return 'gedan'


def analyse(rows, fps):
    t = np.array([r['head']['t'] for r in rows])
    t = t - t[0]
    valid = np.array([r['head']['valid'] for r in rows])
    p1 = np.array([r['p1'] for r in rows])
    p2 = np.array([r['p2'] for r in rows])
    v2 = np.array([r['v2'] for r in rows])
    speed = np.linalg.norm(v2, axis=1)
    speed[~valid] = np.nan
    sm = speed.copy()                                    # light median smoothing (5 frames)
    for k in range(len(sm)):
        w = speed[max(0, k - 2):k + 3]
        w = w[~np.isnan(w)]
        sm[k] = np.median(w) if len(w) else np.nan
    if VIEW == 'facing':                                 # into the fencer's own frame (see VIEW)
        F = np.array([-1.0, -1.0, 1.0])
        p1, p2, v2 = p1 * F, p2 * F, v2 * F
    u, elev, head = blade_angles(p1, p2)
    elev[~valid] = np.nan
    head[~valid] = np.nan
    events = []
    # cuts: above HI, grown while above LO
    hi = np.nan_to_num(sm) > HI
    for a, b in segments(hi, 2):
        while a > 0 and np.nan_to_num(sm[a - 1]) > LO:
            a -= 1
        while b < len(sm) - 1 and np.nan_to_num(sm[b + 1]) > LO:
            b += 1
        if events and events[-1]['kind'] == 'cut' and a <= events[-1]['end_frame']:
            continue
        dur = t[b] - t[a]
        if not (0.1 <= dur <= 1.5):
            continue
        tracked = valid[a:b + 1]
        gaps = [y - x + 1 for x, y in segments(~tracked, 1)]
        if tracked.mean() < 0.75 or (gaps and max(gaps) > 3):
            continue                                     # mostly untracked (motion blur): a jump, not a measured cut
        d = p2[b] - p2[a]
        peak = float(np.nanmax(sm[a:b + 1]))
        if peak > 4 * np.linalg.norm(d) / max(dur, 1e-3) + 2:
            continue                                     # speed spike unrelated to how far the tip moved: track reset
        ctype = classify_cut(d)
        if ctype is None:
            continue
        events.append({'kind': 'cut', 'type': ctype, 'start_frame': int(a), 'end_frame': int(b),
                       'start_s': round(float(t[a]), 3), 'end_s': round(float(t[b]), 3), 'duration_s': round(float(dur), 3),
                       'peak_tip_speed_mps': round(float(np.nanmax(sm[a:b + 1])), 2),
                       'tip_path_m': [round(float(v), 3) for v in d],
                       'elevation_start_deg': round(float(elev[a]), 1) if not np.isnan(elev[a]) else None,
                       'elevation_end_deg': round(float(elev[b]), 1) if not np.isnan(elev[b]) else None,
                       'tracked_fraction': round(float(valid[a:b + 1].mean()), 2)})
    # guards: still & tracked
    still = valid & (np.nan_to_num(sm, nan=9) < GUARD_MAX_SPEED)
    for a, b in segments(still, int(GUARD_MIN_S * fps)):
        e, hd = float(np.nanmedian(elev[a:b + 1])), float(np.nanmedian(head[a:b + 1]))
        g = classify_guard(e, hd, float(np.median(p1[a:b + 1, 2])), float(np.median(u[a:b + 1, 1])))
        events.append({'kind': 'guard', 'type': g, 'start_frame': int(a), 'end_frame': int(b),
                       'start_s': round(float(t[a]), 3), 'end_s': round(float(t[b]), 3), 'duration_s': round(float(t[b] - t[a]), 3),
                       'elevation_deg': round(e, 1), 'heading_deg': round(hd, 1),
                       'base_height_vs_camera_m': round(float(np.median(p1[a:b + 1, 2])), 3)})
    events.sort(key=lambda ev: ev['start_frame'])
    if VIEW == 'facing':                                 # the drawn overlay / plots stay in the camera frame
        p1, p2 = p1 * F, p2 * F
    return {'t': t, 'valid': valid, 'p1': p1, 'p2': p2, 'speed': sm, 'elev': elev, 'head': head}, events


def plot_timeline(path, A, events, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = A['t']
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True, gridspec_kw={'hspace': 0.12})
    for ax in (ax1, ax2):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e6e6e6', linewidth=0.8)
        ax.set_axisbelow(True)
    used_c, used_g = [], []
    for ev in events:
        if ev['kind'] == 'cut':
            ax1.axvspan(ev['start_s'], ev['end_s'], color=CUT_COLOR[ev['type']], alpha=0.28, linewidth=0)
            used_c.append(ev['type'])
        else:
            ax2.axvspan(ev['start_s'], ev['end_s'], color=GUARD_COLOR[ev['type']], alpha=0.22, linewidth=0)
            used_g.append(ev['type'])
    ax1.plot(t, A['speed'], color='#191919', linewidth=1.5)
    ax1.axhline(HI, color='#999999', linewidth=0.8, linestyle=(0, (3, 3)))
    ax1.text(t[-1], HI, f' cut threshold {HI} m/s', va='bottom', ha='right', fontsize=8, color='#666666')
    ax1.set_ylabel('tip speed (m/s)')
    ax1.set_title(title, loc='left', fontsize=12, color='#191919')
    ax2.plot(t, A['elev'], color='#191919', linewidth=1.5)
    ax2.axhline(0, color='#bbbbbb', linewidth=0.8)
    ax2.set_ylabel('blade elevation (deg)\n+ = tip up')
    ax2.set_xlabel('time (s)')
    ax2.set_ylim(-90, 90)
    from matplotlib.patches import Patch
    hc = [Patch(color=CUT_COLOR[c], alpha=0.5, label=c) for c in CUT_TYPES if c in used_c]
    hg = [Patch(color=GUARD_COLOR[g], alpha=0.45, label=g) for g in GUARD_TYPES if g in used_g]
    if hc:
        ax1.legend(handles=hc, title='cuts', fontsize=8, title_fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    if hg:
        ax2.legend(handles=hg, title='guards', fontsize=8, title_fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    untracked = ~A['valid']
    for a, b in segments(untracked, 3):
        ax2.axvspan(t[a], t[b], ymin=0, ymax=0.04, color='#999999', linewidth=0)
    ax2.text(0, -86, 'grey ticks = sword not tracked', fontsize=7, color='#666666')
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_trajectory(path, A, events, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p2, valid = A['p2'], A['valid']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    views = (('front view (as the camera sees it)', 0, 2, 'x: right (m)'), ('side view', 1, 2, 'y: forward from camera (m)'))
    for ax, (name, i, j, xl) in zip(axes, views):
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_aspect('equal', adjustable='datalim')
        ax.plot(np.where(valid, p2[:, i], np.nan), np.where(valid, p2[:, j], np.nan), color='#cccccc', linewidth=1)
        used = []
        for ev in events:
            a, b = ev['start_frame'], ev['end_frame'] + 1
            if ev['kind'] == 'cut':
                ax.plot(p2[a:b, i], p2[a:b, j], color=CUT_COLOR[ev['type']], linewidth=2.2, solid_capstyle='round',
                        label=ev['type'] if ev['type'] not in used else None)
                ax.annotate('', xy=(p2[b - 1, i], p2[b - 1, j]), xytext=(p2[max(a, b - 3), i], p2[max(a, b - 3), j]),
                            arrowprops=dict(arrowstyle='->', color=CUT_COLOR[ev['type']], lw=1.6))
                used.append(ev['type'])
            else:
                m = slice(a, b)
                ax.scatter([np.median(p2[m, i])], [np.median(p2[m, j])], s=70, marker='o', color=GUARD_COLOR[ev['type']],
                           edgecolor='white', linewidth=2, zorder=5, label=ev['type'] if ev['type'] not in used else None)
                used.append(ev['type'])
        ax.scatter([0], [0], marker='s', s=40, color='#191919', zorder=6)
        ax.annotate('camera', (0, 0), xytext=(6, -12), textcoords='offset points', fontsize=8, color='#666666')
        ax.set_xlabel(xl)
        ax.set_ylabel('z: up (m)')
        ax.set_title(name, loc='left', fontsize=10, color='#191919')
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    seen = dict(zip(l + l2, h + h2))
    fig.legend(seen.values(), seen.keys(), loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=min(5, len(seen)),
               frameon=False, fontsize=8)
    fig.suptitle(title + ' - tip path: lines = cuts (arrow = direction), dots = guards', x=0.01, ha='left', fontsize=12)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def render_overlay(video, out_path, rows, A, events, cal, scale=0.5):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    Ti = np.linalg.inv(T_UPRIGHT_CAM)                  # upright camera frame -> OpenCV camera frame
    K, D = cal.K[0], cal.D[0]
    label_at = {}
    for ev in events:
        for k in range(ev['start_frame'], ev['end_frame'] + 1):
            label_at[k] = ev
    trail = []
    writer = None
    k = -1
    while True:
        ok, img = cap.read()
        if not ok or k + 1 >= len(rows):
            break
        k += 1
        if A['valid'][k]:
            pts = np.array([rows[k]['p1'], rows[k]['p2']])
            pc = (Ti[:3, :3] @ pts.T).T + Ti[:3, 3]
            if np.all(pc[:, 2] > 0.05):
                px = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
                trail.append((k, px[1]))
                cv2.line(img, tuple(px[0].astype(int)), tuple(px[1].astype(int)), (255, 140, 40), 5)
                cv2.circle(img, tuple(px[0].astype(int)), 10, (255, 140, 40), -1)
                cv2.circle(img, tuple(px[1].astype(int)), 10, (40, 40, 230), -1)
        trail = [(kk, p) for kk, p in trail if k - kk < 20]
        for (k0, a), (k1, b) in zip(trail, trail[1:]):
            if k1 - k0 <= 2:
                cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (40, 40, 230), 3)
        ev = label_at.get(k)
        bar = np.zeros((90, img.shape[1], 3), np.uint8)
        if ev:
            col = tuple(int(ev_c[i:i + 2], 16) for ev_c in [(CUT_COLOR if ev['kind'] == 'cut' else GUARD_COLOR)[ev['type']].lstrip('#')] for i in (4, 2, 0))
            cv2.rectangle(bar, (0, 0), (18, 90), col, -1)
            txt = (f"CUT  {ev['type']}   peak {ev['peak_tip_speed_mps']} m/s" if ev['kind'] == 'cut'
                   else f"GUARD  {ev['type']}   blade {ev['elevation_deg']:+.0f} deg")
            cv2.putText(bar, txt, (30, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 3)
        else:
            s = A['speed'][k]
            cv2.putText(bar, 'not tracked' if not A['valid'][k] else f'tip {s:.1f} m/s   blade {A["elev"][k]:+.0f} deg',
                        (30, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (200, 200, 200), 2)
        frame = np.vstack([bar, img])
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, frame.shape[1::-1])
        writer.write(frame)
    if writer:
        writer.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='+')
    ap.add_argument('--calib', required=True, help='single-camera calibration json (e.g. calibration/iphone15pro_portrait.json)')
    ap.add_argument('--sword', default='sword_2')
    ap.add_argument('--view', choices=['pov', 'facing'], default='pov',
                    help='pov: camera at the chest looking forward (default); facing: the camera faces the fencer (desk webcam)')
    ap.add_argument('--model', help='model file (default shinai/config/swords.json), e.g. shinai/config/shoto.json')
    ap.add_argument('--q', type=float, default=200.0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'analysis', 'out'))
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--slowmo', type=float, nargs='?', const=0.25, default=None, metavar='SPEED',
                    help='also write <clip>_slowmo_mujoco.mp4: footage | MuJoCo (camera view) | MuJoCo (orbit), at SPEED x (default 0.25)')
    ap.add_argument('--no-kalman', action='store_true', help='toggle off Kalman fusion (raw per-frame poses)')
    ap.add_argument('--no-contours', action='store_true', help='toggle off box-contour tracking')
    ap.add_argument('--shaft-lines', action='store_true', help='toggle on shaft-line RANSAC tracking')
    ap.add_argument('--rigid', action='store_true', help='rigid-body Kalman filter (pose + twist) instead of two point filters')
    ap.add_argument('--blur', action='store_true', help='motion blur -> velocity (needs --rigid)')
    ap.add_argument('--roi', action='store_true', help='ROI upscaled re-detection of undecoded cubes')
    ap.add_argument('--exposure-ms', type=float, help='exposure for --blur (default: learnt)')
    ap.add_argument('--max-inbetween', type=float, default=0.5, metavar='S',
                    help='fill tracking gaps up to S seconds by interpolating hilt + slerping the blade (0 = off)')
    ap.add_argument('--no-continuity', action='store_true',
                    help='toggle off the flip fix: one camera, a fit as good as the best -> keep the pose nearest the last')
    ap.add_argument('--fixed-noise', action='store_true', help='fixed per-mode noise instead of adaptive confidences')
    a = ap.parse_args()
    global MODEL_PATH, HI, LO, GUARD_MAX_SPEED, VIEW, CUT_MIN_PATH
    MODEL_PATH, VIEW = a.model, a.view
    from shinai.model import Model as _M
    sw = next(x for x in (_M(a.model) if a.model else _M()).swords if x.name == a.sword)
    k = min(1.0, sw.length / REF_LENGTH)
    if k < 1.0:
        HI, LO, GUARD_MAX_SPEED = HI * k, LO * k, GUARD_MAX_SPEED * k
        # a cut still moves the tip at least 10 cm (prompt 263: at 0.15 x 0.32 = 5 cm, slow 5-8 cm drifts of the
        # shoto counted as withdraw / thrust cuts)
        CUT_MIN_PATH = max(0.10, CUT_MIN_PATH * k)
        print(f'{a.sword}: {sw.length:.3f} m -> speed thresholds x{k:.2f}: cut > {HI:.2f} m/s, guard < {GUARD_MAX_SPEED:.2f} m/s')
    os.makedirs(a.out, exist_ok=True)
    summary = []
    for video in a.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        rows, cal, n, points, lines = track(video, a.calib, a.sword, a.q, kalman=not a.no_kalman,
                                            contours=not a.no_contours, shaft_lines=a.shaft_lines, rigid=a.rigid,
                                            blur=a.blur, exposure_ms=a.exposure_ms, noise='fixed' if a.fixed_noise else 'adaptive',
                                            roi=a.roi, continuity=not a.no_continuity)
        fps = Source(f'video:{video}')._caps[0].get(cv2.CAP_PROP_FPS) or 30
        n_slerp = inbetween(rows, a.max_inbetween) if a.max_inbetween > 0 else 0
        A, events = analyse(rows, fps)
        base = os.path.join(a.out, name)
        with open(base + '_events.json', 'w') as fh:
            json.dump({'video': video, 'calibration': a.calib, 'sword': a.sword, 'frames': n,
                       'tracked_fraction': round(float(A['valid'].mean()), 3), 'events': events}, fh, indent=1)
        with open(base + '_frames.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['frame', 't', 'valid', 'source', 'p1_x', 'p1_y', 'p1_z', 'p2_x', 'p2_y', 'p2_z', 'tip_speed', 'elevation_deg', 'heading_deg'])
            for k, r in enumerate(rows):
                w.writerow([k, round(float(A['t'][k]), 4), int(A['valid'][k]), r['head']['source'], *r['p1'], *r['p2'],
                            round(float(A['speed'][k]), 3) if not np.isnan(A['speed'][k]) else '',
                            round(float(A['elev'][k]), 1) if not np.isnan(A['elev'][k]) else '',
                            round(float(A['head'][k]), 1) if not np.isnan(A['head'][k]) else ''])
        title = f'{name} ({a.sword}): {100 * A["valid"].mean():.0f}% of frames tracked'
        plot_timeline(base + '_timeline.png', A, events, title)
        plot_trajectory(base + '_trajectory.png', A, events, name)
        if not a.no_video:
            render_overlay(video, base + '_overlay.mp4', rows, A, events, cal)
        if a.slowmo is not None:
            render_slowmo_mujoco(video, base + '_slowmo_mujoco.mp4', rows, points, A, events, cal, slow=a.slowmo)
        cuts = [e for e in events if e['kind'] == 'cut']
        guards = [e for e in events if e['kind'] == 'guard']
        from collections import Counter
        src = Counter(r['head']['source'] for r in rows)
        print(f'{name}: {n} frames, tracked {100 * A["valid"].mean():.0f}%, {len(cuts)} cuts, {len(guards)} guards  '
              f'(sources: {dict(src.most_common(7))}; {n_slerp} gap frames slerped)')
        for e in events:
            if e['kind'] == 'cut':
                print(f"   {e['start_s']:6.2f}-{e['end_s']:6.2f}s  CUT   {e['type']:20s} peak {e['peak_tip_speed_mps']:4.1f} m/s  "
                      f"tip path {e['tip_path_m']}  tracked {int(100 * e['tracked_fraction'])}%")
            else:
                print(f"   {e['start_s']:6.2f}-{e['end_s']:6.2f}s  GUARD {e['type']:20s} blade {e['elevation_deg']:+5.1f} deg  heading {e['heading_deg']:+5.0f}")
        summary.append({'clip': name, 'tracked_fraction': round(float(A['valid'].mean()), 3), 'cuts': len(cuts), 'guards': len(guards)})
    with open(os.path.join(a.out, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)


if __name__ == '__main__':
    main()
