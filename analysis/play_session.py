#!/usr/bin/env python3
"""Offline analysis of an uploaded play-sandbox session (/play-sandbox): its camera feed, re-detected and calibrated.

    python analysis/play_session.py <session_id> [--sessions data/game/sessions] [--max-views 80]
    python analysis/play_session.py --all            every session with a feed that has no analysis yet

The browser tracks the tag with a GUESSED camera: a field-of-view slider (mono) or the stereo file scaled to the
stream. Using the uploaded feed (feed.webm), this script does five things.

1. RE-DETECT the session's tag in every feed frame with Python OpenCV (each eye of a side-by-side stream).
2. ALIGN the feed to the browser's frames. The feed starts at meta.video.start_t of session time (approximately);
   the offset is refined by sliding the feed's tag-centre track over the browser's recorded corners (grid search,
   +-1 s), against the browser's processing clock (t) and its frames' capture clock (mt); the clock and offset with
   the smallest median pixel distance win.
3. CALIBRATE each eye from the tag views (Zhang's method on the 4 corners of the one known square, up to --max-views
   frames spread over the session; k3 and tangential distortion fixed). Reported:
   - fx, fy, cx, cy, k1, k2 and the RMS;
   - the horizontal field of view to type into /play-sandbox;
   - the views' tilt spread (a weak fit when the tag was barely turned).
   A side-by-side stereo stream also gets R, T from the views both eyes saw (stereoCalibrate, intrinsics fixed),
   compared with the calibration file.
4. RE-SOLVE every pose with the fitted camera (solvePnP IPPE_SQUARE) and compare with the browser's poses. A wrong
   field of view scales every depth by the same factor, which is reported as depth_scale.
5. Write to <session>/analysis/:
   - analysis.json;
   - calib_eye0.json (+ calib_eye1.json, stereo.json for stereo);
   - poses_offline.csv;
   - review.jpg (frames with the detections and the fitted axes).
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSIONS = os.path.join(ROOT, 'data', 'game', 'sessions')


def load(sdir):
    s = json.load(open(os.path.join(sdir, 'session.json')))
    v = json.load(open(os.path.join(sdir, 'video.json'))) if os.path.exists(os.path.join(sdir, 'video.json')) else None
    return s, v


def parse_ids(txt, fallback=None):
    """'0' | '100-106' | '3,5,9' | 'any' -> set of ids (None = any)."""
    txt = str(txt if txt is not None else (fallback if fallback is not None else '')).strip().lower()
    if not txt or txt in ('any', '*', 'none'):
        return None
    out = set()
    for part in txt.replace(' ', ',').split(','):
        if not part:
            continue
        a, _, b = part.partition('-')
        if a.isdigit():
            lo, hi = int(a), int(b) if b.isdigit() else int(a)
            out.update(range(min(lo, hi), max(lo, hi) + 1))
    return out or None


def frame_markers(px_eye):
    """A browser frame's corners for one eye -> {id: (4,2)}: the plate format [{id, c}] or the old single-tag list."""
    if not px_eye:
        return {}
    if isinstance(px_eye[0], dict):
        return {int(m['id']): np.array(m['c'], float) for m in px_eye}
    return {-1: np.array(px_eye, float)}


def obj_points(size_m):
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)


def detect_feed(path, dict_name, ids, sbs):
    """-> list of {k, ft (s, feed time), eyes: [{id: corners (4,2)}, ...]}, frame size per eye, sample frames."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)), _subpix())
    cap = cv2.VideoCapture(path)
    out, k, size, samples = [], 0, None, {}
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        ft = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        halves = [g[:, :g.shape[1] // 2], g[:, g.shape[1] // 2:]] if sbs else [g]
        size = (halves[0].shape[1], halves[0].shape[0])
        eyes = []
        for hlf in halves:
            c, found, _ = det.detectMarkers(hlf)
            eyes.append({} if found is None else {int(i): cc.reshape(4, 2) for cc, i in zip(c, found.ravel())
                                                  if ids is None or int(i) in ids})
        out.append({'k': k, 'ft': ft, 'eyes': eyes})
        if eyes[0] and len(samples) < 400:
            samples[k] = fr
        k += 1
    cap.release()
    fts = np.array([o['ft'] for o in out])
    if len(fts) > 2 and (np.all(fts == 0) or np.any(np.diff(fts) < 0)):
        for o in out:
            o['ft'] = None
    return out, size, samples


def _subpix():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return p


def align(feed, frames, start_t, key='t'):
    """Offset (s) such that feed time + offset = the browser frame's clock `key` ('t' = when the browser processed
    the frame, 'mt' = the frame's capture (media) time, free of processing delay). The tag seen most often by both
    is tracked; grid search +-1 s around the starting guess for the smallest median distance between its centres."""
    bm = [(f[key], frame_markers(f['px'][0])) for f in frames if f.get('px') and f['px'][0] and f.get(key) is not None]
    counts = {}
    for _, m in bm:
        for i in m:
            counts[i] = counts.get(i, 0) + 1
    if not counts:
        return None, None
    tid = max(counts, key=counts.get)
    fr = [(t, m[tid]) for t, m in bm if tid in m]
    bt = np.array([t for t, _ in fr])
    bc = np.array([c.mean(0) for _, c in fr])
    pick = (lambda e: next(iter(e.values())) if e else None) if tid == -1 else (lambda e: e.get(tid))
    fd = [(o['ft'], pick(o['eyes'][0]).mean(0)) for o in feed if pick(o['eyes'][0]) is not None and o['ft'] is not None]
    if len(bt) < 5 or len(fd) < 5:
        return None, None
    ft = np.array([a for a, _ in fd])
    fc = np.array([b for _, b in fd])
    guess = start_t if key == 't' else start_t + float(np.median([f['mt'] - f['t'] for f in frames
                                                                 if f.get('mt') is not None]))
    best = (np.inf, guess)
    for off in np.arange(guess - 1.0, guess + 1.0, 0.004):
        st = ft + off
        j = np.clip(np.searchsorted(bt, st), 1, len(bt) - 1)
        jj = np.where(np.abs(bt[j - 1] - st) < np.abs(bt[j] - st), j - 1, j)
        ok = np.abs(bt[jj] - st) < 0.02
        if ok.sum() < 5:
            continue
        e = np.median(np.linalg.norm(bc[jj[ok]] - fc[ok], axis=1))
        if e < best[0]:
            best = (e, off)
    return float(best[1]), (None if not np.isfinite(best[0]) else float(best[0]))


def pick_views(views, n):
    if len(views) <= n:
        return views
    idx = np.linspace(0, len(views) - 1, n).round().astype(int)
    return [views[i] for i in idx]


def coverage(views, size, nx=6, ny=4):
    """Share of a 6 x 4 grid of image cells that some tag corner fell in."""
    hit = set()
    for v in views:
        for x, y in v:
            hit.add((min(nx - 1, max(0, int(x / size[0] * nx))), min(ny - 1, max(0, int(y / size[1] * ny)))))
    return len(hit) / (nx * ny)


FULL_MODEL_COVERAGE = 0.6


def calibrate(views, size, K0, size_m, full=None):
    """views: list of corners (4,2), each a planar view of the one known square (Zhang). With corners in less than
    FULL_MODEL_COVERAGE of the image the principal point and the skew-free aspect cannot be pinned down (a tag held in
    the middle of the frame): then the principal point stays at the image centre, fx = fy, and only f, k1, k2 are
    fitted. k3 and tangential distortion are always fixed."""
    obj = obj_points(size_m)
    cov = coverage(views, size)
    full = cov >= FULL_MODEL_COVERAGE if full is None else full
    K0 = K0.copy()
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    if not full:
        K0[0, 2], K0[1, 2] = size[0] / 2, size[1] / 2
        K0[1, 1] = K0[0, 0]
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
    rms, K, D, rv, tv = cv2.calibrateCamera([obj] * len(views), [v.astype(np.float32) for v in views], size,
                                            K0, np.zeros(5), flags=flags)
    normals = [cv2.Rodrigues(r)[0][:, 2] for r in rv]
    tilt = [math.degrees(math.acos(min(1.0, abs(n[2])))) for n in normals]
    fov = 2 * math.degrees(math.atan(size[0] / 2 / K[0, 0]))
    return {'rms_px': round(float(rms), 3), 'K': np.round(K, 3).tolist(), 'dist': np.round(D.ravel(), 5).tolist(),
            'fx': round(float(K[0, 0]), 2), 'fy': round(float(K[1, 1]), 2), 'cx': round(float(K[0, 2]), 2),
            'cy': round(float(K[1, 2]), 2), 'hfov_deg': round(fov, 2), 'views': len(views),
            'model': 'full (f_x, f_y, c_x, c_y, k1, k2)' if full else 'constrained (f, k1, k2; centre fixed, fx = fy)',
            'image_coverage': round(cov, 2),
            'tilt_deg_p10_p90': [round(float(np.percentile(tilt, 10)), 1), round(float(np.percentile(tilt, 90)), 1)],
            'weak': bool(np.percentile(tilt, 90) < 20 or len(views) < 15), 'image_size': list(size)}


UNIT = np.array([[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]])


def plate_layout(feed, ref, eye=0, iters=4, min_tags=4):
    """The plate's tags as flat 2-D squares in units of the tag side, reference tag = the unit square at the origin.
    Camera-free: each frame's homography (plate plane -> image) is fitted to the tags already placed, the other tags'
    corners are mapped back through it, and the median over frames is kept; repeated so later tags anchor on more."""
    frames = [o['eyes'][eye] for o in feed if ref in o['eyes'][eye] and len(o['eyes'][eye]) >= min_tags]
    if len(frames) < 10:
        return None
    lay = {ref: UNIT.copy()}
    for _ in range(iters):
        acc = {}
        for fr in frames:
            known = [i for i in fr if i in lay]
            src = np.concatenate([lay[i] for i in known]).astype(np.float32)
            dst = np.concatenate([fr[i] for i in known]).astype(np.float32)
            H, _ = cv2.findHomography(src, dst, 0)
            if H is None:
                continue
            Hi = np.linalg.inv(H)
            for i, c in fr.items():
                if i == ref:
                    continue
                q = cv2.perspectiveTransform(c.reshape(-1, 1, 2).astype(np.float64), Hi).reshape(4, 2)
                acc.setdefault(i, []).append(q)
        for i, qs in acc.items():
            if len(qs) >= 5:
                lay[i] = np.median(np.array(qs), axis=0)
    return lay


def plate_views(feed, lay, size_m, eye=0, min_tags=3):
    """Every frame with >= min_tags placed tags -> (object points (n,3) in metres, image points (n,2))."""
    out = []
    for o in feed:
        fr = {i: c for i, c in o['eyes'][eye].items() if i in lay}
        if len(fr) < min_tags:
            continue
        obj = np.concatenate([np.c_[lay[i] * size_m, np.zeros(4)] for i in fr]).astype(np.float32)
        img = np.concatenate([fr[i] for i in fr]).astype(np.float32)
        out.append((obj, img))
    return out


def calibrate_plate(views, size, K0, full=None, boot=6, n=60, seed=0):
    """Zhang on whole-plate views (many corners over a larger area: much stronger perspective than one tag) + the
    spread of fx over random subsets of the views (a fit that moves by > 5 % is reported as weak)."""
    cov = coverage([v[1] for v in views], size)
    full = cov >= FULL_MODEL_COVERAGE if full is None else full
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    K0 = K0.copy()
    if not full:
        K0[0, 2], K0[1, 2] = size[0] / 2, size[1] / 2
        K0[1, 1] = K0[0, 0]
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO

    def fit(vs):
        rms, K, D, rv, tv = cv2.calibrateCamera([v[0] for v in vs], [v[1] for v in vs], size, K0.copy(), np.zeros(5),
                                                flags=flags)
        return rms, K, D, rv
    rng = np.random.default_rng(seed)
    fx = [fit([views[i] for i in rng.choice(len(views), min(n, len(views)), replace=False)])[1][0, 0] for _ in range(boot)]
    rms, K, D, rv = fit(pick_views(views, 120))
    tilt = [math.degrees(math.acos(min(1.0, abs(cv2.Rodrigues(r)[0][2, 2])))) for r in rv]
    spread = float(np.std(fx) / np.mean(fx) * 100)
    return {'rms_px': round(float(rms), 3), 'K': np.round(K, 3).tolist(), 'dist': np.round(D.ravel(), 5).tolist(),
            'fx': round(float(K[0, 0]), 2), 'fy': round(float(K[1, 1]), 2), 'cx': round(float(K[0, 2]), 2),
            'cy': round(float(K[1, 2]), 2), 'hfov_deg': round(2 * math.degrees(math.atan(size[0] / 2 / K[0, 0])), 2),
            'views': min(len(views), 120), 'target': 'plate',
            'model': 'full (f_x, f_y, c_x, c_y, k1, k2)' if full else 'constrained (f, k1, k2; centre fixed, fx = fy)',
            'image_coverage': round(cov, 2), 'fx_spread_pct': round(spread, 1),
            'tilt_deg_p10_p90': [round(float(np.percentile(tilt, 10)), 1), round(float(np.percentile(tilt, 90)), 1)],
            'weak': bool(spread > 5 or np.percentile(tilt, 90) < 20), 'image_size': list(size)}


def solve(c, K, D, size_m):
    ok, rv, tv = cv2.solvePnP(obj_points(size_m), c.astype(np.float32), K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return (cv2.Rodrigues(rv)[0], tv.ravel()) if ok else (None, None)


def qrot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def browser_K(meta, eye, eye_w):
    """The browser's intrinsics for full-resolution eye pixels."""
    Kp = np.array(meta['camera'].get(f'intrinsics_eye{eye}') or meta['camera']['intrinsics_eye0'], float).reshape(3, 3)
    s = eye_w / meta['camera']['proc_width']
    Kf = Kp.copy()
    Kf[:2] *= s
    return Kf


def analyse(sdir, max_views=80, write=True, ids_override=None, dict_override=None):
    s, v = load(sdir)
    meta, frames = s['meta'], s['frames']
    if ids_override:                       # e.g. a session recorded with the wrong id set: analyse the tags really held
        meta['tag']['ids'] = ids_override
        meta['tag']['layout'] = None
    if dict_override:
        meta['tag']['dict'] = dict_override
    if not v:
        raise SystemExit(f'{sdir}: no feed uploaded')
    sbs = meta['camera']['mode'] == 'sbs'
    tag = meta['tag']
    ids = parse_ids(tag.get('ids'), tag.get('id'))
    layout = tag.get('layout') or {}
    ref = int(layout['ref']) if layout.get('ref') is not None else (min(ids) if ids and len(ids) == 1 else None)
    feed, size, samples = detect_feed(os.path.join(sdir, v['file']), tag['dict'], ids, sbs)
    n_eyes = 2 if sbs else 1
    seen = [sum(bool(o['eyes'][e]) for o in feed) for e in range(n_eyes)]
    if all(o['ft'] is None for o in feed):                 # no timestamps: spread over the recorded duration
        dur = frames[-1]['t'] - (meta.get('video') or {}).get('start_t', 0)
        for o in feed:
            o['ft'] = o['k'] * dur / max(len(feed) - 1, 1)
    start_t = (meta.get('video') or {}).get('start_t') or 0.0
    cands = [(k,) + align(feed, frames, start_t, k) for k in ('mt', 't')]
    cands = [c for c in cands if c[2] is not None] or [('t', start_t, None)]
    key, offset, align_px = min(cands, key=lambda c: c[2] if c[2] is not None else np.inf)
    res = {'session_id': meta['session_id'], 'feed': v, 'tag_dict': tag['dict'], 'tag_ids': tag.get('ids', tag.get('id')),
           'reference_tag': ref, 'layout_tags': sorted(int(i) for i in (layout.get('rel') or {})), 'feed_frames': len(feed), 'eye_size': list(size),
           'tag_seen_frames_per_eye': seen, 'browser_frames': len(frames),
           'browser_seen': sum(bool(f.get('seen')) for f in frames),
           'align_clock': key, 'offset_s': round(float(offset), 3), 'offset_start_t': start_t,
           'align_px_by_clock': {c[0]: (None if c[2] is None else round(c[2], 2)) for c in cands},
           'align_median_px': None if align_px is None else round(align_px, 2), 'eyes': []}
    fits = []
    for e in range(n_eyes):
        views = [c for o in feed for c in o['eyes'][e].values()]     # every tag of every frame: one planar view
        K0 = browser_K(meta, e, size[0])
        if len(views) < 6:
            res['eyes'].append({'eye': e, 'error': f'only {len(views)} views'})
            fits.append(None)
            continue
        lay = plate_layout(feed, ref, e) if ref is not None and len({i for o in feed for i in o['eyes'][e]}) >= 3 else None
        pv = plate_views(feed, lay, tag['size_m'], e) if lay and len(lay) >= 3 else []
        if len(pv) >= 15:
            fit = calibrate_plate(pv, size, K0)
            fit['plate_layout_tag_units'] = {str(i): np.round(c.mean(0), 3).tolist() for i, c in sorted(lay.items())}
        else:
            fit = calibrate(pick_views(views, max_views), size, K0, tag['size_m'])
        fit['browser_fx'] = round(float(K0[0, 0]), 2)
        fit['browser_hfov_deg'] = round(2 * math.degrees(math.atan(size[0] / 2 / K0[0, 0])), 2)
        fits.append(fit)
        res['eyes'].append({'eye': e, **fit})
        if write:
            os.makedirs(os.path.join(sdir, 'analysis'), exist_ok=True)
            json.dump(fit, open(os.path.join(sdir, 'analysis', f'calib_eye{e}.json'), 'w'), indent=1)
    # stereo extrinsics from views both eyes saw
    if sbs and all(fits):
        both = [(o['eyes'][0][i], o['eyes'][1][i]) for o in feed for i in o['eyes'][0] if i in o['eyes'][1]]
        if len(both) >= 6:
            both = pick_views(both, max_views)
            K1, D1 = np.array(fits[0]['K']), np.array(fits[0]['dist'])
            K2, D2 = np.array(fits[1]['K']), np.array(fits[1]['dist'])
            obj = obj_points(tag['size_m'])
            rms, *_, R, T, E, F = cv2.stereoCalibrate([obj] * len(both), [a.astype(np.float32) for a, _ in both],
                                                       [b.astype(np.float32) for _, b in both], K1, D1, K2, D2, size,
                                                       flags=cv2.CALIB_FIX_INTRINSIC)
            st = {'rms_px': round(float(rms), 3), 'R': np.round(R, 5).tolist(), 'T_m': np.round(T.ravel(), 5).tolist(),
                  'baseline_mm': round(float(np.linalg.norm(T)) * 1000, 2), 'views': len(both)}
            calf = os.path.join(ROOT, meta['camera'].get('calibration') or 'calibration/stereo.json')
            if os.path.exists(calf):
                st['file_baseline_mm'] = round(float(np.linalg.norm(json.load(open(calf))['T_m'])) * 1000, 2)
            res['stereo'] = st
            if write:
                json.dump(st, open(os.path.join(sdir, 'analysis', 'stereo.json'), 'w'), indent=1)
    # re-solve with the fitted camera (eye 0), compare with the browser's poses
    rows, dp, da, ratio = [], [], [], []
    bt = np.array([f.get(key) if f.get(key) is not None else np.nan for f in frames])
    if fits[0]:
        K, D = np.array(fits[0]['K']), np.array(fits[0]['dist'])
        for o in feed:
            c = o['eyes'][0].get(ref) if ref is not None else (next(iter(o['eyes'][0].values())) if o['eyes'][0] else None)
            if c is None:
                continue
            R, t = solve(c, K, D, tag['size_m'])
            if R is None:
                continue
            st = o['ft'] + offset
            j = int(np.nanargmin(np.abs(bt - st))) if np.isfinite(bt).any() else -1
            row = {'feed_frame': o['k'], f'browser_{key}': round(st, 4), 'x': round(t[0], 5), 'y': round(t[1], 5),
                   'z': round(t[2], 5)}
            if j >= 0 and abs(bt[j] - st) < 0.04 and frames[j].get('p_cam') and not sbs:
                pb = np.array(frames[j]['p_cam'])
                dp.append(np.linalg.norm(pb - t))
                ratio.append(pb[2] / t[2])
                Rb = qrot(frames[j]['q_cam'])
                da.append(math.degrees(math.acos(np.clip((np.trace(Rb @ R.T) - 1) / 2, -1, 1))))
                row.update(browser_dz=round(pb[2] - t[2], 5))
            rows.append(row)
    if dp:
        res['browser_vs_offline'] = {'n': len(dp), 'position_mm_median': round(float(np.median(dp)) * 1000, 1),
                                     'position_mm_p95': round(float(np.percentile(dp, 95)) * 1000, 1),
                                     'angle_deg_median': round(float(np.median(da)), 2),
                                     'depth_scale_browser_over_offline': round(float(np.median(ratio)), 4)}
    if fits[0]:
        res['advice'] = advice(res, fits[0], sbs)
    if write:
        d = os.path.join(sdir, 'analysis')
        os.makedirs(d, exist_ok=True)
        json.dump(res, open(os.path.join(d, 'analysis.json'), 'w'), indent=1)
        if rows:
            with open(os.path.join(d, 'poses_offline.csv'), 'w', newline='') as fh:
                keys = list(dict.fromkeys(k for r in rows for k in r))
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
        if fits[0] and samples:
            cv2.imwrite(os.path.join(d, 'review.jpg'), review(samples, feed, fits[0], tag['size_m'], sbs))
    return res


def advice(res, fit, sbs):
    out = []
    if fit['weak']:
        out.append('weak fit: turn the tag more (tilt it 30-60 deg left/right/up/down) and fill the frame corners')
    if fit['image_coverage'] < FULL_MODEL_COVERAGE:
        out.append(f"tags covered {100 * fit['image_coverage']:.0f} % of the image: the principal point was fixed at the "
                   'centre; for a full calibration move the tags through all four corners of the frame')
    if not sbs:
        out.append(f"set the field of view in /play-sandbox to {fit['hfov_deg']:.1f} deg (it was {fit['browser_hfov_deg']:.1f})")
    bv = res.get('browser_vs_offline')
    if bv and abs(bv['depth_scale_browser_over_offline'] - 1) > 0.03:
        out.append(f"the browser's depths were {100 * (bv['depth_scale_browser_over_offline'] - 1):+.0f} % off "
                   '(wrong field of view or tag size)')
    return out


def review(samples, feed, fit, size_m, sbs, n=8):
    """Frames spread over the session with every tag, its id and the fitted axes."""
    K, D = np.array(fit['K']), np.array(fit['dist'])
    ks = sorted(samples)
    pick = [ks[i] for i in np.linspace(0, len(ks) - 1, min(n, len(ks))).round().astype(int)]
    tiles = []
    for k in pick:
        fr = samples[k].copy()
        if sbs:
            fr = fr[:, :fr.shape[1] // 2].copy()
        for i, c in feed[k]['eyes'][0].items():
            cv2.polylines(fr, [c.astype(np.int32)], True, (0, 255, 0), 2)
            cv2.putText(fr, str(i), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            R, t = solve(c, K, D, size_m)
            if R is not None:
                cv2.drawFrameAxes(fr, K, D, cv2.Rodrigues(R)[0], t, size_m * 0.7)
        cv2.putText(fr, f"frame {k}  t {feed[k]['ft']:.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(cv2.resize(fr, (480, int(480 * fr.shape[0] / fr.shape[1]))))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session', nargs='?')
    ap.add_argument('--sessions', default=SESSIONS)
    ap.add_argument('--max-views', type=int, default=80)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--ids', default=None, help="override the session's tag ids, e.g. 100-106")
    ap.add_argument('--dict', default=None, help="override the session's dictionary, e.g. DICT_ARUCO_ORIGINAL")
    a = ap.parse_args()
    if a.all:
        todo = [d for d in sorted(glob.glob(os.path.join(a.sessions, '*', ''))) if os.path.exists(os.path.join(d, 'video.json'))
                and not os.path.exists(os.path.join(d, 'analysis', 'analysis.json'))]
    elif a.session:
        todo = [os.path.join(a.sessions, a.session)]
    else:
        ap.error('a session id or --all')
    for d in todo:
        r = analyse(d.rstrip('/'), a.max_views, ids_override=a.ids, dict_override=a.dict)
        print(json.dumps({k: v for k, v in r.items() if k != 'feed'}, indent=1))


if __name__ == '__main__':
    main()
