#!/usr/bin/env python3
"""What makes the play-sandbox tracking jitter? Per-frame noise of an uploaded session vs its likely causes.

    python analysis/play_jitter.py <session_id> [--sessions data/game/sessions]

Uses the session's RAW per-frame measurement (frames[].p_cam / q_cam: the plate pose before the browser's filter) and
its corners (px), plus the camera feed (feed.webm) for the lighting.

1. NOISE: within runs of consecutive tracked frames, the pose minus a local quadratic fit (Savitzky-Golay, 9 frames)
   = the frame's high-frequency jitter: position (camera x / y / depth, mm) and orientation (deg). Real motion is
   smooth over 9 frames and stays in the fit; jitter does not. Flips: > 30 deg between two frames and back.
2. CAUSES per frame:
   - from the session: tag size in pixels, number of tags in the solve, a change of the tag set since the previous
     frame, unlocked layout tags in view, the frame interval, image position.
   - from the feed (aligned by re-detecting the tags and matching the browser's corners): brightness of the whole
     image and of the tag region, tag contrast (white - black), clipped pixels in the tag region (glare), sharpness
     (Laplacian variance: blur), frame-to-frame exposure change, and the corner disagreement between the browser's
     corners and an offline sub-pixel re-detection.
3. REPORT: Spearman correlation of each cause with the jitter, the jitter by bins of the strongest causes, and the
   worst moments (time, what was going on). Writes <session>/analysis/jitter.json and jitter.csv.
"""
import argparse
import csv
import json
import math
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = 9


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def qinv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qang(a, b):
    return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(a, b))))))


def rotvec(q):
    q = q if q[3] >= 0 else -q
    s = np.linalg.norm(q[:3])
    if s < 1e-12:
        return 2 * q[:3]
    return q[:3] / s * 2 * math.atan2(s, q[3])


def savgol_resid(x):
    """x: (n, d) -> x minus a centred quadratic fit over WIN samples (edges: the nearest full window)."""
    n = len(x)
    h = WIN // 2
    out = np.full_like(x, np.nan, dtype=float)
    if n < WIN:
        return out
    k = np.arange(-h, h + 1)
    A = np.stack([np.ones_like(k), k, k * k], 1).astype(float)
    P = np.linalg.pinv(A)                      # (3, WIN)
    for i in range(n):
        c = min(max(i, h), n - 1 - h)
        seg = x[c - h:c + h + 1]
        coef = P @ seg
        out[i] = x[i] - (np.array([1, i - c, (i - c) ** 2], float) @ coef)
    return out


def runs(frames, max_gap=0.12):
    """Consecutive tracked frames (no gap > max_gap s)."""
    cur, out = [], []
    for i, f in enumerate(frames):
        if f.get('seen') and f.get('p_cam') and f.get('q_cam'):
            if cur and f['t'] - frames[cur[-1]]['t'] > max_gap:
                out.append(cur)
                cur = []
            cur.append(i)
        else:
            if cur:
                out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def tag_stats(f):
    tags = (f.get('px') or [None])[0] or []
    sides, cs = [], []
    for t in tags:
        c = np.array(t['c'], float)
        sides.append(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
        cs.append(c.mean(0))
    return {'ids': sorted(t['id'] for t in tags), 'side_px': float(np.mean(sides)) if sides else np.nan,
            'min_side_px': float(np.min(sides)) if sides else np.nan,
            'cx': float(np.mean([c[0] for c in cs])) if cs else np.nan, 'cy': float(np.mean([c[1] for c in cs])) if cs else np.nan}


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float('nan')
    ra = np.argsort(np.argsort(a[m])).astype(float)
    rb = np.argsort(np.argsort(b[m])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def feed_metrics(path, frames, start_t, dict_name):
    """Per browser frame: lighting of the matching feed frame + the offline sub-pixel corners vs the browser's."""
    cap = cv2.VideoCapture(path)
    vt, imgs = [], []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        vt.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not imgs:
        return None, {}
    vt = np.array(vt)
    if not np.all(np.diff(vt) > 0):               # webm without usable timestamps: assume the nominal rate
        vt = np.arange(len(imgs)) / 30.0
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)), params)
    cache = {}

    def detect(j):
        if j not in cache:
            c, ids, _ = det.detectMarkers(imgs[j])
            cache[j] = {} if ids is None else {int(i): cc.reshape(4, 2) for i, cc in zip(ids.ravel(), c)}
        return cache[j]

    def match_err(i, j):
        f = frames[i]
        tags = (f.get('px') or [None])[0] or []
        d = detect(j)
        e = [np.abs(np.array(t['c']) - d[t['id']]).max() for t in tags if t['id'] in d]
        return float(np.median(e)) if e else np.nan

    # align: the offset (video time - (t - start_t)) with the smallest corner distance on a sample of frames
    sample = [i for i, f in enumerate(frames) if f.get('seen')][::25][:24]
    best = (np.inf, 0.0)
    for off in np.arange(-0.5, 0.51, 1 / 30):
        errs = []
        for i in sample:
            j = int(np.argmin(np.abs(vt - (frames[i]['t'] - start_t + off))))
            errs.append(match_err(i, j))
        m = np.nanmedian(errs) if np.isfinite(errs).any() else np.inf
        if m < best[0]:
            best = (m, off)
    off = best[1]
    out = []
    prev_mean = None
    for i, f in enumerate(frames):
        j = int(np.argmin(np.abs(vt - (f['t'] - start_t + off))))
        g = imgs[j]
        r = {'v_frame': j, 'img_mean': float(g.mean())}
        r['exp_change'] = abs(r['img_mean'] - prev_mean) if prev_mean is not None else np.nan
        prev_mean = r['img_mean']
        tags = (f.get('px') or [None])[0] or []
        if tags:
            pts = np.concatenate([np.array(t['c'], np.float32) for t in tags])
            x0, y0 = np.maximum(pts.min(0).astype(int) - 4, 0)
            x1, y1 = np.minimum(pts.max(0).astype(int) + 4, [g.shape[1] - 1, g.shape[0] - 1])
            roi = g[y0:y1 + 1, x0:x1 + 1]
            if roi.size > 50:
                lo, hi = np.percentile(roi, [5, 95])
                r.update({'tag_mean': float(roi.mean()), 'contrast': float(hi - lo), 'clipped': float((roi >= 250).mean()),
                          'dark': float((roi <= 5).mean()), 'sharp': float(cv2.Laplacian(roi, cv2.CV_64F).var())})
            r['corner_err_px'] = match_err(i, j)
        out.append(r)
    return out, {'offset_s': float(off), 'align_median_px': float(best[0]), 'video_frames': len(imgs),
                 'video_fps': float((len(vt) - 1) / (vt[-1] - vt[0])) if len(vt) > 1 and vt[-1] > vt[0] else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session')
    ap.add_argument('--sessions', default=os.path.join(ROOT, 'data', 'game', 'sessions'))
    a = ap.parse_args()
    d = os.path.join(a.sessions, a.session)
    s = json.load(open(os.path.join(d, 'session.json')))
    frames, meta = s['frames'], s['meta']
    layout = (meta.get('tag') or {}).get('layout') or {}
    unlocked = {int(k) for k, v in (layout.get('rel') or {}).items() if not v.get('locked')}
    n = len(frames)
    cols = {k: np.full(n, np.nan) for k in ('jx', 'jy', 'jz', 'jpos', 'jang', 'flip', 'side_px', 'min_side_px', 'n_tags',
                                             'set_change', 'unlocked_in_view', 'dt', 'cx', 'cy', 'det_ms', 'depth')}
    ids_of = [None] * n
    for i, f in enumerate(frames):
        st = tag_stats(f)
        ids_of[i] = st['ids']
        cols['side_px'][i], cols['min_side_px'][i], cols['cx'][i], cols['cy'][i] = st['side_px'], st['min_side_px'], st['cx'], st['cy']
        cols['n_tags'][i] = f.get('n_tags', len(st['ids'])) if f.get('seen') else np.nan
        cols['det_ms'][i] = f.get('det_ms', np.nan)
        if i:
            cols['dt'][i] = f['t'] - frames[i - 1]['t']
            if f.get('seen') and frames[i - 1].get('seen'):
                cols['set_change'][i] = float(ids_of[i] != ids_of[i - 1])
        cols['unlocked_in_view'][i] = float(bool(unlocked & set(st['ids']))) if st['ids'] else np.nan
        if f.get('p_cam'):
            cols['depth'][i] = f['p_cam'][2]
    for r in runs(frames):
        if len(r) < WIN:
            continue
        P = np.array([frames[i]['p_cam'] for i in r], float)
        Q = np.array([frames[i]['q_cam'] for i in r], float)
        for k in range(1, len(Q)):
            if np.dot(Q[k], Q[k - 1]) < 0:
                Q[k] = -Q[k]
        rp = savgol_resid(P) * 1000
        # orientation: rotation vectors relative to the run's first frame (small spans: fine), then the same fit
        RV = np.array([rotvec(qmul(qinv(Q[0]), q)) for q in Q])
        ra = np.degrees(np.linalg.norm(savgol_resid(RV), axis=1))
        for k, i in enumerate(r):
            cols['jx'][i], cols['jy'][i], cols['jz'][i] = rp[k]
            cols['jpos'][i] = float(np.linalg.norm(rp[k]))
            cols['jang'][i] = ra[k]
            if 0 < k < len(r) - 1:
                a_, b_ = qang(Q[k - 1], Q[k]), qang(Q[k], Q[k + 1])
                cols['flip'][i] = float(a_ > 30 and b_ > 30 and qang(Q[k - 1], Q[k + 1]) < 15)
    feed, align = None, {}
    vpath = os.path.join(d, 'feed.webm')
    if os.path.exists(vpath):
        feed, align = feed_metrics(vpath, frames, (meta.get('video') or {}).get('start_t', 0.0), meta['tag']['dict'])
    fcols = ['img_mean', 'exp_change', 'tag_mean', 'contrast', 'clipped', 'dark', 'sharp', 'corner_err_px']
    for k in fcols:
        cols[k] = np.array([(feed[i].get(k, np.nan) if feed else np.nan) for i in range(n)], float)

    ok = np.isfinite(cols['jpos'])
    rep = {'session': a.session, 'frames': n, 'tracked_frames': int(sum(1 for f in frames if f.get('seen'))),
           'jitter_frames': int(ok.sum()), 'fps': float(1 / np.nanmedian(cols['dt'])), 'feed_alignment': align}
    med = lambda v: float(np.nanmedian(v[ok]))
    p90 = lambda v: float(np.nanpercentile(v[ok], 90))
    rms = lambda v: float(np.sqrt(np.nanmean(v[ok] ** 2)))
    rep['jitter'] = {'x_mm_rms': rms(cols['jx']), 'y_mm_rms': rms(cols['jy']), 'depth_mm_rms': rms(cols['jz']),
                     'pos_mm_median': med(cols['jpos']), 'pos_mm_p90': p90(cols['jpos']),
                     'ang_deg_median': med(cols['jang']), 'ang_deg_p90': p90(cols['jang']),
                     'flips': int(np.nansum(cols['flip']))}
    causes = ['side_px', 'min_side_px', 'n_tags', 'set_change', 'unlocked_in_view', 'dt', 'det_ms', 'depth', 'cx', 'cy'] + fcols
    rep['spearman_vs_pos_jitter'] = {c: round(spearman(cols[c], cols['jpos']), 3) for c in causes}
    rep['spearman_vs_ang_jitter'] = {c: round(spearman(cols[c], cols['jang']), 3) for c in causes}

    def bins(c, edges):
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = ok & (cols[c] >= lo) & (cols[c] < hi)
            if m.sum() >= 5:
                out.append({'range': [lo, hi], 'frames': int(m.sum()), 'pos_mm_median': float(np.median(cols['jpos'][m])),
                            'depth_mm_rms': float(np.sqrt(np.mean(cols['jz'][m] ** 2))), 'ang_deg_median': float(np.median(cols['jang'][m]))})
        return out

    def q(c, qs):
        e = [float(x) for x in np.unique(np.nanpercentile(cols[c][ok], qs))]
        return e[:-1] + [e[-1] + 1e-9] if e else e
    rep['by'] = {'side_px': bins('side_px', q('side_px', [0, 25, 50, 75, 100])),
                 'n_tags': bins('n_tags', [0.5, 1.5, 2.5, 3.5, 4.5, 9]),
                 'set_change': bins('set_change', [-0.5, 0.5, 1.5]),
                 'unlocked_in_view': bins('unlocked_in_view', [-0.5, 0.5, 1.5])}
    for c in ('contrast', 'clipped', 'sharp', 'tag_mean', 'exp_change', 'corner_err_px'):
        if np.isfinite(cols[c][ok]).sum() > 20:
            rep['by'][c] = bins(c, q(c, [0, 25, 50, 75, 100]))
    # brightness over time (auto exposure)
    if feed:
        im = cols['img_mean']
        rep['lighting'] = {'img_mean_range': [float(np.nanmin(im)), float(np.nanmax(im))],
                           'img_mean_std': float(np.nanstd(im)),
                           'tag_mean_range': [float(np.nanmin(cols['tag_mean'])), float(np.nanmax(cols['tag_mean']))],
                           'clipped_share_frames_over_5pct': float(np.nanmean(cols['clipped'][ok] > 0.05)),
                           'contrast_median': float(np.nanmedian(cols['contrast'])),
                           'corner_err_px_median': float(np.nanmedian(cols['corner_err_px'])),
                           'corner_err_px_p90': float(np.nanpercentile(cols['corner_err_px'][np.isfinite(cols['corner_err_px'])], 90))}
    worst = np.argsort(np.where(ok, cols['jpos'], -1))[::-1][:12]
    rep['worst'] = [{'t': frames[i]['t'], 'pos_mm': round(float(cols['jpos'][i]), 1), 'depth_mm': round(float(cols['jz'][i]), 1),
                     'ang_deg': round(float(cols['jang'][i]), 2), 'ids': ids_of[i], 'ids_prev': ids_of[i - 1] if i else None,
                     'side_px': round(float(cols['side_px'][i]), 1),
                     **({k: round(float(cols[k][i]), 3) for k in ('contrast', 'clipped', 'sharp', 'tag_mean', 'corner_err_px')} if feed else {})}
                    for i in worst]
    out = os.path.join(d, 'analysis')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'jitter.json'), 'w') as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(out, 'jitter.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        keys = list(cols)
        w.writerow(['t', 'ids'] + keys)
        for i, f in enumerate(frames):
            w.writerow([f['t'], ' '.join(map(str, ids_of[i]))] + [('' if not np.isfinite(cols[k][i]) else round(float(cols[k][i]), 5)) for k in keys])
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
