"""Score every annotated demo video by pose-tracking stability and export the best ones as small MP4s.

Sources it looks at:
  analysis/out/IMG_*_frames.csv           + IMG_*_slowmo_mujoco.mp4   (iPhone analysis, slow-motion side by side)
  recordings/session_*/stream.jsonl       + combined.avi              (live stereo `make record-all` sessions)

Stable frame = pose valid AND the base->tip length within --len-tol of the clip's median length (a jump in length means
a bad pose: wrong plate, planar flip, a base/tip drifting along the blade) AND no physically impossible tip jump
(second difference above 300 m/s^2 plus 6 cm; needed for the rigid filter, whose length is always exact). Per clip and sword it reports:
  coverage   fraction of frames with a valid pose
  stable     fraction of frames that are stable
  longest    longest unbroken run of stable frames, in seconds of real time
  jitter     median |2nd difference| of the tip during that run (mm per frame^2; lower = smoother)
The score is `longest` (ties broken by stable fraction). The top --top-sessions live sessions are exported whole and
the top --top-iphone iPhone clips are exported as a highlight around their longest stable run (padded by --pad s),
plus the full slow-mo of the best iPhone clip. A README.md with the score table goes alongside.

  python analysis/find4export.py                    # -> export/preview_<date>/
  python analysis/find4export.py --dry-run          # scores only
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stable_runs(t, valid, P1, P2, len_tol):
    n = len(t)
    L = np.linalg.norm(P2 - P1, axis=1)
    Lm = float(np.median(L[valid])) if valid.any() else 0.0
    good = valid & (np.abs(L - Lm) < len_tol)
    # a rigid-body filter keeps the length exact, so also reject physically impossible tip jumps: second difference
    # above a 300 m/s^2 acceleration (a hard cut is ~100) plus a 6 cm noise floor
    if n >= 3:
        dt = np.maximum(np.diff(t), 1e-3)
        d2 = np.linalg.norm(P2[2:] - 2 * P2[1:-1] + P2[:-2], axis=1)
        lim = 300.0 * (dt[1:] * dt[:-1]) + 0.06
        jump = np.zeros(n, bool)
        jump[1:-1] = d2 > lim
        good &= ~jump
    best = (0.0, 0, 0)
    i = 0
    while i < n:
        if not good[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and good[j + 1]:
            j += 1
        if t[j] - t[i] > best[0]:
            best = (float(t[j] - t[i]), i, j)
        i = j + 1
    d, i, j = best
    seg = P2[i:j + 1]
    jit = float(np.median(np.linalg.norm(np.diff(seg, 2, axis=0), axis=1)) * 1000) if j - i > 3 else float('nan')
    return {'coverage': float(valid.mean()) if n else 0.0, 'stable': float(good.mean()) if n else 0.0,
            'longest_s': d, 'i0': i, 'i1': j, 't0': float(t[i] - t[0]) if n else 0.0,
            't1': float(t[j] - t[0]) if n else 0.0, 'jitter_mm': jit, 'length_m': Lm, 'frames': n}


def score_iphone(len_tol):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'analysis/out/IMG_*_frames.csv'))):
        clip = os.path.basename(f)[:-len('_frames.csv')]
        video = os.path.join(ROOT, 'analysis/out', clip + '_slowmo_mujoco.mp4')
        if not os.path.exists(video):
            continue
        r = list(csv.DictReader(open(f)))
        if not r:
            continue
        t = np.array([float(x['t']) for x in r])
        v = np.array([x['valid'] == '1' for x in r])
        P1 = np.array([[float(x[f'p1_{a}']) for a in 'xyz'] for x in r])
        P2 = np.array([[float(x[f'p2_{a}']) for a in 'xyz'] for x in r])
        s = stable_runs(t, v, P1, P2, len_tol)
        s.update(kind='iphone', clip=clip, sword='-', video=video)
        out.append(s)
    return out


def score_sessions(len_tol):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'recordings/session_*/stream.jsonl'))):
        d = os.path.dirname(f)
        rr = os.path.join(d, 'rerender')                  # re-rendered replay (newer filter + ghost/Kalman visuals)
        if os.path.exists(os.path.join(rr, 'stream.jsonl')) and os.path.exists(os.path.join(rr, 'combined.avi')):
            f = os.path.join(rr, 'stream.jsonl')
        video = os.path.join(os.path.dirname(f), 'combined.avi')
        if not os.path.exists(video):
            continue
        by = {}
        for line in open(f):
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if 'head' in m:
                by.setdefault(m['head']['sword'], []).append(m)
        for sw, ms in sorted(by.items()):
            t = np.array([m['head']['t'] for m in ms])
            v = np.array([bool(m['head']['valid']) for m in ms])
            P1 = np.array([m['p1'] for m in ms], float)
            P2 = np.array([m['p2'] for m in ms], float)
            s = stable_runs(t, v, P1, P2, len_tol)
            s.update(kind='session', clip=os.path.basename(d) + (' (re-rendered)' if f.startswith(rr) else ''), sword=sw, video=video,
                     real_fps=(len(t) - 1) / max(t[-1] - t[0], 1e-6))
            out.append(s)
    return out


def encode(src, dst, start=0.0, dur=None, crf=26, width=1920, in_fps=None):
    cmd = ['ffmpeg', '-y', '-v', 'error', '-ss', f'{start:.2f}']
    if in_fps:                                       # play at the real capture rate, not the nominal 30 fps
        cmd += ['-r', f'{in_fps:.3f}']
    if dur:
        cmd += ['-t', f'{dur:.2f}']
    cmd += ['-i', src, '-vf', f"scale='trunc(min(iw,max({width},720*iw/ih))/2)*2':-2", '-c:v', 'libx264', '-preset', 'medium',
            '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', dst]
    subprocess.run(cmd, check=True)


def fmt_row(s):
    return (f"| {s['clip']} | {s['sword']} | {s['coverage']:.0%} | {s['stable']:.0%} | {s['longest_s']:.1f} s "
            f"| {s['t0']:.1f}-{s['t1']:.1f} s | {s['jitter_mm']:.1f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None, help='export folder (default export/preview_<YYYYMMDD>)')
    ap.add_argument('--top-sessions', type=int, default=2)
    ap.add_argument('--top-iphone', type=int, default=3)
    ap.add_argument('--slow', type=float, default=0.25, help='speed of the slow-mo renders (0.25 = 4x slower)')
    ap.add_argument('--pad', type=float, default=1.5, help='real-time seconds of padding around a highlight')
    ap.add_argument('--len-tol', type=float, default=0.05, help='m; sword length tolerance for a stable frame')
    ap.add_argument('--crf', type=int, default=26, help='x264 quality (higher = smaller)')
    ap.add_argument('--width', type=int, default=1920, help='max output width (very wide side-by-side renders keep >= 720 px height)')
    ap.add_argument('--no-full', action='store_true', help='skip the full slow-mo of the best iPhone clip')
    ap.add_argument('--dry-run', action='store_true', help='print the scores, export nothing')
    a = ap.parse_args()

    iph = sorted(score_iphone(a.len_tol), key=lambda s: (s['longest_s'], s['stable']), reverse=True)
    ses = sorted(score_sessions(a.len_tol), key=lambda s: (s['longest_s'], s['stable']), reverse=True)
    head = '| clip | sword | coverage | stable | longest stable run | run at | tip jitter (mm) |\n|---|---|---|---|---|---|---|'
    table = '\n'.join([head] + [fmt_row(s) for s in ses + iph])
    print(table)
    if a.dry_run:
        return

    if not shutil.which('ffmpeg'):
        raise SystemExit('ffmpeg not found')
    out = a.out or os.path.join(ROOT, 'export', 'preview_' + time.strftime('%Y%m%d'))
    os.makedirs(out, exist_ok=True)
    made, k = [], 1
    picked = set()
    for s in ses:                                   # best sword run per session, whole video
        if len(picked) >= a.top_sessions or s['clip'] in picked:
            continue
        picked.add(s['clip'])
        name = f"{k:02d}_live_stereo_{s['clip'].split(' ')[0].replace('session_', '')}_{s['sword']}_{s['longest_s']:.0f}s_stable.mp4"
        encode(s['video'], os.path.join(out, name), crf=a.crf, width=a.width, in_fps=s['real_fps'])
        made.append((name, f"whole session at real speed ({s['real_fps']:.0f} fps); best: {s['sword']} stable for {s['longest_s']:.1f} s"))
        k += 1
    for s in iph[:a.top_iphone]:                    # highlight around the longest stable run (slow-mo timeline)
        t0 = max(0.0, s['t0'] - a.pad) / a.slow
        dur = (s['t1'] - s['t0'] + 2 * a.pad) / a.slow
        name = f"{k:02d}_{s['clip'].lower()}_highlight_slowmo_{s['longest_s']:.1f}s_stable.mp4"
        encode(s['video'], os.path.join(out, name), t0, dur, crf=a.crf, width=a.width)
        made.append((name, f"{s['clip']} {s['t0']:.1f}-{s['t1']:.1f} s real time, {1 / a.slow:.0f}x slow"))
        k += 1
    if iph and not a.no_full:
        s = iph[0]
        name = f"{k:02d}_{s['clip'].lower()}_full_slowmo.mp4"
        encode(s['video'], os.path.join(out, name), crf=a.crf, width=a.width)
        made.append((name, f"best iPhone clip, whole video, {1 / a.slow:.0f}x slow"))

    with open(os.path.join(out, 'README.md'), 'w') as fh:
        fh.write(f"# Shinai tracking preview ({time.strftime('%Y-%m-%d')})\n\n")
        fh.write('Annotated camera footage side by side with the MuJoCo sword representation. '
                 'Picked automatically by `make find4export` (longest unbroken run of stable pose).\n\n'
                 '## What you are looking at\n\n'
                 '- **Gold sword**: the tracked pose (rigid-body Kalman filter: one filter for the whole sword).\n'
                 '- **Pale-blue translucent sword + fading dots**: the GHOST = the Kalman filter\'s own prediction '
                 'while the cameras have lost the sword (its predict step: the cut carries on through its arc, '
                 'velocity and spin decay, and the uncertainty grows). Faint pale-blue bubbles = its 2-sigma; the '
                 'ghost fades as that grows, and the real sword snaps back when tags are seen again. On the '
                 'footage it is the dashed pale-blue line, labelled GHOST.\n'
                 '- **Yellow bubbles**: 2-sigma position uncertainty of each end from the Kalman covariance.\n'
                 '- **Measurements fed to the update step (translucent, 2-sigma)**: cyan sphere = cube pose from '
                 'stereo tags, blue = mono tags, orange = from box contours (undecoded tag outlines), green slab = '
                 'shaft-line plane (RANSAC; pins the blade sideways only), red = rejected by the gate; the whisker '
                 'on a cube sphere is its measured blade direction (thin red = orientation not fused).\n'
                 '- **Green / red arrows**: filtered base / tip velocity. **Magenta arrow**: the filter\'s spin '
                 '(angular velocity) axis.\n'
                 '- **Read-out (top left of the orbit view)**: filter, pose source, tip speed, 1-sigma of base/tip, '
                 'spin |w| +- its sigma, innovation d2 (how surprising the last measurement was; ~3 is normal, the '
                 'gate is 22), and rejected flipped mono orientations.\n\n## Files\n\n')
        for n, why in made:
            fh.write(f'- `{n}`: {why}\n')
        fh.write('\n## Scores\n\nStable = valid pose with the base-to-tip length within '
                 f'{a.len_tol * 100:.0f} cm of the median.\n\n' + table + '\n')
    total = sum(os.path.getsize(os.path.join(out, n)) for n, _ in made)
    print(f'\nexported {len(made)} videos ({total / 1e6:.0f} MB) -> {out}')
    for n, _ in made:
        print('  ', n)


if __name__ == '__main__':
    main()
