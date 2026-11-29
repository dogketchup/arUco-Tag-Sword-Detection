#!/usr/bin/env python3
"""Full pipeline demo video: annotated cameras + MuJoCo, with title cards, from the current commit.

    python analysis/full_demo.py [--flags "--rigid --roi --shaft-lines"] [--seconds 25]

Renders (with the given tracker flags):
  1. live stereo sessions 171339 and 165235 - replayed from raw.avi through the tracker with --record:
     annotated stereo pair (tags, ROI windows + predicted ellipses, shaft lines, sword lines) over MuJoCo seen from
     the camera's own pose + an orbit view (sword, ghost, 2-sigma bubbles, measurement ellipsoids, velocities, spin)
  2. iPhone first-person IMG_7608 - analysis/sword_analysis.py --slowmo (0.25x): footage | MuJoCo camera | orbit
  3. ROI off vs on - analysis/roi_demo.py on session 170748
and joins them with title cards into export/full_demo/shinai_full_demo_<sha>.mp4 (1920x1080, H.264).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, '.venv', 'bin', 'python')
OUT = os.path.join(ROOT, 'export', 'full_demo')
W, H, FPS = 1920, 1080, 30


def sh(cmd, **kw):
    print('$', ' '.join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, **kw)


def card(path, lines, seconds=3.5, sub=None):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (24, 22, 20)
    y = 380 if sub is None else 330
    for k, (txt, big) in enumerate(lines):
        sc, th = (2.0, 4) if big else (1.05, 2)
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, th)
        cv2.putText(img, txt, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (240, 240, 240) if big else (200, 210, 220), th)
        y += 110 if big else 58
    if sub:
        for k, txt in enumerate(sub):
            cv2.putText(img, txt, (220, y + 40 + 46 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (170, 200, 230), 2)
    png = path[:-4] + '.png'
    cv2.imwrite(png, img)
    sh(['ffmpeg', '-y', '-v', 'error', '-loop', '1', '-i', png, '-t', str(seconds), '-r', str(FPS), '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p', path])
    os.remove(png)


def norm(src, dst, start=0.0, dur=None, in_fps=None, label=None):
    """Any clip -> 1920x1080 letterboxed, 30 fps, H.264 (in_fps: play at the real capture rate)."""
    vf = f'scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x141618,fps={FPS}'
    if label:
        txt = label.replace(':', '\\:').replace("'", '')
        vf += f",drawtext=text='{txt}':x=20:y=h-44:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"
    cmd = ['ffmpeg', '-y', '-v', 'error']
    if in_fps:
        cmd += ['-r', f'{in_fps:.3f}']
    cmd += ['-ss', f'{start:.2f}'] + (['-t', f'{dur:.2f}'] if dur else []) + ['-i', src, '-vf', vf, '-c:v', 'libx264',
                                                                             '-crf', '22', '-pix_fmt', 'yuv420p', '-an', dst]
    try:
        sh(cmd)
    except subprocess.CalledProcessError:                    # no drawtext (ffmpeg without freetype): no label
        cmd[cmd.index('-vf') + 1] = vf.split(',drawtext')[0]
        sh(cmd)


def iphone_layout(src, dst, start, dur):
    """The slow-mo render is one wide strip (title bar over footage | MuJoCo camera | MuJoCo orbit, 3 equal
    panels). Re-lay it for 16:9: footage large on the left, the two MuJoCo views stacked on the right, the title bar
    on top."""
    w, h = (int(v) for v in subprocess.check_output(
        ['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', src],
        text=True).strip().split(','))
    pw = w // 3
    bar = 70
    ph = h - bar
    big_w = 1280
    big_h = int(round(ph * big_w / pw / 2) * 2)
    sm_w, sm_h = W - big_w, big_h // 2
    fc = (f"[0:v]split=4[a][b][c][d];"
          f"[a]crop={W}:{bar}:0:0[bar];"
          f"[b]crop={pw}:{ph}:0:{bar},scale={big_w}:{big_h}[cam];"
          f"[c]crop={pw}:{ph}:{pw}:{bar},scale={sm_w}:{sm_h}[mj1];"
          f"[d]crop={pw}:{ph}:{2 * pw}:{bar},scale={sm_w}:{sm_h}[mj2];"
          f"[mj1][mj2]vstack[mj];[cam][mj]hstack[row];[bar][row]vstack,"
          f"pad={W}:{H}:0:(oh-ih)/2:color=0x141618,fps={FPS}[out]")
    sh(['ffmpeg', '-y', '-v', 'error', '-ss', f'{start:.2f}', '-t', f'{dur:.2f}', '-i', src, '-filter_complex', fc,
        '-map', '[out]', '-c:v', 'libx264', '-crf', '22', '-pix_fmt', 'yuv420p', '-an', dst])


def real_fps(session_dir):
    import json
    ts = [json.loads(l)['head']['t'] for l in open(os.path.join(session_dir, 'stream.jsonl')) if '"head"' in l]
    ts = sorted(set(ts))
    return (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--flags', default='--rigid --roi --shaft-lines')
    ap.add_argument('--seconds', type=float, default=25.0, help='length of each live-session segment')
    ap.add_argument('--skip-render', action='store_true', help='reuse the latest renders (only when the tracker code is '
                    'unchanged since they were made)')
    a = ap.parse_args()
    sha = subprocess.check_output(['git', 'rev-parse', '--short=7', 'HEAD'], cwd=ROOT, text=True).strip()
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, '_parts')
    os.makedirs(tmp, exist_ok=True)
    flags = a.flags.split()
    sessions = [('session_20261127_171339', 'Live stereo, session 171339: both fencers'),
                ('session_20261127_165235', 'Live stereo, session 165235: sword_2 tracked for 50 s')]
    # ---- renders
    rdirs = {}
    for sname, _ in sessions:
        d = os.path.join(ROOT, 'recordings', sname)
        rd = os.path.join(d, f'demo_{sha}')
        prev = sorted(glob.glob(os.path.join(d, 'demo_*', 'combined.avi')), key=os.path.getmtime)
        if a.skip_render and prev:                           # reuse the latest render (tracker code unchanged)
            rd = os.path.dirname(prev[-1])
        rdirs[sname] = rd
        if not (a.skip_render and os.path.exists(os.path.join(rd, 'combined.avi'))):
            shutil.rmtree(rd, ignore_errors=True)
            sh([PY, '-m', 'shinai', 'track', '--source', f'video:{d}/raw.avi,sbs', '--calib', 'calibration/stereo.json',
                '--world', 'camera', '--udp', '', '--record', rd, '--record-no-raw'] + flags)
    iph = os.path.join(ROOT, 'analysis', 'out', 'IMG_7608_slowmo_mujoco.mp4')
    an_flags = [f for f in flags if f in ('--rigid', '--roi', '--shaft-lines', '--blur', '--fixed-noise')]
    if not a.skip_render:
        sh([PY, 'analysis/sword_analysis.py', 'recordings/iphone_20261128/IMG_7608.MOV', '--calib',
            'calibration/iphone15pro_landscape.json', '--slowmo', '--no-video'] + an_flags)
        sh([PY, 'analysis/roi_demo.py', 'session', 'recordings/session_20261127_170748', '--sword', 'sword_1'])
    # ---- assemble
    parts = []
    p = os.path.join(tmp, '00_title.mp4')
    card(p, [('Shinai tracker: full pipeline demo', True), (f'commit {sha}   flags: {a.flags}', False)],
         sub=['ArUco cubes on two shinai -> stereo / mono pose -> rigid-body Kalman filter -> MuJoCo',
              'top: annotated camera(s)   bottom-left: MuJoCo from the camera pose   bottom-right: MuJoCo orbit view'])
    parts.append(p)
    for k, (sname, title) in enumerate(sessions):
        d = rdirs[sname]
        p = os.path.join(tmp, f'{k + 1:02d}a_card.mp4')
        card(p, [(title, True), (f'replayed from the raw stereo video at real speed, {a.flags}', False)], seconds=3)
        parts.append(p)
        p = os.path.join(tmp, f'{k + 1:02d}b_clip.mp4')
        norm(os.path.join(d, 'combined.avi'), p, start=0.0, dur=a.seconds, in_fps=real_fps(d), label=sname)
        parts.append(p)
    p = os.path.join(tmp, '03a_card.mp4')
    card(p, [('iPhone first person, IMG_7608', True), ('0.25x slow motion: footage | MuJoCo camera view | MuJoCo orbit', False)],
         seconds=3, sub=['pale blue = ghost (the Kalman prediction while the cubes are lost), faint bubbles = its 2-sigma',
                         'ellipsoids = cube measurements (cyan stereo, blue mono, orange contours), green slab = shaft line'])
    parts.append(p)
    p = os.path.join(tmp, '03b_clip.mp4')
    iphone_layout(iph, p, start=46.0, dur=30.0)                                   # the 5.7 s stable cut sequence
    parts.append(p)
    roi = sorted(glob.glob(os.path.join(ROOT, 'export', 'roi_demo', 'session_20261127_170748_sword_1_roi_off_vs_on.mp4')))
    if roi:
        p = os.path.join(tmp, '04a_card.mp4')
        card(p, [('ROI re-detection: off vs on', True), ('the Kalman prediction aims an upscaled search window', False)],
             seconds=3, sub=['yellow box = window that found tags (zoom factor), light-blue ellipse = predicted 3-sigma',
                             'zoom inset: green = normal detection, yellow = recovered only by ROI'])
        parts.append(p)
        p = os.path.join(tmp, '04b_clip.mp4')
        norm(roi[0], p, label='session 170748, sword_1: ROI off (left) vs on (right)')
        parts.append(p)
    p = os.path.join(tmp, '05_legend.mp4')
    card(p, [('Legend', True)], seconds=6, sub=[
        'gold sword = tracked pose (rigid-body filter: one filter for the whole sword, length exact)',
        'pale-blue sword + fading dots = ghost: the filter prediction and its path while not seen',
        'yellow bubbles = 2-sigma of each end; green / red arrows = base / tip velocity; magenta = spin',
        'cyan / blue / orange ellipsoids = cube measurements from stereo tags / mono tags / box contours',
        'green slab = shaft-line plane (RANSAC); red = rejected by the gate',
        'camera view: tag outlines + ids, cube axes, yellow lines = shaft lines, yellow box = ROI window, light-blue ellipse = predicted 3-sigma',
        f'benchmarks: benchmarks/BENCHMARK_<commit>.md   docs: docs/RIGID_BODY_FILTER.md, docs/ROI_REDETECTION.md'])
    parts.append(p)
    lst = os.path.join(tmp, 'list.txt')
    with open(lst, 'w') as fh:
        fh.writelines(f"file '{x}'\n" for x in parts)
    out = os.path.join(OUT, f'shinai_full_demo_{sha}.mp4')
    sh(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', out])
    shutil.rmtree(tmp)
    dur = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', out], text=True))
    print(f'\nwrote {os.path.relpath(out, ROOT)}  ({dur:.0f} s, {os.path.getsize(out) / 1e6:.0f} MB)')


if __name__ == '__main__':
    sys.exit(main())
