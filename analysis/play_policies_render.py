#!/usr/bin/env python3
"""Render analysis/play_policies.py results for the gallery (prompt 267): per held-out bout one MuJoCo video, the
RECORDED bout on top and the two imitation agents (duel: they only see each other) below, same start, same clock.

    MUJOCO_GL=egl python analysis/play_policies_render.py RUN_DIR [--out data/gallery/policies]

Copies report.json and the recon_*.png plots next to the videos (the gallery reads them from there).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
os.environ.setdefault('MUJOCO_GL', 'egl')
from policy.duel import CONTACT_M, Fencer, ffmpeg_exe, render  # noqa: E402
from policy.features import RATE, closest  # noqa: E402
from play_policies import D_HEADS, hit_check, other_frame  # noqa: E402


def recs_for(PA, PB, head_A, head_B):
    recs, prev, score = [], None, {'A': 0, 'B': 0}
    state = {'last_contact': -1e9, 'last_hit': {'A': -1e9, 'B': -1e9}}
    for j in range(len(PA)):
        t = j / RATE
        s = {'A': {'p1': PA[j, :3].copy(), 'p2': PA[j, 3:].copy()},
             'B': {'p1': other_frame(PB[j, :3]), 'p2': other_frame(PB[j, 3:])}}
        for n in s:
            s[n]['v1'] = (s[n]['p1'] - prev[n]['p1']) * RATE if prev else np.zeros(3)
            s[n]['v2'] = (s[n]['p2'] - prev[n]['p2']) * RATE if prev else np.zeros(3)
        prev = s
        dist = closest(s['A']['p1'], s['A']['p2'], s['B']['p1'], s['B']['p2'])
        hits = hit_check(s, t, dist, head_A, head_B, state)
        for h in hits:
            score[h['striker']] += 1
        recs.append({'t': t, 'A': s['A'], 'B': s['B'], 'dist': dist, 'contact': dist < CONTACT_M, 'hits': hits,
                     'score': dict(score)})
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'gallery', 'policies'))
    ap.add_argument('--height', type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fencers = (Fencer('A', None), Fencer('B', None, D_HEADS, turned=True))
    ff = ffmpeg_exe()
    for npz in sorted(glob.glob(os.path.join(a.run, 'traj_*.npz'))):
        b = os.path.basename(npz)[5:-4]
        z = np.load(npz)
        parts = []
        for kind, note in (('rec', 'RECORDED bout (the player, both sides)'),
                           ('duel', 'IMITATION AGENTS: simulated, both policies held out on this bout')):
            recs = recs_for(z[f'{kind}_A'], z[f'{kind}_B'], z['head_A'], z['head_B'])
            mp = os.path.join(a.out, f'_{b}_{kind}.mp4')
            render(recs, fencers, mp, f'{b}  {"recorded" if kind == "rec" else "two agents"}', h=a.height, note=note)
            parts.append(mp)
        out = os.path.join(a.out, f'{b}_recorded_vs_agents.mp4')
        subprocess.run([ff, '-y', '-loglevel', 'error', '-i', parts[0], '-i', parts[1], '-filter_complex', 'vstack=2',
                        '-c:v', 'libx264', '-crf', '26', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags',
                        '+faststart', out], check=True)
        for p in parts:
            os.remove(p)
        png = os.path.join(a.run, f'recon_{b}.png')
        if os.path.exists(png):
            shutil.copy(png, os.path.join(a.out, f'{b}_recon.png'))
        print('wrote', out)
    shutil.copy(os.path.join(a.run, 'report.json'), os.path.join(a.out, 'report.json'))


if __name__ == '__main__':
    main()
