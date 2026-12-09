#!/usr/bin/env python3
"""Two imitation policies fence each other (self-play inference), scored and rendered in MuJoCo.

    python -m policy.duel [--a data/models/policy] [--b <bundle>] [--seconds 20] [--seed 0]
                          [--out data/fights/shinai_takes_20261129/policy_duel] [--udp 127.0.0.1:5005] [--no-video]

Setup: fencer A's head is at the origin of the world frame (camera_upright: x right, y forward, z up), which is
exactly the frame A was trained in. Fencer B stands --distance m in front, turned 180 deg, so B also sees the world
from its own head. Every 1/60 s each policy observes:
- its own sword (its previous output, closed loop);
- the other's sword (transformed into its own frame);
- the other's head and torso.

It then steps its Runner (temporal ensembling, speed caps, workspace box, fixed blade length).

Scoring (the fight_keyframes rules, simplified):
- CONTACT: the blades within 4 cm.
- HIT: the outer 65 % of a blade reaches the other's head (sphere) or torso (capsule) within 3 cm at > 1 m/s,
  with no blade contact in the 0.2 s before (that is a parry), and at most one hit per fencer per second.
These are labels for looking at, not a validated referee.

Execution: re-plan every 4 steps (default). --replan 0 = temporal ensembling every step, which runs away to the speed
cap within ~3 s (kept to show the failure).

Start: each fencer begins in the training data's guard pose plus a random offset (--seed), so runs differ; --jitter
adds per-step noise to the actions.

Outputs (--out):
- duel_<tag>.mp4: two MuJoCo views (side, and behind A) with tip trails, a contact marker, hit flashes, the score;
- duel_<tag>.csv: per step both swords in world coordinates, the blade distance, events;
- duel_<tag>.json: summary (hits, contacts, speeds, inference latency).
--udp also streams both swords live (sword_1 = A, sword_2 = B) to the MuJoCo viewer / web UI, paced at 60 Hz.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy.features import RATE, closest  # noqa: E402
from policy.runtime import Runner, load_meta, make_backend  # noqa: E402

HEAD_R, TORSO_R = 0.11, 0.17
BODY = {'head': np.array([0.0, -0.10, 0.0]), 'top': np.array([0.0, -0.12, -0.25]), 'bot': np.array([0.0, -0.12, -0.75])}
CONTACT_M = 0.04
HIT_MARGIN = 0.03
MIN_HIT_SPEED = 1.0
PARRY_WINDOW = 0.20
HIT_DEBOUNCE = 1.0
STRIKE_FROM = 0.35          # the outer 65 % of the blade strikes
RGBA = {'A': (0.95, 0.62, 0.05, 1.0), 'B': (0.20, 0.50, 0.95, 1.0)}
BGR = {'A': (13, 158, 242), 'B': (242, 128, 51)}


class Fencer:
    """Local (own head) frame <-> world. A: identity. B: rotated 180 deg about z, head at (0, D, 0)."""

    def __init__(self, name, runner, D=0.0, turned=False):
        self.name, self.r = name, runner
        c, s = (-1.0, 0.0) if turned else (1.0, 0.0)
        self.R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        self.t = np.array([0.0, D, 0.0])

    def to_world(self, p):
        return self.R @ np.asarray(p, float) + self.t

    def to_local(self, p):
        return self.R.T @ (np.asarray(p, float) - self.t)

    def vec_world(self, v):
        return self.R @ np.asarray(v, float)

    def vec_local(self, v):
        return self.R.T @ np.asarray(v, float)

    def body_world(self):
        return {k: self.to_world(v) for k, v in BODY.items()}

    def sword_world(self):
        s = self.r.own()
        return {'p1': self.to_world(s['p1']), 'p2': self.to_world(s['p2']),
                'v1': self.vec_world(s['v1']), 'v2': self.vec_world(s['v2'])}

    def observe(self, other):
        """The other fencer's sword and body in this fencer's frame (the features' 'other' and 'body')."""
        sw = other.sword_world()
        o = {'p1': self.to_local(sw['p1']), 'p2': self.to_local(sw['p2']),
             'v1': self.vec_local(sw['v1']), 'v2': self.vec_local(sw['v2'])}
        b = other.body_world()
        head, top = self.to_local(b['head']), self.to_local(b['top'])
        return o, {'head': head, 'torso': top[:2]}


def seg_point(a, b, p):
    d = b - a
    u = np.clip((p - a) @ d / max(d @ d, 1e-12), 0, 1)
    return float(np.linalg.norm(a + d * u - p))


def strike(sw, body):
    """Closest approach of the striking part of the blade to the body: (gap to the surface, part, point index)."""
    best = (np.inf, '', None)
    for s in np.linspace(STRIKE_FROM, 1.0, 14):
        p = sw['p1'] + (sw['p2'] - sw['p1']) * s
        g_head = np.linalg.norm(p - body['head']) - HEAD_R
        g_torso = seg_point(body['top'], body['bot'], p) - TORSO_R
        for g, part in ((g_head, 'head'), (g_torso, 'torso')):
            if g < best[0]:
                best = (g, part, s)
    return best


def run_duel(runner_a, runner_b, seconds=20.0, distance=1.42, seed=0, jitter=0.0, start_spread=0.05, on_step=None):
    """-> per-step records (world frame) and the event list."""
    rng = np.random.default_rng(seed)
    D = distance - 0.10                     # the other's head as seen from each camera = distance
    A, B = Fencer('A', runner_a), Fencer('B', runner_b, D, turned=True)
    for f in (A, B):
        g = np.array(f.r.meta['guard'], float)
        g[:3] += rng.normal(0, start_spread, 3)
        g[3:] += rng.normal(0, start_spread * 2, 3)
        f.r.reset(g)
    n = int(seconds * RATE)
    recs, events = [], []
    last_contact, last_hit = -1e9, {'A': -1e9, 'B': -1e9}
    score = {'A': 0, 'B': 0}
    for k in range(n):
        t = k / RATE
        oa, ba = A.observe(B)
        ob, bb = B.observe(A)
        A.r.step(oa, ba)
        B.r.step(ob, bb)
        if jitter:
            for f in (A, B):
                f.r.p = f.r._safe(f.r.p + rng.normal(0, jitter, 6))
        sa, sb = A.sword_world(), B.sword_world()
        dist = closest(sa['p1'], sa['p2'], sb['p1'], sb['p2'])
        contact = dist < CONTACT_M
        if contact:
            if t - last_contact > 0.3:
                events.append({'t': round(t, 3), 'type': 'contact', 'dist_m': round(dist, 3)})
            last_contact = t
        hit_now = []
        for me, sw, other in (('A', sa, B), ('B', sb, A)):
            gap, part, s = strike(sw, other.body_world())
            if gap > HIT_MARGIN or t - last_hit[me] < HIT_DEBOUNCE or t - last_contact <= PARRY_WINDOW:
                continue
            v = sw['v1'] + (sw['v2'] - sw['v1']) * s
            speed = float(np.linalg.norm(v))
            if speed < MIN_HIT_SPEED:
                continue
            last_hit[me] = t
            score[me] += 1
            p = sw['p1'] + (sw['p2'] - sw['p1']) * s
            ev = {'t': round(t, 3), 'type': 'hit', 'striker': me, 'part': part, 'speed_mps': round(speed, 2),
                  'point': np.round(p, 3).tolist()}
            events.append(ev)
            hit_now.append(ev)
        recs.append({'t': t, 'A': sa, 'B': sb, 'dist': dist, 'contact': contact, 'hits': hit_now,
                     'score': dict(score)})
        if on_step:
            on_step(k, t, sa, sb)
    return recs, events, (A, B)


# ------------------------------------------------------------------------------------------------ rendering
def mjcf(len_a, len_b, D):
    def sword(n, L, c):
        cs = ' '.join(f'{v:g}' for v in c)
        return f'''
    <body name="{n}" mocap="true" pos="0 0 -9">
      <geom type="box" size="0.03 0.03 0.03" rgba="0.08 0.08 0.08 1"/>
      <geom type="cylinder" size="0.017 0.125" pos="0 0 -0.155" rgba="0.93 0.93 0.9 1"/>
      <geom name="{n}_blade" type="capsule" fromto="0 0 0.03 0 0 {L - 0.03}" size="0.014" rgba="{cs}"/>
      <geom type="box" size="0.03 0.03 0.03" pos="0 0 {L}" rgba="0.08 0.08 0.08 1"/>
    </body>'''

    def person(n, rgba):
        return f'''
    <body name="{n}_body" mocap="true" pos="0 0 -9">
      <geom type="sphere" size="{HEAD_R}" rgba="{rgba}"/>
      <geom type="capsule" fromto="0 -0.02 -0.25 0 -0.02 -0.75" size="{TORSO_R}" rgba="{rgba}"/>
    </body>'''
    return f'''
<mujoco model="policy_duel">
  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/>
    <quality shadowsize="0"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.24 0.25 0.27" rgb2="0.19 0.2 0.22" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="10 10" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0.5 {D / 2:g} 3" dir="0 0 -1"/>
    <geom type="plane" size="4 4 0.05" pos="0 {D / 2:g} -1.55" material="grid"/>
    {person('A', '0.75 0.62 0.4 0.55')}{person('B', '0.45 0.58 0.8 0.55')}
    {sword('A', len_a, RGBA['A'])}{sword('B', len_b, RGBA['B'])}
    <body name="hit" mocap="true" pos="0 0 -9"><geom type="sphere" size="0.07" rgba="1 0.1 0.1 0.7"/></body>
    <body name="contact" mocap="true" pos="0 0 -9"><geom type="sphere" size="0.04" rgba="1 0.9 0.1 0.9"/></body>
  </worldbody>
</mujoco>'''


def quat_from(p1, p2):
    import mujoco
    z = p2 - p1
    z = z / max(np.linalg.norm(z), 1e-9)
    y = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.95 else np.array([0, 1.0, 0])
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).reshape(-1))
    return q


def ffmpeg_exe():
    import shutil
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def render(recs, fencers, out_mp4, title, fps=30, h=420, note='self-play of the imitation policy: simulated, not a recording'):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import cv2
    import mujoco
    A, B = fencers
    D = B.t[1]
    la = float(np.linalg.norm(recs[0]['A']['p2'] - recs[0]['A']['p1']))
    lb = float(np.linalg.norm(recs[0]['B']['p2'] - recs[0]['B']['p1']))
    m = mujoco.MjModel.from_xml_string(mjcf(la, lb, D))
    d = mujoco.MjData(m)
    w = int(h * 4 / 3)
    r = mujoco.Renderer(m, h, w)
    cams = []
    for az, dist, el in ((0.0, 3.0, -12.0), (90.0, 2.4, -16.0)):     # side view; behind fencer A
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = [0, D / 2, -0.3]
        c.distance, c.azimuth, c.elevation = dist, az, el
        cams.append(c)
    mid = {n: m.body(n).mocapid[0] for n in ('A', 'B', 'A_body', 'B_body', 'hit', 'contact')}
    d.mocap_pos[mid['A_body']] = A.body_world()['head']
    d.mocap_pos[mid['B_body']] = B.body_world()['head']
    d.mocap_quat[mid['B_body']] = [0, 0, 0, 1.0]                     # turned 180 deg about z
    tmp = out_mp4[:-4] + '_tmp.avi'
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), fps, (2 * w, h + 56))
    step = int(round(RATE / fps))
    flash_until, flash = -1.0, ''
    trail = {'A': [], 'B': []}
    for i in range(0, len(recs), step):
        rec = recs[i]
        for j in range(max(0, i - step + 1), i + 1):
            for ev in recs[j]['hits']:
                flash_until = rec['t'] + 0.8
                flash = f"HIT: {ev['striker']} -> {'B' if ev['striker'] == 'A' else 'A'}'s {ev['part']} ({ev['speed_mps']} m/s)"
                d.mocap_pos[mid['hit']] = ev['point']
        if rec['t'] > flash_until:
            d.mocap_pos[mid['hit']] = [0, 0, -9]
        for n in ('A', 'B'):
            sw = rec[n]
            d.mocap_pos[mid[n]] = sw['p1']
            d.mocap_quat[mid[n]] = quat_from(sw['p1'], sw['p2'])
            trail[n] = (trail[n] + [sw['p2'].copy()])[-12:]
        d.mocap_pos[mid['contact']] = ((rec['A']['p2'] + rec['B']['p2']) / 2 if rec['contact'] else [0, 0, -9])
        mujoco.mj_forward(m, d)
        views = []
        for c in cams:
            r.update_scene(d, c)
            for n in ('A', 'B'):
                for p in trail[n]:
                    if r.scene.ngeom >= r.scene.maxgeom:
                        break
                    g = r.scene.geoms[r.scene.ngeom]
                    rgba = np.array(RGBA[n], np.float32)
                    rgba[3] = 0.6
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.01, 0, 0]), p, np.eye(3).ravel(), rgba)
                    r.scene.ngeom += 1
            views.append(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        frame = np.hstack(views)
        cv2.putText(frame, 'side', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, 'behind A', (w + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        if rec['contact']:
            cv2.putText(frame, 'BLADE CONTACT', (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 220, 255), 2, cv2.LINE_AA)
        if rec['t'] <= flash_until:
            cv2.rectangle(frame, (0, 0), (2 * w - 1, h - 1), (40, 40, 230), 5)
            cv2.putText(frame, flash, (w + 10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 255), 2, cv2.LINE_AA)
        bar = np.full((56, 2 * w, 3), 24, np.uint8)
        cv2.putText(bar, f"{title}   t = {rec['t']:5.2f} s", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(bar, f"A (gold) {rec['score']['A']}", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BGR['A'], 2, cv2.LINE_AA)
        cv2.putText(bar, f"B (blue) {rec['score']['B']}", (170, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BGR['B'], 2, cv2.LINE_AA)
        cv2.putText(bar, f"blade gap {rec['dist'] * 100:5.1f} cm", (330, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(bar, note, (2 * w - tw - 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
        vw.write(np.vstack([frame, bar]))
    vw.release()
    r.close()
    exe = ffmpeg_exe()
    if exe:
        subprocess.run([exe, '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '26', '-preset', 'veryfast',
                        '-pix_fmt', 'yuv420p', out_mp4], check=True)
        os.remove(tmp)
        return out_mp4
    os.replace(tmp, out_mp4[:-4] + '.avi')
    return out_mp4[:-4] + '.avi'


def summarize(recs, events, fencers, a_name, b_name, seconds, seed):
    sp = {n: np.array([np.linalg.norm(r[n]['v2']) for r in recs]) for n in ('A', 'B')}
    hits = [e for e in events if e['type'] == 'hit']
    lat = np.array(fencers[0].r.lat + fencers[1].r.lat) * 1000
    r0 = fencers[0].r
    return {'a': a_name, 'b': b_name, 'seconds': seconds, 'seed': seed,
            'execution': f'replan every {r0.replan} steps' if r0.replan else f'temporal ensembling, ens_k {r0.ens_k}',
            'score': recs[-1]['score'] if recs else {},
            'hits': len(hits), 'hits_by_part': {p: sum(e['part'] == p for e in hits) for p in ('head', 'torso')},
            'contacts': sum(e['type'] == 'contact' for e in events),
            'blade_gap_median_m': round(float(np.median([r['dist'] for r in recs])), 3),
            'tip_speed_p50_p95': {n: [round(float(np.percentile(v, 50)), 2), round(float(np.percentile(v, 95)), 2)]
                                  for n, v in sp.items()},
            'at_speed_cap_share': {n: round(float(np.mean(v > 0.98 * fencers[i].r.vmax[1])), 3)
                                   for i, (n, v) in enumerate(sp.items())},
            'inference_ms_p50_p99': [round(float(np.median(lat)), 3), round(float(np.percentile(lat, 99)), 3)],
            'events': events}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', default='data/models/policy', help='bundle for fencer A (gold)')
    ap.add_argument('--b', default=None, help='bundle for fencer B (blue); default = the same as A')
    ap.add_argument('--backend', default='torch', choices=['torch', 'onnx', 'openvino'])
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--distance', type=float, default=1.42, help="the other's head seen from each camera, m (data median 1.42)")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--runs', type=int, default=1, help='several seeds: seed, seed+1, ...; the video is made for the first')
    ap.add_argument('--jitter', type=float, default=0.0, help='m of per-step noise on each sword')
    ap.add_argument('--replan', type=int, default=4, help='steps of each chunk executed before predicting again; 0 = '
                    'temporal ensembling (unstable: shows the runaway)')
    ap.add_argument('--ens', type=float, default=0.1)
    ap.add_argument('--out', default='data/fights/shinai_takes_20261129/policy_duel')
    ap.add_argument('--udp', default=None, help='also stream both swords live to host:port (paced at 60 Hz)')
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()
    b_path = a.b or a.a
    ia = make_backend(a.a, a.backend, a.device)
    ib = ia if b_path == a.a else make_backend(b_path, a.backend, a.device)
    print(f'A: {a.a} | B: {b_path} | {ia.name}')
    os.makedirs(a.out, exist_ok=True)
    tag_ab = os.path.basename(os.path.normpath(a.a)) + ('' if b_path == a.a else '_vs_' + os.path.basename(os.path.normpath(b_path)))
    tag_ab += f'_replan{a.replan}' if a.replan else f'_ensemble{a.ens:g}'
    sender = None
    if a.udp:
        from policy.serve import message
        from shinai.stream import UdpSender, parse_destinations
        sender = UdpSender(destinations=parse_destinations(a.udp))
    all_s = []
    for run in range(a.runs):
        seed = a.seed + run
        ra = Runner(ia, load_meta(a.a), ens_k=a.ens, replan=a.replan)
        rb = Runner(ib, load_meta(b_path), ens_k=a.ens, replan=a.replan)
        t_next = time.perf_counter()

        def on_step(k, t, sa, sb):
            nonlocal t_next
            if sender and run == 0:
                now = time.time()
                sender([message('sword_1', sa, 'camera_upright', k, now), message('sword_2', sb, 'camera_upright', k, now)])
                t_next += 1.0 / RATE
                time.sleep(max(0.0, t_next - time.perf_counter()))
        recs, events, fencers = run_duel(ra, rb, a.seconds, a.distance, seed, a.jitter, on_step=on_step)
        tag = f'{tag_ab}_seed{seed}'
        s = summarize(recs, events, fencers, a.a, b_path, a.seconds, seed)
        all_s.append(s)
        with open(os.path.join(a.out, f'duel_{tag}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['t'] + [f'{n}_{k}_{c}' for n in ('A', 'B') for k in ('p1', 'p2', 'v2') for c in 'xyz'] +
                       ['blade_dist_m', 'contact', 'hit', 'score_A', 'score_B'])
            for r in recs:
                w.writerow([round(r['t'], 4)] + [round(float(x), 4) for n in ('A', 'B') for k in ('p1', 'p2', 'v2') for x in r[n][k]] +
                           [round(r['dist'], 4), int(r['contact']), ';'.join(f"{e['striker']}:{e['part']}" for e in r['hits']),
                            r['score']['A'], r['score']['B']])
        json.dump(s, open(os.path.join(a.out, f'duel_{tag}.json'), 'w'), indent=1)
        print(f"seed {seed}: score A {s['score']['A']} - B {s['score']['B']}, contacts {s['contacts']}, "
              f"tip speed p50 A {s['tip_speed_p50_p95']['A'][0]} B {s['tip_speed_p50_p95']['B'][0]} m/s, "
              f"at speed cap {s['at_speed_cap_share']}, infer {s['inference_ms_p50_p99'][0]} ms")
        if run == 0 and not a.no_video:
            out = render(recs, fencers, os.path.join(a.out, f'duel_{tag}.mp4'), f'policy duel: {tag}')
            print('video ->', out)
    if a.runs > 1:
        tot = {'runs': a.runs, 'seconds_each': a.seconds,
               'hits_per_min': round(sum(s['hits'] for s in all_s) / (a.runs * a.seconds / 60), 2),
               'contacts_per_min': round(sum(s['contacts'] for s in all_s) / (a.runs * a.seconds / 60), 2),
               'wins': {'A': sum(s['score']['A'] > s['score']['B'] for s in all_s),
                        'B': sum(s['score']['B'] > s['score']['A'] for s in all_s),
                        'draw': sum(s['score']['A'] == s['score']['B'] for s in all_s)}}
        json.dump(tot, open(os.path.join(a.out, f'duel_{tag_ab}_summary.json'), 'w'), indent=1)
        print(json.dumps(tot))


if __name__ == '__main__':
    main()
