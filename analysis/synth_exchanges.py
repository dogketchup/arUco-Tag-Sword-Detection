#!/usr/bin/env python3
"""Synthetic fencing exchanges for analysis: scripted techniques run through the REAL exchange engine.

    python analysis/synth_exchanges.py [--n 300] [--seed 0] [--url http://127.0.0.1:8080/play-record-data]
                                       [--out data/game/exchanges_synth]          (tools venv: needs playwright)

Each exchange is a random combination from a small technique library, written in each fencer's own frame
(x right, y up, -z toward the opponent; the hands' position and the blade direction per key):
  tempo 1  A attacks: zornhau | oberhau_left | scheitelhau | unterhau_right | zwerchhau | thrust
  tempo 2  B answers A's replayed attack: counter_zornhau (bind) | high_block | side_block | late_block | none |
           counter_attack (no defence, a simultaneous strike: doubles)  + riposte: thrust | cut | none
  tempo 3  A answers B's riposte: hold | counter_parry (+ a riposte thrust; tempo 4: B holds)
with random tempo speed (0.8-1.25x), defence timing error (+-0.12 s; late_block +0.3 s), target offsets (+-6-8 cm)
and small hand noise. Defences are AIMED: the attacker's planned blade path is reconstructed with the engine's own
interpolation, and the defender's blade is put across it (perpendicular, in the defender's frontal plane, within
reach of the right shoulder), approached in the defence's own way; ripostes and the counter-parry aim at the head /
the riposte's path the same way. The engine (static/play_record.js, runScripted in headless Chromium) does the physics, events and labels exactly
as for a recording; the INTENT is stored next to them (meta.intent) so the labels can be checked.

Output: data/game/exchanges_synth/<id>.json (meta.synthetic = true; kept apart from data/game/exchanges/ and from every
capture / recording) and synth_report.json:
  - outcomes by attack x defence;
  - parry rates;
  - cut-classifier agreement with the intended attack / riposte;
  - tempo counts.
Then `python analysis/play_exchanges.py --exchanges data/game/exchanges_synth --out data/game/synth` gives the
training rows.
"""
import argparse
import asyncio
import collections
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- technique library: [t, hand, blade dir], own frame, times from the tempo start (seconds at speed 1)
R_SH = [0.24, 1.45, -0.10]


def attack(name, s, dx, dy):
    end = lambda h, d: [[0.7 * s, [h[0] + dx, h[1] + dy, h[2]], d], [1.2 * s, [h[0] + dx, h[1] + dy, h[2]], d]]
    if name == 'zornhau':
        return [[0.35 * s, R_SH, [0.3, 0.8, 0.5]], [0.52 * s, [0.2, 1.5, -0.38], [-0.15, 0.75, -0.65]]] + end([0.12, 1.48, -0.62], [-0.12, 0.04, -1])
    if name == 'oberhau_left':
        return [[0.35 * s, [-0.24, 1.45, -0.1], [-0.3, 0.8, 0.5]], [0.52 * s, [-0.2, 1.5, -0.38], [0.15, 0.75, -0.65]]] + end([-0.12, 1.48, -0.62], [0.12, 0.04, -1])
    if name == 'scheitelhau':
        return [[0.35 * s, [0.02, 1.55, -0.1], [0, 0.7, 0.7]], [0.52 * s, [0.02, 1.55, -0.4], [0, 0.6, -0.8]]] + end([0.0, 1.47, -0.62], [0, 0.08, -1])
    if name == 'unterhau_right':
        return [[0.35 * s, [0.25, 0.95, -0.15], [0.45, -0.35, -0.8]], [0.52 * s, [0.15, 1.05, -0.4], [0.1, -0.05, -1]]] + end([0.05, 1.3, -0.62], [-0.15, 0.3, -1])   # rising to the head (the only target)
    if name == 'zwerchhau':
        return [[0.35 * s, [0.3, 1.5, -0.1], [0.8, 0.3, 0.4]], [0.52 * s, [0.2, 1.5, -0.35], [0.4, 0.2, -0.9]]] + end([0.05, 1.5, -0.58], [-0.2, 0.08, -1])
    if name == 'thrust':
        return [[0.35 * s, [0.06, 1.25, -0.15], [0, 0.15, -1]]] + end([0.04, 1.45, -0.8], [0, 0.12, -1])
    raise ValueError(name)


# ---- targeting: where the attacker's blade will be, and a defender's blade across it
import math  # noqa: E402

D_OPP = 1.8
GUARD = ([0.06, 1.12, -0.24], [0.0, 0.6, -1.0])        # HAND_REST, the blade direction of Q_NEUTRAL (own frame)
LEAD = 0.05                                             # runScripted(fromStart) puts the start pose 0.05 s before


def _n(v):
    m = math.sqrt(sum(c * c for c in v)) or 1.0
    return [c / m for c in v]


def path(keys, start=GUARD):
    """The engine's scripted() interpolation (smoothstep between keys, hand lerp, direction ~ slerp) in the fencer's
    own frame, with the start pose first as runScripted(fromStart) does. -> pose(t) = (hand, dir)."""
    full = [[0.0, start[0], start[1]]] + [[k[0] + LEAD, k[1], k[2]] for k in keys]

    def pose(t):
        i = 0
        while i < len(full) - 2 and full[i + 1][0] <= t:
            i += 1
        ta, ha, da = full[i]
        tb, hb, db = full[min(i + 1, len(full) - 1)]
        u = min(1.0, max(0.0, (t - ta) / max(1e-6, tb - ta)))
        e = u * u * (3 - 2 * u)
        return [ha[j] + (hb[j] - ha[j]) * e for j in range(3)], _n([_n(da)[j] + (_n(db)[j] - _n(da)[j]) * e for j in range(3)])
    return pose


def other_frame(v, is_dir=False):
    """A point / direction in one fencer's own frame -> the other's (they face each other D_OPP apart)."""
    return [-v[0], v[1], -v[2]] if is_dir else [-v[0], v[1], -v[2] - D_OPP]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def intercept(att_pose, t_c, at=0.7):
    """The defender's hand + blade direction (in the DEFENDER's frame) that put its blade across the attacker's blade at
    time t_c, at `at` of the way from the attacker's guard to its tip: perpendicular to it in the defender's frontal
    plane, pointing up, the hand as close to the defender's right shoulder as the contact allows."""
    h, d = att_pose(t_c)
    h, d = other_frame(h), other_frame(d, True)
    g = [h[j] + d[j] * (0.27 - 0.05) for j in range(3)]
    tip = [h[j] + d[j] * 1.05 for j in range(3)]
    P = [g[j] + (tip[j] - g[j]) * at for j in range(3)]
    db = cross(d, [0, 0, -1])
    if math.sqrt(sum(c * c for c in db)) < 0.25:          # a thrust straight at the defender: a blade beside it, upright
        db = [-0.35 if P[0] > 0 else 0.35, 1.0, -0.2]
    db = _n(db)
    if db[1] < 0:
        db = [-c for c in db]
    sh = [0.2, 1.42, 0.0]
    best = None
    for c in [0.35 + 0.05 * k for k in range(13)]:
        hand = [P[j] - db[j] * c for j in range(3)]
        dist = math.dist(hand, sh)
        if best is None or dist < best[0]:
            best = (dist, hand)
    hand = best[1]
    if best[0] > 0.62:                                 # out of reach: as far as the arms go
        hand = [sh[j] + (hand[j] - sh[j]) * 0.62 / best[0] for j in range(3)]
    return hand, db


def defence(name, att_pose, t_arrive, d, rng):
    """B's answer (keys in B's frame, exchange clock: B's first tempo starts at 0 like A's attack); t_arrive = when
    the attack reaches B; d = timing error. Returns (keys, end time, the bind pose or None)."""
    if name == 'none':
        return [], t_arrive, None
    if name == 'counter_attack':                        # no defence: strike at the same moment
        return [[t_arrive - 0.35, [0.06, 1.25, -0.15], [0, 0.15, -1]], [t_arrive, [0.04, 1.45, -0.8], [0, 0.12, -1]],
                [t_arrive + 0.4, [0.04, 1.45, -0.8], [0, 0.12, -1]]], t_arrive + 0.4, None
    t_c = t_arrive - 0.1
    hand, db = intercept(att_pose, t_c, at=rng.uniform(0.55, 0.8))
    t = t_c + d + (0.3 if name == 'late_block' else 0.0)
    if name == 'counter_zornhau':                       # strike into the blade from above right, pressing forward
        appr = [[hand[0] + 0.12, hand[1] + 0.25, hand[2] + 0.12], _n([db[0] + 0.3, db[1] + 0.8, db[2] + 0.5])]
        hit = [hand[0], hand[1], hand[2] - 0.04]
    elif name == 'side_block':
        appr = [[hand[0] + (0.2 if hand[0] > 0 else -0.2), hand[1], hand[2] + 0.05], db]
        hit = hand
    else:                                               # high_block / late_block: from above
        appr = [[hand[0], hand[1] + 0.2, hand[2] + 0.1], db]
        hit = hand
    return [[max(0.06, t - 0.28), appr[0], appr[1]], [t - 0.02, hit, db], [t + 0.15, hit, db]], t + 0.15, (hit, db)


A_HEAD = [0.0, 1.62, -D_OPP]                              # the opponent's head in the own frame


def riposte(name, t0, bind):
    """From the bind: first disengage under the opponent's blade to the other side (Durchwechseln: a thrust straight from
    the bind runs into the opponent's blade frozen there), then thrust or cut at the head."""
    if name == 'none':
        return []
    h = bind[0] if bind else [0.06, 1.3, -0.3]
    side = -1 if h[0] > 0 else 1
    dis = [h[0] + side * 0.25, h[1] - 0.18, h[2] + 0.2]
    # the frozen blade lies on the line between the heads: the riposte goes around it, a thrust at the face, a cut at
    # the side of the head, both from the disengaged side (only the head is a target)
    if name == 'thrust':                              # the blade is aimed during the disengage, then driven straight
        tgt = [side * 0.05, 1.58, -D_OPP]
        d0 = _n([tgt[j] - dis[j] for j in range(3)])
        end = [tgt[j] - d0[j] * 1.0 for j in range(3)]
        return [[t0 + 0.3, dis, d0], [t0 + 0.42, dis, d0], [t0 + 0.68, end, d0], [t0 + 1.1, end, d0]]
    keys = [[t0 + 0.18, dis, _n([side * 0.2, 0.5, -1])]]
    if name == 'cut':
        up_ = [dis[0] + side * 0.05, 1.5, -0.12]
        tgt = [side * 0.14, 1.6, -D_OPP]
        dc = _n([tgt[j] - [dis[0] * 0.6, 1.48, -0.6][j] for j in range(3)])
        end = [tgt[j] - dc[j] * 1.0 for j in range(3)]
        return keys + [[t0 + 0.38, up_, _n([side * 0.3, 0.8, 0.5])], [t0 + 0.62, end, dc], [t0 + 1.0, end, dc]]
    raise ValueError(name)


ATTACKS = ['zornhau', 'oberhau_left', 'scheitelhau', 'unterhau_right', 'zwerchhau', 'thrust']
DEFENCES = ['counter_zornhau', 'high_block', 'side_block', 'late_block', 'none', 'counter_attack']
RIPOSTES = ['thrust', 'cut', 'none']
THIRD = ['hold', 'counter_parry']


def jitter(keys, rng, sd=0.012):
    return [[k[0], [v + rng.gauss(0, sd) for v in k[1]], k[2]] for k in keys]


def make_spec(rng):
    a, dfn = rng.choice(ATTACKS), rng.choice(DEFENCES)
    rip = 'none' if dfn in ('none', 'counter_attack') else rng.choice(RIPOSTES)
    third = rng.choice(THIRD)
    s = rng.uniform(0.8, 1.25)
    d = rng.uniform(-0.12, 0.12)
    dx, dy = rng.uniform(-0.06, 0.06), rng.uniform(-0.08, 0.08)
    ka = jitter(attack(a, s, dx, dy), rng)
    a_pose = path(ka)
    t_arrive = 0.7 * s + LEAD
    kd, t_end, bind = defence(dfn, a_pose, t_arrive, d, rng)
    kr = riposte(rip, t_end, bind) if kd else []
    kb = jitter(kd + kr, rng) if kd else None
    tempos = [{'who': 'A', 'keys': ka}, {'who': 'B', 'keys': kb}]
    if third == 'hold' or not kr:
        tempos.append({'who': 'A', 'keys': None})
    else:
        # A blocks B's riposte where it will be (A's tempo starts about when B's parry froze it), then thrusts
        b_pose = path(kb)
        t_r = kr[0][0] + LEAD
        t_s = (kd[1][0] + LEAD) if len(kd) > 1 else t_end
        hand, db = intercept(b_pose, t_r - 0.1, at=rng.uniform(0.55, 0.8))
        tb = max(0.12, t_r - 0.12 - t_s + rng.uniform(-0.08, 0.08))
        d0 = _n([A_HEAD[j] - hand[j] for j in range(3)])
        end = [A_HEAD[j] - d0[j] * 1.0 for j in range(3)]
        tempos.append({'who': 'A', 'keys': jitter([[tb, hand, db], [tb + 0.3, hand, db], [tb + 0.65, end, d0], [tb + 1.05, end, d0]], rng)})
        tempos.append({'who': 'B', 'keys': None})
    intent = {'attack': a, 'defence': dfn, 'riposte': rip, 'third': third if kr else 'hold', 'speed': round(s, 3),
              'defence_offset_s': round(d, 3), 'target_offset_m': [round(dx, 3), round(dy, 3)]}
    return tempos, intent


async def generate(url, n, seed, out):
    from playwright.async_api import async_playwright
    rng = random.Random(seed)
    os.makedirs(out, exist_ok=True)
    res = []
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page()
        errs = []
        pg.on('pageerror', lambda e: errs.append(str(e)[:300]))
        await pg.goto(url)
        await pg.wait_for_function('!!window.__playRecord && typeof window.__playRecord.runScripted === "function"', timeout=120000)
        await pg.evaluate("() => { const c = document.getElementById('rdAutoUpload'); if (c) c.checked = false; }")
        for i in range(n):
            tempos, intent = make_spec(rng)
            x = await pg.evaluate('([t, o]) => window.__playRecord.runScripted(t, o)',
                                  [tempos, {'fromStart': True, 'noSave': True, 'synthetic': 'scripted (analysis/synth_exchanges.py)'}])
            x['meta']['intent'] = intent
            x['meta']['synthetic'] = True
            x['meta']['exchange_id'] = f"synth{seed:03d}_{i:04d}"
            with open(os.path.join(out, x['meta']['exchange_id'] + '.json'), 'w') as fh:
                json.dump(x, fh, separators=(',', ':'))
            res.append(x)
        await b.close()
    if errs:
        print('page errors:', errs[:3])
    return res


def report(xs):
    by = collections.defaultdict(collections.Counter)
    parry = collections.Counter()
    tot = collections.Counter()
    cut_ok, cut_n, conf = 0, 0, collections.Counter()
    rip_ok, rip_n = 0, 0
    tempos = collections.Counter()
    for x in xs:
        it, o = x['meta']['intent'], x['outcome'] or {}
        res = o.get('type')
        if res == 'hit':
            res = f"{o['by']}_wins"
        by[f"{it['attack']} vs {it['defence']}"][res] += 1
        tot[it['defence']] += 1
        if any(e['type'] == 'blade_contact' and e.get('parry') and e.get('defender') == 'B' for e in x['events']):
            parry[it['defence']] += 1
        t1 = x['tempos'][0]
        cut_n += 1
        got = (t1.get('cut') or {}).get('cut')
        conf[(it['attack'], got)] += 1
        want = it['attack']
        cut_ok += got == want or (want == 'zornhau' and got in ('zornhau', 'oberhau_right'))
        if it['riposte'] != 'none' and len(x['tempos']) > 1 and x['tempos'][1]['active'] == 'B':
            rip_n += 1
            g2 = (x['tempos'][1].get('cut') or {}).get('cut')
            rip_ok += (it['riposte'] == 'thrust' and g2 == 'thrust') or (it['riposte'] == 'cut' and g2 not in ('thrust', 'none', None))
        tempos[len(x['tempos'])] += 1
    out = {
        'exchanges': len(xs),
        'outcomes_overall': dict(collections.Counter(((x['outcome'] or {}).get('type') == 'hit' and f"{x['outcome']['by']}_wins") or (x['outcome'] or {}).get('type') for x in xs)),
        'parry_rate_by_defence': {d: round(parry[d] / tot[d], 3) for d in sorted(tot)},
        'outcome_by_attack_x_defence': {k: dict(v) for k, v in sorted(by.items())},
        'attack_cut_label_agreement': round(cut_ok / max(cut_n, 1), 3),
        'attack_cut_confusion': {f'{a} -> {g}': n for (a, g), n in sorted(conf.items())},
        'riposte_label_agreement': round(rip_ok / max(rip_n, 1), 3),
        'tempos_per_exchange': dict(sorted(tempos.items())),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--url', default='http://127.0.0.1:8080/play-record-data')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'game', 'exchanges_synth'))
    a = ap.parse_args()
    xs = asyncio.run(generate(a.url, a.n, a.seed, a.out))
    r = report(xs)
    json.dump(r, open(os.path.join(a.out, 'synth_report.json'), 'w'), indent=1)
    print(json.dumps(r, indent=1))


if __name__ == '__main__':
    main()
