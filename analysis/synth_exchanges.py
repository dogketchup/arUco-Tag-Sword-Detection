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
with random tempo speed (0.8-1.25x), defence timing (-0.15 .. +0.25 s), target offsets (+-6-8 cm) and small hand
noise. The engine (static/play_record.js, runScripted in headless Chromium) does the physics, events and labels exactly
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
        return [[0.35 * s, [0.25, 0.95, -0.15], [0.45, -0.35, -0.8]], [0.52 * s, [0.15, 1.05, -0.4], [0.1, -0.05, -1]]] + end([0.05, 1.15, -0.62], [-0.15, 0.15, -1])
    if name == 'zwerchhau':
        return [[0.35 * s, [0.3, 1.5, -0.1], [0.8, 0.3, 0.4]], [0.52 * s, [0.2, 1.5, -0.35], [0.4, 0.2, -0.9]]] + end([0.05, 1.5, -0.58], [-0.2, 0.08, -1])
    if name == 'thrust':
        return [[0.35 * s, [0.06, 1.25, -0.15], [0, 0.15, -1]]] + end([0.04, 1.45, -0.8], [0, 0.12, -1])
    raise ValueError(name)


def defence(name, t_hit, d, side):
    """B's answer to an attack whose blade arrives around t_hit (exchange clock); d = timing offset."""
    t = t_hit + d
    if name == 'none':
        return [], t
    if name in ('counter_zornhau', 'late_block'):
        if name == 'late_block':
            t += 0.3
        return [[t - 0.3, [0.22, 1.42, -0.12], [0.25, 0.85, 0.45]], [t - 0.05, [0.1, 1.45, -0.45], [-0.3, 0.3, -1]],
                [t + 0.3, [0.1, 1.45, -0.45], [-0.3, 0.3, -1]]], t + 0.3
    if name == 'high_block':
        return [[t - 0.2, [-0.35, 1.7, -0.35], [1, 0.12, -0.05]], [t + 0.3, [-0.35, 1.7, -0.35], [1, 0.12, -0.05]]], t + 0.3
    if name == 'side_block':                            # the side the cut comes from (in B's frame)
        x = -0.15 if side <= 0 else 0.15
        return [[t - 0.2, [x, 1.25, -0.35], [x, 1, -0.2]], [t + 0.3, [x, 1.25, -0.35], [x, 1, -0.2]]], t + 0.3
    if name == 'counter_attack':                        # no defence: strike at the same moment
        return [[t - 0.35, [0.06, 1.25, -0.15], [0, 0.15, -1]], [t, [0.04, 1.45, -0.8], [0, 0.12, -1]],
                [t + 0.4, [0.04, 1.45, -0.8], [0, 0.12, -1]]], t + 0.4
    raise ValueError(name)


def riposte(name, t0):
    if name == 'none':
        return []
    if name == 'thrust':
        return [[t0 + 0.35, [0.03, 1.46, -0.78], [-0.02, 0.12, -1]], [t0 + 0.8, [0.03, 1.46, -0.8], [-0.02, 0.12, -1]]]
    if name == 'cut':
        return [[t0 + 0.25, [0.2, 1.45, -0.15], [0.3, 0.8, 0.5]], [t0 + 0.5, [0.1, 1.48, -0.6], [-0.12, 0.04, -1]],
                [t0 + 0.9, [0.1, 1.48, -0.6], [-0.12, 0.04, -1]]]
    raise ValueError(name)


ATTACKS = ['zornhau', 'oberhau_left', 'scheitelhau', 'unterhau_right', 'zwerchhau', 'thrust']
DEFENCES = ['counter_zornhau', 'high_block', 'side_block', 'late_block', 'none', 'counter_attack']
RIPOSTES = ['thrust', 'cut', 'none']
THIRD = ['hold', 'counter_parry']
SIDE = {'zornhau': -1, 'oberhau_left': 1, 'scheitelhau': 0, 'unterhau_right': -1, 'zwerchhau': -1, 'thrust': 0}


def jitter(keys, rng, sd=0.012):
    return [[k[0], [v + rng.gauss(0, sd) for v in k[1]], k[2]] for k in keys]


def make_spec(rng):
    a, dfn = rng.choice(ATTACKS), rng.choice(DEFENCES)
    rip = 'none' if dfn in ('none', 'counter_attack') else rng.choice(RIPOSTES)
    third = rng.choice(THIRD)
    s = rng.uniform(0.8, 1.25)
    d = rng.uniform(-0.15, 0.25)
    dx, dy = rng.uniform(-0.06, 0.06), rng.uniform(-0.08, 0.08)
    ka = jitter(attack(a, s, dx, dy), rng)
    t_hit = 0.7 * s + 0.05
    kd, t_end = defence(dfn, t_hit, d, SIDE[a])
    kb = jitter(kd + riposte(rip, t_end), rng) if kd else None
    tempos = [{'who': 'A', 'keys': ka}, {'who': 'B', 'keys': kb}]
    if third == 'hold':
        tempos.append({'who': 'A', 'keys': None})
    else:                                               # a high block at the riposte's time, then a thrust
        tb = rng.uniform(0.15, 0.4)
        tempos.append({'who': 'A', 'keys': jitter([[tb, [-0.35, 1.7, -0.35], [1, 0.12, -0.05]], [tb + 0.35, [-0.35, 1.7, -0.35], [1, 0.12, -0.05]],
                                                   [tb + 0.7, [0.04, 1.45, -0.8], [0, 0.12, -1]], [tb + 1.1, [0.04, 1.45, -0.8], [0, 0.12, -1]]], rng)})
        tempos.append({'who': 'B', 'keys': None})
    intent = {'attack': a, 'defence': dfn, 'riposte': rip, 'third': third, 'speed': round(s, 3), 'defence_offset_s': round(d, 3),
              'target_offset_m': [round(dx, 3), round(dy, 3)]}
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
