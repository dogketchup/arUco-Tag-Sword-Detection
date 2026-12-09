#!/usr/bin/env python3
"""Recorded exchanges (/play-record-data, shinai-exchange-v1) -> imitation-learning rows + RL labels.

    python analysis/play_exchanges.py [--exchanges data/game/exchanges] [--out data/game] [--no-examples]

Every exchange gives TWO perspectives, one per fencer ("self"), resampled at 60 Hz on the exchange clock, in the same
frame and columns as the sparring dataset (fight_dataset.csv): camera_upright with self's head at the origin (x right,
y forward = toward the opponent, z up), sword_1 = self (hilt = the hands, tip), sword_2 = the opponent, opponent head /
torso. So `python -m policy.train --data data/game/exchanges_dataset.csv` trains on it unchanged.

Blade contacts: ev_parry (self parried a replayed attack), ev_beat_given / ev_beat_taken (a fast sideways knock on a
blade that was not attacking: the beater gets right of way, hits then flagged right_of_way in the RL events), ev_bump
(any other touch: no parry). Exchanges recorded before these kinds have contacts as parry / blade_contact only.

Hit labels on the step of a hit (either fencer's): hit_kind (strike | thrust), hit_name (thrust / vertical /
diagonal / horizontal / rising cut), hit_rating (weak | sufficient | strong, from the peak tip speed) and hit_peak_mps;
the RL events carry the same fields. Exchanges recorded before these labels have them empty.

Extra label columns per row: exchange, self (A/B), tempo (self's tempo that recorded this keyframe; each fencer's
track is its own live recording, tempo by tempo), self_action (attack | parry | parry+riposte | hold) and self_cut of
that tempo, opponent_tempo / opponent_action at the same time, event (parry / hit_given / hit_taken, '_provisional' when
the strike was still to be answered / blade_contact at this step), self_stuck (self's sword held at a collider), outcome,
and BINARY flags (no reward values: weights are chosen later): ev_hit_given, ev_hit_taken, ev_parry (1 on the step of
the event), win / loss / double (1 on the exchange's last step), example (1 = the scripted Zornhau).

Also writes exchanges_rl.jsonl: per exchange and fencer the event timeline as binary flags (hit_given, hit_taken,
parry, double) with times, the outcome flags and the tempo labels. A reward is weights . flags, e.g.
  r = w_hit * hit_given - w_hit * hit_taken + w_parry * parry - w_double * double
so the values can change without touching the data.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD_Y = 1.62                     # avatar head height (m): the camera_upright origin
RATE = 60.0


def qrot(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def to_self(p, who, D):
    """World (A's avatar frame: x right, y up, -z toward B) -> self's camera_upright (x right, y forward, z up)."""
    p = np.asarray(p, float)
    if who == 'A':
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        return np.stack([x, -z, y - HEAD_Y], -1)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]          # B stands at z = -D facing +z: its right is -x
    return np.stack([-x, z + D, y - HEAD_Y], -1)


def resample(track, ts):
    t = np.array([k['t'] for k in track])
    hand = np.array([k['hand'] for k in track])
    tip = np.array([k['tip'] for k in track])
    stuck = np.array([k.get('stuck', 0) for k in track])
    out_h = np.stack([np.interp(ts, t, hand[:, i]) for i in range(3)], 1)
    out_t = np.stack([np.interp(ts, t, tip[:, i]) for i in range(3)], 1)
    j = np.clip(np.searchsorted(t, ts), 0, len(t) - 1)
    return out_h, out_t, stuck[j]


FIELDS_POSE = [f'sword_{s}_{k}_{a}' for s in (1, 2) for k in ('p1', 'p2', 'v1', 'v2') for a in 'xyz']


def rows_for(x, who):
    D = abs(x['meta']['fencers']['B']['origin'][2])
    other = 'B' if who == 'A' else 'A'
    end = max(x['tracks']['A'][-1]['t'], x['tracks']['B'][-1]['t'])
    ts = np.arange(0, end + 1e-9, 1 / RATE)
    hs, tsf, sts = resample(x['tracks'][who], ts)
    ho, tso, _ = resample(x['tracks'][other], ts)
    P = {'s1': to_self(hs, who, D), 's2': to_self(tsf, who, D), 'o1': to_self(ho, who, D), 'o2': to_self(tso, who, D)}
    V = {k: np.gradient(v, 1 / RATE, axis=0) for k, v in P.items()}
    # the opponent's body in self's frame: its origin, D ahead
    opp_head = np.array([0.0, D, 0.0])
    tempos = x['tempos']
    outcome = (x.get('outcome') or {})
    o_type = outcome.get('type', '')
    last = {'win': int(o_type == 'hit' and outcome.get('by') == who), 'loss': int(o_type == 'hit' and outcome.get('on') == who),
            'double': int(o_type == 'double')}
    ev_at, hit_at = {}, {}
    for e in x['events']:
        if e['type'] == 'hit':                          # what kind of hit, and how hard (the browser's labels)
            hit_at.setdefault(int(round(e['t'] * RATE)), e)
        i = int(round(e['t'] * RATE))
        if e['type'] == 'hit':
            name = 'hit_given' if e['by'] == who else 'hit_taken'
            name += '' if e.get('final') else '_provisional'
        elif e['type'] == 'blade_contact':
            if e.get('kind') == 'beat':
                name = 'beat_given' if e.get('attacker') == who else 'beat_taken'
            elif e.get('kind') == 'bump':
                name = 'bump'
            elif e.get('kind') == 'broken':                # a block the attack's momentum broke through
                name = 'block_broken' if e.get('defender') == who else 'broke_block'
            else:
                name = 'parry' if e.get('defender') == who and e.get('parry') else 'blade_contact'
        else:
            name = e['type']
        ev_at.setdefault(i, []).append(name)
    rows = []
    for i, t in enumerate(ts):
        # tempos overlap in time (B's answer spans A's attack): the keyframe at t came from self's latest tempo that
        # started by t; the opponent's at t from theirs
        mine = [tp for tp in tempos if tp['active'] == who and tp['t_start'] <= t + 1e-9]
        theirs = [tp for tp in tempos if tp['active'] == other and tp['t_start'] <= t + 1e-9]
        r = {'take': f"{x['meta']['exchange_id']}_{who}", 't': round(float(t), 4), 'exchange': x['meta']['exchange_id'],
             'self': who, 'sword_1_holder': 'wearer', 'sword_1_kind': 'key', 'sword_2_holder': 'opponent', 'sword_2_kind': 'key'}
        for s, a, b in (('1', 's1', 's2'), ('2', 'o1', 'o2')):
            for k, src in (('p1', a), ('p2', b)):
                for j, ax in enumerate('xyz'):
                    r[f'sword_{s}_{k}_{ax}'] = round(float(P[src][i, j]), 5)
            for k, src in (('v1', a), ('v2', b)):
                for j, ax in enumerate('xyz'):
                    r[f'sword_{s}_{k}_{ax}'] = round(float(V[src][i, j]), 4)
        r.update({'opponent_head_x': opp_head[0], 'opponent_head_y': opp_head[1], 'opponent_head_z': opp_head[2],
                  'opponent_torso_x': 0.0, 'opponent_torso_y': D, 'opponent_body_source': 'exchange',
                  'tempo': mine[-1]['k'] if mine else '', 'opponent_tempo': theirs[-1]['k'] if theirs else '',
                  'opponent_action': theirs[-1]['action'] if theirs else '',
                  'self_action': mine[-1]['action'] if mine else '', 'self_cut': (mine[-1].get('cut') or {}).get('cut', '') if mine else '',
                  'event': ';'.join(ev_at.get(i, [])), 'self_stuck': int(sts[i]), 'outcome': o_type,
                  'ev_hit_given': int('hit_given' in ev_at.get(i, [])), 'ev_hit_taken': int('hit_taken' in ev_at.get(i, [])),
                  'ev_parry': int('parry' in ev_at.get(i, [])),
                  'ev_beat_given': int('beat_given' in ev_at.get(i, [])), 'ev_beat_taken': int('beat_taken' in ev_at.get(i, [])),
                  'ev_bump': int('bump' in ev_at.get(i, [])),
                  'ev_block_broken': int('block_broken' in ev_at.get(i, [])), 'ev_broke_block': int('broke_block' in ev_at.get(i, [])),
                  'hit_kind': (hit_at.get(i) or {}).get('kind', ''), 'hit_name': (hit_at.get(i) or {}).get('name', ''),
                  'hit_rating': (hit_at.get(i) or {}).get('rating', ''), 'hit_peak_mps': (hit_at.get(i) or {}).get('peak_mps', ''),
                  **{k: (v if i == len(ts) - 1 else 0) for k, v in last.items()},
                  'example': int(bool(x['meta'].get('example')))})
        rows.append(r)
    return rows


def rl_record(x, who):
    """Binary flags only (no reward values): the RL side applies its own weights."""
    evs = []
    for e in x['events']:
        if e['type'] == 'hit' and e.get('final'):
            evs.append({'t': e['t'], 'flag': 'hit_given' if e['by'] == who else 'hit_taken', 'part': e['part'],
                        'kind': e.get('kind', 'strike'), 'name': e.get('name', ''), 'rating': e.get('rating', ''),
                        'peak_mps': e.get('peak_mps'), **({'right_of_way': 1} if e.get('right_of_way') else {})})
        elif e['type'] == 'blade_contact' and e.get('kind') == 'beat':
            evs.append({'t': e['t'], 'flag': 'beat_given' if e.get('attacker') == who else 'beat_taken'})
        elif e['type'] == 'blade_contact' and e.get('parry') and e.get('defender') == who:
            evs.append({'t': e['t'], 'flag': 'parry'})
    o = x.get('outcome') or {}
    if o.get('type') == 'double':
        evs.append({'t': o.get('t'), 'flag': 'double'})
    return {'exchange': x['meta']['exchange_id'], 'self': who, 'example': bool(x['meta'].get('example')),
            'tempos': [{'k': tp['k'], 'active': tp['active'], 't_start': tp['t_start'], 't_end': tp['t_end'],
                        'label': tp['label'], 'self': tp['active'] == who} for tp in x['tempos']],
            'events': sorted(evs, key=lambda e: e['t'] or 0), 'outcome': o.get('type'),
            'outcome_flags': {'win': int(o.get('type') == 'hit' and o.get('by') == who),
                              'loss': int(o.get('type') == 'hit' and o.get('on') == who),
                              'double': int(o.get('type') == 'double')}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exchanges', default=os.path.join(ROOT, 'data', 'game', 'exchanges'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'game'))
    ap.add_argument('--no-examples', action='store_true', help='leave out the scripted example exchanges')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.exchanges, '*.json')))
    rows, rl, n = [], [], 0
    for f in files:
        x = json.load(open(f))
        if x.get('format') != 'shinai-exchange-v1' or (a.no_examples and x['meta'].get('example')):
            continue
        if not (x.get('tracks', {}).get('A') and x['tracks'].get('B')):     # an exchange ended before any tempo
            continue
        n += 1
        for who in ('A', 'B'):
            rows += rows_for(x, who)
            rl.append(rl_record(x, who))
    if not rows:
        raise SystemExit(f'no exchanges in {a.exchanges}')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out_csv = os.path.join(a.out, 'exchanges_dataset.csv')
    with open(out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, 'exchanges_rl.jsonl'), 'w') as fh:
        for r in rl:
            fh.write(json.dumps(r) + '\n')
    print(f'{n} exchanges -> {len(rows)} rows ({len(rows) / RATE:.1f} s, two perspectives each) -> {out_csv}; '
          f'{len(rl)} RL records -> exchanges_rl.jsonl')


if __name__ == '__main__':
    main()
