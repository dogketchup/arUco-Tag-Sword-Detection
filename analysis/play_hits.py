#!/usr/bin/env python3
"""Every labelled hit of the play modes in one table: what kind of hit, and how hard.

    python analysis/play_hits.py [--sessions data/game/sessions] [--exchanges data/game/exchanges] [--out data/game/hits.csv]

Sources:
- /play-sandbox sessions (frames[].events, type hit): against the post or the mirror opponent;
- /play-record-data exchanges (events, type hit): fencer vs fencer (final = landed by the replayed fencer, provisional
  = reached by the live one).
Synthetic exchanges are NOT included (they are kept apart from real data).

One row per hit: source, id, t, by / on, part, kind (strike | thrust), name (thrust / vertical / diagonal / horizontal /
rising cut), rating (weak | sufficient | strong), peak_mps (peak tip speed of the last 0.3 s: the rating's input),
speed_mps (at the touch), push_m (thrust: how far the tracked tip pushed on through), final / provisional, at (x, y, z),
input (aruco tag | phone motion + touch: the /play-*-mobile pages).
Hits recorded before the labels existed get kind 'strike' (the only rule then) and an empty name / rating.
"""
import argparse
import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ['source', 'id', 't', 'by', 'on', 'part', 'kind', 'name', 'rating', 'peak_mps', 'speed_mps', 'push_m',
          'final', 'provisional', 'at_x', 'at_y', 'at_z', 'phone', 'filter', 'input']


def row(src, sid, e, extra):
    at = e.get('at') or [None] * 3
    return {'source': src, 'id': sid, 't': e.get('t'), 'by': e.get('by', 'player'), 'on': e.get('on', e.get('target', '')),
            'part': e.get('part', ''), 'kind': e.get('kind', 'strike'), 'name': e.get('name', ''), 'rating': e.get('rating', ''),
            'peak_mps': e.get('peak_mps', ''), 'speed_mps': e.get('speed_mps', ''), 'push_m': e.get('push_m', ''),
            'final': int(bool(e.get('final'))), 'provisional': int(bool(e.get('provisional'))),
            'at_x': at[0], 'at_y': at[1], 'at_z': at[2], **extra}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sessions', default=os.path.join(ROOT, 'data', 'game', 'sessions'))
    ap.add_argument('--exchanges', default=os.path.join(ROOT, 'data', 'game', 'exchanges'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'game', 'hits.csv'))
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.sessions, '*', 'session.json'))):
        s = json.load(open(f))
        m = s.get('meta', {})
        extra = {'phone': int(bool(m.get('phone'))), 'filter': (m.get('controller') or {}).get('filter', ''),
                 'input': (m.get('input') or {}).get('source', 'aruco tag')}
        for fr in s.get('frames', []):
            for e in fr.get('events') or []:
                if e.get('type') == 'hit':
                    rows.append(row('sandbox', m.get('session_id', os.path.basename(os.path.dirname(f))), e, extra))
    for f in sorted(glob.glob(os.path.join(a.exchanges, '*.json'))):
        x = json.load(open(f))
        if x.get('format') != 'shinai-exchange-v1' or x['meta'].get('synthetic'):
            continue
        for e in x.get('events', []):
            if e.get('type') == 'hit':
                rows.append(row('exchange', x['meta']['exchange_id'], e, {'phone': '', 'filter': '',
                                                                          'input': (x['meta'].get('input') or {}).get('source', 'aruco tag')}))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        k = (r['source'], r['kind'], r['rating'] or '(unlabelled)')
        by[k] = by.get(k, 0) + 1
    print(f'{len(rows)} hits -> {a.out}')
    for k, n in sorted(by.items()):
        print(f'  {k[0]:9s} {k[1]:7s} {k[2]:13s} {n}')


if __name__ == '__main__':
    main()
