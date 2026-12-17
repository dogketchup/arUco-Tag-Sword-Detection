#!/usr/bin/env python3
"""The imitation-policy RUN REGISTRY behind the training dashboard (/play-training, prompt 301).

    python analysis/policy_runs.py add NAME --report OUT/report.json [--log OUT.log] [--label "..."] [--notes "..."]
                                           [--version v4] [--protocol strict|leave-one-out] [--remote]
    python analysis/policy_runs.py index        # rebuild data/game/policies/runs/index.json

`add` copies a play_policies.py report into data/game/policies/runs/NAME/report.json and writes summary.json: the
data composition (real / synthetic bouts, seconds, samples: the pie), the benchmark metrics per held-out group
(phone / camera / synthetic: open-loop tip error at 0.1 / 0.2 s against constant velocity, the agent against the
recorded opponent, the two agents against each other, same-direction tempos, hits), per held-out bout rows, and the
training block when the report has one (reports from prompt 301 on: per-epoch train / val loss, learning rate,
gradient norm, seconds and samples / s per model, GPU name / VRAM / peak memory, hyperparameters, wall, train and
eval times). Older reports get the composition and metrics; their per-model train times are read from --log
("trained A in N s").
`video NAME --mp4 duel.mp4` attaches a free-bout render of the run's final policies (prompt 304; the dashboard shows the
selected run's video).
`index` gathers every summary (and the learning curve, learning_curve_v3.json) into runs/index.json, which the
dashboard loads from GET /api/play/training.
"""
import argparse
import glob
import json
import os
import re
import shutil
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'data', 'game', 'policies', 'runs')
EXCH = os.path.join(ROOT, 'data', 'game', 'exchanges')
_SRC = {}


def synth(b):
    return 'chain' in b or 'synth' in b


def source(b):
    """phone | camera | synthetic: how a bout was recorded (the exchange's meta.input.source)."""
    if synth(b):
        return 'synthetic'
    if b not in _SRC:
        try:
            m = json.load(open(os.path.join(EXCH, b + '.json'))).get('meta', {})
            inp = m.get('input') or {}
            s = str(inp.get('source', '') if isinstance(inp, dict) else inp).lower()
            _SRC[b] = 'phone' if 'phone' in s else 'camera'          # 'phone motion + touch' | 'aruco tag'
        except OSError:
            _SRC[b] = 'unknown'
    return _SRC[b]


def med(x):
    return round(st.median(x), 2) if x else None


def bout_row(b, R):
    row = {'bout': b, 'source': source(b), 'eval_seconds': R.get('eval_seconds')}
    for who in 'AB':
        o = (R.get('open_loop') or {}).get(who)
        if o:
            row[f'{who}_tip100'] = o['policy']['6']['tip_cm']; row[f'{who}_tip200'] = o['policy']['12']['tip_cm']
            row[f'{who}_cv200'] = o['const_velocity']['12']['tip_cm']
        for mode in ('replay', 'duel'):
            row[f'{who}_{mode}_cm'] = R[mode][who]['distance']['tip_cm_median']
            sd = [t['same_dir'] for t in R[mode][who]['tempos'] if t['same_dir'] is not None]
            row[f'{who}_{mode}_same'] = [sum(sd), len(sd)]
        row[f'{who}_hold_cm'] = R['replay'][who]['distance']['hold_cm_median']
    for k in ('recorded_events',):
        row['recorded_hits'] = sum(e['type'] == 'hit' for e in R[k])
    row['duel_hits'] = sum(e['type'] == 'hit' for e in R['duel']['events'])
    row['duel_contacts'] = sum(e['type'] == 'contact' for e in R['duel']['events'])
    row['recorded_contacts'] = sum(e['type'] == 'contact' for e in R['recorded_events'])
    return row


def group_metrics(rows):
    g = {}
    for r in rows:
        x = g.setdefault(r['source'], {'tip100': [], 'tip200': [], 'cv200': [], 'replay': [], 'duel': [], 'hold': [],
                                       'replay_same': [0, 0], 'duel_same': [0, 0], 'bouts': 0,
                                       'duel_hits': 0, 'recorded_hits': 0})
        x['bouts'] += 1; x['duel_hits'] += r['duel_hits']; x['recorded_hits'] += r['recorded_hits']
        for who in 'AB':
            if f'{who}_tip200' in r:
                x['tip100'].append(r[f'{who}_tip100']); x['tip200'].append(r[f'{who}_tip200']); x['cv200'].append(r[f'{who}_cv200'])
            x['replay'].append(r[f'{who}_replay_cm']); x['duel'].append(r[f'{who}_duel_cm']); x['hold'].append(r[f'{who}_hold_cm'])
            for mode in ('replay', 'duel'):
                s = r[f'{who}_{mode}_same']; x[f'{mode}_same'][0] += s[0]; x[f'{mode}_same'][1] += s[1]
    out = {}
    for k, x in g.items():
        out[k] = {'bouts': x['bouts'], 'tip100_cm': med(x['tip100']), 'tip200_cm': med(x['tip200']), 'cv200_cm': med(x['cv200']),
                  'replay_cm': med(x['replay']), 'duel_cm': med(x['duel']), 'hold_cm': med(x['hold']),
                  'replay_same': x['replay_same'], 'duel_same': x['duel_same'],
                  'duel_hits': x['duel_hits'], 'recorded_hits': x['recorded_hits']}
    return out


def summarise(rep, meta, log_text=None):
    bouts, secs, hold = rep['bouts'], rep['seconds_per_bout'], rep['holdout']
    tr = rep.get('training')
    if tr:
        comp = tr['composition']
    else:
        comp = {}
        train_b = [b for b in bouts if b not in hold]
        for kind, sel in (('real', lambda b: not synth(b)), ('synthetic', synth)):
            bs = [b for b in train_b if sel(b)]
            comp[kind] = {'bouts': len(bs), 'seconds': round(sum(secs[b] for b in bs), 1),
                          'samples': int(sum(rep['samples'][w].get(b, 0) for b in bs for w in 'AB'))}
        comp['holdout'] = {'bouts': len(hold), 'seconds': round(sum(secs[b] for b in hold), 1)}
    rows = [bout_row(b, R) for b, R in rep['per_bout'].items()]
    s = dict(meta)
    s.update({'composition': comp, 'groups': group_metrics(rows), 'per_bout': rows,
              'real_sources': {k: sum(1 for b in bouts if b not in hold and source(b) == k) for k in ('phone', 'camera')}})
    if tr:
        s['compute'] = tr['compute']; s['hyper'] = tr['hyper']; s['created'] = tr['created']
        s['times'] = {k: tr.get(k) for k in ('wall_seconds', 'train_seconds', 'eval_seconds')}
        s['models'] = [{k: v for k, v in r.items()} for r in tr['runs']]
    else:
        s['models'] = []
        if log_text:                                       # older runs: "trained A in 12 s" (one line per model)
            for who, sec in re.findall(r'trained ([AB]) in (\d+) s', log_text):
                s['models'].append({'player': who, 'stage': 'train', 'seconds': float(sec), 'history': []})
            for who, n, sec in re.findall(r'pretrained ([AB]) on (\d+) bouts in (\d+) s', log_text):
                s['models'].append({'player': who, 'stage': 'pretrain', 'bouts': int(n), 'seconds': float(sec), 'history': []})
        s['times'] = {'train_seconds': round(sum(m['seconds'] for m in s['models']), 1) if s['models'] else None}
    return s


def cmd_add(a):
    d = os.path.join(RUNS, a.name)
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(a.report, os.path.join(d, 'report.json'))
    rep = json.load(open(a.report))
    log_text = open(a.log).read() if a.log and os.path.exists(a.log) else None
    meta = {'name': a.name, 'label': a.label or a.name, 'notes': a.notes, 'version': a.version, 'protocol': a.protocol,
            'remote': a.remote, 'order': a.order,
            'created': a.created or time_of(a.report)}
    if not rep.get('training'):
        meta['compute'] = {'device': 'cuda:0' if a.remote else 'cpu', 'gpu': 'RTX 3070 Ti (Jupyter box, not recorded)' if a.remote else None}
        meta['hyper'] = {'epochs': a.epochs, 'note': 'recorded from prompt 301 on'}
    json.dump(summarise(rep, meta, log_text), open(os.path.join(d, 'summary.json'), 'w'), indent=1)
    cmd_index(a)
    print('added', a.name)


def time_of(p):
    import time
    return time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(os.path.getmtime(p)))


def bouts_timeline(runs):
    """Every recorded exchange (data/game/exchanges/index.csv): the day it arrived (server local time), phone / camera,
    tempos, and the first registered run that trained or tested on it (prompt 302: the "bouts added" charts)."""
    import csv
    first = {}
    for r in runs:                                       # runs are sorted by order: the first one wins
        try:
            rep = json.load(open(os.path.join(RUNS, r['name'], 'report.json')))
        except OSError:
            continue
        for b in rep['bouts']:
            if not synth(b):
                first.setdefault(b, r.get('version') or r['name'])
    out = []
    f = os.path.join(EXCH, 'index.csv')
    if not os.path.exists(f):
        return out
    seen = set()
    for row in csv.DictReader(open(f)):
        b = row['exchange_id']
        if b in seen or not os.path.exists(os.path.join(EXCH, b + '.json')):
            continue
        seen.add(b)
        out.append({'bout': b, 'day': (row.get('received') or row.get('created') or b[:8])[:10] if row.get('received') else
                    f'{b[:4]}-{b[4:6]}-{b[6:8]}', 'source': source(b), 'tempos': int(row.get('tempos') or 0),
                    'example': row.get('example') == '1', 'first_run': first.get(b)})
    out.sort(key=lambda x: x['bout'])
    return out


def cmd_video(a):
    """(prompt 304) attach a free-bout render (policy.duel: the run's FINAL A / B policies fencing each other) to a run:
    runs/NAME/free_bout.mp4 + .json + poster.jpg; summary['video'] says which epoch of which run made it.
    --prompted (prompt 308): a duel with prompted cuts (policy.duel --inject) instead: runs/NAME/prompted.mp4 + .json +
    prompted_poster.jpg, summary['video_prompted'], with the reaction stats."""
    import subprocess
    d = os.path.join(RUNS, a.name)
    sp = os.path.join(d, 'summary.json')
    s = json.load(open(sp))
    stem = 'prompted' if a.prompted else 'free_bout'
    poster = 'prompted_poster.jpg' if a.prompted else 'poster.jpg'
    shutil.copyfile(a.mp4, os.path.join(d, stem + '.mp4'))
    js = a.mp4[:-4] + '.json'
    stats = json.load(open(js)) if os.path.exists(js) else {}
    if os.path.exists(js):
        shutil.copyfile(js, os.path.join(d, stem + '.json'))
    ff = shutil.which('ffmpeg')
    if ff:
        dur = float(stats.get('seconds') or 30)
        at = 0.4 * dur
        inj = [e for e in stats.get('events', []) if e.get('type') == 'inject']
        if a.prompted and inj:                           # mid-cut of the first prompted cut that hit, else the first
            hit = [p['t'] for p in (stats.get('prompted') or {}).get('per_cut', []) if p['hits_by_attacker']]
            e = next((x for x in inj if x['t'] in hit), inj[0])
            at = e['t'] + e['blend_s'] + e['seconds'] * 0.5
        subprocess.run([ff, '-y', '-loglevel', 'error', '-ss', f'{at:.2f}', '-i', os.path.join(d, stem + '.mp4'),
                        '-frames:v', '1', '-q:v', '4', os.path.join(d, poster)], check=False)
    # the best epoch on the HELD-OUT bouts: from the models trained without them (the final ones train on every bout)
    fin = [m for m in s.get('models', []) if m.get('stage') in ('train', 'finetune') and m.get('history')]
    best = {m['player']: min(m['history'], key=lambda e: e.get('val_loss', 1e9))['epoch'] for m in fin if m['history'][0].get('val_loss') is not None}
    V = {'file': stem + '.mp4', 'poster': poster if os.path.exists(os.path.join(d, poster)) else None,
                  'epoch': a.epoch, 'epochs': a.epoch, 'policies': a.policies, 'best_val_epoch': best or None,
                  'stats': {'length': f"{stats.get('seconds', 0):.0f} s",
                            'score A - B': f"{stats.get('score', {}).get('A', 0)} - {stats.get('score', {}).get('B', 0)}",
                            'blade contacts': stats.get('contacts', 0),
                            'tip speed median / p95': ', '.join(f"{k} {v[0]} / {v[1]} m/s" for k, v in stats.get('tip_speed_p50_p95', {}).items()),
                            'execution': stats.get('execution', '')}}
    q = stats.get('prompted')
    if a.prompted and q:
        name = next((e.get('cut', 'cut') for e in stats.get('events', []) if e.get('type') == 'inject'), 'cut')
        shift = [e.get('reach_shift_m', 0) for e in stats.get('events', []) if e.get('type') == 'inject']
        V['prompt'] = name
        V['stats'].update({'prompted cuts': f"{q['cuts']} recorded {name.capitalize()} cuts, alternating A / B"
                                            + (f", moved up to {max(shift):.2f} m forward to land" if any(shift) else ''),
                           'cuts that hit': q['hits_by_attacker'], 'cuts with blade contact': q['cuts_with_contact'],
                           'defender hits (ripostes)': q['hits_by_defender'],
                           'defender tip p95 during cuts / at rest': f"{q['defender_tip_p95_median']} / "
                           + ', '.join(f"{k} {v}" for k, v in q['tip_p95_outside_cuts'].items()) + ' m/s',
                           'attacker tip p95 after hand-back': f"{q['attacker_after_tip_p95_median']} m/s"})
    s['video_prompted' if a.prompted else 'video'] = V
    json.dump(s, open(sp, 'w'), indent=1)
    cmd_index()
    print('video ->', a.name)


def rl_index():
    """(prompt 311) RL fine-tuning in RL-SwordNet's robot duel (policy/rl/): bridge stats, imitation seeds, PPO runs
    (their log.jsonl, thinned to <= 400 rows per run, with the per-opponent match points flattened)."""
    base = os.path.join(ROOT, 'data', 'game', 'rl')
    if not os.path.isdir(base):
        return None
    out = {'bridge': None, 'seeds': [], 'runs': []}
    bs = os.path.join(base, 'bridge_stats.json')
    if os.path.exists(bs):
        b = json.load(open(bs))
        out['bridge'] = {k: v for k, v in b.items() if k != 'per_bout'}
        out['bridge']['per_bout'] = [{k: s.get(k) for k in ('bout', 'stretch', 'seconds_recorded', 'seconds_replayed', 'stops',
                                                            'ik_grip_cm_p50', 'track_rad_p50', 'imitation_share')}
                                     for s in b.get('per_bout', {}).values() if 'error' not in s]
    for f in sorted(glob.glob(os.path.join(base, 'seeds', '*', 'seed_report.json'))):
        if os.path.basename(os.path.dirname(f)).endswith('_latest'):     # an alias of a dated seed
            continue
        r = json.load(open(f))
        r['name'] = os.path.basename(os.path.dirname(f))
        out['seeds'].append(r)
    for d in sorted(glob.glob(os.path.join(base, 'runs', '*'))):
        meta = json.load(open(os.path.join(d, 'meta.json'))) if os.path.exists(os.path.join(d, 'meta.json')) else {}
        rows = []
        lp = os.path.join(d, 'log.jsonl')
        if os.path.exists(lp):
            for line in open(lp):
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
        step = max(1, len(rows) // 400)
        keep = []
        for r in rows[::step] + (rows[-1:] if rows and (len(rows) - 1) % step else []):
            m = r.get('match') or {}
            keep.append({'update': r.get('update'), 'env_steps': r.get('env_steps'), 'wall_h': r.get('wall_h'),
                         'sps': r.get('sps'), 'kl': r.get('kl'), 'explained_var': r.get('explained_var'),
                         'std': r.get('std'), 'pg': r.get('pg'), 'v': r.get('v'), 'ent': r.get('ent'),
                         'clipfrac': r.get('clipfrac'), 'episodes': r.get('episodes'), 'invalid': r.get('invalid'),
                         'safety_stop': r.get('safety_stop'), 'mean_episode_s': r.get('mean_episode_s'),
                         'imitation_drift_mse': r.get('imitation_drift_mse'), 'imitation_mse': r.get('imitation_mse'),
                         'outcomes': r.get('outcomes'), 'kl_seed': r.get('kl_seed'), 'kl_seed_coef': r.get('kl_seed_coef'), 'guard_starts': r.get('guard_starts'), 'human_starts': r.get('human_starts'), 'stop_cost_charged': r.get('stop_cost_charged'),
                         **{f'for_{k}': v.get('points_for_per_30s') for k, v in m.items()},
                         'hits_for': sum((v.get('hits_for') or 0) for v in m.values()),
                         'own_fouls': sum((v.get('own_fouls') or 0) for v in m.values()),
                         'play_s': sum((v.get('play_s') or 0) for v in m.values()),
                         **{f'against_{k}': v.get('points_against_per_30s') for k, v in m.items()}})
        cfg = os.path.join(d, 'config.json')
        out['runs'].append({'name': os.path.basename(d), **meta, 'updates': len(rows),
                            'env_steps': rows[-1].get('env_steps') if rows else 0,
                            'wall_h': rows[-1].get('wall_h') if rows else 0,
                            'config': json.load(open(cfg)) if os.path.exists(cfg) else None, 'log': keep,
                            # (prompt 319) MuJoCo renders of the latest checkpoint (policy/rl/render.py)
                            'videos': {o: json.load(open(os.path.join(d, 'videos', o + '.json')))   # self, static, replay_<bout>
                                       for o in sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(d, 'videos', '*.mp4')))
                                       if os.path.exists(os.path.join(d, 'videos', o + '.json'))}})
    # (prompt 315/317) CPU vs MuJoCo Warp physics benchmark (policy/rl/warp_bench.py), as synced by pipeline sync
    wb = os.path.join(base, 'warp_bench')
    if os.path.isdir(wb):
        out['warp'] = {os.path.splitext(f)[0]: json.load(open(os.path.join(wb, f)))
                       for f in sorted(os.listdir(wb)) if f.endswith('.json')}
    return out


def cmd_index(a=None):
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(RUNS, '*', 'summary.json'))]
    runs.sort(key=lambda r: (r.get('order') or 0, r.get('created') or ''))
    lc = os.path.join(ROOT, 'data', 'game', 'policies', 'learning_curve_v3.json')
    dep = os.path.join(ROOT, 'data', 'game', 'policies', 'deployed.json')   # which run's policies are player_A / B
    idx = {'runs': runs, 'learning_curve': json.load(open(lc)) if os.path.exists(lc) else None, 'bouts': bouts_timeline(runs),
           'deployed': json.load(open(dep)) if os.path.exists(dep) else None, 'rl': rl_index()}
    json.dump(idx, open(os.path.join(RUNS, 'index.json'), 'w'))
    print(f'index: {len(runs)} runs -> {os.path.relpath(os.path.join(RUNS, "index.json"), ROOT)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('add')
    p.add_argument('name'); p.add_argument('--report', required=True); p.add_argument('--log')
    p.add_argument('--label'); p.add_argument('--notes', default=''); p.add_argument('--version', default='')
    p.add_argument('--protocol', default='strict', help='strict: every holdout out of every training (prompt 296 on); '
                   'leave-one-out: the other holdouts were trained on')
    p.add_argument('--remote', action='store_true'); p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--order', type=float, default=0); p.add_argument('--created')
    sub.add_parser('index')
    v = sub.add_parser('video'); v.add_argument('name'); v.add_argument('--mp4', required=True)
    v.add_argument('--epoch', type=int, default=25, help='the epoch the rendered policies stopped at (their last)')
    v.add_argument('--policies', default='', help='where the rendered policies are (e.g. data/game/policies/player_A / B)')
    v.add_argument('--prompted', action='store_true', help='the mp4 is a prompted-cut duel (policy.duel --inject)')
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    {'add': cmd_add, 'video': cmd_video, 'index': cmd_index}[a.cmd](a)


if __name__ == '__main__':
    main()
