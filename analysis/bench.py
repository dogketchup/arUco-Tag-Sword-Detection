#!/usr/bin/env python3
"""Benchmark the tracker's pose sources / filters on every recording, tied to the git commit.

    python analysis/bench.py [--frames 600] [--jobs 10] [--configs all|NAME,NAME] [--videos all|SUBSTR,SUBSTR]
    make bench  [BENCH_FRAMES=600 BENCH_JOBS=10 BENCH_CONFIGS=all BENCH_VIDEOS=all]

Videos (found automatically):
  recordings/iphone_*/IMG_*.MOV        mono; iPhone 15 Pro calibration picked from the frame shape (portrait /
                                       landscape 1080p); other sizes (e.g. 4:3 1440x1920) are listed as skipped
  recordings/session_*/raw.avi         live stereo sessions (side by side), calibration/stereo.json (current camera)
  recordings/sword*_*/video.avi        stereo cube / turnaround takes, recorded before the camera switch ->
                                       calibration/stereo_v2.json (chosen from meta.json 'started' < SWITCH)
Each (video, config) runs the tracker on the first --frames frames (world = camera frame) and scores every sword that
was measured at least 5 times. Configs are combinations of the switches in head.flags (see CONFIGS).

Metrics (per video x sword x config):
  coverage     % of frames with a valid pose                       measured  % of frames with a cube measurement
  jitter       tip |second difference| over consecutive valid frames, median / p90 (mm): smoothness
  jumps/100    physically impossible tip jumps (> 300 m/s^2 + 6 cm) per 100 valid frames: glitches
  len p5-p95   spread of the base->tip distance (mm): 0 for the rigid filter by construction
  speed p95    tip speed (m/s)                                     ghost  % of frames sent as the filter's prediction
  NIS          median normalised innovation of accepted cube measurements (~2.4 = consistent; << = over-cautious)
  blur         blur velocity updates used                          fps    processing speed
Output: benchmarks/BENCHMARK_<sha>.md (+ benchmarks/bench_<sha>.csv). The commit is the one checked out; if the
working tree has uncommitted changes to tracked files the report says so ("-dirty").
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

# Threads per worker (--threads-per-job, read before numpy/cv2 load): 1 = each run is one process on one core;
# 0 = library defaults (every worker also starts ~12 OpenCV / BLAS / decoder threads -> oversubscription).
_TPJ = next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == '--threads-per-job'), '1')
if _TPJ != '0':
    for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(_v, _TPJ)
    os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', f'threads;{_TPJ}')   # video decoder (HEVC iPhone clips)

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SWITCH = '2026-11-27 16:30:00'          # stereo camera switched: earlier takes use stereo_v2.json
CONFIGS = {                             # name -> Tracker switches
    'raw':            dict(use_kalman=False, contours=True, shaft_lines=False, rigid=False, noise='fixed', blur=False),
    'points':         dict(use_kalman=True, contours=True, shaft_lines=False, rigid=False, noise='fixed', blur=False),
    'points+adapt':   dict(use_kalman=True, contours=True, shaft_lines=False, rigid=False, noise='adaptive', blur=False),
    'points+lines':   dict(use_kalman=True, contours=True, shaft_lines=True, rigid=False, noise='adaptive', blur=False),
    'rigid':          dict(use_kalman=True, contours=True, shaft_lines=False, rigid=True, noise='fixed', blur=False),
    'rigid+adapt':    dict(use_kalman=True, contours=True, shaft_lines=False, rigid=True, noise='adaptive', blur=False),
    'rigid+lines':    dict(use_kalman=True, contours=True, shaft_lines=True, rigid=True, noise='adaptive', blur=False),
    'rigid+lines+blur': dict(use_kalman=True, contours=True, shaft_lines=True, rigid=True, noise='adaptive', blur=True),
    'points+roi':     dict(use_kalman=True, contours=True, shaft_lines=False, rigid=False, noise='fixed', blur=False,
                         roi=True),
    'rigid+adapt+roi': dict(use_kalman=True, contours=True, shaft_lines=False, rigid=True, noise='adaptive', blur=False,
                            roi=True),
    'rigid+lines+roi': dict(use_kalman=True, contours=True, shaft_lines=True, rigid=True, noise='adaptive', blur=False,
                            roi=True),
    'rigid+lines+roi+tex': dict(use_kalman=True, contours=True, shaft_lines=True, rigid=True, noise='adaptive',
                                blur=False, roi=True, texture=True),
    'rigid+lines+blur-contours': dict(use_kalman=True, contours=False, shaft_lines=True, rigid=True, noise='adaptive',
                                      blur=True),
}


def git_rev():
    try:
        sha = subprocess.check_output(['git', 'rev-parse', '--short=10', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(['git', 'diff', '--quiet', 'HEAD', '--'], cwd=ROOT) != 0
        subj = subprocess.check_output(['git', 'log', '-1', '--format=%s'], cwd=ROOT, text=True).strip()
        return sha, dirty, subj
    except Exception:
        return 'nogit', True, ''


def discover():
    import cv2
    vids, skipped = [], []
    for f in sorted(glob.glob(os.path.join(ROOT, 'recordings', 'iphone_*', 'IMG_*.MOV'))):
        cap = cv2.VideoCapture(f)
        ok, fr = cap.read()
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not ok:
            skipped.append((os.path.relpath(f, ROOT), 'unreadable'))
            continue
        h, w = fr.shape[:2]
        cal = {(1080, 1920): 'iphone15pro_landscape.json', (1920, 1080): 'iphone15pro_portrait.json'}.get((h, w))
        if cal is None:
            skipped.append((os.path.relpath(f, ROOT), f'{w}x{h}: no calibration for this format'))
            continue
        vids.append({'name': os.path.basename(f)[:-4], 'kind': 'iPhone mono', 'spec': f'video:{f}',
                     'calib': os.path.join(ROOT, 'calibration', cal), 'frames': n})
    for d in sorted(glob.glob(os.path.join(ROOT, 'recordings', 'session_*'))):
        f = os.path.join(d, 'raw.avi')
        if os.path.exists(f):
            # the calibration recorded in meta.json (two camera units share one USB id: 11-27 sessions were
            # recorded with unit B -> stereo_unitB_20261127.json); else the current calibration/stereo.json
            cal = os.path.join(ROOT, 'calibration', 'stereo.json')
            try:
                c = json.load(open(os.path.join(d, 'meta.json'))).get('calibration') or ''
                c = c if os.path.isabs(c) else os.path.join(ROOT, c)
                cal = c if c.endswith('.json') and os.path.exists(c) else cal
            except (OSError, ValueError):
                pass
            vids.append({'name': os.path.basename(d), 'kind': f'stereo live ({os.path.basename(cal)})',
                         'spec': f'video:{f},sbs', 'calib': cal, 'frames': None})
    for d in sorted(glob.glob(os.path.join(ROOT, 'recordings', 'sword*_*'))):
        f = os.path.join(d, 'video.avi')
        if not os.path.exists(f):
            continue
        started = ''
        try:
            started = json.load(open(os.path.join(d, 'meta.json'))).get('started', '')
        except (OSError, ValueError):
            pass
        cal = 'stereo_v2.json' if started and started < SWITCH else 'stereo.json'
        vids.append({'name': os.path.basename(d).rsplit('_', 2)[0], 'kind': f'stereo take ({cal})',
                     'spec': f'video:{f},sbs', 'calib': os.path.join(ROOT, 'calibration', cal), 'frames': None})
    return vids, skipped


def _worker_init():
    if _TPJ != '0':
        import cv2
        cv2.setNumThreads(int(_TPJ))


def run_one(job):
    vid, cfg_name, max_frames = job
    from shinai.camera import Calibration, Source
    from shinai.model import Model
    from shinai.tracker import Tracker
    cfg = CONFIGS[cfg_name]
    out = []
    try:
        cal = Calibration(vid['calib'])
        tr = Tracker(Model(), cal, world='camera', **cfg)
        src = Source(vid['spec'])
        rows = {}
        n = 0
        t0 = time.time()
        while n < max_frames:
            r = src.read()
            if r is None:
                break
            for m in tr.process(*r):
                rows.setdefault(m['head']['sword'], []).append(m)
            n += 1
        dt = time.time() - t0
        src.close()
    except SystemExit as e:                               # e.g. calibration size mismatch
        return [{'video': vid['name'], 'kind': vid['kind'], 'config': cfg_name, 'error': str(e)}]
    except Exception as e:  # noqa: BLE001 - a benchmark reports, it does not crash
        return [{'video': vid['name'], 'kind': vid['kind'], 'config': cfg_name, 'error': f'{type(e).__name__}: {e}'}]
    for sw, ms in rows.items():
        measured = [any(x.get('k') == 'cube' for x in m['head'].get('meas', [])) or m['head'].get('base_seen') or
                    m['head'].get('tip_seen') for m in ms]
        if sum(measured) < 5:
            continue
        valid = np.array([m['head']['valid'] for m in ms])
        t = np.array([m['head']['t'] for m in ms])
        P1 = np.array([m['p1'] for m in ms])
        P2 = np.array([m['p2'] for m in ms])
        # consecutive valid triples
        k = np.where(valid[:-2] & valid[1:-1] & valid[2:])[0]
        d2 = np.linalg.norm(P2[k + 2] - 2 * P2[k + 1] + P2[k], axis=1) if len(k) else np.zeros(0)
        dt_ = np.maximum(np.diff(t), 1e-3)
        lim = 300.0 * dt_[k + 1] * dt_[k] + 0.06 if len(k) else np.zeros(0)
        L = np.linalg.norm(P2[valid] - P1[valid], axis=1) * 1000
        sp = np.array([np.linalg.norm(m['v2']) for m, v in zip(ms, valid) if v])
        nis = [x['nis'] for m in ms for x in m['head'].get('meas', []) if x.get('k') == 'cube' and x.get('used')
               and x.get('nis') is not None]
        out.append({
            'video': vid['name'], 'kind': vid['kind'], 'config': cfg_name, 'sword': sw, 'frames': len(ms),
            'coverage': round(float(valid.mean()) * 100, 1), 'measured': round(100 * float(np.mean(measured)), 1),
            'jit_med': round(float(np.median(d2)) * 1000, 1) if len(d2) else '',
            'jit_p90': round(float(np.percentile(d2, 90)) * 1000, 1) if len(d2) else '',
            'jumps_100': round(100 * float(np.sum(d2 > lim)) / max(int(valid.sum()), 1), 2),
            'len_spread': round(float(np.percentile(L, 95) - np.percentile(L, 5)), 1) if len(L) > 5 else '',
            'speed_p95': round(float(np.percentile(sp, 95)), 2) if len(sp) else '',
            'ghost': round(100 * float(np.mean([m['head']['source'] == 'ghost' for m in ms])), 1),
            'nis_med': round(float(np.median(nis)), 3) if nis else '',
            'blur_updates': sum(1 for m in ms for x in m['head'].get('meas', []) if x.get('k') == 'blur' and x.get('used')),
            'roi_tags': sum(m['head'].get('roi_tags', 0) for m in ms),
            'fps': round(len(ms) / max(dt, 1e-6), 1), 'error': ''})
    if not out:
        out.append({'video': vid['name'], 'kind': vid['kind'], 'config': cfg_name, 'error': 'no sword measured'})
    return out


def fmt(v, nd=1):
    return '–' if v in ('', None) or (isinstance(v, float) and np.isnan(v)) else (f'{v:.{nd}f}' if isinstance(v, float) else str(v))


def report(rows, skipped, sha, dirty, subj, a, elapsed, path):
    ok = [r for r in rows if not r.get('error')]
    cfgs = [c for c in CONFIGS if any(r['config'] == c for r in ok)]
    pairs = sorted({(r['video'], r['sword'], r['kind']) for r in ok})
    L = []
    L.append(f'# Benchmark @ `{sha}{"-dirty" if dirty else ""}`\n')
    L.append(f'Commit `{sha}`: {subj}  ')
    L.append(f'{"**Working tree had uncommitted changes.**  " if dirty else ""}Run {time.strftime("%Y-%m-%d %H:%M")}, '
             f'first {a.frames} frames of every video, {a.jobs} parallel jobs, {elapsed / 60:.1f} min. '
             f'Reproduce: `git checkout {sha} && make bench BENCH_FRAMES={a.frames}`.\n')
    L.append('## Configurations (the switches in `head.flags`)\n')
    L.append('| config | Kalman | filter | confidences | contours | shaft lines | blur | ROI |\n|---|---|---|---|---|---|---|---|')
    for c in cfgs:
        k = CONFIGS[c]
        L.append(f"| {c} | {'on' if k['use_kalman'] else 'off'} | {'rigid' if k['rigid'] else 'points'} | "
                 f"{k['noise']} | {'on' if k['contours'] else 'off'} | {'on' if k['shaft_lines'] else 'off'} | "
                 f"{'on' if k['blur'] else 'off'} | {'on' if k.get('roi') else 'off'} |")
    L.append('\n## Summary per configuration (median over all video x sword pairs)\n')
    L.append('Lower is better for jitter, jumps and length spread; coverage higher is better; NIS ~2.4 = consistent.\n')
    L.append('| config | pairs | coverage % | jitter med (mm) | jitter p90 (mm) | jumps/100 | len spread (mm) | speed p95 (m/s) | ghost % | NIS | fps |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for c in cfgs:
        r = [x for x in ok if x['config'] == c]

        def med(key):
            v = [x[key] for x in r if x[key] != '']
            return float(np.median(v)) if v else ''
        L.append(f"| {c} | {len(r)} | {fmt(med('coverage'))} | {fmt(med('jit_med'))} | {fmt(med('jit_p90'))} | "
                 f"{fmt(med('jumps_100'), 2)} | {fmt(med('len_spread'))} | {fmt(med('speed_p95'), 2)} | "
                 f"{fmt(med('ghost'))} | {fmt(med('nis_med'), 3)} | {fmt(med('fps'))} |")
    for kind in sorted({p[2] for p in pairs}):
        L.append(f'\n## {kind}\n')
        L.append('Per video and sword: coverage % / jitter p90 mm / jumps per 100 valid frames.\n')
        L.append('| video | sword | measured % | ' + ' | '.join(cfgs) + ' |')
        L.append('|---|---|---|' + '---|' * len(cfgs))
        for v, sw, k in pairs:
            if k != kind:
                continue
            cells = []
            meas = ''
            for c in cfgs:
                x = next((y for y in ok if y['video'] == v and y['sword'] == sw and y['config'] == c), None)
                if x is None:
                    cells.append('–')
                    continue
                meas = x['measured']
                cells.append(f"{fmt(x['coverage'], 0)} / {fmt(x['jit_p90'], 0)} / {fmt(x['jumps_100'], 1)}")
            L.append(f'| {v} | {sw} | {fmt(meas, 0)} | ' + ' | '.join(cells) + ' |')
    errs = [r for r in rows if r.get('error')]
    if errs or skipped:
        L.append('\n## Not scored\n')
        for f, why in skipped:
            L.append(f'- `{f}`: {why}')
        seen = set()
        for r in errs:
            key = (r['video'], r['error'])
            if key in seen:
                continue
            seen.add(key)
            L.append(f"- {r['video']} ({r['kind']}): {r['error']}")
    L.append('\n## Metric definitions\n')
    L.append('- coverage: frames with a valid pose; measured: frames with a cube measurement (same for all configs '
             'except contours). Ghost frames (the filter\'s prediction while lost) are not counted as valid.')
    L.append('- jitter: tip |second difference| over consecutive valid frames (mm); jumps: second differences above '
             '300 m/s² x dt² + 6 cm, per 100 valid frames.')
    L.append('- len spread: p95 - p5 of the base-to-tip distance (0 for the rigid filter by construction).')
    L.append('- NIS: median normalised innovation squared of accepted cube measurements (3 numbers: ~2.4 if the '
             'filter is consistent).')
    L.append(f'\nRaw numbers: `{os.path.basename(path)[:-3].replace("BENCHMARK_", "bench_")}.csv`.')
    with open(path, 'w') as fh:
        fh.write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', type=int, default=600, help='frames per video (from the start)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 2, help='parallel runs (one per core)')
    ap.add_argument('--configs', default='all', help='all or comma list of ' + ', '.join(CONFIGS))
    ap.add_argument('--videos', default='all', help='all or comma list of substrings of video names')
    ap.add_argument('--out', default=os.path.join(ROOT, 'benchmarks'))
    ap.add_argument('--threads-per-job', default='1', help='threads per run: 1 (default) or 0 = library defaults')
    a = ap.parse_args()
    cfgs = list(CONFIGS) if a.configs == 'all' else [c.strip() for c in a.configs.split(',')]
    vids, skipped = discover()
    if a.videos != 'all':
        keys = [k.strip() for k in a.videos.split(',')]
        vids = [v for v in vids if any(k in v['name'] for k in keys)]
    sha, dirty, subj = git_rev()
    jobs = [(v, c, a.frames) for v in vids for c in cfgs]
    print(f'benchmark @ {sha}{"-dirty" if dirty else ""}: {len(vids)} videos x {len(cfgs)} configs = {len(jobs)} runs, '
          f'{a.frames} frames each, {a.jobs} jobs')
    t0 = time.time()
    rows = []
    with Pool(a.jobs, initializer=_worker_init) as pool:
        for k, res in enumerate(pool.imap_unordered(run_one, jobs), 1):
            rows += res
            if k % 10 == 0 or k == len(jobs):
                print(f'  {k}/{len(jobs)} runs ({(time.time() - t0) / 60:.1f} min)', flush=True)
    os.makedirs(a.out, exist_ok=True)
    tag = sha + ('-dirty' if dirty else '')
    csv_path = os.path.join(a.out, f'bench_{tag}.csv')
    keys = ['video', 'kind', 'config', 'sword', 'frames', 'coverage', 'measured', 'jit_med', 'jit_p90', 'jumps_100',
            'len_spread', 'speed_p95', 'ghost', 'nis_med', 'blur_updates', 'roi_tags', 'fps', 'error']
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r['kind'], r['video'], r.get('sword', ''), list(CONFIGS).index(r['config']))):
            w.writerow(r)
    md = os.path.join(a.out, f'BENCHMARK_{tag}.md')
    report(rows, skipped, sha, dirty, subj, a, time.time() - t0, md)
    print(f'wrote {os.path.relpath(md, ROOT)} and {os.path.relpath(csv_path, ROOT)}')


if __name__ == '__main__':
    main()
