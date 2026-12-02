#!/usr/bin/env python3
"""Benchmark: locating the OPPONENT in the sparring takes - OpenCV ArUco tag tracking vs YOLOv8-pose.

    python analysis/bench_opencv_yolo.py data/fights/shinai_takes_20261129 \
        [--baseline /mnt/shared/shinai-data/fights_unitB_calib_20261202] [--speed-take 133104]
    make bench-opponent

The two ways this project can say where the opponent's hilt is:
  OpenCV / ArUco   the tag tracker (shinai.tracker: ArUco detection, stereo / PnP cube poses, rigid Kalman) - the
                   opponent sword's hilt where its cube was actually decoded (`measured`, plausible length);
  YOLO             YOLOv8n-pose (ONNX, run by OpenCV DNN) on both eyes - the opponent's hands (mean of the visible
                   wrists; both hands are on the grip), 3-D by stereo or body-length depth (analysis/fight_pose.py).
On the same timeline (the YOLO samples, ~20 Hz) per take:
  coverage     share of samples with a position from each method, both, either;
  agreement    where both: distance hands <-> tag hilt (median, p75), range bias (|hands| - |hilt|);
  depth        YOLO samples triangulated in stereo vs body-length (mono);
  speed        ms per stereo frame on --speed-take: ArUco detection on both eyes, YOLO on both eyes (same
               threads); and the whole tag tracker's wall time per frame from track.json.
--baseline: the same take outputs tracked with another calibration (e.g. the dataset's unit-B one) -> both columns.
Writes <fights>/bench_opencv_vs_yolo.json and docs/BENCH_OPENCV_VS_YOLO.md.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_keyframes as fk  # noqa: E402
import fight_pose as fp  # noqa: E402

MATCH_S = 0.03          # s: a tag measurement this close to a YOLO sample counts as simultaneous


def opponent_name(sw):
    names = sorted(sw)
    d = {}
    for n in names:
        m, _ = fk.seen_mask(sw[n])
        d[n] = float(np.median(np.linalg.norm(sw[n]['p1'][m], axis=1))) if m.any() else np.inf
    wearer = min(names, key=lambda n: d[n])
    return wearer, next(n for n in names if n != wearer)


def take_metrics(td):
    if not (os.path.exists(os.path.join(td, 'poses.csv')) and os.path.exists(os.path.join(td, 'opponent_pose.csv'))):
        return None
    sw = fk.load_take(td)
    wearer, opp = opponent_name(sw)
    P = fp.load_pose(td)
    o = sw[opp]
    m, _ = fk.seen_mask(o)
    ot, op1 = o['t'][m], o['p1'][m]
    t = P['t']
    j = np.searchsorted(ot, t)
    near = np.full(len(t), -1)
    for k, (a, b) in enumerate(zip(np.clip(j - 1, 0, max(len(ot) - 1, 0)), np.clip(j, 0, max(len(ot) - 1, 0)))):
        if not len(ot):
            break
        c = a if abs(ot[a] - t[k]) <= abs(ot[b] - t[k]) else b
        if abs(ot[c] - t[k]) <= MATCH_S:
            near[k] = c
    aruco = near >= 0
    yolo = np.isfinite(P['hands'][:, 0])
    both = aruco & yolo
    err = np.linalg.norm(P['hands'][both] - op1[near[both]], axis=1) if both.any() else np.array([])
    bias = (np.linalg.norm(P['hands'][both], axis=1) - np.linalg.norm(op1[near[both]], axis=1)) if both.any() else np.array([])
    st = both & (P['mode'] == 'stereo')
    err_st = np.linalg.norm(P['hands'][st] - op1[near[st]], axis=1) if st.any() else np.array([])
    wm, _ = fk.seen_mask(sw[wearer])
    tr = json.load(open(os.path.join(td, 'track.json')))
    po = json.load(open(os.path.join(td, 'opponent_pose.json'))) if os.path.exists(os.path.join(td, 'opponent_pose.json')) else {}
    q = lambda a, p: round(float(np.percentile(a, p)), 3) if len(a) else None   # noqa: E731
    return {'samples': int(len(t)), 'seconds': round(float(t[-1] - t[0]), 1) if len(t) else 0.0,
            'coverage': {'aruco': round(float(aruco.mean()), 3), 'yolo': round(float(yolo.mean()), 3),
                         'both': round(float(both.mean()), 3), 'either': round(float((aruco | yolo).mean()), 3)},
            'wearer_aruco_frames': round(float(wm.mean()), 3),
            'agreement_m': {'n': int(both.sum()), 'median': q(err, 50), 'p75': q(err, 75),
                            'range_bias_median': q(bias, 50), 'stereo_only_n': int(st.sum()),
                            'stereo_only_median': q(err_st, 50)},
            'yolo_depth': {k: round(float(np.mean(P['mode'] == k)), 3) for k in ('stereo', 'mono', 'none')},
            'calibration': tr.get('calibration'),
            'tracker_ms_per_frame': round(1000 * tr['seconds'] / max(tr['frames'], 1), 1) if tr.get('seconds') else None,
            'yolo_ms_per_sample': round(1000 * po['seconds'] / max(po.get('frames', 1), 1), 1) if po.get('seconds') else None}


def pooled(per):
    tot = sum(v['samples'] for v in per.values()) or 1
    w = lambda f: round(sum(f(v) * v['samples'] for v in per.values()) / tot, 3)   # noqa: E731
    out = {'samples': tot, 'coverage': {k: w(lambda v, k=k: v['coverage'][k]) for k in ('aruco', 'yolo', 'both', 'either')},
           'yolo_depth': {k: w(lambda v, k=k: v['yolo_depth'][k]) for k in ('stereo', 'mono', 'none')}}
    ns = [v['agreement_m'] for v in per.values() if v['agreement_m']['n']]
    if ns:
        n = sum(a['n'] for a in ns)
        out['agreement_m'] = {'n': n, 'median_of_takes_weighted': round(sum(a['median'] * a['n'] for a in ns) / n, 3),
                              'range_bias_weighted': round(sum(a['range_bias_median'] * a['n'] for a in ns) / n, 3),
                              'stereo_only_n': sum(a['stereo_only_n'] for a in ns)}
    return out


def speed(video, cal_path, n=40):
    import cv2
    cv2.setNumThreads(2)
    from shinai.pose import make_detector
    det = make_detector()
    net = fp.PoseNet()
    cap = cv2.VideoCapture(video)
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in np.linspace(0, N - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    w = frames[0].shape[1] // 2
    res = {}
    for name, fn in (('aruco_both_eyes', lambda f: (det(f[:, :w]), det(f[:, w:]))),
                     ('yolo_both_eyes', lambda f: (net(f[:, :w]), net(f[:, w:])))):
        fn(frames[0])
        t0 = time.perf_counter()
        for f in frames:
            fn(f)
        res[name] = round(1000 * (time.perf_counter() - t0) / len(frames), 1)
    res.update(frames=len(frames), eye=[w, frames[0].shape[0]], threads=2, opencl=False,
               load_avg=round(os.getloadavg()[0], 1))
    return res


def fmt(x, pct=False):
    if x is None:
        return '-'
    return f'{100 * x:.0f} %' if pct else f'{x:.2f}'


def report(res, path):
    L = ['# Benchmark: OpenCV ArUco vs YOLO pose for locating the opponent', '',
         f"Built {res['built']} by `analysis/bench_opencv_yolo.py` on `{res['fights']}` (sparring takes, camera worn "
         'by one fencer). **ArUco** = the tag tracker\'s opponent-sword hilt where its cube was decoded; **YOLO** = '
         'YOLOv8n-pose hands (OpenCV DNN), on the same ~20 Hz timeline.', '']
    for run, title in (('current', 'Current calibration'), ('baseline', 'Baseline calibration')):
        if run not in res:
            continue
        r = res[run]
        L += [f'## {title}: `{r["calibration"]}`', '',
              '| take | s | ArUco | YOLO | both | either | YOLO stereo | hands vs hilt median (m) | p75 | range bias (m) |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for k, v in r['takes'].items():
            a = v['agreement_m']
            L.append(f"| {k.split('_')[-1]} | {v['seconds']:.0f} | {fmt(v['coverage']['aruco'], 1)} | "
                     f"{fmt(v['coverage']['yolo'], 1)} | {fmt(v['coverage']['both'], 1)} | {fmt(v['coverage']['either'], 1)} | "
                     f"{fmt(v['yolo_depth']['stereo'], 1)} | {fmt(a['median'])} | {fmt(a['p75'])} | {fmt(a['range_bias_median'])} |")
        p = r['pooled']
        a = p.get('agreement_m', {})
        L += [f"| **all** | | **{fmt(p['coverage']['aruco'], 1)}** | **{fmt(p['coverage']['yolo'], 1)}** | "
              f"{fmt(p['coverage']['both'], 1)} | **{fmt(p['coverage']['either'], 1)}** | {fmt(p['yolo_depth']['stereo'], 1)} | "
              f"{fmt(a.get('median_of_takes_weighted'))} (n={a.get('n', 0)}) | | {fmt(a.get('range_bias_weighted'))} |", '']
    if 'speed' in res:
        s = res['speed']
        L += ['## Speed', '', f"{s['frames']} frames of `{s['take']}` ({s['eye'][0]}x{s['eye'][1]} per eye), "
              f"{s['threads']} OpenCV threads, no OpenCL, this machine (`{res.get('cpu', '?')}`), load average "
              f"{s.get('load_avg', '?')} while measuring (absolute times rise with other load; the ratio is the point).", '',
              '| step | ms per stereo frame |', '|---|---|',
              f"| ArUco detection, both eyes | {s['aruco_both_eyes']} |",
              f"| YOLOv8n-pose, both eyes (640x640) | {s['yolo_both_eyes']} |",
              f"| whole tag tracker (detect + ROI + poses + filters + decode, from track.json) | "
              f"{res['current']['takes'][next(iter(res['current']['takes']))].get('tracker_ms_per_frame', '-')} |", '']
    L += ['## Reading it', '']
    cur = res['current']['pooled']
    L.append(f"- **Coverage:** YOLO finds the opponent in {fmt(cur['coverage']['yolo'], 1)} of the samples, the tags in "
             f"{fmt(cur['coverage']['aruco'], 1)}: at this resolution the opponent's tags are ~10 px, the person is "
             f"~300 px. Together: {fmt(cur['coverage']['either'], 1)}.")
    if 'agreement_m' in cur:
        L.append(f"- **Accuracy:** where both see the opponent, the YOLO hands are {fmt(cur['agreement_m']['median_of_takes_weighted'])} m "
                 f"from the tag-measured hilt (median; range bias {fmt(cur['agreement_m']['range_bias_weighted'])} m). The tags "
                 'are the accurate measurement (cm level when decoded); YOLO is the always-on, coarse one.')
    if 'baseline' in res:
        b = res['baseline']['pooled']
        L.append(f"- **Calibration:** YOLO stereo depth was usable in {fmt(b['yolo_depth']['stereo'], 1)} of the samples with "
                 f"the baseline calibration and {fmt(cur['yolo_depth']['stereo'], 1)} with the current one; tag coverage "
                 f"{fmt(b['coverage']['aruco'], 1)} -> {fmt(cur['coverage']['aruco'], 1)}.")
    if 'speed' in res:
        s = res['speed']
        L.append(f"- **Cost:** YOLO costs {s['yolo_both_eyes'] / max(s['aruco_both_eyes'], 1e-9):.1f}x the ArUco "
                 'detection per frame on this CPU: fine offline, too slow for the live 120 fps tracker without a GPU.')
    L.append('')
    open(path, 'w').write('\n'.join(L))


def run_set(fights):
    per = {}
    for td in sorted(glob.glob(os.path.join(fights, '*', ''))):
        m = take_metrics(td.rstrip('/'))
        if m:
            per[os.path.basename(td.rstrip('/'))] = m
    cal = {v['calibration'] for v in per.values()}
    return {'takes': per, 'pooled': pooled(per), 'calibration': ', '.join(sorted(c for c in cal if c))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fights')
    ap.add_argument('--baseline', help='the same takes tracked with another calibration')
    ap.add_argument('--dataset', help='raw-take dataset (videos) for the speed test (default data/datasets/<name>)')
    ap.add_argument('--speed-take', default='133104')
    ap.add_argument('--out-md', default=os.path.join(ROOT, 'docs', 'BENCH_OPENCV_VS_YOLO.md'))
    a = ap.parse_args()
    fights = os.path.abspath(a.fights)
    shown = os.path.relpath(fights, ROOT)
    res = {'built': time.strftime('%Y-%m-%d %H:%M'), 'fights': fights if shown.startswith('..') else shown,
           'current': run_set(fights)}
    if a.baseline:
        res['baseline'] = run_set(os.path.abspath(a.baseline))
    ds = os.path.abspath(a.dataset or os.path.join(ROOT, 'data', 'datasets', os.path.basename(fights)))
    vid = next(iter(sorted(glob.glob(os.path.join(ds, 'takes', f'*{a.speed_take}', 'video.mp4')))), None)
    if vid:
        res['speed'] = speed(vid, None) | {'take': os.path.basename(os.path.dirname(vid))}
    try:
        res['cpu'] = next(ln.split(':', 1)[1].strip() for ln in open('/proc/cpuinfo') if ln.startswith('model name'))
    except (OSError, StopIteration):
        pass
    json.dump(res, open(os.path.join(fights, 'bench_opencv_vs_yolo.json'), 'w'), indent=1)
    os.makedirs(os.path.dirname(a.out_md), exist_ok=True)
    report(res, a.out_md)
    print(open(a.out_md).read())


if __name__ == '__main__':
    main()
