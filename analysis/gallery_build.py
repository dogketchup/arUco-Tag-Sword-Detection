#!/usr/bin/env python3
"""Build the web UI's /gallery: video captures, analysed demo videos and project progress.

    python analysis/gallery_build.py            # or: make gallery

Scans what exists (nothing is re-analysed here):
  - sparring takes   data/fights/<dataset>/<take>/: mujoco.mp4 (measured) and mujoco_synth.mp4 (+ synthetic opponent),
                     review sheets, and the numbers from events*.json / synth_events.json / opponent_pose.json;
  - tracking demos   data/gallery/demos/** (the Drive folder's preview_20261128, roi_demo, full_demo videos;
                     descriptions from their README);
  - guard captures   data/datasets/*/captures/*/recording/preview.mp4 + the hold stills;
  - analysed plots   analysis/out/*_timeline.png / *_trajectory.png (iPhone clip analysis).
For every video it cuts a 5 s muted PREVIEW loop and a POSTER frame at its most interesting moment (sparring:
the densest run of synthetic actions / hits; other videos: 40 % in) with ffmpeg, into data/gallery/thumbs/.
Writes data/gallery/manifest.json; the web server (shinai/web/server.py) serves /gallery, /api/gallery, and
/media/<path> for exactly the files listed in it (nothing else under the repo).
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
GALLERY = os.path.join(ROOT, 'data', 'gallery')
THUMBS = os.path.join(GALLERY, 'thumbs')
MANIFEST = os.path.join(GALLERY, 'manifest.json')
PREVIEW_S = 5.0


def rel(p):
    return os.path.relpath(p, ROOT)


def load(p, default=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def duration(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return (n / fps if n > 0 else 0.0), w, h


def thumbs(src, key, at, ffmpeg, force=False):
    """-> (poster jpg, preview mp4) paths (repo-relative), cut at `at` seconds."""
    os.makedirs(THUMBS, exist_ok=True)
    poster = os.path.join(THUMBS, key + '.jpg')
    prev = os.path.join(THUMBS, key + '.mp4')
    stamp = os.path.getmtime(src)
    if force or not os.path.exists(poster) or os.path.getmtime(poster) < stamp:
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-ss', f'{at + PREVIEW_S / 2:.2f}', '-i', src,
                        '-frames:v', '1', '-vf', 'scale=720:-2', '-q:v', '4', poster], check=False)
    if force or not os.path.exists(prev) or os.path.getmtime(prev) < stamp:
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-ss', f'{at:.2f}', '-t', f'{PREVIEW_S}', '-i', src,
                        '-an', '-vf', 'scale=640:-2,fps=24', '-c:v', 'libx264', '-crf', '30', '-preset', 'veryfast',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', prev], check=False)
    return (rel(poster) if os.path.exists(poster) else None, rel(prev) if os.path.exists(prev) else None)


def busiest(times, dur, win=PREVIEW_S):
    """Start of the PREVIEW_S window holding the most event times (else 40 % in)."""
    if not times:
        return max(0.0, min(dur * 0.4, dur - win))
    best = max(times, key=lambda t: sum(t - 1.0 <= u <= t - 1.0 + win for u in times))
    return max(0.0, min(best - 1.0, dur - win))


def video_item(src, key, title, sub, ffmpeg, at=None, extra=None, force=False):
    dur, w, h = duration(src)
    if dur <= 0:
        return None
    at = busiest([], dur) if at is None else max(0.0, min(at, dur - PREVIEW_S))
    poster, prev = thumbs(src, key, at, ffmpeg, force)
    it = {'type': 'video', 'key': key, 'title': title, 'subtitle': sub, 'src': rel(src), 'poster': poster,
          'preview': prev, 'duration_s': round(dur, 1), 'size': [w, h],
          'mb': round(os.path.getsize(src) / 1e6, 1)}
    it.update(extra or {})
    return it


# ---------------------------------------------------------------------------------------------------- captions
FILTERS = {   # tracker flag -> what it does (shinai/tracker.py; Tracker.from_flags)
    'kalman': 'Kalman filter: smooths each pose and predicts through short dropouts',
    'rigid': 'rigid-body filter: one 6-DoF state for the whole sword, so base and tip cubes constrain each other',
    'noise': 'adaptive measurement noise: small / oblique tags are trusted less',
    'contours': 'box contours: undecoded tag outlines still locate a cube',
    'shaft_lines': 'shaft lines: RANSAC on the blade edges pins the blade sideways between the cubes',
    'roi': 'ROI re-detection: zooms into where the sword should be to read small, far tags',
    'blur': 'motion-blur deconvolution', 'texture': 'texture matching of the cubes',
}
FIGHT_LEGEND = [
    ('#f29e0d', 'gold: the wearer\'s sword (sword_1), tracked from its tags'),
    ('#3380f2', 'blue: the opponent\'s sword (sword_2) where its tags were read'),
    ('#d940d9', 'dashed magenta: SYNTHETIC opponent sword (rules below), never a measurement'),
    ('#888888', 'faint / dashed sword colour: a gap of up to 0.35 s bridged by interpolation'),
    ('#f29e0d', 'dots in MuJoCo: the keyframes of the last 0.4 s (tip positions)'),
    ('#e64040', 'red frame + text: a hit (the person hit loses the exchange); BLADE CONTACT = blades within 4 cm'),
    ('#a8a29a', 'grey / beige capsules in MuJoCo: the wearer and the opponent (opponent placed by the pose model)'),
]


def fight_method(td, ev, se, po):
    tr = load(os.path.join(td, 'track.json'), {})
    fl = tr.get('flags', {})
    on = [FILTERS[k] for k in FILTERS if fl.get(k) and k in FILTERS]
    pr = ev.get('params', {})
    sp = se.get('params', {})
    out = [
        f"Capture: stereo camera worn by one fencer, 1600x600 side by side at ~119 fps; tracked with the dataset's "
        f"calibration in the camera's upright frame ({tr.get('frames', '?')} frames).",
        'Tracker filters: ' + ('; '.join(on) if on else 'defaults') + '.',
        f"Keyframes: only where a sword's cube was decoded with a plausible length; thinned (Ramer-Douglas-Peucker) "
        f"so straight-line interpolation stays within {100 * pr.get('KEY_TOL', 0.015):.1f} cm; a new segment after "
        f"{pr.get('SEG_GAP', 0.1)} s unseen.",
        f"Interpolation at 60 Hz: hilt linear, blade direction slerp, gaps up to {pr.get('BRIDGE', 0.35)} s bridged "
        f"(flagged), longer gaps left empty.",
        f"Hits: the outer blade reaching the other person's head / torso at > {pr.get('MIN_HIT_SPEED', 1.0)} m/s, "
        f"without blade contact in the {pr.get('PARRY_WINDOW', 0.2)} s before (= a parry); high confidence only "
        f"with a tracked blade and a known body.",
    ]
    if po:
        out.append(f"Opponent body: YOLOv8n-pose (COCO keypoints) on both eyes at {po.get('rate_hz', 20)} Hz, the "
                   f"person with a visible head; depth from body lengths, arms placed at bone lengths "
                   f"({po.get('hands', 0)} of {po.get('frames', 0)} sampled frames with hands).")
    if se:
        out.append(f"Synthetic opponent: a sudden change of the wearer's blade velocity across the blade "
                   f"(>= {sp.get('DV_MIN', 1.0)} m/s: a stop, or a held guard knocked aside) = it met the opponent's "
                   f"blade; only if the wearer "
                   f"then holds a COVERING guard (guard SVM, p >= {sp.get('GUARD_P', 0.5)}: Ochs, Pflug, Langort), "
                   f"which says which opening the strike was aimed at. Two-tempo: wearer parries then ripostes, or "
                   f"attacks and is parried, and the opponent ripostes (stops short, never scores).")
        out.append('Synthetic hands: the opponent\'s tag-measured hilt nearby in time, else the pose model\'s hands, '
                   'else the take\'s median; between actions the opponent rests only in covering guards.')
        vi = (se.get('summary') or {}).get('vision') or {}
        if vi:
            vm = vi.get('vs_measured', {})
            num = lambda k: (vm.get(k) or {}).get('median_deg')                       # noqa: E731
            out.append(f"Synthetic orientation from vision ({vi.get('mode', 'plane')} fusion): the opponent's sword "
                       f"is turned into the plane of the stick seen by YOLO-World (box near the hands) + MobileSAM "
                       f"(mask, fitted line, tip = end away from the hands) on {vi.get('steps_stick', 0)} steps, else "
                       f"into the plane of the line between the opponent's wrists (YOLO pose) on "
                       f"{vi.get('steps_hands_line', 0)} steps; sticks along the wearer's own blade are dropped "
                       f"({vi.get('stick_rejected_as_wearer_sword', 0)}). Where tags measured it: synthetic "
                       f"{num('synthetic')} deg off, hands line {num('hands_line')} deg, stick {num('stick_plane')} deg "
                       f"(median).")
    return out


def demo_legend():
    """'What you are looking at' bullets of the demo README(s)."""
    out = []
    for readme in sorted(glob.glob(os.path.join(GALLERY, 'demos', '**', 'README.md'), recursive=True)):
        txt = open(readme).read()
        m = re.search(r'## What you are looking at\s*(.+?)(\n## |\Z)', txt, re.S)
        if m:
            out += [re.sub(r'\*\*', '', b.strip()[2:]) for b in m.group(1).strip().split('\n') if b.startswith('- ')]
    return out


DEMO_METHOD = {
    'preview_20261128': ['Tracker: rigid-body Kalman filter, stereo + mono tags, box contours, shaft lines; picked '
                         'automatically (make find4export) as the longest unbroken run of stable pose.',
                         'Stable = a valid pose with the base-to-tip length within 5 cm of the median.'],
    'roi_demo': ['Left: the tracker without ROI re-detection; right: with it. ROI re-detection predicts where each '
                 'cube should be (Kalman), crops that region, upsamples it 2-4x and runs the ArUco detector on the '
                 'crop, so tags too small for the full-frame detector (< ~12 px) are read again.',
                 'See docs/ROI_REDETECTION.md.'],
    'full_demo': ['The whole pipeline end to end: capture, tracking with every filter on, the MuJoCo view.'],
}
CAPTURE_METHOD = ['Captured with make capture-svm (camera facing the fencer) / capture-svm-fpv (camera worn): a '
                  'prompt window asks for each Messer guard; after 1 s still, the next 3 s are labelled with it.',
                  'Langort first: its hold sets the session\'s reference (origin and level) of the fencer frame, so '
                  'features from a worn camera and a facing camera are comparable.',
                  'Stills: one frame per hold. These labels train the guard SVM used by the synthetic opponent.']
ANALYSIS_METHOD = ['Single phone camera (mono PnP + contours + Kalman) in the phone\'s upright frame.',
                   'Cuts = tip speed above 1.5 m/s (0.1-1.5 s), classified by the tip\'s path (men, kesa L/R, do, '
                   'kiriage, tsuki); guards = tip below 0.6 m/s for >= 0.4 s, classified by the blade angle (jodan, '
                   'hasso, seigan, chudan, gedan, waki).', 'analysis/sword_analysis.py']


# ---------------------------------------------------------------------------------------------------- sections
def fights_section(ffmpeg, force):
    items, totals = [], {'takes': 0, 'seconds': 0.0, 'actions': 0, 'stops': 0}
    cover = {'wearer': [], 'opponent': [], 'pose': []}
    for ds in sorted(glob.glob(os.path.join(ROOT, 'data', 'fights', '*', ''))):
        for td in sorted(glob.glob(os.path.join(ds, '*', ''))):
            take = os.path.basename(os.path.dirname(td))
            ev = load(os.path.join(td, 'events.json'))
            if not ev:
                continue
            se = load(os.path.join(td, 'synth_events.json'), {})
            po = load(os.path.join(td, 'opponent_pose.json'), {})
            acc = [e for e in se.get('events', []) if e.get('accepted')]
            times = [e['t'] for e in acc] + [h['t'] - 0 for h in ev.get('hits', [])]
            dur = ev.get('duration_s', 0.0)
            roles = ev.get('roles', {})
            wearer = next((n for n, r in roles.items() if r == 'wearer'), 'sword_1')
            opp = next((n for n, r in roles.items() if r == 'opponent'), 'sword_2')
            vis = ev.get('visible_fraction', {})
            stats = {'duration': f"{dur:.0f} s", 'wearer sword seen': f"{100 * vis.get(wearer, 0):.0f} %",
                     'opponent sword seen': f"{100 * vis.get(opp, 0):.0f} %",
                     'opponent body (pose)': f"{100 * ev.get('opponent_body_from_pose', 0):.0f} %",
                     'stops / synthetic actions': f"{se.get('summary', {}).get('stops', 0)} / {len(acc)}",
                     'result': ev.get('winner', '')}
            videos = []
            for name, label in (('mujoco_synth.mp4', 'with synthetic opponent'), ('mujoco.mp4', 'measured only')):
                p = os.path.join(td, name)
                if os.path.exists(p):
                    videos.append({'label': label, 'src': rel(p)})
            if not videos:
                continue
            main = os.path.join(ROOT, videos[0]['src'])
            images = [{'label': lab, 'src': rel(os.path.join(td, f))} for f, lab in
                      (('review_synth.jpg', 'synthetic actions on the footage'), ('review_hits.jpg', 'hits on the footage'),
                       ('review_stick.jpg', "the opponent's shinai: YOLO-World box, SAM mask, fitted line"))
                      if os.path.exists(os.path.join(td, f))]
            short = take.split('_')[-1]
            it = video_item(main, f'fight_{short}', f'Sparring take {short[:2]}:{short[2:4]}:{short[4:]}',
                            f"{os.path.basename(os.path.dirname(ds))} - worn stereo camera, footage | MuJoCo",
                            ffmpeg, at=busiest(times, dur), force=force,
                            extra={'videos': videos, 'images': images, 'stats': stats,
                                   'method': fight_method(td, ev, se, po)})
            if it:
                items.append(it)
                totals['takes'] += 1
                totals['seconds'] += dur
                totals['actions'] += len(acc)
                totals['stops'] += se.get('summary', {}).get('stops', 0)
                cover['wearer'].append((vis.get(wearer, 0), dur))
                cover['opponent'].append((vis.get(opp, 0), dur))
                cover['pose'].append((ev.get('opponent_body_from_pose', 0), dur))
    wavg = {k: (sum(v * d for v, d in xs) / max(sum(d for _, d in xs), 1e-9)) for k, xs in cover.items()}
    return items, totals, wavg


def demos_section(ffmpeg, force):
    items = []
    notes = {}
    for readme in glob.glob(os.path.join(GALLERY, 'demos', '**', 'README.md'), recursive=True):
        for m in re.finditer(r'^- `([^`]+\.mp4)`: (.+)$', open(readme).read(), re.M):
            notes[m.group(1)] = m.group(2).strip()
    group_title = {'preview_20261128': 'Tracking preview (Kalman ghost, uncertainty, measurements)',
                   'roi_demo': 'ROI re-detection: off vs on', 'full_demo': 'Full pipeline demo'}
    for p in sorted(glob.glob(os.path.join(GALLERY, 'demos', '**', '*.mp4'), recursive=True)):
        group = os.path.basename(os.path.dirname(p))
        name = os.path.basename(p)
        title = re.sub(r'^\d+_', '', name[:-4]).replace('_', ' ')
        it = video_item(p, 'demo_' + re.sub(r'\W+', '_', name[:-4]), title,
                        notes.get(name, group_title.get(group, group)), ffmpeg, force=force,
                        extra={'group': group_title.get(group, group), 'method': DEMO_METHOD.get(group, [])})
        if it:
            items.append(it)
    return items


def captures_section(ffmpeg, force):
    items = []
    for rec in sorted(glob.glob(os.path.join(ROOT, 'data', 'datasets', '*', 'captures', '*', 'recording', 'preview.mp4'))):
        cap_dir = os.path.dirname(os.path.dirname(rec))
        cap = os.path.basename(cap_dir)
        ds = os.path.basename(os.path.dirname(os.path.dirname(cap_dir)))
        lab = load(os.path.join(cap_dir, 'labels_retracked.json')) or load(os.path.join(cap_dir, 'labels.json')) or {}
        views = sorted({v for v in (lab.get('views') or {})}) if isinstance(lab.get('views'), dict) else []
        stills = sorted(glob.glob(os.path.join(cap_dir, 'stills', '*.jpg')))
        it = video_item(rec, f'capture_{cap}', f'Guard capture {cap}', f'{ds}' + (f' - view {", ".join(views)}' if views else ''),
                        ffmpeg, force=force,
                        extra={'images': [{'label': os.path.basename(s)[:-4].replace('_', ' '), 'src': rel(s)}
                                          for s in stills[:16]], 'method': CAPTURE_METHOD})
        if it:
            items.append(it)
    return items


def analysis_section():
    items = []
    summ = load(os.path.join(ROOT, 'analysis', 'out', 'summary.json'), {})
    for tl in sorted(glob.glob(os.path.join(ROOT, 'analysis', 'out', '*_timeline.png'))):
        clip = os.path.basename(tl)[:-len('_timeline.png')]
        tr = tl.replace('_timeline.png', '_trajectory.png')
        info = next((c for c in (summ.get('clips') or summ.get('videos') or []) if isinstance(c, dict)
                     and clip in json.dumps(c)), None) if isinstance(summ, dict) else None
        items.append({'type': 'images', 'key': 'plot_' + clip, 'title': f'{clip}: analysed clip',
                      'subtitle': 'speed / guard timeline and 3-D trajectory (analysis/sword_analysis.py)',
                      'images': [{'label': 'timeline', 'src': rel(tl)}] +
                                ([{'label': 'trajectory', 'src': rel(tr)}] if os.path.exists(tr) else []),
                      'stats': {k: v for k, v in (info or {}).items() if isinstance(v, (int, float, str))
                                and len(str(v)) < 40}, 'method': ANALYSIS_METHOD})
    return items


def about():
    """The split under the tracking demos: what this data capture is for, and the research it builds on (numbers
    from the latest OpenCV ArUco vs YOLO benchmark, analysis/bench_opencv_yolo.py)."""
    b = {}
    for p in glob.glob(os.path.join(ROOT, 'data', 'fights', '*', 'bench_opencv_vs_yolo.json')):
        b = load(p, {})
    po, sp = b.get('current', {}).get('pooled', {}), b.get('speed', {})
    cov, ag, dep = po.get('coverage', {}), po.get('agreement_m', {}), po.get('yolo_depth', {})
    facts = []
    if cov:
        facts.append(f"Opponent found: ArUco tags {cov['aruco']:.0%} of frames vs YOLO pose {cov['yolo']:.0%}")
    if ag:
        facts.append(f"YOLO hands vs tag-measured hilt: {ag['median_of_takes_weighted']:.2f} m median (n={ag['n']})")
    if dep:
        facts.append(f"YOLO with stereo depth: {dep['stereo']:.0%} of samples (fixed stereo calibration)")
    if sp:
        facts.append(f"Cost per stereo frame: ArUco {sp['aruco_both_eyes']:.0f} ms vs YOLO {sp['yolo_both_eyes']:.0f} ms "
                     f"(CPU), so YOLO runs offline")
    return {
        'left': {'title': 'YOLO data capture for the reinforcement learning class',
                 'text': ['These captures are the data-collection side of a reinforcement-learning class project: '
                          'sparring recorded from a head-worn stereo camera, with both shinai tracked and the '
                          "opponent's body found by YOLOv8 pose.",
                          'Each take becomes keyframed sword poses, blade contacts, hits and guards (Messer guard '
                          'SVM), exported as a dataset an imitation / RL policy can train on. Where the '
                          "opponent's sword is out of view, a rule-based synthetic opponent (magenta, never scored) "
                          'fills in two-tempo actions, kept apart from the measured data.']},
        'right': {'title': 'Builds on the perception research and benchmarks',
                  'text': ['The tracking underneath is the ArUco-cube pose pipeline: stereo calibration, Kalman / '
                           'rigid-body filtering, ROI re-detection of far tags (docs/RIGID_BODY_FILTER.md, '
                           'docs/ROI_REDETECTION.md, docs/whitepaper).',
                           'The OpenCV vs YOLO benchmark (docs/BENCH_OPENCV_VS_YOLO.md) is why both are used: '
                           'tags are precise but rarely see the opponent; pose sees the opponent but coarsely.'],
                  'facts': facts},
    }


def progress(fight_totals, cover):
    val = {}
    for p in glob.glob(os.path.join(ROOT, 'data', 'fights', '*', 'synth_validation.json')):
        val = load(p, {})
    tests = 0
    for p in glob.glob(os.path.join(ROOT, 'tests', 'test_*.py')):
        tests += len(re.findall(r'^def test_', open(p).read(), re.M))
    datasets = sorted(os.path.basename(d) for d in glob.glob(os.path.join(ROOT, 'data', 'datasets', '*'))
                      if os.path.exists(os.path.join(d, 'manifest.json')))
    try:
        log = subprocess.run(['git', '-C', ROOT, 'log', '-12', '--date=short', '--pretty=%ad\t%s'],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        log = []
    has = lambda pat: bool(glob.glob(os.path.join(ROOT, pat)))   # noqa: E731
    stages = [
        ('Stereo ArUco tracker + Kalman / rigid-body filter', has('shinai/tracker.py')),
        ('Web UI: live camera, calibration, simulated demo', has('shinai/web/calib.py')),
        ('Guard dataset + Messer guard SVM', bool(datasets)),
        ('Sparring keyframes + interpolated trajectories', has('data/fights/*/keyframes_all.csv')),
        ('Hit / win-loss labels + MuJoCo renders', has('data/fights/*/*/mujoco.mp4')),
        ('Synthetic opponent (two-tempo, covered guards)', has('data/fights/*/fight_dataset_synth.csv')),
        ('Opponent body from YOLO pose', has('data/fights/*/*/opponent_pose.csv')),
        ('Full-resolution sparring capture (both swords)', False),
    ]
    tiles = [
        {'label': 'sparring analysed', 'value': f"{fight_totals['seconds'] / 60:.1f} min",
         'note': f"{fight_totals['takes']} takes"},
        {'label': 'wearer sword tracked', 'value': f"{100 * cover.get('wearer', 0):.0f} %", 'note': 'of the time'},
        {'label': 'opponent sword tracked', 'value': f"{100 * cover.get('opponent', 0):.0f} %",
         'note': 'tags ~10 px at 800x600'},
        {'label': 'opponent body (pose)', 'value': f"{100 * cover.get('pose', 0):.0f} %", 'note': 'YOLOv8 pose'},
        {'label': 'synthetic actions', 'value': str(fight_totals['actions']),
         'note': f"from {fight_totals['stops']} stops"},
        {'label': 'synthetic hilt error',
         'value': f"{val['synthetic']['hilt_err_m']:.2f} m" if val.get('synthetic') else 'no check yet',
         'note': (f"baseline {val['guard_baseline']['hilt_err_m']:.2f} m, n={val['synthetic']['n']}"
                  if val.get('synthetic') and val.get('guard_baseline') else 'no action next to a measured sword')},
        {'label': 'YOLO hands vs tags', 'value': (f"{val['pose_hands']['hands_vs_tag_hilt_m']['raw_median']:.2f} m"
                                                  if val.get('pose_hands', {}).get('hands_vs_tag_hilt_m') else '-'),
         'note': 'median, docs/BENCH_OPENCV_VS_YOLO.md'},
        {'label': 'tests', 'value': str(tests), 'note': 'tests/'},
        {'label': 'datasets', 'value': str(len(datasets)), 'note': ', '.join(d.replace('shinai_', '') for d in datasets)},
    ]
    return {'tiles': tiles, 'stages': [{'name': n, 'done': d} for n, d in stages],
            'commits': [dict(zip(('date', 'subject'), ln.split('\t', 1))) for ln in log if '\t' in ln]}


def media_paths(m):
    out = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ('src', 'poster', 'preview') and isinstance(v, str):
                    out.add(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(m['sections'])
    return sorted(out)


def build(force=False):
    import fight_keyframes as fk
    ffmpeg = fk.ffmpeg_exe()
    if not ffmpeg:
        sys.exit('no ffmpeg (pip install imageio-ffmpeg, or apt install ffmpeg)')
    fights, totals, cover = fights_section(ffmpeg, force)
    demos = {'id': 'demos', 'title': 'Tracking demos', 'blurb': 'Annotated tracker output: Kalman ghost, uncertainty, '
                                                                'measurement sources, ROI re-detection.',
             'items': demos_section(ffmpeg, force), 'legend': [{'text': t} for t in demo_legend()]}
    sections = [
        demos,
        {'id': 'fights', 'title': 'Sparring, analysed',
         'blurb': 'Worn stereo camera. Left: the footage with the tracked swords (dashed magenta = synthetic opponent). '
                  'Right: MuJoCo from the keyframes. Hover to preview, click to play.', 'items': fights,
         'legend': [{'color': c, 'text': t} for c, t in FIGHT_LEGEND]},
        {'id': 'captures', 'title': 'Guard captures', 'blurb': 'Messer guard dataset sessions (SVM training data).',
         'items': captures_section(ffmpeg, force)},
        {'id': 'analysis', 'title': 'Analysed clips', 'blurb': 'Speed / guard timelines and 3-D trajectories.',
         'items': analysis_section()},
    ]
    m = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'progress': progress(totals, cover), 'about': about(),
         'sections': sections}
    m['media'] = media_paths(m)
    os.makedirs(GALLERY, exist_ok=True)
    tmp = MANIFEST + '.part'
    json.dump(m, open(tmp, 'w'), indent=1)
    os.replace(tmp, MANIFEST)
    return m


if __name__ == '__main__':
    m = build(force='--force' in sys.argv)
    n = {s['id']: len(s['items']) for s in m['sections']}
    print(f"wrote {rel(MANIFEST)}: {n}, {len(m['media'])} media files")
