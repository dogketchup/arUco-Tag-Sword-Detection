#!/usr/bin/env python3
"""Package the SVM guard training data + their recordings into a zip others can download and train with.

    python analysis/package_dataset.py                          # every COMPLETE capture (all prompts done)
    python analysis/package_dataset.py --video raw              # original MJPEG raw.avi (large, bit-exact)
    python analysis/package_dataset.py --video none             # labels + features + stills only (small)
    python analysis/package_dataset.py --split-mb 95            # <name>.zip.001, .002 ... of <= 95 MB (git / LFS-free)
    make dataset [DATASET_VIDEO=h264|raw|none] [DATASET_SPLIT_MB=95]
    python analysis/package_dataset.py --takes recordings/raw125_* --split-mb 95   # raw record / record-fast takes
    make dataset-takes TAKES="recordings/raw125_*"

--takes packs unlabelled raw takes (capture/record.py --raw, make record-fast) for annotating later:
  takes/<id>/video.mp4 (x264 --crf, every frame kept), frames.csv (even capture times t + arrival t_wall),
  meta.json; name shinai_takes_<date>. Re-track one with the dataset's calibration (half-size 120 fps modes are
  scaled automatically): python -m shinai track --source "video:takes/<id>/video.mp4,sbs" --calib calibration/stereo.json

Per capture (data/svm/guards_<time>.csv / .json and its recording, see capture/svm_guards.py):
  captures/<id>/labels.csv, labels.json            as captured (labels, phases, fencer-frame features f_*)
  captures/<id>/labels_retracked.csv/.json         re-tracked with a newer tracker, if data/svm/retracked/ has it
  captures/<id>/stills/                            one picture per hold + contact sheet (make svm-snapshots)
  captures/<id>/recording/raw.mp4|raw.avi          the side-by-side stereo video the tracker saw (re-trackable)
  captures/<id>/recording/preview.mp4              annotated camera + MuJoCo view, small (--no-preview skips)
  captures/<id>/recording/frames.csv, stream.jsonl, meta.json   capture timestamps, tracker output, metadata
plus calibration/ (the camera calibrations used), model/swords.json (cubes, tags, sword geometry), README.md
(labels, columns, how to train), manifest.json (files, sizes, sha256, per-capture summary, tracker commit).

--video h264 (default) re-encodes raw.avi near-losslessly (x264 crf 16, every frame kept - checked - timestamps in
frames.csv): fine for re-tracking. On dim, noisy footage that is only ~3/4 of the MJPEG size (2026-11-29: 564 -> 417
and 1009 -> 763 MB); --crf 22 shrinks it further at some detection risk. --video raw keeps the camera's MJPEG bit-exact.
GitHub: files in a repository must be < 100 MB (use --split-mb 95, or Git LFS); a release asset may be up to 2 GB,
so the default single zip can be attached to a release. The videos show the people and rooms filmed - check
that everyone in them agrees before publishing.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'export', 'dataset')

README = """# Shinai / Messer guard dataset (ArUco-tracked swords)

Poses of a tagged sword held in German Messer guards, captured with `make capture-svm` (a camera facing the
fencer: view `opponent`) and `make capture-svm-fpv` (the camera worn by the fencer: view `fpv`), for training a
guard classifier (SVM). Built {built} from commit `{commit}` of the shinai tracker.

## Labels

| label | guard |
|---|---|
| `langort` | Langort (long point) - always first: it sets the per-session reference |
| `vom_tag_right`, `vom_tag_left` | Vom Tag (roof, thumb grip) |
| `alber` | Alber (fool) |
| `pflug_right`, `pflug_left` | Pflug (plow) |
| `ochs_right`, `ochs_left` | Ochs (ox) |
| `transition` | between guards (not a guard) |

Left / right = the side of the fencer's own body the hilt is on. A label is given while the fencer holds the
prompted guard still (after 1 s still, 3 s are labelled); see `labels.json` for the prompts, holds and settings.

## Captures

{captures}

## Files (per capture, `captures/<id>/`)

- `labels.csv` - one row per sword per tracker frame, as captured:
  - `t, frame, sword, side, valid, source, tip_seen, n_tags` - time (unix s), frame index (= video frame), pose
    source (`stereo`, `mono`, `mono2` = one eye, `+contour`, `+line`, `ghost` / `lost` = no measurement);
  - `p1_*` base (hilt) cube centre, `p2_*` tip cube centre (m), `v1_*`, `v2_*` Kalman velocities (m/s), `spine_*`
    unit vector toward the back edge - all in the stream frame (`camera_upright`: x right, y away from the camera,
    z up; fpv: `@place(x,y,z,yaw)`, the worn camera placed at head height);
  - `measured` (1 = a cube was decoded this frame - train on these), `label`, `phase`, `prompt`, `rep`, `rule_ok`
    (a sanity rule, warns only), `view` (`fpv` / `opponent`), `ref_source` (`langort` = features are referenced);
  - `f_*` - viewpoint-independent features in the FENCER FRAME (x = fencer's right, y = toward the opponent,
    z = up, origin = the session's Langort hilt; level, edge roll and origin all taken from the Langort hold):
    `f_dir_*` blade direction, `f_spn_*` spine direction, `f_hilt_*`, `f_tip_*` positions (m), and angles
    `f_elev_deg, f_yaw_deg, f_roll_deg`.
- `labels_retracked.csv` - the same labels, with poses and features from a newer tracker (prefer it if present).
- `stills/` - one picture per hold (`<label>_rep<k>.jpg`) and `contact_sheet.jpg`.
- `recording/` - `raw.mp4` / `raw.avi`: side-by-side stereo video (left half = camera 1) - every frame the tracker
  processed, frame k = `frame` k; `frames.csv`: capture time of each frame; `stream.jsonl`: the full tracker
  output; `preview.mp4`: annotated view; `meta.json`.
- `calibration/` - camera calibration(s) (`stereo.json`: intrinsics, distortion, R/T of the stereo pair).
- `model/swords.json` - tag ids and corner positions of every cube, base-to-tip geometry.

## Train

Rows with `measured == 1`, a guard label, and `ref_source == langort`:

```python
import csv, numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
F = ['dir_x','dir_y','dir_z','spn_x','spn_y','spn_z','hilt_x','hilt_y','hilt_z','tip_x','tip_y','tip_z']
rows = [r for r in csv.DictReader(open('captures/<id>/labels_retracked.csv'))
        if r['measured'] == '1' and r['label'] not in ('', 'transition') and r['ref_source'] == 'langort']
X = np.array([[float(r['f_' + k]) for k in F] for r in rows]); y = [r['label'] for r in rows]
clf = make_pipeline(StandardScaler(), SVC(C=10, gamma=0.005, class_weight='balanced')).fit(X, y)
```

Frames of one hold are nearly identical: evaluate by session or by `rep` (train on some reps, test on another),
never with a random split. With the tracker repository: `python analysis/train_guard_svm.py captures/*/labels*.csv`
(cross-validation by session, and cross-view fpv <-> opponent), and `python analysis/retrack_svm.py` to re-track a
recording with a newer tracker.

## Notes

- Tags: ArUco `DICT_ARUCO_ORIGINAL`, small cubes; distant or dim footage gives single-eye poses with a mirror
  ambiguity (rows whose hilt sits in front of the fencer are implausible - the tracker repository filters them).
- The videos show the people and rooms filmed.
"""


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(buf)
            if not b:
                return h.hexdigest()
            h.update(b)


def ffmpeg(args):
    subprocess.run(['ffmpeg', '-y', '-v', 'error'] + args, check=True)


def frames_in(path):
    out = subprocess.check_output(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0',
                                   '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', path], text=True)
    return int(out.strip() or 0)


def scrub(obj):
    """Absolute local paths -> paths relative to the repository (no user / machine names in the dataset)."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str) and obj.startswith(ROOT):
        return os.path.relpath(obj, ROOT)
    if isinstance(obj, str) and obj.startswith(os.path.expanduser('~')):
        return os.path.basename(obj)
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('captures', nargs='*', help='guards_<time>.csv files (default: all with >= --min-holds holds)')
    ap.add_argument('--min-holds', type=int, default=1)
    ap.add_argument('--include-incomplete', action='store_true',
                    help='also captures stopped before every prompt was done (default: complete ones only)')
    ap.add_argument('--video', choices=['h264', 'raw', 'none'], default='h264')
    ap.add_argument('--crf', type=int, default=16, help='x264 quality for --video h264 (lower = better, bigger)')
    ap.add_argument('--no-preview', action='store_true', help='skip the annotated preview video')
    ap.add_argument('--split-mb', type=int, default=0,
                    help='cut the zip into <name>.zip.001, .002, ... of this many MB (+ <name>.zip.sha256)')
    ap.add_argument('--name', default=None, help='dataset name (default shinai_guards_<date>)')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--keep-staging', action='store_true')
    ap.add_argument('--takes', nargs='+', metavar='TAKE_DIR', default=[],
                    help='package these raw takes (recordings/<take>/video.mkv|video.avi) instead of the SVM captures')
    a = ap.parse_args()
    for tool in ('zip', 'ffmpeg', 'ffprobe'):
        if not shutil.which(tool) and (tool == 'zip' or a.video != 'none'):
            sys.exit(f'{tool} not found')
    paths = a.captures or ([] if a.takes else sorted(glob.glob(os.path.join(ROOT, 'data', 'svm', 'guards_*.csv'))))
    caps = []
    for p in paths:
        j = json.load(open(p[:-4] + '.json'))
        if sum((j.get('holds') or {}).values()) < a.min_holds:
            print(f'skip {os.path.basename(p)}: {sum((j.get("holds") or {}).values())} holds')
            continue
        if not j.get('completed') and not a.include_incomplete:
            print(f'skip {os.path.basename(p)}: incomplete (stopped early; --include-incomplete keeps it)')
            continue
        caps.append((p, j))
    if not caps and not a.takes:
        sys.exit('no captures to package')
    commit = subprocess.check_output(['git', 'rev-parse', '--short=10', 'HEAD'], cwd=ROOT, text=True).strip()
    name = a.name or f'shinai_{"takes" if a.takes and not caps else "guards"}_{time.strftime("%Y%m%d")}'
    stage = os.path.join(a.out, name)
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    manifest = {'name': name, 'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'tracker_commit': commit,
                'video': a.video, 'captures': {}, 'files': {}}
    calibs = set()
    lines = []
    for p, j in caps:
        cid = os.path.basename(p)[:-4].replace('guards_', '')
        d = os.path.join(stage, 'captures', cid)
        os.makedirs(os.path.join(d, 'recording'))
        shutil.copy(p, os.path.join(d, 'labels.csv'))
        json.dump(scrub(j), open(os.path.join(d, 'labels.json'), 'w'), indent=1)
        rt = os.path.join(ROOT, 'data', 'svm', 'retracked', os.path.basename(p))
        has_rt = os.path.exists(rt) and os.path.exists(rt[:-4] + '.json')     # (a re-track still running: skip)
        if has_rt:
            shutil.copy(rt, os.path.join(d, 'labels_retracked.csv'))
            json.dump(scrub(json.load(open(rt[:-4] + '.json'))), open(os.path.join(d, 'labels_retracked.json'), 'w'),
                      indent=1)
        stills = p[:-4] + '_frames'
        if os.path.isdir(stills):
            shutil.copytree(stills, os.path.join(d, 'stills'))
        sess = j.get('session_dir')
        sess = sess if not sess or os.path.isabs(sess) else os.path.join(ROOT, sess)
        rec = os.path.join(d, 'recording')
        if sess and os.path.isdir(sess):
            for f in ('frames.csv', 'stream.jsonl'):
                if os.path.exists(os.path.join(sess, f)):
                    shutil.copy(os.path.join(sess, f), rec)
            sm = json.load(open(os.path.join(sess, 'meta.json')))
            if sm.get('calibration'):
                calibs.add(sm['calibration'] if os.path.isabs(sm['calibration']) else
                           os.path.join(ROOT, sm['calibration']))
            json.dump(scrub(sm), open(os.path.join(rec, 'meta.json'), 'w'), indent=1)
            raw = os.path.join(sess, 'raw.avi')
            if a.video == 'raw' and os.path.exists(raw):
                shutil.copy(raw, rec)
            elif a.video == 'h264' and os.path.exists(raw):
                print(f'{cid}: re-encoding raw.avi ({os.path.getsize(raw) / 1e6:.0f} MB) ...', flush=True)
                dst = os.path.join(rec, 'raw.mp4')
                ffmpeg(['-i', raw, '-c:v', 'libx264', '-crf', str(a.crf), '-preset', 'medium', '-pix_fmt', 'yuv420p',
                        '-fps_mode', 'passthrough', '-movflags', '+faststart', dst])
                n0, n1 = frames_in(raw), frames_in(dst)
                if n0 != n1:
                    sys.exit(f'{cid}: frame count changed in re-encoding ({n0} -> {n1})')
            comb = os.path.join(sess, 'combined.avi')
            if not a.no_preview and a.video != 'none' and os.path.exists(comb):
                ffmpeg(['-i', comb, '-vf', 'scale=1280:-2', '-c:v', 'libx264', '-crf', '28', '-preset', 'medium',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', os.path.join(rec, 'preview.mp4')])
        holds = j.get('holds') or {}
        rows = sum(1 for r in csv.DictReader(open(p)) if r['measured'] == '1' and r['label'] not in
                   ('', 'transition', 'cut_check'))
        vc = j.get('views') or {}
        views = ', '.join(sorted(v for v, n in vc.items() if n >= 0.1 * sum(vc.values())))   # not a few stray frames
        manifest['captures'][cid] = {'views': j.get('views'), 'holds': holds, 'measured_labelled_rows': rows,
                                     'duration_s': j.get('duration_s'), 'reference': j.get('reference'),
                                     'retracked': has_rt}
        lines.append(f'- `{cid}`: view {views}; {sum(holds.values())} holds '
                     f'({", ".join(f"{k} {v}" for k, v in holds.items() if v)}); {rows} measured labelled rows; '
                     f'{j.get("duration_s")} s')
    manifest['takes'] = {}
    for td in a.takes:
        td = td.rstrip('/')
        src = next((os.path.join(td, v) for v in ('video.mkv', 'video.avi') if os.path.exists(os.path.join(td, v))),
                   None)
        if not src:
            print(f'skip {td}: no video.mkv / video.avi')
            continue
        tid = os.path.basename(td)
        d = os.path.join(stage, 'takes', tid)
        os.makedirs(d)
        tm = json.load(open(os.path.join(td, 'meta.json'))) if os.path.exists(os.path.join(td, 'meta.json')) else {}
        if tm.get('calibration'):
            calibs.add(tm['calibration'] if os.path.isabs(tm['calibration']) else os.path.join(ROOT, tm['calibration']))
        json.dump(scrub(tm), open(os.path.join(d, 'meta.json'), 'w'), indent=1)
        if os.path.exists(os.path.join(td, 'frames.csv')):
            shutil.copy(os.path.join(td, 'frames.csv'), d)
        if a.video == 'raw':
            shutil.copy(src, d)
            dst = os.path.join(d, os.path.basename(src))
        else:
            print(f'{tid}: re-encoding {os.path.basename(src)} ({os.path.getsize(src) / 1e6:.0f} MB) ...', flush=True)
            dst = os.path.join(d, 'video.mp4')
            ffmpeg(['-i', src, '-c:v', 'libx264', '-crf', str(a.crf), '-preset', 'medium', '-pix_fmt', 'yuv420p',
                    '-fps_mode', 'passthrough', '-movflags', '+faststart', dst])
            n0, n1 = frames_in(src), frames_in(dst)
            if n0 != n1:
                sys.exit(f'{tid}: frame count changed in re-encoding ({n0} -> {n1})')
        manifest['takes'][tid] = {'size': tm.get('size'), 'fps_measured': tm.get('fps_measured'),
                                  'frames': tm.get('frames'), 'duration_s': tm.get('duration_s')}
        lines.append(f'- take `{tid}`: {tm.get("size")} side by side, {tm.get("fps_measured")} fps, '
                     f'{tm.get("frames")} frames, unlabelled')
    if a.takes and not manifest['takes']:
        sys.exit('no takes packaged')
    os.makedirs(os.path.join(stage, 'calibration'))
    for c in sorted(calibs):
        if os.path.exists(c):
            shutil.copy(c, os.path.join(stage, 'calibration'))
    os.makedirs(os.path.join(stage, 'model'))
    shutil.copy(os.path.join(ROOT, 'shinai', 'config', 'swords.json'), os.path.join(stage, 'model'))
    with open(os.path.join(stage, 'README.md'), 'w') as fh:
        fh.write(README.format(built=manifest['built'], commit=commit, captures='\n'.join(lines)))
    for dp, _, fs in os.walk(stage):
        for f in fs:
            fp = os.path.join(dp, f)
            manifest['files'][os.path.relpath(fp, stage)] = {'bytes': os.path.getsize(fp), 'sha256': sha256(fp)}
    json.dump(manifest, open(os.path.join(stage, 'manifest.json'), 'w'), indent=1)
    total = sum(v['bytes'] for v in manifest['files'].values())
    zp = os.path.join(a.out, name + '.zip')
    for old in glob.glob(os.path.join(a.out, name + '.z*')):
        os.remove(old)
    subprocess.run(['zip', '-r', '-q', '-n', '.mp4:.avi:.jpg:.png', os.path.basename(zp), name], cwd=a.out,
                   check=True)
    if not a.keep_staging:
        shutil.rmtree(stage)
    if a.split_mb:
        # Plain byte chunks of the finished zip (<name>.zip.001, .002, ...) + a checksum file, joined again by
        # concatenation. (zip -s split archives were tried first: zip -s 0 rejoined them CORRUPTED - bad CRC,
        # "overlapped components" - with these large stored videos.)
        whole = sha256(zp)
        chunk, k, sums = a.split_mb * 1_000_000, 0, []
        with open(zp, 'rb') as fh:
            while True:
                b = fh.read(chunk)
                if not b:
                    break
                k += 1
                pp = f'{zp}.{k:03d}'
                with open(pp, 'wb') as po:
                    po.write(b)
                sums.append(f'{hashlib.sha256(b).hexdigest()}  {os.path.basename(pp)}')
        with open(zp + '.sha256', 'w') as fh:
            fh.write('\n'.join([f'{whole}  {os.path.basename(zp)}'] + sums) + '\n')
        os.remove(zp)
    parts = sorted(glob.glob(os.path.join(a.out, name + '.z*')))
    print(f'\n{len(caps)} captures, {len(manifest["takes"])} takes, {len(manifest["files"])} files, {total / 1e6:.0f} MB staged')
    for q in parts:
        print(f'  {os.path.relpath(q, ROOT)}  {os.path.getsize(q) / 1e6:.0f} MB')
    biggest = max(os.path.getsize(q) for q in parts)
    if biggest > 2e9:
        print('WARNING: a file is over 2 GB - too big for a GitHub release asset; use --split-mb or --video h264')
    elif biggest > 100e6:
        print('GitHub: attach to a release (assets up to 2 GB); in a repository files must be < 100 MB '
              '(--split-mb 95, or Git LFS)')
    if a.split_mb:
        print(f'split: upload every {name}.zip.NNN + {name}.zip.sha256. Rejoin: make setup-dataset '
              f'DATASET={name}.zip.001  (or: cat {name}.zip.0* > {name}.zip && sha256sum -c {name}.zip.sha256)')
    print('The videos show the people and rooms filmed: check everyone agrees before publishing.')


if __name__ == '__main__':
    main()
