#!/usr/bin/env python3
"""Set up a downloaded guard dataset (made by analysis/package_dataset.py / make dataset) for training.

    python analysis/setup_dataset.py shinai_guards_20261129.zip           # a zip, or <name>.zip.001 of a split set
    python analysis/setup_dataset.py https://github.com/<owner>/<repo>/releases/download/<tag>/shinai_guards_20261129.zip
    make setup-dataset DATASET=<zip path or URL>
    make train-svm SVM_CSV="data/datasets/<name>/captures/*/labels_retracked.csv"

1. A URL is downloaded to data/datasets/_downloads/; for a split dataset (<name>.zip.001, .002, ... made by
   --split-mb) every part and <name>.zip.sha256 are fetched, until a part is missing.
2. Parts are joined by concatenation and checked against <name>.zip.sha256, then unpacked into
   data/datasets/<name>/.
3. Every file is checked against manifest.json (size + sha256).
4. Each capture's labels*.json gets session_dir = its unpacked recording/ folder, so
   analysis/retrack_svm.py and analysis/svm_snapshots.py work on the dataset as on a local capture.
Prints the training command at the end.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, 'data', 'datasets')


def download(url, dst):
    print(f'download {url}', flush=True)
    tmp = dst + '.part'
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, 'wb') as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
    except urllib.error.HTTPError as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        if e.code == 404:
            return False
        raise
    os.replace(tmp, dst)
    return True


def fetch(url):
    """URL of <name>.zip (or <name>.zip.001) -> local path of <name>.zip or its first part, with every part
    <name>.zip.001, .002, ... and <name>.zip.sha256 downloaded next to it."""
    os.makedirs(os.path.join(DEST, '_downloads'), exist_ok=True)
    base = url[:-4] if url.endswith('.001') else url                 # .../<name>.zip
    name = base.rstrip('/').rsplit('/', 1)[1]
    local = os.path.join(DEST, '_downloads', name)
    if not url.endswith('.001') and (os.path.exists(local) or download(base, local)):
        return local                                                  # a single zip
    k = 1
    while True:
        part = f'{local}.{k:03d}'
        if not os.path.exists(part) and not download(f'{base}.{k:03d}', part):
            break
        k += 1
    if k == 1:
        sys.exit(f'not found: {base} (nor {base}.001)')
    download(base + '.sha256', local + '.sha256')
    return local + '.001'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', help='<name>.zip (single or the last file of a split archive), or its URL')
    ap.add_argument('--dest', default=DEST)
    ap.add_argument('--no-verify', action='store_true', help='skip the sha256 check (faster)')
    ap.add_argument('--force', action='store_true', help='replace an existing unpacked dataset of the same name')
    a = ap.parse_args()
    for tool in ('zip', 'unzip'):
        if not shutil.which(tool):
            sys.exit(f'{tool} not found (sudo apt install zip unzip)')
    zp = fetch(a.dataset) if a.dataset.startswith(('http://', 'https://')) else os.path.abspath(a.dataset)
    if zp.endswith('.001'):
        zp = zp[:-4]                                                  # <name>.zip, from its parts
    parts = sorted(glob.glob(zp + '.[0-9][0-9][0-9]'))
    if not zp.endswith('.zip') or not (os.path.exists(zp) or parts):
        sys.exit(f'{zp}: expected an existing <name>.zip or <name>.zip.001, .002, ...')
    name = os.path.basename(zp)[:-4]
    out = os.path.join(a.dest, name)
    if os.path.exists(out):
        if not a.force:
            sys.exit(f'{out} exists (--force replaces it)')
        shutil.rmtree(out)
    os.makedirs(a.dest, exist_ok=True)
    src = zp
    joined = None
    if not os.path.exists(zp):
        print(f'joining {len(parts)} parts ...', flush=True)
        joined = os.path.join(a.dest, f'_{name}_joined.zip')
        with open(joined, 'wb') as out_fh:
            for q in parts:
                with open(q, 'rb') as fh:
                    shutil.copyfileobj(fh, out_fh, 1 << 20)
        sums = zp + '.sha256'
        if os.path.exists(sums):
            want = open(sums).read().split()[0]
            if sha256(joined) != want:
                os.remove(joined)
                sys.exit(f'joined archive does not match {os.path.basename(sums)}: a part is missing or corrupt')
            print('joined archive checksum OK')
        src = joined
    print(f'unpacking into {os.path.relpath(out, ROOT)} ...', flush=True)
    subprocess.run(['unzip', '-q', src, '-d', a.dest], check=True)
    if joined:
        os.remove(joined)
    if not os.path.isdir(out):
        sys.exit(f'{src} did not contain a top folder {name}/')
    man = json.load(open(os.path.join(out, 'manifest.json')))
    bad = []
    if not a.no_verify:
        print(f'verifying {len(man["files"])} files ...', flush=True)
        for rel, info in man['files'].items():
            fp = os.path.join(out, rel)
            if not os.path.exists(fp) or os.path.getsize(fp) != info['bytes'] or sha256(fp) != info['sha256']:
                bad.append(rel)
        if bad:
            sys.exit(f'{len(bad)} files missing or corrupt, e.g. {bad[:3]} - download again')
    csvs = []
    for cdir in sorted(glob.glob(os.path.join(out, 'captures', '*'))):
        for lj in glob.glob(os.path.join(cdir, 'labels*.json')):
            j = json.load(open(lj))
            j['session_dir'] = os.path.relpath(os.path.join(cdir, 'recording'), ROOT)
            json.dump(j, open(lj, 'w'), indent=1)
        mj = os.path.join(cdir, 'recording', 'meta.json')
        if os.path.exists(mj):                                   # re-track with the DATASET's calibration
            m = json.load(open(mj))
            cal = os.path.join(out, 'calibration', os.path.basename(m.get('calibration') or 'stereo.json'))
            if os.path.exists(cal):
                m['calibration'] = os.path.relpath(cal, ROOT)
                json.dump(m, open(mj, 'w'), indent=1)
        best = os.path.join(cdir, 'labels_retracked.csv')
        csvs.append(best if os.path.exists(best) else os.path.join(cdir, 'labels.csv'))
    print(f'\n{name}: {len(man["captures"])} captures, tracker commit {man.get("tracker_commit")}, '
          f'video {man.get("video")}' + ('' if a.no_verify else ', all files verified'))
    for cid, c in man['captures'].items():
        print(f'  {cid}: views {c.get("views")}, {sum((c.get("holds") or {}).values())} holds, '
              f'{c.get("measured_labelled_rows")} measured labelled rows')
    for tid, t in (man.get('takes') or {}).items():
        print(f'  take {tid}: {t.get("size")}, {t.get("fps_measured")} fps, {t.get("frames")} frames (unlabelled)')
    if csvs:
        rel = ' '.join(os.path.relpath(c, ROOT) for c in csvs)
        print(f'\ntrain:   make train-svm SVM_CSV="{rel}"')
        print(f'retrack: python analysis/retrack_svm.py '
              f'{os.path.relpath(csvs[0], ROOT).replace("labels_retracked", "labels")}'
              '   (re-runs a recording through the current tracker)')
    for tid in list(man.get('takes') or {})[:1]:
        v = os.path.relpath(os.path.join(out, 'takes', tid, 'video.mp4'), ROOT)
        print(f'\ntrack a take: python -m shinai track --source "video:{v},sbs" '
              f'--calib {os.path.relpath(os.path.join(out, "calibration", "stereo.json"), ROOT)} --show')


if __name__ == '__main__':
    main()
