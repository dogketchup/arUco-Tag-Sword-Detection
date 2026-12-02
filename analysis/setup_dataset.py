#!/usr/bin/env python3
"""Set up a downloaded guard dataset (made by analysis/package_dataset.py / make dataset) for training.

    python analysis/setup_dataset.py                                      # the newest dataset on this repo's releases
    python analysis/setup_dataset.py shinai_guards_20261129.zip           # a zip, or <name>.zip.001 of a split set
    python analysis/setup_dataset.py https://github.com/<owner>/<repo>/releases/download/<tag>/shinai_guards_20261129.zip
    make setup-dataset                     # newest release dataset (skips if it is already unpacked)
    make setup-dataset DATASET=<zip path or URL>
    make setup-dataset DATASET=git          # every dataset sent over SSH (make send-data): refs/datasets/* on origin
    make setup-dataset DATASET=git:shinai_takes_20261129
    make train-svm SVM_CSV="data/datasets/<name>/captures/*/labels_retracked.csv"

0. Without a dataset argument, the GitHub releases of --repo (default: the `origin` remote) are searched and
   the newest release with a <name>.zip or <name>.zip.001 asset is used; if data/datasets/<name>/ already
   exists it is up to date and nothing is downloaded.
1. A URL is downloaded to data/datasets/_downloads/; for a split dataset (<name>.zip.001, .002, ... made by
   --split-mb) every part and <name>.zip.sha256 are fetched, until a part is missing.
2. Parts are read in place as one archive (no joined copy) and checked against <name>.zip.sha256, then unpacked into
   data/datasets/<name>/.
3. Every file is checked against manifest.json (size + sha256).
4. Each capture's labels*.json gets session_dir = its unpacked recording/ folder, so
   analysis/retrack_svm.py and analysis/svm_snapshots.py work on the dataset as on a local capture.
Prints the training command at the end.
"""
import argparse
import bisect
import io
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile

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


def origin_repo():
    """'owner/repo' of the git remote `origin` (https or ssh GitHub URL)."""
    try:
        url = subprocess.run(['git', '-C', ROOT, 'remote', 'get-url', 'origin'], capture_output=True,
                             text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sys.exit('no git remote "origin": pass --repo <owner>/<repo>')
    m = re.search(r'github\.com[:/]([^/]+/[^/]+?)(?:\.git)?/?$', url)
    if not m:
        sys.exit(f'origin {url} is not a GitHub repository: pass --repo <owner>/<repo>')
    return m.group(1)


def latest_url(repo):
    """Download URL of the dataset (<name>.zip, or <name>.zip.001 of a split set) in the newest release of
    `repo` that has one. GITHUB_TOKEN, if set, is sent (private repos, API rate limit)."""
    req = urllib.request.Request(f'https://api.github.com/repos/{repo}/releases?per_page=100',
                                 headers={'Accept': 'application/vnd.github+json'})
    if os.environ.get('GITHUB_TOKEN'):
        req.add_header('Authorization', f'Bearer {os.environ["GITHUB_TOKEN"]}')
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            releases = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f'GitHub releases of {repo}: HTTP {e.code} (private repo? set GITHUB_TOKEN)')
    releases = [r for r in releases if not r.get('draft')]
    releases.sort(key=lambda r: r.get('published_at') or r.get('created_at') or '', reverse=True)
    for rel in releases:
        assets = sorted((a for a in rel.get('assets', []) if re.search(r'\.zip(\.001)?$', a['name'])),
                        key=lambda a: a['name'], reverse=True)       # newest dataset name first
        if assets:
            print(f'latest dataset: release {rel["tag_name"]} ({(rel.get("published_at") or "")[:10]}), '
                  f'{assets[0]["name"]}', flush=True)
            return assets[0]['browser_download_url']
    sys.exit(f'no release of {repo} has a dataset (<name>.zip or <name>.zip.001) attached')


def fetch_git(spec, dest, force, url=None):
    """DATASET=git or git:<name>: datasets pushed by analysis/publish_dataset.py to refs/datasets/<name> of the
    origin remote (fetched with your normal git access - SSH key or https). Each is fetched into a scratch repo,
    its parts written to <dest>/_downloads/, and this script runs once per dataset."""
    url = url or subprocess.check_output(['git', '-C', ROOT, 'remote', 'get-url', 'origin'], text=True).strip()
    want = spec.split(':', 1)[1] if ':' in spec else ''
    refs = [ln.split()[1] for ln in subprocess.check_output(['git', 'ls-remote', url, 'refs/datasets/*'],
                                                            text=True).splitlines() if ln.strip()]
    names = [r.rsplit('/', 1)[1] for r in refs if not want or r.rsplit('/', 1)[1] == want]
    if not names:
        sys.exit(f'no refs/datasets/{want or "*"} on {url} (send them with make send-data)')
    work = os.path.join(dest, '_downloads', '_git')
    os.makedirs(work, exist_ok=True)
    if not os.path.isdir(os.path.join(work, '.git')):
        subprocess.run(['git', 'init', '-q', work], check=True)
    for name in names:
        if os.path.isdir(os.path.join(dest, name)) and not force:
            print(f'{name}: already set up (FORCE=1 re-downloads)')
            continue
        print(f'{name}: fetching refs/datasets/{name} ...', flush=True)
        subprocess.run(['git', '-C', work, 'fetch', '-q', '--depth', '1', url,
                        f'+refs/datasets/{name}:refs/datasets/{name}'], check=True)
        out = os.path.join(dest, '_downloads')
        arc = subprocess.Popen(['git', '-C', work, 'archive', f'refs/datasets/{name}'], stdout=subprocess.PIPE)
        subprocess.run(['tar', '-x', '-C', out], stdin=arc.stdout, check=True)
        if arc.wait():
            sys.exit(f'{name}: git archive failed')
        first = os.path.join(out, name + '.zip.001')
        first = first if os.path.exists(first) else os.path.join(out, name + '.zip')
        subprocess.run([sys.executable, os.path.abspath(__file__), first, '--dest', dest] +
                       (['--force'] if force else []), check=True)
        for f in glob.glob(os.path.join(out, name + '.zip*')):       # the unpacked copy is what is kept
            os.remove(f)
        subprocess.run(['git', '-C', work, 'update-ref', '-d', f'refs/datasets/{name}'], check=True)
    subprocess.run(['git', '-C', work, 'gc', '-q', '--prune=now'], check=False)


class MultiPart(io.RawIOBase):
    """Split archive parts (<name>.zip.001, .002, ...) read as one seekable file."""

    def __init__(self, paths):
        self.paths = list(paths)
        self.fhs = [open(q, 'rb') for q in paths]
        self.sizes = [os.path.getsize(q) for q in paths]
        self.starts = [sum(self.sizes[:i]) for i in range(len(paths))]
        self.size, self.pos = sum(self.sizes), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = [off, self.pos + off, self.size + off][whence]
        return self.pos

    def readinto(self, buf):
        n = 0
        while n < len(buf) and self.pos < self.size:
            i = bisect.bisect_right(self.starts, self.pos) - 1
            fh = self.fhs[i]
            fh.seek(self.pos - self.starts[i])
            k = fh.readinto(memoryview(buf)[n:n + min(len(buf) - n, self.sizes[i] - (self.pos - self.starts[i]))])
            if not k:
                break
            n += k
            self.pos += k
        return n

    def drop_before(self, offset):
        """Delete the part files that end before `offset` (the archive is read in order from here on)."""
        for i, q in enumerate(self.paths):
            if self.starts[i] + self.sizes[i] <= offset and os.path.exists(q) and i < len(self.paths) - 1:
                self.fhs[i].close()                      # an open file keeps its disk space until closed
                os.remove(q)

    def close(self):
        for fh in self.fhs:
            if not fh.closed:
                fh.close()
        super().close()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', nargs='?', help='<name>.zip or <name>.zip.001 (split archive), or its URL; '
                    'omitted = the newest dataset in the GitHub releases of --repo')
    ap.add_argument('--repo', help='owner/repo whose releases are searched (default: the git remote origin)')
    ap.add_argument('--dest', default=DEST)
    ap.add_argument('--remote', help='DATASET=git: git URL to fetch from (default: the origin remote)')
    ap.add_argument('--no-verify', action='store_true', help='skip the sha256 check (faster)')
    ap.add_argument('--delete-parts', action='store_true',
                    help='delete each split part once unpacked (automatic when the disk is too full for both)')
    ap.add_argument('--force', action='store_true', help='replace an existing unpacked dataset of the same name')
    a = ap.parse_args()
    for tool in ('zip', 'unzip'):
        if not shutil.which(tool):
            sys.exit(f'{tool} not found (sudo apt install zip unzip)')
    if not a.dataset:
        a.dataset = latest_url(a.repo or origin_repo())
        name = re.sub(r'\.zip(\.001)?$', '', a.dataset.rsplit('/', 1)[1])
        if os.path.isdir(os.path.join(a.dest, name)) and not a.force:
            print(f'{os.path.relpath(os.path.join(a.dest, name), ROOT)} already set up: up to date (--force re-downloads)')
            return
    if a.dataset == 'git' or a.dataset.startswith('git:'):
        return fetch_git(a.dataset, a.dest, a.force, a.remote)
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
    if not os.path.exists(zp):
        # the parts are read in place as one seekable archive (no joined copy: half the disk space)
        sums = zp + '.sha256'
        if os.path.exists(sums) and not a.no_verify:
            print(f'checking {len(parts)} parts ...', flush=True)
            h = hashlib.sha256()
            for q in parts:
                with open(q, 'rb') as fh:
                    for b in iter(lambda: fh.read(1 << 20), b''):
                        h.update(b)
            if h.hexdigest() != open(sums).read().split()[0]:
                sys.exit(f'the parts do not match {os.path.basename(sums)}: a part is missing or corrupt')
            print('archive checksum OK')
        src = MultiPart(parts)
    print(f'unpacking into {os.path.relpath(out, ROOT)} ...', flush=True)
    if isinstance(src, MultiPart):
        consume = a.delete_parts or shutil.disk_usage(a.dest).free < src.size + (200 << 20)
        if consume:
            print('  low disk space: each part is deleted once it has been unpacked', flush=True)
        with src, zipfile.ZipFile(src) as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.header_offset):   # archive order
                zf.extract(info, a.dest)
                if consume:
                    src.drop_before(info.header_offset)
        if consume:
            for q in parts:
                if os.path.exists(q):
                    os.remove(q)
    else:
        subprocess.run(['unzip', '-q', src, '-d', a.dest], check=True)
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
