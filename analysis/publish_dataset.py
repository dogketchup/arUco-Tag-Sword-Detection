#!/usr/bin/env python3
"""Send every packaged dataset (export/dataset/*.zip.NNN + .sha256, or single .zip) to GitHub.

    make send-data                       # over SSH (your git key, nothing else): one hidden ref per dataset
    make send-data SEND_BUILD=1          # first (re)build both datasets (guards + raw takes)
    make send-data SEND_VIA=release      # a GitHub release instead (needs GITHUB_TOKEN)
    python analysis/publish_dataset.py [--via git|release] [--tag T] [--publish] [--dry-run] [files ...]

--via git (default): each dataset <name> is committed (its .zip.NNN parts + .zip.sha256 only, in a scratch repo
under export/.send/) and pushed with your SSH key to refs/datasets/<name> on the origin remote. That ref is not a
branch: `git clone` and `git pull` never download it, the code history stays small, and only
`make setup-dataset DATASET=git` fetches it. Parts must be < 100 MB (GitHub's file limit: build with
DATASET_SPLIT_MB=95); pushes are cut into batches under 1.5 GB (GitHub refuses pushes over 2 GB). Sending the same
dataset again replaces its ref. Everyone who can read the repository can fetch the data.

--via release: Token: $GITHUB_TOKEN (or $GH_TOKEN, or `gh auth token` when the GitHub CLI is installed). A fine-grained token
with "Contents: read and write" on this repository is enough (github.com -> Settings -> Developer settings ->
Personal access tokens). It is only sent to api.github.com / uploads.github.com.

- The repository is taken from `git remote get-url origin`.
- The release is created if it does not exist (as a draft unless --publish); files already attached with the same
  size are skipped, so an interrupted upload can simply be run again.
- A draft is only visible to you: check it on GitHub, then press Publish (or run again with --publish). Others
  download everything with:  make setup-dataset DATASET=https://github.com/<owner>/<repo>/releases/tag/<tag>
The videos show the people and rooms filmed: check everyone agrees before publishing.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT = os.path.join(ROOT, 'export', 'dataset')
API = 'https://api.github.com'


def token():
    t = os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN')
    if not t and shutil.which('gh'):
        t = subprocess.run(['gh', 'auth', 'token'], capture_output=True, text=True).stdout.strip()
    return t


def origin_repo():
    url = subprocess.check_output(['git', 'remote', 'get-url', 'origin'], cwd=ROOT, text=True).strip()
    if 'github.com' not in url:
        sys.exit(f'origin is not on GitHub ({url}); pass --repo owner/name')
    path = url.split('github.com', 1)[1].lstrip(':/')
    return path[:-4] if path.endswith('.git') else path


def call(method, url, tok, body=None, data=None, ctype='application/json'):
    headers = {'Authorization': f'Bearer {tok}', 'Accept': 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'shinai-dataset-uploader'}
    if body is not None:
        data = json.dumps(body).encode()
    if data is not None:
        headers['Content-Type'] = ctype
        headers['Content-Length'] = str(len(data))
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            txt = r.read()
            return json.loads(txt) if txt else None
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors='replace')[:300]
        if e.code == 404 and method == 'GET':
            return None
        if e.code in (401, 403):
            sys.exit(f'GitHub refused ({e.code}): {msg}\n-> the token needs "Contents: read and write" on this repo')
        raise SystemExit(f'{method} {url} -> {e.code}: {msg}')


def find_release(repo, tag, tok):
    """The release with this tag, drafts included (GET /releases/tags/<tag> does not return drafts)."""
    page = 1
    while True:
        rels = call('GET', f'{API}/repos/{repo}/releases?per_page=100&page={page}', tok) or []
        for r in rels:
            if r.get('tag_name') == tag:
                return r
        if len(rels) < 100:
            return None
        page += 1


def git(args, cwd, **kw):
    return subprocess.run(['git'] + args, cwd=cwd, check=True, **kw)


def send_git(files, names, batch_mb, url=None):
    """One scratch repo per dataset (export/.send/<name>), committed in batches of <= batch_mb and pushed with
    the user's own git credentials (SSH key) to <origin>:refs/datasets/<name>."""
    url = url or subprocess.check_output(['git', 'remote', 'get-url', '--push', 'origin'], cwd=ROOT, text=True).strip()
    big = [f for f in files if os.path.getsize(f) >= 100e6]
    if big:
        sys.exit(f'GitHub refuses files of 100 MB or more: {[os.path.basename(f) for f in big]} - rebuild with '
                 'DATASET_SPLIT_MB=95')
    for name in names:
        mine = [f for f in files if os.path.basename(f).startswith(name + '.')]
        ref = f'refs/datasets/{name}'
        work = os.path.join(ROOT, 'export', '.send', name)
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        git(['init', '-q'], work)
        for k, v in (('core.compression', '0'), ('pack.window', '0'), ('core.bigFileThreshold', '1m'),
                     ('advice.pushUpdateRejected', 'false')):
            git(['config', k, v], work)        # zip parts don't compress or delta: skip that work before the push
        git(['config', 'user.name', subprocess.check_output(['git', 'config', 'user.name'], cwd=ROOT,
                                                            text=True).strip() or 'dataset'], work)
        git(['config', 'user.email', subprocess.check_output(['git', 'config', 'user.email'], cwd=ROOT,
                                                             text=True).strip() or 'dataset@localhost'], work)
        batches, cur, size = [], [], 0
        for f in mine:
            if cur and size + os.path.getsize(f) > batch_mb * 1e6:
                batches.append(cur)
                cur, size = [], 0
            cur.append(f)
            size += os.path.getsize(f)
        batches.append(cur)
        print(f'\n{name}: {len(mine)} files in {len(batches)} push(es) -> {ref}', flush=True)
        for k, batch in enumerate(batches, 1):
            for f in batch:
                os.link(f, os.path.join(work, os.path.basename(f))) if os.stat(f).st_dev == os.stat(work).st_dev \
                    else shutil.copy(f, work)
            git(['add', '--'] + [os.path.basename(f) for f in batch], work)
            git(['commit', '-q', '-m', f'dataset {name} ({k}/{len(batches)})'], work)
            mb = sum(os.path.getsize(f) for f in batch) / 1e6
            print(f'  push {k}/{len(batches)}: {len(batch)} files, {mb:.0f} MB ...', flush=True)
            t0 = time.time()
            r = subprocess.run(['git', 'push', '--force', '--no-verify', url, f'HEAD:{ref}'], cwd=work)
            # (GitHub warns about files over 50 MB - only a recommendation; its hard limit is 100 MB)
            if r.returncode:
                sys.exit(f'push failed - run make send-data again (the scratch repo is rebuilt, the ref replaced)')
            print(f'  done in {time.time() - t0:.0f} s ({mb / max(time.time() - t0, 1e-3):.1f} MB/s)')
        shutil.rmtree(work, ignore_errors=True)
    print('\nsent. Others (or another machine), from a clone of the repository:\n'
          '  make setup-dataset DATASET=git              # every dataset sent this way\n'
          f'  make setup-dataset DATASET=git:{names[0]}')
    print('Delete one again: git push origin --delete refs/datasets/<name>')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*', help='default: every dataset part in export/dataset/')
    ap.add_argument('--via', choices=['git', 'release'], default='git')
    ap.add_argument('--remote', help='--via git: git URL to push to (default: the origin remote)')
    ap.add_argument('--batch-mb', type=int, default=1500, help='--via git: max MB per push (GitHub limit 2 GB)')
    ap.add_argument('--tag', default=f'dataset-{time.strftime("%Y-%m-%d")}')
    ap.add_argument('--repo', default=None, help='owner/name (default: from git remote origin)')
    ap.add_argument('--publish', action='store_true', help='publish the release (default: leave it a draft)')
    ap.add_argument('--dry-run', action='store_true', help='list what would be sent, send nothing')
    a = ap.parse_args()
    files = a.files or sorted(set(glob.glob(os.path.join(EXPORT, '*.zip.[0-9][0-9][0-9]'))) |
                              set(glob.glob(os.path.join(EXPORT, '*.zip.sha256'))) |
                              set(glob.glob(os.path.join(EXPORT, '*.zip'))))
    if not files:
        sys.exit('nothing in export/dataset/ - build first: make dataset DATASET_SPLIT_MB=95 and/or '
                 'make dataset-takes TAKES="recordings/raw*" DATASET_SPLIT_MB=95  (or make send-data SEND_BUILD=1)')
    big = [f for f in files if os.path.getsize(f) > 2e9]
    if big:
        sys.exit(f'over 2 GB (GitHub release limit): {big} - rebuild with DATASET_SPLIT_MB=95')
    repo = a.repo or origin_repo()
    total = sum(os.path.getsize(f) for f in files)
    names = sorted({os.path.basename(f).split('.zip')[0] for f in files})
    where = (f'refs/datasets/<name> over SSH' if a.via == 'git' else
             f'release {a.tag} ({"published" if a.publish else "draft"})')
    print(f'{len(files)} files, {total / 1e9:.2f} GB -> github.com/{repo} {where}')
    for n in names:
        print(f'  dataset {n}: {sum(1 for f in files if os.path.basename(f).startswith(n + "."))} files')
    if a.dry_run:
        return
    if a.via == 'git':
        return send_git(files, names, a.batch_mb, a.remote)
    tok = token()
    if not tok:
        sys.exit('no token: export GITHUB_TOKEN=<token with Contents: read and write on this repo> '
                 '(or install the GitHub CLI and run gh auth login)')
    rel = find_release(repo, a.tag, tok)
    if rel is None:
        body = ('Shinai sword-tracking datasets: ' + ', '.join(names) + '.\n\nSet up with a clone of the repository:\n'
                f'`make setup-dataset DATASET=https://github.com/{repo}/releases/tag/{a.tag}`\n\n'
                'Each dataset has a README.md and manifest.json (sha256 of every file) inside.')
        rel = call('POST', f'{API}/repos/{repo}/releases', tok,
                   {'tag_name': a.tag, 'name': f'Datasets {a.tag.replace("dataset-", "")}', 'body': body,
                    'draft': not a.publish})
        print(f'created release {a.tag} ({"draft" if rel.get("draft") else "published"})')
    have = {x['name']: x for x in rel.get('assets', [])}
    up = rel['upload_url'].split('{')[0]
    sent = 0
    for k, f in enumerate(files, 1):
        name = os.path.basename(f)
        size = os.path.getsize(f)
        old = have.get(name)
        if old and old.get('size') == size and old.get('state') == 'uploaded':
            print(f'[{k}/{len(files)}] {name}: already there')
            continue
        if old:                                                     # partial / different: replace it
            call('DELETE', f'{API}/repos/{repo}/releases/assets/{old["id"]}', tok)
        t0 = time.time()
        print(f'[{k}/{len(files)}] {name} ({size / 1e6:.0f} MB) ...', end=' ', flush=True)
        with open(f, 'rb') as fh:
            data = fh.read()
        ctype = 'text/plain' if name.endswith('.sha256') else 'application/octet-stream'
        for attempt in range(3):
            try:
                call('POST', f'{up}?name={urllib.parse.quote(name)}', tok, data=data, ctype=ctype)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == 2:
                    sys.exit(f'\nupload failed ({e}); run the same command again to resume')
                print(f'retry ({e}) ...', end=' ', flush=True)
                time.sleep(5)
        sent += size
        print(f'{size / 1e6 / max(time.time() - t0, 1e-3):.1f} MB/s')
    if a.publish and rel.get('draft'):
        rel = call('PATCH', f'{API}/repos/{repo}/releases/{rel["id"]}', tok, {'draft': False})
        print('release published')
    print(f'\ndone: {sent / 1e9:.2f} GB sent. Release: {rel.get("html_url")}')
    if rel.get('draft'):
        print('It is a DRAFT (only you see it): check it, then press Publish on GitHub, or run again with '
              'SEND_PUBLISH=1.')
    print(f'Others: make setup-dataset DATASET=https://github.com/{repo}/releases/tag/{a.tag}')


if __name__ == '__main__':
    main()
