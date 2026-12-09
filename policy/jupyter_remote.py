"""Minimal Jupyter Server client for the GPU box (the 3070 Ti): password login, upload / download through the contents
API, and running code in a fresh kernel with its output streamed back.

    python -m policy.jupyter_remote upload <local> <remote path>
    python -m policy.jupyter_remote download <remote path> <local>
    python -m policy.jupyter_remote run <code file> [timeout s]

The server URL and password come from the repo's .env (JUPYTER_URL, JUPYTER_PASSWORD) or the environment; neither is
printed. Remote paths are relative to the Jupyter root (/app/projects on the GPU box). Needs websocket-client
(in .venv).
"""
import base64
import http.cookiejar
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUPYTER_ROOT = '/app/projects'          # the server's notebook root: remote contents paths are relative to it


def _env():
    env = {}
    p = os.path.join(ROOT, '.env')
    if os.path.exists(p):
        for line in open(p).read().splitlines():
            if '=' in line and not line.lstrip().startswith('#'):
                k, v = line.split('=', 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    env.update({k: v for k, v in os.environ.items() if k.startswith('JUPYTER_')})
    return env


class Jupyter:
    def __init__(self):
        env = _env()
        if not env.get('JUPYTER_URL') or not env.get('JUPYTER_PASSWORD'):
            raise SystemExit('set JUPYTER_URL and JUPYTER_PASSWORD in .env')
        self.base = env['JUPYTER_URL'].rstrip('/')
        self.cj = http.cookiejar.CookieJar()
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        self.op.addheaders = [('User-Agent', 'python-urllib (jupyter client)')]
        self.op.open(self.base + '/login', timeout=30)
        self.x = self._cookie('_xsrf')
        self.op.open(urllib.request.Request(self.base + '/login', data=urllib.parse.urlencode(
            {'password': env['JUPYTER_PASSWORD'], '_xsrf': self.x}).encode()), timeout=30)

    def _cookie(self, name):
        return next(c.value for c in self.cj if c.name == name)

    def api(self, method, path, body=None, timeout=300):
        req = urllib.request.Request(self.base + path, method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={'X-XSRFToken': self.x, 'Content-Type': 'application/json'})
        try:
            r = self.op.open(req, timeout=timeout)
            t = r.read()
            return r.status, (json.loads(t) if t else None)
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()[:300]

    def mkdir(self, path):
        parts = path.strip('/').split('/')
        for i in range(1, len(parts) + 1):
            p = '/'.join(parts[:i])
            if self.api('GET', '/api/contents/' + urllib.parse.quote(p) + '?content=0')[0] != 200:
                self.api('PUT', '/api/contents/' + urllib.parse.quote(p), {'type': 'directory'})

    def upload(self, local, remote):
        self.mkdir(os.path.dirname(remote))
        s, j = self.api('PUT', '/api/contents/' + urllib.parse.quote(remote),
                        {'type': 'file', 'format': 'base64', 'content': base64.b64encode(open(local, 'rb').read()).decode()})
        if s not in (200, 201):
            raise RuntimeError(f'upload {remote}: {s} {j}')
        return j.get('size')

    def listdir(self, remote):
        s, j = self.api('GET', '/api/contents/' + urllib.parse.quote(remote))
        return [] if s != 200 else [(c['name'], c['type']) for c in j['content']]

    def download(self, remote, local):
        s, j = self.api('GET', '/api/contents/' + urllib.parse.quote(remote) + '?format=base64&type=file')
        if s != 200:
            raise RuntimeError(f'download {remote}: {s} {j}')
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        data = base64.b64decode(j['content']) if j.get('format') == 'base64' else j['content'].encode()
        open(local, 'wb').write(data)
        return len(data)

    def download_tree(self, remote, local):
        n = 0
        for name, typ in self.listdir(remote):
            if typ == 'directory':
                n += self.download_tree(f'{remote}/{name}', os.path.join(local, name))
            else:
                self.download(f'{remote}/{name}', os.path.join(local, name))
                n += 1
        return n

    def run(self, code, timeout=3600, out=sys.stdout):
        """Run `code` in a new python3 kernel, stream its output, shut the kernel down. -> True if no error."""
        import websocket
        s, k = self.api('POST', '/api/kernels', {'name': 'python3'})
        if s not in (200, 201):
            raise RuntimeError(f'kernel: {s} {k}')
        kid = k['id']
        cookies = '; '.join(f'{c.name}={c.value}' for c in self.cj)
        ws = websocket.create_connection(self.base.replace('https://', 'wss://').replace('http://', 'ws://')
                                         + f'/api/kernels/{kid}/channels',
                                         header=[f'Cookie: {cookies}', f'X-XSRFToken: {self.x}'], timeout=timeout)
        mid, ok = uuid.uuid4().hex, True
        ws.send(json.dumps({'header': {'msg_id': mid, 'username': 'shinai', 'session': uuid.uuid4().hex,
                                       'msg_type': 'execute_request', 'version': '5.3', 'date': ''},
                            'parent_header': {}, 'metadata': {}, 'channel': 'shell',
                            'content': {'code': code, 'silent': False, 'store_history': False,
                                        'user_expressions': {}, 'allow_stdin': False, 'stop_on_error': True}}))
        t0 = time.time()
        try:
            while time.time() - t0 < timeout:
                m = json.loads(ws.recv())
                if m.get('parent_header', {}).get('msg_id') != mid:
                    continue
                t, c = m['msg_type'], m['content']
                if t == 'stream':
                    out.write(c['text']); out.flush()
                elif t in ('execute_result', 'display_data'):
                    print(c['data'].get('text/plain', ''), file=out)
                elif t == 'error':
                    ok = False
                    print('ERROR', c['ename'], c['evalue'], file=out)
                elif t == 'status' and c['execution_state'] == 'idle':
                    break
        finally:
            ws.close()
            self.api('DELETE', f'/api/kernels/{kid}')
        return ok


if __name__ == '__main__':
    j = Jupyter()
    cmd = sys.argv[1]
    if cmd == 'upload':
        print(sys.argv[3], j.upload(sys.argv[2], sys.argv[3]))
    elif cmd == 'download':
        print(sys.argv[3], j.download(sys.argv[2], sys.argv[3]))
    elif cmd == 'run':
        sys.exit(0 if j.run(open(sys.argv[2]).read(), timeout=int(sys.argv[3]) if len(sys.argv) > 3 else 3600) else 1)
