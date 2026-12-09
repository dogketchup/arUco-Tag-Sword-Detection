# usage: python analysis/browser_replay.py FEED.webm OUT.json FAKE_1280x720.y4m [http://host:port]  (prompt 265)
# Re-run the CURRENT browser tracker (play.js, OpenCV.js) on a recorded session feed, frame by frame:
# the page starts a fake 1280x720 camera, then its <video> is switched to the feed (played at 1/4 speed so every frame
# is processed); per processed frame: clip time, the fused tag pose (camera frame) and the tags seen. No uploads.
import json, sys
from playwright.sync_api import sync_playwright
feed, out, fake = sys.argv[1], sys.argv[2], sys.argv[3]
HOOK = """() => { const S = window.__play, v = document.getElementById('video'); window.__cap = [];
  const orig = window.__playAPI; let last = -1;
  (function grab() { v.requestVideoFrameCallback(() => {
      const L = S.last; if (L && L.mediaTime !== last) { last = L.mediaTime; const m = L.meas, e = L.eyes[0];
        window.__cap.push({ mt: L.mediaTime, seen: !!m, p: m ? m.p : null, R: m ? m.R : null, ids: e && e.ids ? e.ids : null,
                            n: e ? e.nUsed || 0 : 0, err: e ? e.err : null, K: e ? e.K : null, scale: S.scale }); }
      grab(); }); })();
  v.srcObject = null; v.src = '/__feed.webm'; v.muted = true; v.playbackRate = 0.25; v.loop = false;
  return v.play().then(() => 'ok'); }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
                                f'--use-file-for-fake-video-capture={fake}', '--autoplay-policy=no-user-gesture-required'])
    ctx = b.new_context(viewport={'width': 1400, 'height': 860})
    data = open(feed, 'rb').read()
    ctx.route('**/__feed.webm', lambda r: r.fulfill(status=200, body=data, headers={'Content-Type': 'video/webm', 'Accept-Ranges': 'none'}))
    ctx.route('**/api/**', lambda r: r.abort() if r.request.method == 'POST' else r.continue_())
    pg = ctx.new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.goto((sys.argv[4] if len(sys.argv) > 4 else 'http://127.0.0.1:8081') + '/play-sandbox')
    pg.wait_for_function('window.__play && window.__play.ready', timeout=180000)
    pg.wait_for_function('window.__playAPI.S.profiles.length > 0', timeout=20000)
    pg.evaluate('''() => { const set = (id, v, ev) => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event(ev)); };
      set('modeSel', 'mono', 'change'); set('resSel', '1280x720', 'change'); set('procW', '960', 'change'); set('fov', 65, 'input'); }''')
    pg.click('#startCam'); pg.wait_for_timeout(2500)
    pg.evaluate("() => { const e = document.getElementById('swordProfile'); e.value = 'shoto'; e.dispatchEvent(new Event('change')); }")
    pg.wait_for_timeout(500)
    print(pg.evaluate(HOOK))
    pg.wait_for_function("() => document.getElementById('video').ended", timeout=600000, polling=2000)
    cap = pg.evaluate('() => window.__cap')
    prof = pg.evaluate("() => { const S = window.__playAPI.S; return { layout: S.layout, profile: S.profile, eyeW: S.eyeW, vh: S.vh, procW: S.procW, mode: S.mode }; }")
    json.dump({'frames': cap, 'page': prof}, open(out, 'w'))
    print('frames', len(cap), 'seen', sum(f['seen'] for f in cap), 'errors', errs); b.close()
