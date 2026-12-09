# usage: python analysis/browser_vs_native.py BROWSER.json NATIVE_frames.csv NATIVE_overlay.mp4 FEED.webm OUT.mp4 FFMPEG  (prompt 265)
# browser (play.js) vs native (sword_analysis.py) on one clip: blade per frame in the upright camera frame, agreement
# stats, and a side-by-side video (left: footage + the browser's blade, right: the native overlay)
import csv, json, math, sys, subprocess
import cv2, numpy as np
sys.path.insert(0, '.')
sys.path.insert(0, 'analysis')
from shinai.model import Model
from sword_analysis import inbetween
bj, ncsv, nvid, feed, out_mp4, ffmpeg = sys.argv[1:7]
B = json.load(open(bj)); frames = B['frames']; rel = B['page']['layout']['rel']
sw = next(s for s in Model('shinai/config/shoto.json').swords if s.name == 'shoto')
# tag centres: model (sword frame) vs browser layout (ref-tag frame) -> rigid map sword -> ref
Ttip = sw.T_base_tip
def centre(i):
    if i in sw.base.corners: return sw.base.corners[i].mean(0)
    c = sw.tip.corners[i].mean(0); return Ttip[:3, :3] @ c + Ttip[:3, 3]
ids = [int(k) for k in rel]
A = np.array([centre(i) for i in ids]); Bp = np.array([rel[str(i)]['t'] for i in ids])
ca, cb = A.mean(0), Bp.mean(0); U, S_, Vt = np.linalg.svd((A - ca).T @ (Bp - cb)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
R_rs = Vt.T @ D @ U.T; t_rs = cb - R_rs @ ca
print('layout fit rms mm', round(1000 * float(np.sqrt(np.mean(np.sum((A @ R_rs.T + t_rs - Bp) ** 2, 1)))), 2))
hilt_r, tip_r = t_rs, R_rs @ sw.tip_in_base + t_rs
UP = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
rows = []
for f in frames:
    ok = f['seen'] and f['R'] is not None
    if ok:
        R = np.array(f['R']).reshape(3, 3); p = np.array(f['p'])
        h, tp = R @ hilt_r + p, R @ tip_r + p
    rows.append({'head': {'t': f['mt'], 'valid': ok, 'source': 'browser' if ok else 'lost'},
                 'p1': (UP @ h).tolist() if ok else [0, 0, 0], 'p2': (UP @ tp).tolist() if ok else [0, 0, 0], 'v2': [0, 0, 0],
                 'cam': (h.tolist(), tp.tolist()) if ok else None, 'K': f['K'], 'scale': f['scale']})
n_fill = inbetween(rows, 0.5)
for r in rows:                                         # slerped frames: camera-frame points back from upright
    if r['head']['source'] == 'slerp':
        r['cam'] = ((UP.T @ np.array(r['p1'])).tolist(), (UP.T @ np.array(r['p2'])).tolist())
bt = np.array([r['head']['t'] for r in rows])
nat = list(csv.DictReader(open(ncsv)))
def blade(r): return np.array(r['p2'], float) - np.array(r['p1'], float)
def ang(a, b): return math.degrees(math.acos(max(-1, min(1, float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))))
both, d_ang, d_tip, d_hilt = 0, [], [], []
for n in nat:
    if n['valid'] != '1' or n['source'] in ('ghost', 'predicted', 'lost'): continue
    k = int(np.argmin(abs(bt - float(n['t']))))
    r = rows[k]
    if not r['head']['valid'] or abs(bt[k] - float(n['t'])) > 0.02: continue
    both += 1
    p1 = np.array([float(n[c]) for c in ('p1_x', 'p1_y', 'p1_z')]); p2 = np.array([float(n[c]) for c in ('p2_x', 'p2_y', 'p2_z')])
    d_ang.append(ang(p2 - p1, blade(r))); d_tip.append(np.linalg.norm(p2 - np.array(r['p2']))); d_hilt.append(np.linalg.norm(p1 - np.array(r['p1'])))
def flips(rs):
    v = [blade(r) if r['head']['valid'] else None for r in rs]; j = s = n = 0
    for i in range(1, len(v) - 1):
        a, b, c = v[i - 1], v[i], v[i + 1]
        if a is None or b is None: continue
        n += 1; d = ang(a, b); j += d > 30
        if c is not None and d > 30 and ang(b, c) > 30 and ang(a, c) < 15: s += 1
    return n, j, s
nb, jb, sb = flips(rows)
nat_rows = [{'head': {'valid': n['valid'] == '1'}, 'p1': [float(n[c]) for c in ('p1_x', 'p1_y', 'p1_z')], 'p2': [float(n[c]) for c in ('p2_x', 'p2_y', 'p2_z')]} for n in nat]
nn, jn, sn = flips(nat_rows)
meas_b = sum(r['head']['source'] == 'browser' for r in rows)
meas_n = sum(n['valid'] == '1' and n['source'] not in ('ghost', 'predicted', 'lost', 'slerp') for n in nat)
val_n = sum(n['valid'] == '1' and n['source'] not in ('ghost', 'predicted', 'lost') for n in nat)
st = {'frames_native': len(nat), 'frames_browser': len(rows),
      'browser_measured_pct': round(100 * meas_b / len(nat), 1), 'browser_with_slerp_pct': round(100 * (meas_b + n_fill) / len(nat), 1),
      'native_measured_pct': round(100 * meas_n / len(nat), 1), 'native_with_slerp_pct': round(100 * val_n / len(nat), 1),
      'both_measured': both, 'blade_angle_diff_deg_median': round(float(np.median(d_ang)), 1), 'blade_angle_diff_deg_p90': round(float(np.percentile(d_ang, 90)), 1),
      'tip_diff_cm_median': round(100 * float(np.median(d_tip)), 1), 'hilt_diff_cm_median': round(100 * float(np.median(d_hilt)), 1),
      'agree_within_15deg_pct': round(100 * float(np.mean(np.array(d_ang) < 15)), 1),
      'browser_jumps_30deg_pct': round(100 * jb / max(1, nb), 1), 'browser_one_frame_flips_pct': round(100 * sb / max(1, nb), 1),
      'native_jumps_30deg_pct': round(100 * jn / max(1, nn), 1), 'native_one_frame_flips_pct': round(100 * sn / max(1, nn), 1),
      'browser_slerped_frames': n_fill}
print(json.dumps(st, indent=1)); json.dump(st, open(out_mp4.rsplit('.', 1)[0] + '_stats.json', 'w'), indent=1)
# ---- video
cf, cn = cv2.VideoCapture(feed), cv2.VideoCapture(nvid)
fps = cn.get(cv2.CAP_PROP_FPS) or 30
H = 540
proc = subprocess.Popen([ffmpeg, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{2 * 960}x{H + 40}', '-r', str(fps), '-i', '-',
                         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24', '-preset', 'veryfast', '-movflags', '+faststart', out_mp4], stdin=subprocess.PIPE)
k = 0
trail = []
while True:
    ok1, a = cf.read(); ok2, b = cn.read()
    if not ok1 or not ok2: break
    t = float(nat[k]['t']) if k < len(nat) else k / fps
    j = int(np.argmin(abs(bt - t))); r = rows[j]
    if r['cam'] is not None and abs(bt[j] - t) < 0.05:
        K = np.array(r['K']).reshape(3, 3).copy(); K[:2] /= r['scale']
        pts = [K @ np.array(x) for x in r['cam']]; pts = [(int(q[0] / q[2]), int(q[1] / q[2])) for q in pts]
        col = (80, 200, 255) if r['head']['source'] == 'slerp' else (255, 160, 40)
        cv2.line(a, pts[0], pts[1], col, 4, cv2.LINE_AA); cv2.circle(a, pts[0], 7, col, -1); cv2.circle(a, pts[1], 9, (60, 60, 230), -1)
        trail.append(pts[1])
        lab = 'slerp in-between' if r['head']['source'] == 'slerp' else 'tracked'
    else:
        lab = 'lost'
    trail = trail[-12:]
    for q1, q2 in zip(trail, trail[1:]): cv2.line(a, q1, q2, (60, 60, 230), 2, cv2.LINE_AA)
    L = cv2.resize(a, (960, H)); R_ = cv2.resize(b, (960, H))
    bar = np.zeros((40, 1920, 3), np.uint8)
    cv2.putText(bar, f'BROWSER play.js (OpenCV.js, re-run)  {lab}', (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, f'NATIVE sword_analysis.py (Python tracker)   t {t:5.2f} s', (972, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    proc.stdin.write(np.vstack([bar, np.hstack([L, R_])]).tobytes()); k += 1
proc.stdin.close(); proc.wait(); print('wrote', out_mp4, k, 'frames')
