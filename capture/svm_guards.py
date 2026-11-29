#!/usr/bin/env python3
"""Guided SVM training capture: German Messer guards, labelled automatically while you hold them.

    make capture-svm                       # tracker + MuJoCo viewer + recording + this prompter, in tmux
    python capture/svm_guards.py --port 5007 [--reps 3] [--hold 3] [--guards ochs_left,ochs_right,langort]

It listens to the tracker's pose stream (UDP) and shows one big prompt window, readable from across the room
(and says the guard out loud with spd-say when it is installed):

  1. SWING CHECK: make a few big cuts. This checks that the sword's velocity is captured: the Kalman tip speed
     must reach a cut speed, and agree with the speed computed from the measured positions frame to frame.
  2. GUARDS, in order, --reps times: the window names the guard and side (Vom Tag, Pflug and Ochs come as
     RIGHT and LEFT = the side of YOUR body the hilt is on; Alber and Langort are central). Take it and hold still. Once the sword has
     been still for --settle s, the next --hold s are labelled with that guard. Then the next guard comes up.

Every sword message goes to data/svm/guards_<time>.csv (the stream CSV columns plus features and labels):
  label     the guard id while it is being held; 'transition' between guards; 'cut_check' during the swing check
  phase     check | prompt | settle | hold | done
  prompt    the guard being asked for (also during transitions)
  rule_ok   1 if the blade orientation is plausible for the prompted guard (a sanity rule, not the label)
and data/svm/guards_<time>.json holds the purpose (svm_training), the guards, counts, the velocity check and
the tracker flags. Assumes you face the camera and the tracker runs in the upright camera frame
(--world camera; `make capture-svm` sets it): x right, y away from the camera, z up.

Keys (prompt window): SPACE = skip / continue, R = redo the current guard, B = back one guard,
F = full screen, Q / Esc = finish and save.
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from shinai.stream import CSV_FIELDS, UdpReceiver, to_row  # noqa: E402

# id: (display name, English, how to stand, (elev_min, elev_max) of the blade in degrees, must point forward)
GUARDS = {
    'vom_tag': ('VOM TAG', 'roof (thumb grip)', 'hilt at the shoulder or above the head, blade up / back', (25, 90), False),
    'alber':   ('ALBER', 'fool', 'blade low in front, point toward the ground', (-90, -15), False),
    'pflug':   ('PFLUG', 'plow', 'hilt at the hip, point rising at the face', (-5, 55), True),
    'ochs':    ('OCHS', 'ox', 'hilt beside the head, point down at the face', (-50, 20), True),
    'langort': ('LANGORT', 'long point', 'arms extended, blade level at the opponent', (-25, 25), True),
}
# left / right = the fencer's own side the hilt is on (facing the camera, your left is the camera's right).
# Guards that are taken on either side get both by default; Alber and Langort are central (alber_left etc. work too).
SIDED = ('vom_tag', 'pflug', 'ochs')
DEFAULT_GUARDS = ['vom_tag_right', 'vom_tag_left', 'alber', 'pflug_right', 'pflug_left', 'ochs_right', 'ochs_left',
                  'langort']


def split_guard(g):
    """'ochs_left' -> ('ochs', 'left'); 'alber' -> ('alber', '')."""
    for side in ('left', 'right'):
        if g.endswith('_' + side) and g[:-len(side) - 1] in GUARDS:
            return g[:-len(side) - 1], side
    return g, ''


def guard_info(g):
    """(display name, English, how to stand, elevation range, must point forward) for a guard id with its side."""
    base, side = split_guard(g)
    name, eng, how, rng, fwd = GUARDS[base]
    if side:
        name = f'{name} {side.upper()}'
        eng = f'{eng}, {side}'
        how = f'{how} - hilt on your {side.upper()}'
    return name, eng, how, rng, fwd


def known_guard(g):
    return split_guard(g)[0] in GUARDS
EXTRA_FIELDS = ['measured', 'tip_speed', 'base_speed', 'w', 'elev_deg', 'toward', 'label', 'phase', 'prompt', 'rep',
                'rule_ok']

CUT_SPEED = 1.5         # m/s: a cut must reach this tip speed (Kalman) for the velocity check
CHECK_CUTS = 3          # cuts needed
CHECK_RATIO = (0.5, 2.0)  # median Kalman / measured across-view motion must lie in here
NOISY_DEPTH = 0.15      # m: median frame-to-frame depth jump above which positions can't verify the velocity


def blade_features(m):
    p1, p2 = np.array(m['p1'], float), np.array(m['p2'], float)
    d = p2 - p1
    n = np.linalg.norm(d)
    if n < 1e-6:
        return 0.0, 0.0
    d /= n
    return math.degrees(math.asin(max(-1.0, min(1.0, d[2])))), float(-d[1])   # elevation, toward the camera


def rule_ok(guard, elev, toward):
    lo, hi = guard_info(guard)[3]
    if not lo <= elev <= hi:
        return False
    return toward > -0.2 if guard_info(guard)[4] else True


class VelocityCheck:
    """Swing check: are cuts visible in the Kalman tip velocity, and does that velocity agree with how far the
    measured tip actually moved?

    The comparison uses ~0.5 s windows and only the motion across the view: perpendicular to the ray from the
    camera (the origin of the upright camera frame) to the tip. Depth along that ray is the noisy axis of a camera
    pose, especially from one eye at a distance: frame-to-frame differences there are mostly noise. Over a window, the mean Kalman velocity should equal the
    measured displacement / time (the integral of the velocity), so their ratio is ~1 when velocity is captured."""

    WIN = (0.3, 0.8)      # s: window length
    MIN_DISP = 0.25       # m: across-view displacement needed to compare

    def __init__(self):
        self.hist = []        # (t, p2, v2, measured) of valid frames
        self.ratios = []
        self.cuts = 0
        self.max_speed = 0.0
        self.in_cut = False
        self.last_cut_t = -1e9
        self.last_ratio_t = -1e9
        self.depth_steps = []

    def feed(self, m, t):
        h = m['head']
        if not h['valid']:
            return
        v2 = np.array(m['v2'], float)
        s = float(np.linalg.norm(v2))
        self.max_speed = max(self.max_speed, s)
        if s > CUT_SPEED and not self.in_cut and t - self.last_cut_t > 0.4:
            self.in_cut = True
            self.cuts += 1
            self.last_cut_t = t
        elif s < 0.5 * CUT_SPEED:
            self.in_cut = False
        meas = bool(h['base_seen'] or h['tip_seen'])
        p2 = np.array(m['p2'], float)
        if meas:
            prev = next((x for x in reversed(self.hist) if x[3]), None)
            if prev is not None and t - prev[0] < 0.35:
                ray = p2 / max(np.linalg.norm(p2), 1e-6)
                self.depth_steps.append(abs(float(ray @ (p2 - prev[1]))))
        self.hist.append((t, p2, v2, meas))
        self.hist = [x for x in self.hist if t - x[0] <= self.WIN[1]]
        if not meas or t - self.last_ratio_t < self.WIN[0]:
            return
        old = next((x for x in self.hist if x[3] and self.WIN[0] <= t - x[0] <= self.WIN[1]), None)
        if old is None:
            return
        mt = [x[0] for x in self.hist if x[3] and x[0] >= old[0]]
        if max(np.diff(mt), default=1.0) > 0.3:                # tracking gap inside: a re-acquisition, not a cut
            return
        ray = 0.5 * (p2 + old[1])
        ray /= max(np.linalg.norm(ray), 1e-6)
        across = np.eye(3) - np.outer(ray, ray)                # drop the line-of-sight (depth) component
        D = across @ (p2 - old[1])
        if np.linalg.norm(D) < self.MIN_DISP:
            return
        vs = np.array([x[2] for x in self.hist if x[0] >= old[0]])
        vmean = across @ vs.mean(axis=0)
        self.ratios.append(float(np.linalg.norm(vmean) / (np.linalg.norm(D) / (t - old[0]))))
        self.last_ratio_t = t

    def ratio(self):
        return float(np.median(self.ratios)) if len(self.ratios) >= 3 else None

    def depth_jitter(self):
        return float(np.median(self.depth_steps)) if len(self.depth_steps) >= 5 else None

    def result(self):
        r = self.ratio()
        dj = self.depth_jitter()
        too_noisy = dj is not None and dj > NOISY_DEPTH
        ok = self.cuts >= CHECK_CUTS and r is not None and CHECK_RATIO[0] <= r <= CHECK_RATIO[1] and not too_noisy
        if too_noisy:
            why = (f'positions too noisy to verify the velocity (depth jumps {100 * dj:.0f} cm per frame): '
                   f'come closer (1-1.5 m) and add light')
        elif self.cuts < CHECK_CUTS:
            why = f'only {self.cuts}/{CHECK_CUTS} cuts above {CUT_SPEED} m/s (max {self.max_speed:.1f} m/s)'
        elif r is None:
            why = 'not enough measured frames during the cuts to compare (sword lost while moving?)'
        elif not ok:
            why = f'Kalman velocity is {r:.2f}x the measured motion (want {CHECK_RATIO[0]}-{CHECK_RATIO[1]})'
        else:
            why = f'{self.cuts} cuts, max {self.max_speed:.1f} m/s, Kalman/measured motion {r:.2f}'
        return {'passed': bool(ok), 'cuts': self.cuts, 'max_tip_speed_mps': round(self.max_speed, 2),
                'speed_ratio_kalman_over_measured': None if r is None else round(r, 3),
                'ratio_samples': len(self.ratios),
                'depth_jitter_m': None if dj is None else round(dj, 3),
                'depth_noisy': bool(dj is not None and dj > 0.05), 'too_noisy': bool(too_noisy), 'detail': why}


class GuardCapture:
    """The state machine, independent of the window and the socket (tests drive it directly).
    Phases: check -> (prompt -> settle -> hold -> done) per guard per rep -> finished."""

    def __init__(self, guards, reps=3, hold=3.0, settle=1.0, still_v=0.3, still_w=1.5, sword='auto',
                 skip_check=False, writer=None, say=None):
        self.guards, self.reps, self.hold, self.settle = guards, reps, hold, settle
        self.still_v, self.still_w, self.sword_arg = still_v, still_w, sword
        self.plan = [(r + 1, g) for r in range(reps) for g in guards]
        self.i = 0
        self.phase = 'prompt' if skip_check else 'check'
        self.check = VelocityCheck()
        self.check_result = None
        self.writer = writer
        self.say = say or (lambda txt: None)
        self.t_phase = None
        self.still_since = None
        self.last_meas_t = -1e9
        self.hold_t = 0.0
        self.counts = {g: 0 for g in guards}           # labelled rows per guard
        self.holds = {g: 0 for g in guards}            # completed holds per guard
        self.rule_misses = {g: 0 for g in guards}
        self.rest_speeds = []                          # tip speed while held still (velocity sanity at rest)
        self.seen = {}                                 # sword -> last measured time (auto sword choice)
        self.last = None                               # last message of the chosen sword
        self.flags = None
        self.rows = 0
        self.finished = False
        if self.phase == 'prompt':
            self._announce()

    # ---- helpers
    @property
    def current(self):
        return self.plan[self.i] if self.i < len(self.plan) else (None, None)

    def sword(self, now):
        if self.sword_arg != 'auto':
            return self.sword_arg
        fresh = {s: t for s, t in self.seen.items() if now - t < 2.0}
        return max(fresh, key=fresh.get) if fresh else (max(self.seen, key=self.seen.get) if self.seen else None)

    def _announce(self):
        rep, g = self.current
        if g:
            self.say(guard_info(g)[0].lower())

    def _goto(self, i):
        self.i = max(0, min(i, len(self.plan)))
        self.phase = 'prompt'
        self.still_since = None
        self.hold_t = 0.0
        self.t_phase = None
        if self.i >= len(self.plan):
            self.finished = True
            self.say('done, thank you')
        else:
            self._announce()

    # ---- key actions
    def skip(self):
        if self.phase == 'check':
            self.check_result = self.check.result()
            self.phase = 'prompt'
            self._announce()
        else:
            self._goto(self.i + 1)

    def redo(self):
        self._goto(self.i)

    def back(self):
        self._goto(self.i - 1)

    # ---- per message
    def feed(self, m, now=None):
        h = m.get('head')
        if not h:
            return
        t = h['t'] if now is None else now
        if self.flags is None and h.get('flags'):
            self.flags = h['flags']
        measured = bool(h['base_seen'] or h['tip_seen'])
        if measured:
            self.seen[h['sword']] = t
        chosen = self.sword(t)
        elev, toward = blade_features(m)
        tip_s = float(np.linalg.norm(m['v2']))
        base_s = float(np.linalg.norm(m['v1']))
        wv = (h.get('kf') or {}).get('w')
        w = float(np.linalg.norm(wv)) if wv is not None else 0.0
        rep, g = self.current
        label, ok = '', ''
        if h['sword'] == chosen and not self.finished:
            self.last = m
            label, ok = self._step(m, t, measured, tip_s, base_s, w, elev, toward)
        if self.writer:
            self.writer.writerow(to_row(m) + [int(measured), round(tip_s, 4), round(base_s, 4), round(w, 4),
                                             round(elev, 2), round(toward, 3), label if h['sword'] == chosen else '',
                                             self.phase, g or '', rep or '', ok])
            self.rows += 1

    def _step(self, m, t, measured, tip_s, base_s, w, elev, toward):
        if self.phase == 'check':
            self.check.feed(m, t)
            if self.check.result()['passed']:
                self.check_result = self.check.result()
                self.say('velocity check passed')
                self._goto(self.i)
            return 'cut_check', ''
        rep, g = self.current
        ok = int(rule_ok(g, elev, toward))
        if measured:
            self.last_meas_t = t
        valid = m['head']['valid'] and t - self.last_meas_t < 0.6
        still = valid and tip_s < self.still_v and base_s < self.still_v and w < self.still_w
        # a brief detection dropout (ghost / lost for < 1 s) neither moves nor holds: it pauses the timers
        dropout = not valid and t - self.last_meas_t < 1.0
        if self.phase == 'done':
            if t - self.t_phase > 1.2:
                self._goto(self.i + 1)
            return 'transition', ok
        if self.phase == 'hold':
            if dropout:
                self.t_phase = t
                return g, ok                                   # labelled (measured = 0 in the row), not timed
            if still:
                dt = min(t - self.t_phase, 0.5)
                self.hold_t += dt
                self.t_phase = t
                self.counts[g] += 1
                self.rest_speeds.append(tip_s)
                if not ok:
                    self.rule_misses[g] += 1
                if self.hold_t >= self.hold:
                    self.holds[g] += 1
                    self.phase, self.t_phase = 'done', t
                    self.say('good')
                return g, ok
            if self.hold_t >= 0.6 * self.hold:                 # moved near the end: keep what was held
                self.holds[g] += 1
                self.phase, self.t_phase = 'done', t
                return 'transition', ok
            self.phase, self.still_since = 'settle', None      # moved early: settle again
            return 'transition', ok
        # prompt / settle: wait until the sword is still for `settle` s
        if dropout:
            return 'transition', ok
        if still:
            if self.still_since is None:
                self.still_since = t
            self.phase = 'settle'
            if t - self.still_since >= self.settle:
                self.phase, self.t_phase, self.hold_t = 'hold', t, 0.0
        else:
            self.still_since = None
            if self.phase == 'settle':
                self.phase = 'prompt'
        return 'transition', ok

    def summary(self):
        rs = np.array(self.rest_speeds) if self.rest_speeds else None
        return {'holds': self.holds, 'labelled_rows': self.counts, 'rule_misses': self.rule_misses,
                'velocity_check': self.check_result or self.check.result(),
                'tip_speed_at_rest_mps': None if rs is None else
                {'median': round(float(np.median(rs)), 3), 'p90': round(float(np.percentile(rs, 90)), 3)},
                'rows': self.rows, 'completed': self.finished}


# ---------------------------------------------------------------- window
def render(cap, now, connected, W=1280, H=720):
    import cv2
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (28, 24, 22)
    F = cv2.FONT_HERSHEY_DUPLEX

    def text(s, x, y, sc, col=(240, 240, 240), th=2, center=False):
        if center:
            (tw, _), _ = cv2.getTextSize(s, F, sc, th)
            x = (W - tw) // 2
        cv2.putText(img, s, (x, y), F, sc, col, th, cv2.LINE_AA)

    # banner: recording for SVM training
    cv2.rectangle(img, (0, 0), (W, 60), (30, 30, 150), -1)
    if int(now * 2) % 2 == 0:
        cv2.circle(img, (34, 30), 13, (60, 60, 255), -1)
    text('REC   SVM TRAINING CAPTURE  -  German Messer guards', 60, 42, 1.0, (255, 255, 255), 2)
    m = cap.last
    if not connected:
        text('WAITING FOR THE TRACKER STREAM', 0, 330, 1.6, (80, 200, 255), 3, center=True)
        text('(start it with: make capture-svm)', 0, 400, 1.0, (200, 200, 200), 2, center=True)
        return img
    if cap.finished:
        text('DONE', 0, 300, 5.0, (120, 255, 120), 10, center=True)
        text('press Q to save and quit', 0, 400, 1.2, (220, 220, 220), 2, center=True)
    elif cap.phase == 'check':
        r = cap.check.result()
        text('SWING CHECK', 0, 210, 3.2, (80, 220, 255), 7, center=True)
        text(f'make {CHECK_CUTS} big cuts  -  this checks that sword velocity is captured', 0, 280, 1.0,
             (230, 230, 230), 2, center=True)
        text(f'cuts {r["cuts"]}/{CHECK_CUTS}    max tip speed {r["max_tip_speed_mps"]:.1f} m/s    '
             f'Kalman/measured {r["speed_ratio_kalman_over_measured"] or "-"}', 0, 350, 1.0, (200, 230, 200), 2,
             center=True)
        text('SPACE = skip the check', 0, 400, 0.8, (170, 170, 170), 1, center=True)
        if r['depth_noisy']:
            text(f'depth jumps {100 * r["depth_jitter_m"]:.0f} cm per frame: come closer / more light', 0, 460, 1.0,
                 (80, 160, 255), 2, center=True)
    else:
        rep, g = cap.current
        name, eng, how = guard_info(g)[:3]
        col = {'prompt': (255, 255, 255), 'settle': (80, 220, 255), 'hold': (90, 255, 90), 'done': (90, 255, 90)}[cap.phase]
        text(name, 0, 230, 5.0, col, 12, center=True)
        text(f'({eng})   -   rep {rep}/{cap.reps}', 0, 290, 1.2, (220, 220, 220), 2, center=True)
        text(how, 0, 340, 1.0, (190, 190, 190), 2, center=True)
        st = {'prompt': 'TAKE THE GUARD AND HOLD STILL', 'settle': 'HOLD STILL ...',
              'hold': 'RECORDING - HOLD', 'done': 'GOOD'}[cap.phase]
        text(st, 0, 410, 1.6, col, 3, center=True)
        # progress bar of the hold
        frac = {'prompt': 0.0, 'settle': 0.0, 'hold': cap.hold_t / cap.hold, 'done': 1.0}[cap.phase]
        if cap.phase == 'settle' and cap.still_since is not None and m:
            frac = 0.0
        x0, x1, y = 240, W - 240, 440
        cv2.rectangle(img, (x0, y), (x1, y + 26), (90, 90, 90), 2)
        cv2.rectangle(img, (x0 + 3, y + 3), (x0 + 3 + int((x1 - x0 - 6) * min(frac, 1.0)), y + 23), col, -1)
        if m and cap.phase in ('settle', 'hold'):
            elev, toward = blade_features(m)
            if not rule_ok(g, elev, toward):
                text(f'check: blade at {elev:+.0f} deg does not look like {name}', 0, 500, 0.9, (80, 160, 255), 2,
                     center=True)
    # checklist
    for k, g in enumerate(cap.guards):
        done = cap.holds[g]
        cur = (not cap.finished and cap.phase != 'check' and cap.current[1] == g)
        col = (90, 255, 90) if done >= cap.reps else ((80, 220, 255) if cur else (200, 200, 200))
        text(f'{guard_info(g)[0]} {done}/{cap.reps}', 40 + 305 * (k % 4), 545 + 34 * (k // 4), 0.75, col, 2)
    # tracking status
    if m:
        h = m['head']
        meas = h['base_seen'] or h['tip_seen']
        s = float(np.linalg.norm(m['v2']))
        text(f'{h["sword"]}: {h["source"]}', 40, 620, 0.9, (90, 255, 90) if meas else (80, 80, 255), 2)
        text(f'tip speed {s:4.1f} m/s', 420, 620, 0.9, (220, 220, 220), 2)
        cv2.rectangle(img, (690, 600), (690 + int(min(s / 5.0, 1.0) * 300), 622), (90, 200, 255), -1)
        if not meas:
            text('SWORD NOT SEEN - face the camera, come closer (1-1.5 m), more light', 40, 670, 0.9,
                 (80, 80, 255), 2)
    text(f'rows {cap.rows}    SPACE skip   R redo   B back   F fullscreen   Q save+quit', 40, H - 18, 0.7,
         (150, 150, 150), 1)
    return img


def speaker(enabled):
    exe = shutil.which('spd-say') if enabled else None

    def say(txt):
        print(f'[svm] >>> {txt.upper()}', flush=True)
        if exe:
            subprocess.Popen([exe, '-r', '-20', txt], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return say


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=5007, help='UDP port the tracker sends to')
    ap.add_argument('--guards', default=','.join(DEFAULT_GUARDS), help='comma list, in order; a guard, optionally _left / _right: ' + ', '.join(GUARDS))
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--hold', type=float, default=3.0, help='seconds labelled per hold')
    ap.add_argument('--settle', type=float, default=1.0, help='seconds of stillness before labelling starts')
    ap.add_argument('--still-v', type=float, default=0.3, help='m/s: base and tip slower than this = still')
    ap.add_argument('--sword', default='auto', help='sword to label (auto = the one being seen)')
    ap.add_argument('--skip-check', action='store_true', help='no swing check')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'svm'))
    ap.add_argument('--session-dir', help='the tracker recording of this capture (noted in the metadata)')
    ap.add_argument('--no-voice', action='store_true')
    ap.add_argument('--no-window', action='store_true', help='terminal only')
    ap.add_argument('--fullscreen', action='store_true')
    a = ap.parse_args()
    guards = [g.strip() for g in a.guards.split(',') if g.strip()]
    bad = [g for g in guards if not known_guard(g)]
    if bad:
        sys.exit(f'unknown guard(s) {bad}; known: {", ".join(GUARDS)} (each optionally _left / _right)')

    os.makedirs(a.out, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(a.out, f'guards_{stamp}.csv')
    fh = open(csv_path, 'w', newline='')
    w = csv.writer(fh)
    w.writerow(CSV_FIELDS + EXTRA_FIELDS)
    cap = GuardCapture(guards, a.reps, a.hold, a.settle, a.still_v, sword=a.sword, skip_check=a.skip_check,
                       writer=w, say=speaker(not a.no_voice))
    rx = UdpReceiver(a.port)
    print(f'[svm] SVM TRAINING CAPTURE: guards {", ".join(guards)} x{a.reps}, hold {a.hold} s; listening on UDP '
          f'{a.port}; writing {os.path.relpath(csv_path, ROOT)}', flush=True)
    win = None
    if not a.no_window:
        import cv2
        win = 'SVM TRAINING CAPTURE'
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)
        if a.fullscreen:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    t_start = time.time()
    last_rx = 0.0
    last_print = ''
    full = a.fullscreen
    try:
        while True:
            msgs = rx.poll()
            now = time.time()
            for m in msgs:
                if 'head' in m:
                    cap.feed(m)
                    last_rx = now
            line = (f'{cap.phase:7s} ' + (f'{cap.current[1]} rep {cap.current[0]}' if cap.current[1] else '') +
                    f'  holds {cap.holds}')
            if line != last_print:
                print('[svm]', line, flush=True)
                last_print = line
            if win:
                import cv2
                cv2.imshow(win, render(cap, now, now - last_rx < 2.0))
                k = cv2.waitKey(30) & 0xFF
                if k in (ord('q'), 27):
                    break
                if k == ord(' '):
                    cap.skip()
                elif k == ord('r'):
                    cap.redo()
                elif k == ord('b'):
                    cap.back()
                elif k == ord('f'):
                    full = not full
                    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            else:
                time.sleep(0.02)
                if cap.finished:
                    break
    except KeyboardInterrupt:
        pass
    fh.close()
    meta = {'purpose': 'svm_training', 'task': 'German Messer guard classification',
            'guards': {g: dict(zip(('name', 'english', 'how'), guard_info(g)[:3]), side=split_guard(g)[1] or 'centre')
                       for g in guards},
            'labels': guards + ['transition', 'cut_check'], 'reps': a.reps, 'hold_s': a.hold, 'settle_s': a.settle,
            'still_v_mps': a.still_v, 'csv': os.path.relpath(csv_path, ROOT), 'session_dir': a.session_dir,
            'tracker_flags': cap.flags, 'started': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t_start)),
            'duration_s': round(time.time() - t_start, 1), 'frame': 'upright camera: x right, y away from camera, z up',
            **cap.summary()}
    with open(csv_path[:-4] + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    if a.session_dir and os.path.isdir(a.session_dir):
        with open(os.path.join(a.session_dir, 'svm_capture.json'), 'w') as f:
            json.dump(meta, f, indent=1)
    vc = meta['velocity_check']
    print(f'\n[svm] saved {meta["csv"]} ({cap.rows} rows) + .json')
    print(f'[svm] holds per guard: {cap.holds}   labelled rows: {cap.counts}')
    print(f'[svm] velocity check: {"PASSED" if vc["passed"] else "NOT PASSED"} - {vc["detail"]}')
    if meta['tip_speed_at_rest_mps']:
        print(f'[svm] tip speed while held still: median {meta["tip_speed_at_rest_mps"]["median"]} m/s')


if __name__ == '__main__':
    main()
