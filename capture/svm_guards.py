#!/usr/bin/env python3
"""Guided SVM training capture: German Messer guards and cuts, labelled automatically.

    make capture-svm                       # stereo camera facing you (opponent view)
    make capture-svm-fpv                   # first-person camera on you (fpv view)
    python capture/svm_guards.py --port 5007 [--reps 3] [--hold 3] [--guards ochs_left,langort] [--cuts oberhau_right]

It listens to the tracker's pose stream (UDP) and shows one big prompt window, readable from across the room, and
says each prompt out loud (spd-say).

  GUARDS, --reps times, Langort first (it sets the fencer-frame reference). Vom Tag, Pflug and Ochs come as
  RIGHT and LEFT = the side of YOUR body the hilt is on; Alber and Langort are central. MOVE INTO the guard, then
  hold it still: after --settle s still, the next --hold s are labelled with it.
  Only measured frames move or hold: frames without a detection pause the timers (small tags in dim light give
  bursts of detections with 1-2 s gaps); one noisy velocity is not a move (two measured moving frames are).

  Off for now (the code stays): --swing-check (velocity check) and --cuts (Oberhau / Unterhau, labelled by
  velocity: GET READY, CUT NOW, a segment from the tip passing 0.2 m/s, kept if it peaked above 0.3 m/s).

FPV vs opponent: every pose is mapped into the fencer frame of the sword's owner (shinai/guard_features.py: x = the
fencer's right, y = toward the opponent, z = up, origin = the Langort hilt), detected per message, so captures
from a worn camera and from a camera facing you give the same features and train one SVM
(analysis/train_guard_svm.py).

Output data/svm/guards_<time>.csv: the stream CSV columns plus
  measured, tip_speed, base_speed, w, elev_deg, toward
  label      guard / cut id; 'transition' otherwise; 'cut_check' during the swing check
  phase      check | prompt | settle | hold | armed | cut | done        prompt, rep: what was being asked for
  rule_ok    1 if the pose / motion fits the prompt (a sanity rule; the label always follows the prompt)
  view       fpv | opponent        ref_source: langort | head | running | none
  f_*        the fencer-frame features (FEATURES)
and guards_<time>.json: purpose svm_training, the prompts, holds, velocity check, reference, views, tracker flags.

Keys (prompt window): SPACE = skip / continue, R = redo, B = back, F = full screen, + / - = more / less opaque
(the window is semi-transparent and stays on top: --opacity, X11 with a compositor), Q / Esc = finish and save.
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
from shinai.guard_features import FEATURES, FencerFrame, plausible  # noqa: E402
from shinai.stream import CSV_FIELDS, UdpReceiver, to_row  # noqa: E402

# id: (display name, English, how to stand, (elev_min, elev_max) of the blade in degrees, must point forward)
GUARDS = {
    'vom_tag': ('VOM TAG', 'roof (thumb grip)', 'hilt at the shoulder or above the head, blade up / back', (25, 90), False),
    'alber':   ('ALBER', 'fool', 'blade low in front, point toward the ground', (-90, -15), False),
    'pflug':   ('PFLUG', 'plow', 'hilt at the hip, point rising at the face', (-5, 55), True),
    'ochs':    ('OCHS', 'ox', 'hilt beside the head, point down at the face', (-50, 20), True),
    'langort': ('LANGORT', 'long point', 'arms extended, blade level at the opponent', (-25, 25), True),
}
# cuts (motion, labelled by velocity): id: (name, English, how, -, -). Side = the side the cut starts from.
CUTS = {
    'oberhau':  ('OBERHAU', 'high cut', 'one full cut down from above, through the target', (-90, 90), False),
    'unterhau': ('UNTERHAU', 'low cut', 'one full cut rising from below, through the target', (-90, 90), False),
}
ALL = {**GUARDS, **CUTS}
DEFAULT_CUTS = ['oberhau_right', 'oberhau_left', 'unterhau_right', 'unterhau_left']
CUT_START = 0.2         # m/s: tip speed that starts / ends a cut segment (above the ~0.1 m/s jitter at rest)
CUT_MIN_PEAK = 0.3      # m/s: a cut must reach this tip speed
CUT_END_QUIET = 0.25    # s below CUT_START that ends the segment
CUT_MAX_LEN = 2.5       # s: longer than this is not one cut
CUT_READY = 0.5         # s still before a cut ("GET READY" -> "CUT NOW")
MOVE_SPEED, MOVE_DEG, MOVE_M = 0.8, 15.0, 0.12   # a new guard prompt waits for a move: speed, or a pose change
MAX_GAP = 1.5           # s: a gap between two still measurements up to this long counts as held time
HOLD_MIN_MEAS = 4       # measured frames a hold needs
LOST_RESET = 5.0        # s without any measurement: the settle / hold starts over (you may have moved unseen)

# left / right = the fencer's own side the hilt is on (facing the camera, your left is the camera's right).
# Guards that are taken on either side get both by default; Alber and Langort are central (alber_left etc. work too).
SIDED = ('vom_tag', 'pflug', 'ochs')
# Langort first: its hold sets the session's reference hilt position (the origin of the fencer frame, see
# shinai/guard_features.py), which makes the position features comparable between first-person and opponent views.
DEFAULT_GUARDS = ['langort', 'vom_tag_right', 'vom_tag_left', 'alber', 'pflug_right', 'pflug_left', 'ochs_right',
                  'ochs_left']


def split_guard(g):
    """'ochs_left' -> ('ochs', 'left'); 'alber' -> ('alber', '')."""
    for side in ('left', 'right'):
        if g.endswith('_' + side) and g[:-len(side) - 1] in ALL:
            return g[:-len(side) - 1], side
    return g, ''


def guard_info(g):
    """(display name, English, how to stand, elevation range, must point forward) for a guard id with its side."""
    base, side = split_guard(g)
    name, eng, how, rng, fwd = ALL[base]
    if side:
        name = f'{name} {side.upper()}'
        eng = f'{eng}, {side}'
        how = f'{how} - from your {side.upper()}' if base in CUTS else f'{how} - hilt on your {side.upper()}'
    return name, eng, how, rng, fwd


def known_guard(g):
    return split_guard(g)[0] in ALL


def is_cut(g):
    return split_guard(g)[0] in CUTS


def cut_rule(g, f0, f1):
    """Sanity rule for a cut segment, from the first and last measured fencer-frame features: an Oberhau ends
    lower than it starts, an Unterhau higher; a cut from the right moves the tip toward the fencer's left."""
    base, side = split_guard(g)
    dz, dx = f1['tip_z'] - f0['tip_z'], f1['tip_x'] - f0['tip_x']
    if base == 'oberhau' and dz > -0.15:
        return False, 'tip did not come down'
    if base == 'unterhau' and dz < 0.15:
        return False, 'tip did not rise'
    if side == 'right' and dx > 0.05 or side == 'left' and dx < -0.05:
        return False, f'cut went toward your {"right" if dx > 0 else "left"}'
    return True, ''
EXTRA_FIELDS = (['measured', 'tip_speed', 'base_speed', 'w', 'elev_deg', 'toward', 'label', 'phase', 'prompt', 'rep',
                 'rule_ok', 'view', 'ref_source'] + ['f_' + k for k in FEATURES])
_COL = {k: len(CSV_FIELDS) + i for i, k in enumerate(EXTRA_FIELDS)}

CUT_SPEED = 0.3         # m/s: a swing must reach this tip speed (Kalman) for the velocity check
CHECK_CUTS = 3          # cuts needed
CHECK_RATIO = (0.5, 2.0)  # median Kalman / measured across-view motion must lie in here
NOISY_DEPTH = 0.15      # m: median frame-to-frame depth jump above which positions can't verify the velocity


def toward_of(f):
    """Forward component of the blade direction in the fencer frame (1 = straight at the opponent)."""
    return math.cos(math.radians(f['elev_deg'])) * math.cos(math.radians(f['yaw_deg']))


def rule_ok(guard, elev, toward, hilt_x=None, level_known=True):
    """Sanity rule (warns, never labels): blade elevation, pointing forward, and - once the Langort reference is
    set (hilt_x given) - the hilt on the prompted side of the body."""
    lo, hi = guard_info(guard)[3]
    if level_known and not lo <= elev <= hi:
        return False
    if guard_info(guard)[4] and toward <= -0.2:
        return False
    side = split_guard(guard)[1]
    if side and hilt_x is not None:
        return hilt_x > -0.05 if side == 'right' else hilt_x < 0.05
    return True


def rule_reason(guard, f, src, level_known=True):
    """Why the pose does not fit the prompted guard ('' if it does)."""
    elev, toward = f['elev_deg'], toward_of(f)
    lo, hi = guard_info(guard)[3]
    if level_known and not lo <= elev <= hi:
        return f'blade at {elev:+.0f} deg'
    if guard_info(guard)[4] and toward <= -0.2:
        return 'blade not pointing forward'
    side = split_guard(guard)[1]
    if side and src == 'langort':
        hx = f['hilt_x']
        if (side == 'right' and hx <= -0.05) or (side == 'left' and hx >= 0.05):   # only when it is the WRONG side
            return f'hilt is on your {"left" if hx < 0 else "right"}'
    return ''


class VelocityCheck:
    """Swing check: are cuts visible in the Kalman tip velocity, and does that velocity agree with how far the
    measured tip actually moved?

    The comparison uses ~0.5 s windows and only the motion across the view: perpendicular to the ray from the
    camera (the origin of the upright camera frame) to the tip. Depth along that ray is the noisy axis of a camera
    pose, especially from one eye at a distance: frame-to-frame differences there are mostly noise. Over a window, the mean Kalman velocity should equal the
    measured displacement / time (the integral of the velocity), so their ratio is ~1 when velocity is captured."""

    WIN = (0.3, 0.8)      # s: window length
    MIN_DISP = 0.10       # m: across-view displacement needed to compare (slow 0.3 m/s swings allowed)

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
                 skip_check=False, writer=None, say=None, view='auto'):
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
        self.implausible = {g: 0 for g in guards}    # held frames whose pose fails the plausibility check
        self.rest_speeds = []                          # tip speed while held still (velocity sanity at rest)
        self.seen = {}                                 # sword -> last measured time (auto sword choice)
        self.last = None                               # last message of the chosen sword
        self.flags = None
        self.rows = 0
        self.finished = False
        self.frame = FencerFrame(view)                 # fpv / opponent -> one fencer frame (shinai/guard_features.py)
        self.feats = None                              # (view, ref_source, features) of the last chosen message
        self.views = {}                                # rows per view
        self.hold_hilts = []
        self.hold_dirs = []
        self.hold_spines = []
        self.reference = None
        self.cut = None                                # the cut segment being recorded
        self.cut_buf = []                              # its rows, written once the cut is judged
        self.buffering = False
        self.flush = None                              # (label, rule_ok) for the buffered rows
        self.last_cut = None                           # result of the last cut, for the window
        self.moved = False
        self.prompt_pose = None
        self.move_run = 0
        self.hold_n = 0
        self.settle_n = 0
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
        self.moved = False                     # a new prompt counts only after the sword has moved (else the old
        self.prompt_pose = None                # pose, still held, would be labelled as the new guard)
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
        if h['sword'] == chosen:
            self.frame.observe(m)
        view, src, f = self.frame.features(m)
        elev, toward = f['elev_deg'], toward_of(f)
        tip_s = float(np.linalg.norm(m['v2']))
        base_s = float(np.linalg.norm(m['v1']))
        wv = (h.get('kf') or {}).get('w')
        w = float(np.linalg.norm(wv)) if wv is not None else 0.0
        rep, g = self.current
        label, ok = '', ''
        if h['sword'] == chosen:
            self.views[view] = self.views.get(view, 0) + 1
        if h['sword'] == chosen and not self.finished:
            self.last = m
            self.feats = (view, src, f)
            label, ok = self._step(m, t, measured, tip_s, base_s, w, elev, toward, f, src, view)
        row = to_row(m) + [int(measured), round(tip_s, 4), round(base_s, 4), round(w, 4), round(elev, 2),
                           round(toward, 3), label if h['sword'] == chosen else '', self.phase, g or '', rep or '', ok,
                           view, src] + [round(float(f[k]), 4) for k in FEATURES]
        if h['sword'] == chosen and (self.buffering or self.flush):
            self.cut_buf.append(row)                   # a cut is judged when it ends: label its rows then
            if self.flush:
                lab, rok = self.flush
                for r in self.cut_buf:
                    r[_COL['label']], r[_COL['rule_ok']], r[_COL['phase']] = lab, rok, 'cut'
                    self._write(r)
                self.cut_buf, self.flush = [], None
        else:
            self._write(row)

    def _write(self, row):
        if self.writer:
            self.writer.writerow(row)
        self.rows += 1

    def _hold_done(self, g, t, view):
        self.holds[g] += 1
        self.phase, self.t_phase = 'done', t
        if split_guard(g)[0] == 'langort' and len(self.hold_hilts) >= 3:
            self.frame.set_reference(self.hold_hilts, view, self.hold_dirs, self.hold_spines)   # origin, axes, roll
            self.reference = {'source': 'langort', 'view': view,
                              'hilt': [round(float(v), 4) for v in self.frame.ref],
                              'axes': None if self.frame.ref_axes is None else
                              [[round(float(v), 4) for v in r] for r in self.frame.ref_axes],
                              'roll_deg': None if self.frame.roll_ref is None else
                              round(math.degrees(self.frame.roll_ref), 1)}

    def _cut_step(self, m, t, measured, tip_s, f, g):
        """Cuts are labelled by velocity: a segment starts when the tip passes CUT_START m/s and ends after
        CUT_END_QUIET s below it. It counts if it peaked above CUT_MIN_PEAK m/s with >= 2 measured frames; all its
        rows then get the cut's label, otherwise 'transition'."""
        if self.phase == 'done':
            if t - self.t_phase > 1.2:
                self._goto(self.i + 1)
            return 'transition', ''
        valid = m['head']['valid']
        if self.phase == 'prompt':                     # GET READY: still for CUT_READY s first, so moving into the
            if valid and tip_s < self.still_v:         # starting position is not taken for the cut
                self.still_since = self.still_since if self.still_since is not None else t
                if t - self.still_since >= CUT_READY:
                    self.phase = 'armed'
            elif valid:
                self.still_since = None
            return 'transition', ''
        if self.phase != 'cut':
            if valid and tip_s > CUT_START:
                self.phase, self.buffering = 'cut', True
                self.cut = {'t0': t, 'peak': tip_s, 'quiet': None, 'f0': None, 'f1': None, 'n_meas': 0}
            else:
                return 'transition', ''
        c = self.cut
        if valid:
            c['peak'] = max(c['peak'], tip_s)
        if measured:
            c['n_meas'] += 1
            c['f0'] = c['f0'] or dict(f)
            c['f1'] = dict(f)
        if valid and tip_s < CUT_START:
            c['quiet'] = c['quiet'] if c['quiet'] is not None else t
        elif valid:
            c['quiet'] = None
        ended = (c['quiet'] is not None and t - c['quiet'] >= CUT_END_QUIET) or t - c['t0'] > CUT_MAX_LEN
        if not ended:
            return '', ''
        self.buffering = False
        good = c['peak'] >= CUT_MIN_PEAK and c['n_meas'] >= 2 and t - c['t0'] <= CUT_MAX_LEN + 0.5
        if good:
            rok, why = cut_rule(g, c['f0'], c['f1'])
            self.holds[g] += 1
            self.counts[g] += len(self.cut_buf) + 1
            if not rok:
                self.rule_misses[g] += 1
            self.flush = (g, int(rok))
            self.phase, self.t_phase = 'done', t
            self.last_cut = {'ok': True, 'peak': c['peak'], 'why': why}
            self.say('good')
        else:
            why = (f'too slow ({c["peak"]:.1f} m/s)' if c['peak'] < CUT_MIN_PEAK else
                   'sword not seen during the cut' if c['n_meas'] < 2 else 'too long for one cut')
            self.flush = ('transition', '')
            self.phase, self.still_since = 'prompt', None
            self.last_cut = {'ok': False, 'peak': c['peak'], 'why': why}
            self.say('again')
        self.cut = None
        return '', ''

    def _step(self, m, t, measured, tip_s, base_s, w, elev, toward, f=None, src=None, view=None):
        if self.phase == 'check':
            self.check.feed(m, t)
            if self.check.result()['passed']:
                self.check_result = self.check.result()
                self.say('velocity check passed')
                self._goto(self.i)
            return 'cut_check', ''
        rep, g = self.current
        if is_cut(g):
            return self._cut_step(m, t, measured, tip_s, f, g)
        hx = f['hilt_x'] if f is not None and src == 'langort' else None
        # a worn camera's tilt is only known once the Langort reference sets level: no elevation rule before
        ok = int(rule_ok(g, elev, toward, hx, level_known=not (view == 'fpv' and src != 'langort')))
        if self.phase == 'done':
            if t - self.t_phase > 1.2:
                self._goto(self.i + 1)
            return 'transition', ok
        # Only MEASURED frames move or hold. A frame without a measurement (coasting / ghost / lost) pauses the
        # timers, however long the gap: with small tags in dim light detections come in bursts with gaps of a
        # second or more, while you are holding perfectly still.
        if not measured:
            if self.phase in ('settle', 'hold') and t - self.last_meas_t > LOST_RESET:
                if self.phase == 'hold' and self.hold_t >= 0.6 * self.hold and self.hold_n >= HOLD_MIN_MEAS:
                    self._hold_done(g, t, view)                # long loss near the end: keep what was held
                else:
                    self.phase, self.still_since = 'settle', None   # long loss: you may have moved unseen
            return (g if self.phase == 'hold' else 'transition'), ok
        gap = t - self.last_meas_t
        self.last_meas_t = t
        moving_now = tip_s > self.still_v or base_s > 1.5 * self.still_v or w > self.still_w
        self.move_run = self.move_run + 1 if moving_now else 0
        moving = self.move_run >= 2                    # two measured frames in a row: one noisy velocity is no move
        if self.phase == 'hold':
            if moving:
                if self.hold_t >= 0.6 * self.hold and self.hold_n >= HOLD_MIN_MEAS:
                    self._hold_done(g, t, view)        # moved near the end: keep what was held
                else:
                    self.phase, self.still_since = 'settle', None   # moved early: settle again
                return 'transition', ok
            if not moving_now:
                self.hold_t += min(gap, MAX_GAP)       # time since the previous measurement (gaps up to MAX_GAP)
                self.hold_n += 1
                self.counts[g] += 1
                self.rest_speeds.append(tip_s)
                self.hold_hilts.append(np.asarray(m['p1'], float))
                d = np.asarray(m['p2'], float) - np.asarray(m['p1'], float)
                self.hold_dirs.append(d / max(np.linalg.norm(d), 1e-9))
                self.hold_spines.append(np.asarray(m['head'].get('spine', [0, 0, 1]), float))
                if not plausible(f, src)[0]:
                    self.implausible[g] += 1
                if not ok:
                    self.rule_misses[g] += 1
                if self.hold_t >= self.hold and self.hold_n >= HOLD_MIN_MEAS:
                    self._hold_done(g, t, view)
                    self.say('good')
            return g, ok
        # prompt / settle: wait until the sword has moved into the guard, then is still for `settle` s
        if not self.moved:
            p1, p2 = np.asarray(m['p1'], float), np.asarray(m['p2'], float)
            d = (p2 - p1) / max(np.linalg.norm(p2 - p1), 1e-6)
            if self.prompt_pose is None:
                self.prompt_pose = (p1, d)
            turned = math.degrees(math.acos(max(-1.0, min(1.0, float(d @ self.prompt_pose[1])))))
            if tip_s > MOVE_SPEED or turned > MOVE_DEG or np.linalg.norm(p1 - self.prompt_pose[0]) > MOVE_M:
                self.moved = True
                self.still_since = None
            return 'transition', ok
        if not moving_now:
            if self.still_since is None:
                self.still_since, self.settle_n = t, 0
            self.settle_n += 1
            self.phase = 'settle'
            if t - self.still_since >= self.settle and self.settle_n >= 2:
                self.phase, self.t_phase, self.hold_t, self.hold_n = 'hold', t, 0.0, 0
                self.hold_hilts, self.hold_dirs, self.hold_spines = [], [], []
        elif moving:
            self.still_since = None
            if self.phase == 'settle':
                self.phase = 'prompt'
        return 'transition', ok

    def summary(self):
        rs = np.array(self.rest_speeds) if self.rest_speeds else None
        return {'holds': self.holds, 'labelled_rows': self.counts, 'rule_misses': self.rule_misses,
                'implausible_rows': self.implausible,
                'views': self.views, 'reference': self.reference,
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
        col = {'prompt': (255, 255, 255), 'settle': (80, 220, 255), 'hold': (90, 255, 90), 'done': (90, 255, 90),
               'cut': (80, 220, 255), 'armed': (90, 255, 90)}[cap.phase]
        text(name, 0, 230, 5.0 if len(name) < 13 else 3.6, col, 12, center=True)
        text(f'({eng})   -   rep {rep}/{cap.reps}', 0, 290, 1.2, (220, 220, 220), 2, center=True)
        text(how, 0, 340, 1.0, (190, 190, 190), 2, center=True)
        cut = is_cut(g)
        if cut:
            st = {'prompt': 'GET READY - HOLD STILL', 'armed': 'CUT NOW', 'cut': 'CUTTING ...',
                  'done': 'GOOD'}.get(cap.phase, '')
            lc = cap.last_cut
            if cap.phase == 'done' and lc:
                st = f'GOOD - {lc["peak"]:.1f} m/s'
            elif cap.phase == 'prompt' and lc and not lc['ok']:
                st = f'AGAIN - {lc["why"]}'
                col = (80, 160, 255)
        else:
            st = {'prompt': 'TAKE THE GUARD AND HOLD STILL', 'settle': 'HOLD STILL ...',
                  'hold': 'RECORDING - HOLD', 'done': 'GOOD'}[cap.phase]
            if cap.phase == 'prompt' and not cap.moved:
                st = 'MOVE INTO THE GUARD'
        text(st, 0, 410, 1.6, col, 3, center=True)
        # progress bar of the hold
        frac = {'prompt': 0.0, 'settle': 0.0, 'hold': cap.hold_t / cap.hold, 'done': 1.0, 'armed': 0.0,
                'cut': min(cap.cut['peak'] / CUT_MIN_PEAK, 1.0) if cap.cut else 0.0}[cap.phase]
        if cap.phase == 'settle' and cap.still_since is not None and m:
            frac = 0.0
        x0, x1, y = 240, W - 240, 440
        cv2.rectangle(img, (x0, y), (x1, y + 26), (90, 90, 90), 2)
        cv2.rectangle(img, (x0 + 3, y + 3), (x0 + 3 + int((x1 - x0 - 6) * min(frac, 1.0)), y + 23), col, -1)
        if cut and cap.phase == 'done' and cap.last_cut and cap.last_cut['why']:
            text(f'check: {cap.last_cut["why"]} - does not look like {name}', 0, 500, 0.9, (80, 160, 255), 2,
                 center=True)
        if not cut and cap.feats and cap.phase in ('settle', 'hold'):
            view, src, f = cap.feats
            why = rule_reason(g, f, src, level_known=not (view == 'fpv' and src != 'langort'))
            bad, reason = plausible(f, src)
            if not bad:
                why = (f'{reason}: mirrored pose (only the tip cube seen) - turn so the hilt cube shows'
                       if 'front' in reason else reason)
            if why:
                text(f'check: {why}' + ('' if 'mirrored' in why else f' - does not look like {name}'), 0, 500, 0.85,
                     (80, 160, 255), 2, center=True)
    # checklist
    for k, g in enumerate(cap.guards):
        done = cap.holds[g]
        cur = (not cap.finished and cap.phase != 'check' and cap.current[1] == g)
        col = (90, 255, 90) if done >= cap.reps else ((80, 220, 255) if cur else (200, 200, 200))
        text(f'{guard_info(g)[0]} {done}/{cap.reps}', 40 + 305 * (k % 4), 530 + 30 * (k // 4), 0.7, col, 2)
    # tracking status
    if m:
        h = m['head']
        meas = h['base_seen'] or h['tip_seen']
        s = float(np.linalg.norm(m['v2']))
        view = cap.feats[0] if cap.feats else ''
        text(f'{h["sword"]}: {h["source"]}   view: {view}', 40, 640, 0.8, (90, 255, 90) if meas else (80, 80, 255), 2)
        text(f'tip speed {s:4.1f} m/s', 560, 640, 0.8, (220, 220, 220), 2)
        cv2.rectangle(img, (800, 622), (800 + int(min(s / 5.0, 1.0) * 300), 642), (90, 200, 255), -1)
        if not meas:
            text('SWORD NOT SEEN - face the camera, come closer (1-1.5 m), more light', 40, 675, 0.8,
                 (80, 80, 255), 2)
    text(f'rows {cap.rows}    SPACE skip   R redo   B back   F fullscreen   +/- opacity   Q save+quit', 40, H - 18, 0.7,
         (150, 150, 150), 1)
    return img


def set_window_opacity(title, alpha, on_top=True):
    """See-through prompt window (X11 + a compositing window manager: Cinnamon, GNOME, KDE...): sets
    _NET_WM_WINDOW_OPACITY with xprop, and keeps the window above the others with wmctrl. Returns True if set."""
    if not (shutil.which('xprop') and shutil.which('wmctrl')) or not os.environ.get('DISPLAY'):
        return False
    try:
        out = subprocess.run(['wmctrl', '-l'], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    ids = [ln.split()[0] for ln in out.splitlines() if ln.rstrip().endswith(title)]
    for wid in ids:
        subprocess.run(['xprop', '-id', wid, '-f', '_NET_WM_WINDOW_OPACITY', '32c', '-set', '_NET_WM_WINDOW_OPACITY',
                        str(int(max(0.05, min(alpha, 1.0)) * 0xFFFFFFFF))], capture_output=True, timeout=2)
        if on_top:
            subprocess.run(['wmctrl', '-i', '-r', wid, '-b', 'add,above'], capture_output=True, timeout=2)
    return bool(ids)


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
    ap.add_argument('--cuts', default='',
                    help="cuts after the guards, labelled by velocity (off for now; e.g. " + ','.join(DEFAULT_CUTS) + ')')
    ap.add_argument('--view', default='auto', choices=['auto', 'fpv', 'opponent'],
                    help='camera view for the fencer frame (auto: fpv when the camera is placed on this fencer)')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--hold', type=float, default=3.0, help='seconds labelled per hold')
    ap.add_argument('--settle', type=float, default=1.0, help='seconds of stillness before labelling starts')
    ap.add_argument('--still-v', type=float, default=0.3, help='m/s: base and tip slower than this = still')
    ap.add_argument('--sword', default='auto', help='sword to label (auto = the one being seen)')
    ap.add_argument('--swing-check', action='store_true', help='start with the velocity swing check (off for now)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'svm'))
    ap.add_argument('--session-dir', help='the tracker recording of this capture (noted in the metadata)')
    ap.add_argument('--no-voice', action='store_true')
    ap.add_argument('--no-window', action='store_true', help='terminal only')
    ap.add_argument('--fullscreen', action='store_true')
    ap.add_argument('--opacity', type=float, default=0.6,
                    help='prompt window opacity, 0.05-1 (see the video behind it; +/- keys change it)')
    a = ap.parse_args()
    guards = [g.strip() for g in (a.guards + ',' + a.cuts).split(',') if g.strip()]
    bad = [g for g in guards if not known_guard(g)]
    if bad:
        sys.exit(f'unknown guard(s) {bad}; known: {", ".join(GUARDS)} (each optionally _left / _right)')

    os.makedirs(a.out, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(a.out, f'guards_{stamp}.csv')
    fh = open(csv_path, 'w', newline='')
    w = csv.writer(fh)
    w.writerow(CSV_FIELDS + EXTRA_FIELDS)
    cap = GuardCapture(guards, a.reps, a.hold, a.settle, a.still_v, sword=a.sword, skip_check=not a.swing_check,
                       view=a.view, writer=w, say=speaker(not a.no_voice))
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
    opacity, opacity_set = a.opacity, False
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
                if not opacity_set and now - t_start > 0.5:      # the window exists once it has been shown
                    opacity_set = set_window_opacity(win, opacity) or now - t_start > 5.0
                if k in (ord('+'), ord('='), ord('-')):
                    opacity = min(1.0, opacity + 0.1) if k != ord('-') else max(0.2, opacity - 0.1)
                    set_window_opacity(win, opacity, on_top=False)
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
    meta = {'purpose': 'svm_training', 'task': 'German Messer guard and cut classification',
            'guards': {g: dict(zip(('name', 'english', 'how'), guard_info(g)[:3]), side=split_guard(g)[1] or 'centre',
                               kind='cut' if is_cut(g) else 'guard') for g in guards},
            'cut_rule': {'start_mps': CUT_START, 'min_peak_mps': CUT_MIN_PEAK, 'end_quiet_s': CUT_END_QUIET,
                         'max_len_s': CUT_MAX_LEN},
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
