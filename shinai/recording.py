"""Recording the pose stream.

CsvRecorder  - flat CSV of every sword message (one row per sword per frame) + an optional `label`
               column, for an SVM classifier.
JudgeSession - imitation-learning episodes. The judge presses START, the bouts' sword poses and the
               blade-blade interactions are logged, the judge presses STOP and picks a decision:
                   draw | point_left | point_right | dismiss
               An episode is written to data/imitation/<episode_id>/ :
                   poses.csv         every sword message (same columns as CsvRecorder)
                   interactions.csv  per frame: closest distance between the two blades, where on each
                                     blade (0 = base cube, 1 = tip), relative speed, contact flag
                   meta.json         label, judge, times, counts, sword sides, tracker config
               and a line is appended to data/imitation/index.csv.
"""
import csv
import json
import os
import threading
import time

import numpy as np

from .stream import CSV_FIELDS, to_row

LABELS = ('draw', 'point_left', 'point_right', 'dismiss')
INTERACTION_FIELDS = ['t', 'frame', 'distance_m', 's_a', 's_b', 'closest_a_x', 'closest_a_y', 'closest_a_z',
                      'closest_b_x', 'closest_b_y', 'closest_b_z', 'rel_speed_mps', 'contact']


def segment_closest(p1, p2, q1, q2):
    """Closest points between segments p1-p2 and q1-q2. Returns (dist, s, u, point_on_p, point_on_q)."""
    d1, d2, r = p2 - p1, q2 - q1, p1 - q1
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r)), 0.0, 0.0, p1, q1
    if a < 1e-12:
        s, u = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12:
            u, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            u = (b * s + f) / e
            if u < 0:
                u, s = 0.0, np.clip(-c / a, 0, 1)
            elif u > 1:
                u, s = 1.0, np.clip((b - c) / a, 0, 1)
    cp, cq = p1 + d1 * s, q1 + d2 * u
    return float(np.linalg.norm(cp - cq)), float(s), float(u), cp, cq


def interaction(ma, mb, contact_m=0.03):
    """Blade-blade interaction between two sword messages of the same frame."""
    pa1, pa2 = np.array(ma['p1']), np.array(ma['p2'])
    pb1, pb2 = np.array(mb['p1']), np.array(mb['p2'])
    d, s, u, ca, cb = segment_closest(pa1, pa2, pb1, pb2)
    va = np.array(ma['v1']) * (1 - s) + np.array(ma['v2']) * s
    vb = np.array(mb['v1']) * (1 - u) + np.array(mb['v2']) * u
    return {'t': ma['head']['t'], 'frame': ma['head']['frame'], 'distance_m': round(d, 5), 's_a': round(s, 4),
            's_b': round(u, 4), 'closest_a': ca.round(5).tolist(), 'closest_b': cb.round(5).tolist(),
            'rel_speed_mps': round(float(np.linalg.norm(va - vb)), 4),
            'contact': bool(d < contact_m and ma['head']['valid'] and mb['head']['valid'])}


class CsvRecorder:
    def __init__(self, out_dir='data/svm'):
        self.out_dir = out_dir
        self.path = None
        self._fh = None
        self._w = None
        self.rows = 0
        self.label = ''
        self._lock = threading.Lock()

    @property
    def active(self):
        return self._fh is not None

    def start(self, label='', path=None):
        with self._lock:
            if self._fh:
                return self.path
            os.makedirs(self.out_dir, exist_ok=True)
            self.path = path or os.path.join(self.out_dir, time.strftime('stream_%Y%m%d_%H%M%S.csv'))
            self._fh = open(self.path, 'w', newline='')
            self._w = csv.writer(self._fh)
            self._w.writerow(CSV_FIELDS + ['label'])
            self.rows = 0
            self.label = label
            return self.path

    def write(self, msgs):
        with self._lock:
            if not self._fh:
                return
            for m in msgs:
                self._w.writerow(to_row(m) + [self.label])
                self.rows += 1

    def stop(self):
        with self._lock:
            if self._fh:
                self._fh.close()
            self._fh = self._w = None
            return self.path, self.rows

    def toggle(self, label=''):
        return self.stop() if self.active else self.start(label)


class JudgeSession:
    """States: idle -> recording -> awaiting_label -> idle."""

    def __init__(self, out_dir='data/imitation', judge='judge', contact_m=0.03, extra_meta=None):
        self.out_dir = out_dir
        self.judge = judge
        self.contact_m = contact_m
        self.extra_meta = extra_meta or {}
        self.state = 'idle'
        self._lock = threading.Lock()
        self._reset()
        self.last_saved = None

    def _reset(self):
        self.poses, self.inter = [], []
        self.t_start = self.t_stop = None
        self.contacts = 0
        self._in_contact = False

    def start(self, judge=None):
        with self._lock:
            if self.state == 'recording':
                return False
            self._reset()
            if judge:
                self.judge = judge
            self.state = 'recording'
            self.t_start = time.time()
            return True

    def write(self, msgs):
        with self._lock:
            if self.state != 'recording':
                return
            for m in msgs:
                self.poses.append(to_row(m))
            if len(msgs) >= 2:
                it = interaction(msgs[0], msgs[1], self.contact_m)
                if it['contact'] and not self._in_contact:
                    self.contacts += 1
                self._in_contact = it['contact']
                self.inter.append([it['t'], it['frame'], it['distance_m'], it['s_a'], it['s_b'], *it['closest_a'],
                                   *it['closest_b'], it['rel_speed_mps'], int(it['contact'])])

    def stop(self):
        with self._lock:
            if self.state != 'recording':
                return False
            self.state = 'awaiting_label'
            self.t_stop = time.time()
            return True

    def label(self, label, note=''):
        """Write the episode with its label. Returns the episode folder."""
        if label not in LABELS:
            raise ValueError(f'label must be one of {LABELS}')
        with self._lock:
            if self.state == 'recording':
                self.state = 'awaiting_label'
                self.t_stop = time.time()
            if self.state != 'awaiting_label':
                return None
            eid = time.strftime('ep_%Y%m%d_%H%M%S', time.localtime(self.t_start))
            d = os.path.join(self.out_dir, eid)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, 'poses.csv'), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(CSV_FIELDS)
                w.writerows(self.poses)
            with open(os.path.join(d, 'interactions.csv'), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(INTERACTION_FIELDS)
                w.writerows(self.inter)
            meta = {'episode': eid, 'label': label, 'labels': list(LABELS), 'judge': self.judge, 'note': note,
                    'start_unix': self.t_start, 'stop_unix': self.t_stop,
                    'duration_s': round(self.t_stop - self.t_start, 3),
                    'pose_rows': len(self.poses), 'interaction_rows': len(self.inter), 'contacts': self.contacts,
                    'min_distance_m': min((r[2] for r in self.inter), default=None),
                    'label_meaning': {'draw': 'no point / simultaneous (aiuchi)', 'point_left': 'point to the left (side=left) sword',
                                      'point_right': 'point to the right (side=right) sword', 'dismiss': 'judge dismissed the exchange'},
                    **self.extra_meta}
            with open(os.path.join(d, 'meta.json'), 'w') as fh:
                json.dump(meta, fh, indent=1)
            idx = os.path.join(self.out_dir, 'index.csv')
            new = not os.path.exists(idx)
            with open(idx, 'a', newline='') as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(['episode', 'label', 'judge', 'start_unix', 'duration_s', 'pose_rows', 'contacts', 'note'])
                w.writerow([eid, label, self.judge, self.t_start, meta['duration_s'], len(self.poses), self.contacts, note])
            self.state = 'idle'
            self.last_saved = {'episode': eid, 'label': label, 'path': d}
            self._reset()
            return d

    def discard(self):
        with self._lock:
            self.state = 'idle'
            self._reset()

    def status(self):
        with self._lock:
            return {'state': self.state, 'judge': self.judge, 'frames': len(self.poses) // 2 if self.poses else 0,
                    'contacts': self.contacts, 'elapsed_s': round(time.time() - self.t_start, 1) if self.t_start and self.state == 'recording' else None,
                    'last_saved': self.last_saved, 'labels': list(LABELS)}
