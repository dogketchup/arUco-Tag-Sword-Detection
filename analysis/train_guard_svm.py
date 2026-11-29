#!/usr/bin/env python3
"""Train the Messer guard SVM on make capture-svm data, for first-person (fpv) and opponent views together.

    python analysis/train_guard_svm.py                       # all data/svm/guards_*.csv
    python analysis/train_guard_svm.py data/svm/guards_2026*.csv --orientation-only
    make train-svm

Features: the viewpoint-independent fencer-frame features (shinai/guard_features.py SVM_FEATURES: blade and spine
direction vectors, hilt and tip position relative to the session's Langort hilt; --velocity adds speeds and the tip
velocity, for cuts later). Rows: measured frames labelled
with a guard. With --with-none, moving 'transition' rows become a class 'none' (needs --velocity to separate).

Position features are only comparable across sessions and views when that session's Langort reference was set
(ref_source == 'langort'). Rows without it are dropped, unless --orientation-only, which trains on the
orientation + speed features alone (works without a reference, but cannot tell e.g. Ochs from Langort by height).

Evaluation:
  - by session (GroupKFold over the CSV files) when there are >= 2 files: frames of one hold are nearly identical,
    so a random split would be far too optimistic;
  - CROSS-VIEW: train on fpv, test on opponent (and back), when both views are present. This is the check that
    one model really serves both cameras.
Writes data/svm/models/guard_svm.joblib (pipeline + feature list + labels) and guard_svm_report.json.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from shinai.guard_features import SPINE_FEATURES, SVM_FEATURES, VELOCITY_FEATURES, plausible_row  # noqa: E402

POSITION = {'hilt_x', 'hilt_y', 'hilt_z', 'tip_x', 'tip_y', 'tip_z'}
NONE_MIN_SPEED = 0.5    # m/s: transition rows at least this fast become the 'none' class


class Rows(dict):
    """Column arrays (str) of the selected rows."""


def load(paths, orientation_only, with_none, with_velocity=False, keep_implausible=False, with_spine=False):
    import csv
    rows, used = [], []
    for p in paths:
        with open(p, newline='') as fh:
            r = list(csv.DictReader(fh))
        if r and 'view' not in r[0]:
            print(f'skip {os.path.relpath(p, ROOT)}: no fencer-frame features (captured before the fpv/opponent handler)')
            continue
        sid = os.path.basename(p)
        if sid.startswith('labels'):                     # a dataset capture: captures/<id>/labels*.csv
            sid = os.path.basename(os.path.dirname(os.path.abspath(p)))
        for x in r:
            x['session'] = sid
        rows += r
        used.append(p)
    if not rows:
        sys.exit('no usable capture CSVs (make capture-svm first)')
    rows = [x for x in rows if x['measured'] == '1' and x['label'] not in ('', 'cut_check')]
    # 'none' = moving between guards. Still transition frames are dropped: right after a hold you are still standing
    # in that guard (and before the next one you may already be in it), so they would teach 'none' guard poses.
    rows = [x for x in rows if x['label'] != 'transition' or float(x['tip_speed']) >= NONE_MIN_SPEED]
    for x in rows:
        if x['label'] == 'transition':
            x['label'] = 'none'
    if not with_none:
        rows = [x for x in rows if x['label'] != 'none']
    if not keep_implausible:                    # mirrored single-cube poses (hilt in front of the fencer)
        bad = [x for x in rows if not plausible_row(x)[0]]
        if bad:
            from collections import Counter
            print(f'dropped {len(bad)} implausible poses (--keep-implausible keeps them): '
                  + ', '.join(f'{k} {v}' for k, v in sorted(Counter(x["label"] for x in bad).items())))
        rows = [x for x in rows if plausible_row(x)[0]]
    if not orientation_only:
        n0 = len(rows)
        rows = [x for x in rows if x['ref_source'] == 'langort']
        if len(rows) < n0:
            print(f'dropped {n0 - len(rows)} rows without a Langort reference (use --orientation-only to keep them)')
    pool = SVM_FEATURES + (SPINE_FEATURES if with_spine else []) + (VELOCITY_FEATURES if with_velocity else [])
    feats = [k for k in pool if not (orientation_only and k in POSITION)]
    if not rows:
        sys.exit('no rows left to train on')
    X = np.array([[float(x['f_' + k]) for k in feats] for x in rows])
    d = Rows({c: np.array([x[c] for x in rows]) for c in ('label', 'view', 'session', 'rep')})
    return d, X, d['label'], feats


def table(d):
    labels, views = sorted(set(d['label'])), sorted(set(d['view']))
    out = [f'{"label":<15s}' + ''.join(f'{v:>10s}' for v in views)]
    for lab in labels:
        out.append(f'{lab:<15s}' + ''.join(f'{int(np.sum((d["label"] == lab) & (d["view"] == v))):10d}' for v in views))
    return '\n'.join(out)


def model(C, gamma):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, kernel='rbf', class_weight='balanced'))


def score(y, p, labels):
    from sklearn.metrics import accuracy_score, confusion_matrix
    named = y != 'none'                                     # the guards and cuts themselves
    return {'accuracy': round(float(accuracy_score(y, p)), 4), 'n': int(len(y)), 'labels': labels,
            'accuracy_guards_cuts': round(float(accuracy_score(y[named], p[named])), 4) if named.any() else None,
            'confusion': confusion_matrix(y, p, labels=labels).tolist()}


def print_confusion(s):
    labels = s['labels']
    w = max(len(x) for x in labels) + 1
    print(' ' * w + ' '.join(f'{x[:7]:>7s}' for x in labels))
    for lab, row in zip(labels, s['confusion']):
        print(f'{lab:<{w}s}' + ' '.join(f'{v:7d}' for v in row))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='*')
    ap.add_argument('--orientation-only', action='store_true', help='no position features (no reference needed)')
    ap.add_argument('--with-none', action='store_true',
                    help="also train a 'none' class (moving between guards; needs --velocity to be separable)")
    ap.add_argument('--keep-implausible', action='store_true',
                    help='keep poses that fail the plausibility check (shinai/guard_features.py plausible)')
    ap.add_argument('--spine', action='store_true', help='add the edge (spine) direction features')
    ap.add_argument('--velocity', action='store_true', help='add the velocity features (for cuts; off for guards)')
    ap.add_argument('--C', default='search', help="SVM C, or 'search' (picked by grouped cross-validation)")
    ap.add_argument('--gamma', default='search', help="RBF gamma (number, 'scale'), or 'search'")
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'svm', 'models'))
    a = ap.parse_args()
    paths = a.csv or sorted(glob.glob(os.path.join(ROOT, 'data', 'svm', 'guards_*.csv')))
    d, X, y, feats = load(paths, a.orientation_only, a.with_none, a.velocity, a.keep_implausible, a.spine)
    labels = sorted(set(y))
    print(f'{len(y)} rows from {len(set(d["session"]))} session(s); features: {", ".join(feats)}')
    print(table(d), '\n')
    if len(labels) < 2:
        sys.exit('need at least two classes')
    # ---- C and gamma: grouped CV search (one hold's frames are near-identical, so groups = sessions when there
    # are several; small gamma = smooth boundaries, which generalise across reps and views)
    from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
    # groups: sessions; with one session, its reps (train on some reps, test on another: frames within one hold are
    # near-identical, so a random split would be far too optimistic)
    groups0 = d['session'] if len(set(d['session'])) >= 2 else np.char.add('rep', d['rep'])
    grid_cv = (GroupKFold(n_splits=min(5, len(set(groups0)))) if len(set(groups0)) >= 2
               else StratifiedKFold(5, shuffle=True, random_state=0))
    grid = {'svc__C': [1.0, 10.0, 100.0] if a.C == 'search' else [float(a.C)],
            'svc__gamma': ([0.002, 0.005, 0.01, 0.02, 0.05, 'scale'] if a.gamma == 'search' else
                           [a.gamma if a.gamma in ('scale', 'auto') else float(a.gamma)])}
    if len(grid['svc__C']) * len(grid['svc__gamma']) > 1:
        gs = GridSearchCV(model(1.0, 'scale'), grid, cv=grid_cv, n_jobs=-1)
        gs.fit(X, y, groups=groups0 if len(set(groups0)) >= 2 else None)
        C, gamma = gs.best_params_['svc__C'], gs.best_params_['svc__gamma']
        print(f'picked C={C}, gamma={gamma} (grouped CV {gs.best_score_:.3f})')
    else:
        C, gamma = grid['svc__C'][0], grid['svc__gamma'][0]
    a.C, a.gamma = C, gamma

    report = {'trained': time.strftime('%Y-%m-%d %H:%M:%S'), 'csvs': [os.path.relpath(p, ROOT) for p in paths],
              'features': feats, 'labels': labels, 'orientation_only': a.orientation_only, 'C': a.C,
              'gamma': a.gamma, 'rows': int(len(y)),
              'rows_per_view': {v: int(np.sum(d['view'] == v)) for v in sorted(set(d['view']))}}

    # ---- by-session cross-validation
    from sklearn.model_selection import cross_val_predict
    groups = groups0
    if len(set(groups)) >= 2:
        cv = GroupKFold(n_splits=min(5, len(set(groups))))
        how = 'by session (GroupKFold)' if len(set(d['session'])) >= 2 else 'by rep within the session (GroupKFold)'
        p = cross_val_predict(model(a.C, a.gamma), X, y, cv=cv, groups=groups)
    else:
        cv, how = StratifiedKFold(5, shuffle=True, random_state=0), 'random 5-fold - ONE session only: optimistic'
        p = cross_val_predict(model(a.C, a.gamma), X, y, cv=cv)
    s = score(y, p, labels)
    report['cv'] = {'method': how, **s}
    print(f'cross-validation, {how}: accuracy {s["accuracy"]:.3f} (guards + cuts only: {s["accuracy_guards_cuts"]})')
    print_confusion(s)

    # ---- cross-view: does a model trained on one camera work on the other?
    views = d['view']
    report['cross_view'] = {}
    if {'fpv', 'opponent'} <= set(views):
        for tr, te in (('fpv', 'opponent'), ('opponent', 'fpv')):
            mtr, mte = views == tr, views == te
            if len(set(y[mtr])) < 2:
                continue
            mdl = model(a.C, a.gamma).fit(X[mtr], y[mtr])
            s = score(y[mte], mdl.predict(X[mte]), labels)
            report['cross_view'][f'{tr}->{te}'] = s
            print(f'\ncross-view: train {tr}, test {te}: accuracy {s["accuracy"]:.3f}, guards + cuts only '
                  f'{s["accuracy_guards_cuts"]} ({s["n"]} rows)')
            print_confusion(s)
    else:
        print(f'\ncross-view: needs both fpv and opponent captures (have {sorted(set(views))})')

    # ---- final model on everything
    import joblib
    mdl = model(a.C, a.gamma).fit(X, y)
    os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, 'guard_svm.joblib')
    joblib.dump({'model': mdl, 'features': feats, 'labels': labels, 'orientation_only': a.orientation_only,
                 'feature_module': 'shinai.guard_features'}, mp)
    with open(os.path.join(a.out, 'guard_svm_report.json'), 'w') as fh:
        json.dump(report, fh, indent=1)
    print(f'\nwrote {os.path.relpath(mp, ROOT)} and guard_svm_report.json')


if __name__ == '__main__':
    main()
