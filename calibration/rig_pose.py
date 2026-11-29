#!/usr/bin/env python3
"""Camera pose from the MeshCalibrate corner rig, using a stereo.json from stereo_calibrate.py.

For each eye of the SBS stereo camera this runs stereo_calibrate.py's own detect() + match()
(IPPE hypotheses -> PnP refined over all matched markers) and reports the camera pose in the rig
frame. Two independent checks tell whether the pose is right:

  1. stereo consistency: T_cam2<-rig predicted as [R|T] * T_cam1<-rig vs. the one solved from
     camera 2's own image (should agree to ~mm / ~0.1 deg).
  2. triangulation: rectified stereo triangulates every shared tag corner (depth from the stereo
     pair alone, no rig model), maps it into the rig frame with camera 1's pose, and compares it to
     the rig's known corner positions.

    python rig_pose.py --stereo stereo.json --device 2 --size 3200x1200 [--frames 30] [--show]
    python rig_pose.py --stereo stereo.json --left L.png --right R.png
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SCRIPT = os.path.join(HERE, '..', 'ArucoPrintModels', 'Camera Calibration and Target 1', 'stereo_calibrate(1).py')


def load_script(path):
    spec = importlib.util.spec_from_file_location('stereo_calibrate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.asarray(tvec, float).reshape(3)
    return T


def rot_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def ypr_deg(R):
    """camera orientation in the rig frame as Z-Y-X (yaw, pitch, roll), degrees."""
    return (math.degrees(math.atan2(R[1, 0], R[0, 0])),
            math.degrees(math.asin(max(-1, min(1, -R[2, 0])))),
            math.degrees(math.atan2(R[2, 1], R[2, 2])))


def analyse(sc, rig, detector, cal, img1, img2):
    K1, D1 = np.array(cal['camera1']['K']), np.array(cal['camera1']['dist'])
    K2, D2 = np.array(cal['camera2']['K']), np.array(cal['camera2']['dist'])
    R, T = np.array(cal['R']), np.array(cal['T_m'])
    T21 = np.eye(4)
    T21[:3, :3], T21[:3, 3] = R, T
    d1 = sc.detect(detector, cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY))
    d2 = sc.detect(detector, cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY))
    m1 = sc.match(d1, rig, K1, D1) if d1 else None
    m2 = sc.match(d2, rig, K2, D2) if d2 else None
    out = {'markers': (len(d1), len(d2))}
    for name, m in (('cam1', m1), ('cam2', m2)):
        if not m:
            out[name] = None
            continue
        Tcr = to_T(m['rvec'], m['tvec'])            # rig -> camera
        Trc = np.linalg.inv(Tcr)                     # camera pose in the rig frame
        out[name] = {'T_cam_rig': Tcr, 'pos_mm': Trc[:3, 3] * 1000, 'ypr_deg': ypr_deg(Trc[:3, :3]),
                     'n': m['n'], 'rms_px': m['rms'], 'ambiguous': m['ambiguous'],
                     'dist_mm': float(np.linalg.norm(Trc[:3, 3]) * 1000)}
    if m1 and m2:
        pred = T21 @ out['cam1']['T_cam_rig']
        meas = out['cam2']['T_cam_rig']
        out['stereo_consistency'] = {'mm': float(np.linalg.norm(pred[:3, 3] - meas[:3, 3]) * 1000),
                                     'deg': rot_deg(pred[:3, :3].T @ meas[:3, :3])}
        # triangulate shared corners with the rectified pair (stereo depth only)
        inv2 = {ti: j for j, ti in m2['assign'].items()}
        common = [(j1, ti, inv2[ti]) for j1, ti in m1['assign'].items() if ti in inv2]
        if common:
            p1 = np.concatenate([d1[j]['corners'] for j, _, _ in common]).reshape(-1, 1, 2)
            p2 = np.concatenate([d2[j]['corners'] for _, _, j in common]).reshape(-1, 1, 2)
            rect = cal['rectification']
            u1 = cv2.undistortPoints(p1, K1, D1, R=np.array(rect['R1']), P=np.array(rect['P1'])).reshape(-1, 2)
            u2 = cv2.undistortPoints(p2, K2, D2, R=np.array(rect['R2']), P=np.array(rect['P2'])).reshape(-1, 2)
            X = cv2.triangulatePoints(np.array(rect['P1']), np.array(rect['P2']), u1.T, u2.T)
            X = (X[:3] / X[3]).T                                  # rectified camera-1 frame, metres
            X = X @ np.array(rect['R1'])                          # -> camera-1 frame (R1^T x)
            Xh = np.hstack([X, np.ones((len(X), 1))])
            Xr = (np.linalg.inv(out['cam1']['T_cam_rig']) @ Xh.T).T[:, :3]
            truth = np.concatenate([rig.tags[ti]['corners'] for _, ti, _ in common])
            err = np.linalg.norm(Xr - truth, axis=1) * 1000
            depth = X[:, 2] * 1000
            out['triangulation'] = {'corners': len(err), 'mean_mm': float(err.mean()), 'max_mm': float(err.max()),
                                    'depth_mm': (float(depth.min()), float(depth.max()))}
            # rig size from stereo alone (no pose): distance between corner 0 of tags on opposite sides
            out['tri_cam1_pts'] = X
    return out, m1, m2, d1, d2



def _resolve_device(arg):
    import sys as _sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from shinai.camera import resolve_device
    return resolve_device(str(arg), 'sbs')

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--stereo', default=os.path.join(HERE, 'stereo.json'))
    ap.add_argument('--script', default=DEFAULT_SCRIPT, help='MeshCalibrate stereo_calibrate.py (carries the rig)')
    ap.add_argument('--rig', help='rig.json instead of the one embedded in --script')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--size', default='3200x1200')
    ap.add_argument('--frames', type=int, default=10)
    ap.add_argument('--left')
    ap.add_argument('--right')
    ap.add_argument('--show', action='store_true', help='live window with axes drawn')
    ap.add_argument('--save', help='write an annotated SBS image of the last frame here')
    ap.add_argument('--json', help='write per-frame results here')
    a = ap.parse_args()
    if not a.left:
        a.device = _resolve_device(a.device)         # 'auto' = the 3D USB Camera by USB id, or N, or vid:pid

    sc = load_script(a.script)
    rig = sc.load_rig(a.rig)
    detector = sc.make_detector(rig.dictionary)
    with open(a.stereo) as fh:
        cal = json.load(fh)

    if a.left:
        frames = [(cv2.imread(a.left), cv2.imread(a.right))]
    else:
        cap = cv2.VideoCapture(a.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        w, h = (int(v) for v in a.size.lower().split('x'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        for _ in range(10):
            cap.read()
        frames = None

    results = []
    i = 0
    while True:
        if frames is not None:
            if i >= len(frames):
                break
            img1, img2 = frames[i]
        else:
            ok, f = cap.read()
            if not ok:
                sys.exit('camera read failed')
            img1, img2 = f[:, :f.shape[1] // 2], f[:, f.shape[1] // 2:]
        r, m1, m2, d1, d2 = analyse(sc, rig, detector, cal, img1, img2)
        results.append(r)
        line = f'[{i:03d}] markers {r["markers"][0]}/{r["markers"][1]}'
        for nm in ('cam1', 'cam2'):
            c = r[nm]
            if c:
                line += (f' | {nm} pos(rig) {c["pos_mm"][0]:7.1f} {c["pos_mm"][1]:7.1f} {c["pos_mm"][2]:7.1f} mm'
                         f' ypr {c["ypr_deg"][0]:6.1f} {c["ypr_deg"][1]:6.1f} {c["ypr_deg"][2]:6.1f}'
                         f' n={c["n"]} rms={c["rms_px"]:.2f}px')
            else:
                line += f' | {nm} NO POSE'
        if 'stereo_consistency' in r:
            s = r['stereo_consistency']
            line += f' | stereo {s["mm"]:.1f}mm/{s["deg"]:.2f}deg'
        if 'triangulation' in r:
            t = r['triangulation']
            line += f' | tri err {t["mean_mm"]:.1f}mm (max {t["max_mm"]:.1f}) depth {t["depth_mm"][0]:.0f}-{t["depth_mm"][1]:.0f}mm'
        print(line)

        if a.show or a.save:
            vis = []
            for img, d, m, k in ((img1, d1, m1, 'camera1'), (img2, d2, m2, 'camera2')):
                v = img.copy()
                if d:
                    cv2.aruco.drawDetectedMarkers(v, [x['corners'].reshape(1, 4, 2).astype(np.float32) for x in d],
                                                  np.array([[x['id']] for x in d]))
                if m:
                    cv2.drawFrameAxes(v, np.array(cal[k]['K']), np.array(cal[k]['dist']), m['rvec'], m['tvec'], 0.06, 4)
                vis.append(v)
            both = np.hstack(vis)
            if a.save:
                cv2.imwrite(a.save, both)
            if a.show:
                cv2.imshow('rig_pose', cv2.resize(both, (1600, int(1600 * both.shape[0] / both.shape[1]))))
                if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                    break
        i += 1
        if frames is None and not a.show and i >= a.frames:
            break

    ok = [r for r in results if r.get('cam1') and r.get('cam2')]
    print(f'\n{len(ok)}/{len(results)} frames gave a pose in both cameras')
    if ok:
        P = np.array([r['cam1']['pos_mm'] for r in ok])
        Y = np.array([r['cam1']['ypr_deg'] for r in ok])
        print(f'camera 1 position in rig frame: mean {P.mean(0).round(1)} mm, std {P.std(0).round(2)} mm '
              f'(distance {np.linalg.norm(P.mean(0)):.0f} mm)')
        print(f'camera 1 yaw/pitch/roll: mean {Y.mean(0).round(2)} deg, std {Y.std(0).round(3)} deg')
        sc_ = np.array([[r['stereo_consistency']['mm'], r['stereo_consistency']['deg']] for r in ok])
        print(f'stereo consistency (pred vs measured cam2 pose): {sc_[:, 0].mean():.2f} mm / {sc_[:, 1].mean():.3f} deg mean')
        tri = [r['triangulation'] for r in ok if 'triangulation' in r]
        if tri:
            print(f'stereo-triangulated corners vs rig model: {np.mean([t["mean_mm"] for t in tri]):.2f} mm mean error')
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()
                        if k != 'tri_cam1_pts'} for r in results], fh, indent=1,
                      default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))


if __name__ == '__main__':
    main()
