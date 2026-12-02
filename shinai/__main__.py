"""python -m shinai <command>

  track         run the pipeline: camera -> tags -> pose -> Kalman -> stream (UDP / web / CSV / callback)
  export-model  write the flat sword/rig model YAML used by the C++ tracker
  print-model   print every tag's corner coordinates in its body frame

Examples
  python -m shinai track --source sbs:auto --size 3200x1200 --calib calibration/stereo.json --world auto --show
  python -m shinai track --source sbs:auto --size 3200x1200 --web 8080 --udp 127.0.0.1:5005
  python -m shinai track --source mono:0 --calib calibration/webcam.json      # mono webcam (calibrate.py output)
"""
import argparse
import os

import numpy as np
import sys
import time

from .camera import Calibration, Source
from .model import DEFAULT_CONFIG, Model, export_yaml
from .recording import CsvRecorder
from .stream import UdpSender, parse_destinations
from .tracker import Tracker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cmd_track(a):
    model = Model(a.model)
    cal = Calibration(a.calib)
    if a.source == 'sim':
        # the simulated demo renders AND tracks with its own fixed virtual camera (the optics the scene was tuned
        # for), whatever camera calibration/stereo.json currently describes
        cal = Calibration(os.path.join(ROOT, 'calibration', 'sim_stereo.json'))
    if a.source.startswith('mono') and cal.stereo:
        sys.exit('mono source with a stereo calibration: pass the single camera calibration.json from calibrate.py')
    sim = None
    if a.source == 'sim' or a.sim_fallback:
        from .sim import SimRenderer
        sim = SimRenderer(model, cal, sword=a.sim_sword)
        print(f'[sim] simulated demo: {sim.sword.name} cycling the guards ({sim.anim.period:.0f} s loop)'
              + ('' if a.source == 'sim' else ' - shown while the camera is off or missing'))
    src = Source(a.source, a.size, a.fps, a.swap, sim=sim)
    if a.opencl:
        from . import accel
        try:
            accel.set_opencl(True)
            print(f"[accel] OpenCL on: {accel.opencl_info()['device']}")
        except ValueError as e:
            print(f'[accel] --opencl ignored: {e}')
    world = a.world
    if world == 'auto' and os.path.exists(a.world_file) and not a.relocate:
        world = a.world_file
        print(f'[world] using saved {a.world_file} (pass --relocate to search the rig again)')
    tracker = Tracker(model, cal, world=world, world_save=a.world_file, q=a.q, max_err_px=a.max_err_px, contours=not a.no_contours,
                      undistort=a.undistort, undistort_detect=a.undistort_detect, use_kalman=not a.no_kalman,
                      shaft_lines=a.shaft_lines, rigid=a.rigid, noise='fixed' if a.fixed_noise else 'adaptive',
                      blur=a.blur, exposure_ms=a.exposure_ms, roi=a.roi, texture=a.texture)
    if a.place:                                 # FPV: put this (moving) camera's upright frame into a shared world
        tracker.place(*(float(v) for v in a.place.split(',')))
    only = set(a.only.split(',')) if a.only else None
    if only and not only <= {s.name for s in model.swords}:
        sys.exit(f'--only {a.only}: unknown sword (have {", ".join(s.name for s in model.swords)})')
    if a.blur and not a.rigid:
        sys.exit('--blur needs --rigid (it measures the spin of the whole sword)')
    print('flags:', tracker.flags())
    print('pose sources: ArUco' + ((' + rigid-body Kalman (pose + twist)' if a.rigid else ' + Kalman fusion') if not a.no_kalman else ' (raw, NO Kalman)') +
          (' + box contours' if not a.no_contours else '') + (' + shaft-line RANSAC' if a.shaft_lines else ''))
    print(f'calibration: {cal.summary()}  |  swords: {", ".join(s.name for s in model.swords)}  |  '
          f'world: {tracker.world.name}{" (searching for a rig)" if not tracker.world.locked else ""}')

    callbacks = []
    tracker.points_enabled = not a.no_points
    if a.udp:
        dests = parse_destinations(a.udp)
        udp = UdpSender(destinations=dests)
        callbacks.append(lambda msgs: udp(msgs + ([tracker.last_points] if tracker.last_points else [])))
        print('UDP stream -> ' + ', '.join(f'{h}:{p}' for h, p in dests) + ('' if a.no_points else '  (+ points datagrams)'))
    raw_hook = None
    if a.ros2:
        from .ros2_bridge import Ros2Publisher, rclpy_init
        rclpy_init()
        ros = Ros2Publisher(model, frame_world=a.ros2_world_frame, my_sword=a.my_sword)
        callbacks.append(lambda msgs: ros.publish(msgs, tracker.last_points))
        print(f'ROS 2: publishing on /shinai/* (fixed frame "{a.ros2_world_frame}")' + (f', dense cloud every {a.ros2_cloud} frames' if a.ros2_cloud else ''))
        if a.ros2_cloud:
            from .cloud import DenseCloud
            dense = DenseCloud(cal)
            counter = [0]

            def raw_hook(f1, f2, t):
                counter[0] += 1
                if f2 is not None and counter[0] % a.ros2_cloud == 0:
                    P, C = dense.compute(f1, f2)
                    W = tracker.world.T
                    ros.publish_cloud((P @ W[:3, :3].T + W[:3, 3]).astype(np.float32), C, t)
    csvrec = None
    if a.csv:
        csvrec = CsvRecorder(os.path.dirname(a.csv) or '.')
        csvrec.start(a.label, a.csv)
        callbacks.append(csvrec.write)
    frame_hook = frame_wanted = intercept = None
    if a.web:
        from .web.server import WebApp
        app = WebApp(tracker, model, port=a.web, data_dir=a.data_dir, source=src)
        app.start()
        callbacks.append(app.on_poses)
        frame_hook = app.on_frame
        frame_wanted = app.wants_frame
        intercept = app.calib.intercept             # web UI stereo calibration takes the frames while it runs
        print(f'web UI: http://localhost:{a.web}/   tutorial: http://localhost:{a.web}/tutorial')
    last_print = [0.0]

    def callback(msgs):
        if only:
            msgs = [m for m in msgs if m['head']['sword'] in only]
        for cb in callbacks:
            cb(msgs)
        if a.print and time.time() - last_print[0] > 0.5:
            last_print[0] = time.time()
            for m in msgs:
                h = m['head']
                print(f"{h['sword']:8s} {h['source']:9s} tags={h['n_tags']:2d} valid={int(h['valid'])} "
                      f"p1={m['p1']} p2={m['p2']} |v2|={sum(v * v for v in m['v2']) ** 0.5:.2f} m/s  ({tracker.fps:.1f} fps)")

    rec = None
    if a.record is not None:
        from .record_all import SessionRecorder
        fovy = float(np.degrees(2 * np.arctan(cal.size[0][1] / (2 * cal.K[0][1, 1]))))
        rec = SessionRecorder(model, out_dir=a.record or None, fps=a.record_fps, calib_path=a.calib, raw=not a.record_no_raw, fovy_deg=fovy)
        print(f'recording all feeds -> {rec.dir}  (raw.avi, combined.avi, stream.jsonl)')
        last_msgs = [None]
        callbacks.append(lambda msgs: last_msgs.__setitem__(0, msgs))
        prev_raw = raw_hook

        def raw_hook(f1, f2, t):                # noqa: F811 - wraps the ROS cloud hook if any
            if prev_raw:
                prev_raw(f1, f2, t)
            rec.add(f1, f2, tracker.draw(f1, f2), last_msgs[0] or [], tracker.last_points, t, tracker.frame - 1)
    try:
        n = tracker.run(src, callback=callback, frame_hook=frame_hook, max_frames=a.max_frames, show=a.show, raw_hook=raw_hook,
                        frame_wanted=frame_wanted, intercept=intercept)
    except KeyboardInterrupt:
        n = tracker.frame
    if rec:
        d = rec.close({'world': tracker.world.name, 'world_locked': tracker.world.locked, 'source': a.source})
        print(f'recorded {rec.n_in} frames: combined.avi {rec.n_written} ({rec.dropped} dropped), raw.avi dropped {rec.raw_dropped} -> {d}')
    if csvrec:
        path, rows = csvrec.stop()
        print(f'wrote {rows} rows to {path}')
    print(f'{n} frames')


def cmd_undistort(a):
    import cv2
    cal = Calibration(a.calib)
    maps = cal.rectify_maps() if a.rectify else cal.undistorted(a.alpha)[1]
    cap = cv2.VideoCapture(a.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out, n = None, 0
    while a.max_frames is None or n < a.max_frames:
        ok, f = cap.read()
        if not ok:
            break
        w = f.shape[1] // 2 if cal.stereo else f.shape[1]
        eyes = [f[:, :w], f[:, w:]] if cal.stereo else [f]
        und = [cv2.remap(e, *maps[k], cv2.INTER_LINEAR) for k, e in enumerate(eyes)]
        frame = np.hstack(und)
        if a.rectify:
            for y in range(0, frame.shape[0], 40):
                cv2.line(frame, (0, y), (frame.shape[1], y), (0, 255, 0), 1)
        if a.compare:
            frame = np.vstack([f, frame])
        if out is None:
            out = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*'MJPG'), fps, frame.shape[1::-1])
        out.write(frame)
        n += 1
    if out is not None:
        out.release()
    print(f'wrote {n} frames to {a.output}' + (' (rectified)' if a.rectify else f' (undistorted, alpha {a.alpha})'))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m shinai', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('track')
    t.add_argument('--source', default='sbs:auto', help='sbs:auto (the 3D USB Camera, found by USB id) | sbs:N | sbs:VID:PID | dual:A,B | mono:N | video:PATH[,sbs] | images:LGLOB[,RGLOB] | sim (simulated demo)')
    t.add_argument('--size', default='3200x1200', help='capture size (whole SBS frame for sbs)')
    t.add_argument('--fps', type=int, default=60, help='requested camera fps (the 3D USB camera does 60 at 3200x1200)')
    t.add_argument('--swap', action='store_true', help='swap left/right eyes')
    t.add_argument('--calib', default=os.path.join(ROOT, 'calibration', 'stereo.json'))
    t.add_argument('--model', default=DEFAULT_CONFIG)
    t.add_argument('--world', default='auto', help="auto (upright camera frame until a calibration rig is found, then lock to it) | camera (upright camera frame) | camera_raw (OpenCV axes, y down) | path/to/world.json")
    t.add_argument('--place', help="x,y,z,yaw_deg: pose of this camera's upright frame in a shared world (metres, "
                   "degrees about z). For head-mounted FPV cameras with --world camera, e.g. fencer 2 at 0,2.5,1.5,180")
    t.add_argument('--only', help='send only these swords (comma list), e.g. each FPV camera sends just its own sword')
    t.add_argument('--world-file', default=os.path.join(ROOT, 'calibration', 'world.json'))
    t.add_argument('--relocate', action='store_true', help='ignore the saved world.json and find the rig again')
    t.add_argument('--q', type=float, default=200.0, help='Kalman acceleration noise (m^2/s^3): higher follows fast cuts, lower = smoother velocity')
    t.add_argument('--max-err-px', type=float, default=4.0)
    t.add_argument('--undistort', type=float, nargs='?', const=0.0, default=None, metavar='ALPHA',
                   help='show/record the camera view with the lens distortion straightened (--show / --web / --record); '
                        'detection stays on the raw images. ALPHA 0 = crop to valid pixels (default), 1 = keep the whole view')
    t.add_argument('--undistort-detect', action='store_true',
                   help='with --undistort: also detect tags on the straightened images (experimental; decoded fewer tags in tests)')
    t.add_argument('--no-kalman', action='store_true',
                   help='toggle OFF the Kalman fusion: raw per-frame ArUco poses, velocity by frame differencing')
    t.add_argument('--rigid', action='store_true', help='rigid-body Kalman filter: ONE filter for the whole sword '
                   '(position, orientation, velocity, angular velocity; length exact) instead of two point filters')
    t.add_argument('--sim-fallback', action='store_true', help='simulated demo (shinai/sim.py: the sword cycling '
                   'through the guards, rendered with the calibration) whenever the camera is off or missing; '
                   '--source sim = simulation only. Messages carry head.flags.sim')
    t.add_argument('--sim-sword', help='sword the simulation animates (default: the first in swords.json)')
    t.add_argument('--opencl', action='store_true', help='hardware acceleration: ArUco detection through OpenCV '
                   'OpenCL (T-API) on the GPU; needs an OpenCL runtime (also switchable in the web UI)')
    t.add_argument('--roi', action='store_true', help='re-detect undecoded cubes in an upscaled crop around their '
                   'predicted position (small / far-away tags)')
    t.add_argument('--texture', action='store_true', help='undecoded cubes found by their black/white tag texture near '
                   'the prediction -> weak single-eye bearing updates (needs --rigid; experimental)')
    t.add_argument('--blur', action='store_true', help='motion blur across the shaft -> velocity measurement (needs --rigid)')
    t.add_argument('--exposure-ms', type=float, help='camera exposure time for --blur (default: learnt from tracked frames)')
    t.add_argument('--fixed-noise', action='store_true', help='per-mode fixed measurement noise instead of the '
                   'detection-based covariance (distance, reprojection error, tag count, stereo/mono; along the line of sight)')
    t.add_argument('--shaft-lines', action='store_true',
                   help='toggle ON shaft/blade line matching (RANSAC around the predicted shaft) to continue tracks '
                        'sideways when the tags are blurred or too small (needs the Kalman filter)')
    t.add_argument('--no-contours', action='store_true',
                   help='do not continue tracks from undecoded tag outlines (contour tracking is on by default)')
    t.add_argument('--udp', default='127.0.0.1:5005',
                   help="host:port[,host:port...] for the JSON pose stream, e.g. 127.0.0.1:5005,127.0.0.1:5006 for the MuJoCo "
                        "viewer AND the ROS 2 bridge ('' = off)")
    t.add_argument('--no-points', action='store_true', help='do not compute/send the per-frame tag-corner points datagram')
    t.add_argument('--ros2', action='store_true', help='publish to ROS 2 directly from this process (needs rclpy: source /opt/ros/<distro>/setup.bash)')
    t.add_argument('--ros2-cloud', type=int, default=0, metavar='N', help='with --ros2: dense stereo point cloud on /shinai/cloud every N frames')
    t.add_argument('--ros2-world-frame', default='world', help='ROS fixed frame name')
    t.add_argument('--my-sword', help='with --ros2: which sword is /shinai/my_sword (the other is /shinai/their_sword); default from swords.json roles')
    t.add_argument('--web', type=int, help='serve the web UI on this port')
    t.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    t.add_argument('--csv', help='record the stream to this CSV from the start')
    t.add_argument('--label', default='', help='label column for --csv')
    t.add_argument('--show', action='store_true', help='OpenCV window with the annotated camera view')
    t.add_argument('--print', action='store_true', help='print poses twice a second')
    t.add_argument('--max-frames', type=int)
    t.add_argument('--record', nargs='?', const='', default=None, metavar='DIR',
                   help='record every feed: raw.avi + combined.avi (annotated camera + MuJoCo render with axes) + stream.jsonl '
                        '(default dir recordings/session_<time>/)')
    t.add_argument('--record-fps', type=float, default=30.0, help='frame rate written into the recorded videos')
    t.add_argument('--record-no-raw', action='store_true', help='skip raw.avi (smaller, but the session cannot be re-tracked)')
    e = sub.add_parser('export-model')
    e.add_argument('--model', default=DEFAULT_CONFIG)
    e.add_argument('--out', default=os.path.join(ROOT, 'cpp', 'config', 'model.yaml'))
    u = sub.add_parser('undistort', help='straighten (or rectify) a recorded side-by-side video with the calibration')
    u.add_argument('input', help='side-by-side video (e.g. recordings/<take>/video.avi or raw.avi)')
    u.add_argument('output', help='output .avi (MJPG)')
    u.add_argument('--calib', default=os.path.join(ROOT, 'calibration', 'stereo.json'))
    u.add_argument('--alpha', type=float, default=0.0, help='0 = crop to valid pixels, 1 = keep all pixels')
    u.add_argument('--rectify', action='store_true', help='rectified pair (rows aligned between eyes) with guide lines')
    u.add_argument('--compare', action='store_true', help='stack the original above the straightened frame')
    u.add_argument('--max-frames', type=int)
    p = sub.add_parser('print-model')
    p.add_argument('--model', default=DEFAULT_CONFIG)
    a = ap.parse_args(argv)
    if a.cmd == 'track':
        cmd_track(a)
    elif a.cmd == 'export-model':
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        export_yaml(Model(a.model), a.out)
        print(f'wrote {a.out}')
    elif a.cmd == 'undistort':
        cmd_undistort(a)
    elif a.cmd == 'print-model':
        m = Model(a.model)
        for b in m.bodies():
            print(f'== {b.name} ({len(b.ids)} tags)')
            for i in sorted(b.ids):
                print(f'  {i:3d}  ' + '  '.join(f'({x * 1000:7.2f},{y * 1000:7.2f},{z * 1000:7.2f})' for x, y, z in b.corners[i]))


if __name__ == '__main__':
    main()
