"""python -m shinai <command>

  track         run the pipeline: camera -> tags -> pose -> Kalman -> stream (UDP / web / CSV / callback)
  export-model  write the flat sword/rig model YAML used by the C++ tracker
  print-model   print every tag's corner coordinates in its body frame

Examples
  python -m shinai track --source sbs:2 --size 3200x1200 --calib calibration/stereo.json --world auto --show
  python -m shinai track --source sbs:2 --size 3200x1200 --web 8080 --udp 127.0.0.1:5005
  python -m shinai track --source mono:0 --calib calibration/webcam.json      # mono webcam (calibrate.py output)
"""
import argparse
import os
import sys
import time

from .camera import Calibration, Source
from .model import DEFAULT_CONFIG, Model, export_yaml
from .recording import CsvRecorder
from .stream import UdpSender
from .tracker import Tracker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cmd_track(a):
    model = Model(a.model)
    cal = Calibration(a.calib)
    if a.source.startswith('mono') and cal.stereo:
        sys.exit('mono source with a stereo calibration: pass the single camera calibration.json from calibrate.py')
    src = Source(a.source, a.size, a.fps, a.swap)
    world = a.world
    if world == 'auto' and os.path.exists(a.world_file) and not a.relocate:
        world = a.world_file
        print(f'[world] using saved {a.world_file} (pass --relocate to search the rig again)')
    tracker = Tracker(model, cal, world=world, world_save=a.world_file, q=a.q, max_err_px=a.max_err_px)
    print(f'calibration: {cal.summary()}  |  swords: {", ".join(s.name for s in model.swords)}  |  '
          f'world: {tracker.world.name}{" (searching for a rig)" if not tracker.world.locked else ""}')

    callbacks = []
    if a.udp:
        host, _, port = a.udp.rpartition(':')
        callbacks.append(UdpSender(host or '127.0.0.1', int(port)))
        print(f'UDP stream -> {host or "127.0.0.1"}:{port}')
    csvrec = None
    if a.csv:
        csvrec = CsvRecorder(os.path.dirname(a.csv) or '.')
        csvrec.start(a.label, a.csv)
        callbacks.append(csvrec.write)
    frame_hook = None
    if a.web:
        from .web.server import WebApp
        app = WebApp(tracker, model, port=a.web, data_dir=a.data_dir)
        app.start()
        callbacks.append(app.on_poses)
        frame_hook = app.on_frame
        print(f'web UI: http://localhost:{a.web}/   tutorial: http://localhost:{a.web}/tutorial')
    last_print = [0.0]

    def callback(msgs):
        for cb in callbacks:
            cb(msgs)
        if a.print and time.time() - last_print[0] > 0.5:
            last_print[0] = time.time()
            for m in msgs:
                h = m['head']
                print(f"{h['sword']:8s} {h['source']:9s} tags={h['n_tags']:2d} valid={int(h['valid'])} "
                      f"p1={m['p1']} p2={m['p2']} |v2|={sum(v * v for v in m['v2']) ** 0.5:.2f} m/s  ({tracker.fps:.1f} fps)")

    try:
        n = tracker.run(src, callback=callback, frame_hook=frame_hook, max_frames=a.max_frames, show=a.show)
    except KeyboardInterrupt:
        n = tracker.frame
    if csvrec:
        path, rows = csvrec.stop()
        print(f'wrote {rows} rows to {path}')
    print(f'{n} frames')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m shinai', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('track')
    t.add_argument('--source', default='sbs:2', help='sbs:N | dual:A,B | mono:N | video:PATH[,sbs] | images:LGLOB[,RGLOB]')
    t.add_argument('--size', default='3200x1200', help='capture size (whole SBS frame for sbs)')
    t.add_argument('--fps', type=int, default=60, help='requested camera fps (the 3D USB camera does 60 at 3200x1200)')
    t.add_argument('--swap', action='store_true', help='swap left/right eyes')
    t.add_argument('--calib', default=os.path.join(ROOT, 'calibration', 'stereo.json'))
    t.add_argument('--model', default=DEFAULT_CONFIG)
    t.add_argument('--world', default='auto', help="auto (find a calibration rig, then lock) | camera | path/to/world.json")
    t.add_argument('--world-file', default=os.path.join(ROOT, 'calibration', 'world.json'))
    t.add_argument('--relocate', action='store_true', help='ignore the saved world.json and find the rig again')
    t.add_argument('--q', type=float, default=200.0, help='Kalman acceleration noise (m^2/s^3): higher follows fast cuts, lower = smoother velocity')
    t.add_argument('--max-err-px', type=float, default=4.0)
    t.add_argument('--udp', default='127.0.0.1:5005', help="host:port for the JSON pose stream ('' = off)")
    t.add_argument('--web', type=int, help='serve the web UI on this port')
    t.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    t.add_argument('--csv', help='record the stream to this CSV from the start')
    t.add_argument('--label', default='', help='label column for --csv')
    t.add_argument('--show', action='store_true', help='OpenCV window with the annotated camera view')
    t.add_argument('--print', action='store_true', help='print poses twice a second')
    t.add_argument('--max-frames', type=int)
    e = sub.add_parser('export-model')
    e.add_argument('--model', default=DEFAULT_CONFIG)
    e.add_argument('--out', default=os.path.join(ROOT, 'cpp', 'config', 'model.yaml'))
    p = sub.add_parser('print-model')
    p.add_argument('--model', default=DEFAULT_CONFIG)
    a = ap.parse_args(argv)
    if a.cmd == 'track':
        cmd_track(a)
    elif a.cmd == 'export-model':
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        export_yaml(Model(a.model), a.out)
        print(f'wrote {a.out}')
    elif a.cmd == 'print-model':
        m = Model(a.model)
        for b in m.bodies():
            print(f'== {b.name} ({len(b.ids)} tags)')
            for i in sorted(b.ids):
                print(f'  {i:3d}  ' + '  '.join(f'({x * 1000:7.2f},{y * 1000:7.2f},{z * 1000:7.2f})' for x, y, z in b.corners[i]))


if __name__ == '__main__':
    main()
