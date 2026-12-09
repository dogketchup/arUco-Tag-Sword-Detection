"""Sword / rig geometry: every tracked rigid body is a dict {tag id: 4x3 corner array (metres)}.

Bodies built here:
  <sword>/base   the forte cube (4 MeshCalibrate plates, 16 tags)   frame = sword frame
  <sword>/tip    the tip cube (4 side tags + optional cap)          frame = tip-cube frame, axes nominally = sword axes
  <rig name>     a MeshCalibrate calibration rig (world frame)      frame = rig frame
Corner order is OpenCV's: TL, TR, BR, BL as printed.
"""
import csv
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, 'config', 'swords.json')


class Body:
    def __init__(self, name, corners, kind='rigid'):
        self.name = name
        self.kind = kind
        self.corners = {int(k): np.asarray(v, float).reshape(4, 3) for k, v in corners.items()}
        self.ids = set(self.corners)

    def points(self, ids):
        return np.concatenate([self.corners[i] for i in ids])

    def tag_size(self, tid):
        c = self.corners[tid]
        return float(np.linalg.norm(c[1] - c[0]))


def _rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def load_plate(path, face_mm=None):
    """Tags of one MeshCalibrate plate in its own plate frame (mm): {id: 4x2 (x, y) TL,TR,BR,BL}, face size S.
    `path` = a plate folder (uses rig*.json, else calibration_rig_config*.csv), or a file."""
    files = [path]
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, 'rig*.json'))) or sorted(glob.glob(os.path.join(path, '*.csv')))
        if not files:
            raise FileNotFoundError(f'no rig*.json or *.csv in {path}')
    f = files[0]
    tags = {}
    if f.endswith('.json'):
        with open(f) as fh:
            d = json.load(fh)
        S = d.get('print', {}).get('face_mm', face_mm)
        for t in d['tags']:
            tags[int(t['id'])] = np.asarray(t['corners'], float)[:, :2]       # floor plane: z = 0
    else:   # legacy CSV: centres + size only; a plate's floor has u=+x, v=-y, so TL = (cx-h, cy+h)
        S = face_mm
        with open(f, newline='', encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                cx, cy, h = float(r['center_x_mm']), float(r['center_y_mm']), float(r['size_mm']) / 2
                tags[int(r['tag_id'])] = np.array([[cx - h, cy + h], [cx + h, cy + h], [cx + h, cy - h], [cx - h, cy - h]])
    if S is None:
        raise ValueError(f'{f}: plate face size unknown (no rig.json print.face_mm): set plate_face_mm in swords.json')
    return tags, float(S), f


def _plate_corners(tags2d, S, center, normal, up, roll_deg=0.0):
    """Mount a plate with its marker face centred at `center` (mm), facing `normal`, printed-up along `up`."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.asarray(up, float) / np.linalg.norm(up)
    if roll_deg:
        # rotate the printed-up direction about the face normal (right-hand rule)
        a = math.radians(roll_deg)
        u = u * math.cos(a) + np.cross(n, u) * math.sin(a) + n * (n @ u) * (1 - math.cos(a))
    r = np.cross(u, n)                       # printed-right, seen from outside the face
    return {i: np.array([np.asarray(center) + (x - S / 2) * r + (y - S / 2) * u for x, y in c])
            for i, c in tags2d.items()}


def _cube_corners(cube, base_dir):
    corners, sources = {}, {}

    def plate(face):
        p = face['plate'] if os.path.isabs(face['plate']) else os.path.normpath(os.path.join(base_dir, face['plate']))
        tags, S, f = load_plate(p, cube.get('plate_face_mm'))
        for i in tags:
            sources[i] = os.path.relpath(f, base_dir)
        return tags, S

    # (prompt 257) tags measured straight in the cube frame (calibration/auto_sword.py: one tag per face, no plate files)
    for i, c in cube.get('tag_corners_mm', {}).items():
        corners[int(i)] = np.asarray(c, float).reshape(4, 3)
        sources[int(i)] = cube.get('measured_from', 'tag_corners_mm')
    for k, face in enumerate(cube.get('faces', [])):
        tags, S = plate(face)
        if 'T_cube_plate_mm' in face:      # MEASURED (capture/solve_cube.py): plate frame (mm) -> cube frame (mm)
            T = np.asarray(face['T_cube_plate_mm'], float)
            corners.update({i: (T[:3, :3] @ np.c_[c, np.zeros(4)].T).T + T[:3, 3] for i, c in tags.items()})
            continue
        n = _rot_z(90.0 * k) @ np.array([0, 1.0, 0])        # +y, -x, -y, +x
        corners.update(_plate_corners(tags, S, n * face.get('offset_mm', cube['face_offset_mm']), n, [0, 0, 1],
                                      face.get('roll_deg', 0.0)))
    cap = cube.get('cap')
    if cap:
        tags, S = plate(cap)
        corners.update(_plate_corners(tags, S, [0, 0, cap.get('offset_mm', cube['face_offset_mm'])], [0, 0, 1], [0, 1, 0],
                                      cap.get('roll_deg', 0.0)))
    return corners, sources


class Sword:
    def __init__(self, cfg, base_dir):
        self.name = cfg['name']
        self.side = cfg.get('side', '')
        self.length = cfg['length_mm'] / 1000.0
        self.handle = cfg.get('handle_mm', 250) / 1000.0
        # the hilt is never closer to the camera than this (tracker: a tip-only mirror pose that puts it nearer is
        # dropped); 0.40 m for a full sword on a room camera, less for a short one held near a desk webcam (prompt 257)
        self.min_hilt_depth = cfg.get('min_hilt_depth_mm', 400) / 1000.0
        mm = lambda d: {k: v / 1000.0 for k, v in d.items()}   # noqa: E731
        bc, self.tag_files = _cube_corners(cfg['base'], base_dir)
        tc, tf = _cube_corners(cfg['tip'], base_dir)
        self.tag_files.update(tf)
        self.base = Body(f'{self.name}/base', mm(bc))
        self.tip = Body(f'{self.name}/tip', mm(tc))
        self.base_cube = (cfg['base']['face_offset_mm'] * 2) / 1000.0
        self.tip_cube = (cfg['tip']['face_offset_mm'] * 2) / 1000.0
        # point 2 in the base (sword) frame, used when the tip cube is not seen
        # pose of the tip cube in the sword (= base cube) frame. Default: straight along +z by length_mm, same
        # orientation. calibration/measure_sword.py measures the real one (length, sideways offset, twist).
        self.T_base_tip = np.eye(4)
        self.T_base_tip[2, 3] = self.length
        self.tip_mount_measured = 'T_base_tip_mm' in cfg      # else the tip cube's twist is unknown
        if 'T_base_tip_mm' in cfg:
            T = np.asarray(cfg['T_base_tip_mm'], float)
            self.T_base_tip = T.copy()
            self.T_base_tip[:3, 3] /= 1000.0
            self.length = float(np.linalg.norm(self.T_base_tip[:3, 3]))
        self.tip_in_base = self.T_base_tip[:3, 3].copy()
        self.spine_id = min(self.base.ids)

    def to_dict(self):
        return {'name': self.name, 'side': self.side, 'length_m': self.length, 'handle_m': self.handle,
                'base_cube_m': self.base_cube, 'tip_cube_m': self.tip_cube,
                'base_tags': {k: v.tolist() for k, v in self.base.corners.items()},
                'tip_tags': {k: v.tolist() for k, v in self.tip.corners.items()}}


def load_rig_body(path, name=None):
    with open(path) as fh:
        d = json.load(fh)
    return Body(name or d.get('name', 'rig'),
                {t['id']: np.asarray(t['corners'], float) / 1000.0 for t in d['tags'] if t.get('corners')},
                kind='world')


class Model:
    def __init__(self, path=DEFAULT_CONFIG):
        with open(path) as fh:
            cfg = json.load(fh)
        self.path = path
        self.dictionary = cfg.get('dictionary', 'DICT_ARUCO_ORIGINAL')
        self.swords = [Sword(s, os.path.dirname(os.path.abspath(path))) for s in cfg['swords']]
        names = [s.name for s in self.swords]
        roles = {k: v for k, v in cfg.get('roles', {}).items() if not k.startswith('_')}
        if not roles and len(names) >= 2:
            roles = {'my_sword': names[0], 'their_sword': names[1]}
        self.roles = roles                     # role name -> sword name (e.g. my_sword -> sword_1)
        self.rigs = []
        for r in cfg.get('world_rigs', []):
            p = r['rig_json'] if os.path.isabs(r['rig_json']) else os.path.join(os.path.dirname(path), r['rig_json'])
            if os.path.exists(p):
                self.rigs.append(load_rig_body(p, r['name']))
        seen = {}
        for b in self.bodies():
            for i in b.ids:
                if i in seen:
                    raise ValueError(f'tag {i} is on both {seen[i]} and {b.name}')
                seen[i] = b.name

    def bodies(self):
        for s in self.swords:
            yield s.base
            yield s.tip
        yield from self.rigs

    def to_dict(self):
        return {'dictionary': self.dictionary, 'swords': [s.to_dict() for s in self.swords],
                'rigs': [{'name': r.name, 'tags': {k: v.tolist() for k, v in r.corners.items()}} for r in self.rigs]}


def export_yaml(model, path):
    """Flat model for the C++ tracker (OpenCV FileStorage)."""
    import cv2
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
    fs.write('dictionary', model.dictionary)
    fs.startWriteStruct('swords', cv2.FILE_NODE_SEQ)
    for s in model.swords:
        fs.startWriteStruct('', cv2.FILE_NODE_MAP)
        fs.write('name', s.name)
        fs.write('side', s.side)
        fs.write('length', s.length)
        for key, body in (('base', s.base), ('tip', s.tip)):
            ids = sorted(body.ids)
            fs.write(key + '_ids', np.array(ids, np.int32).reshape(-1, 1))
            fs.write(key + '_corners', body.points(ids).astype(np.float64))
        fs.endWriteStruct()
    fs.endWriteStruct()
    fs.startWriteStruct('rigs', cv2.FILE_NODE_SEQ)
    for r in model.rigs:
        fs.startWriteStruct('', cv2.FILE_NODE_MAP)
        fs.write('name', r.name)
        ids = sorted(r.ids)
        fs.write('ids', np.array(ids, np.int32).reshape(-1, 1))
        fs.write('corners', r.points(ids).astype(np.float64))
        fs.endWriteStruct()
    fs.endWriteStruct()
    fs.release()
