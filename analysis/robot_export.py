#!/usr/bin/env python3
"""Export the RL-SwordNet arm (external/RL-SwordNet, a git submodule) for the play page's robot opponent (prompt 298).

    python analysis/robot_export.py [--robot external/RL-SwordNet/robot.xml] [--out data/game/robot] [--length 1.3]
                                    [--cell 0.004]        (tools venv: needs mujoco)

Reads the MuJoCo model (the compiled one: frames resolved, meshes recentred) and writes:
  robot_model.json  the kinematic tree (bodies: parent, pos, quat; hinge joints: axis, pos; MuJoCo z-up frame),
                    the sword mount at the end effector (RL-SwordNet config/assembly.json: mount + fixture: the grip
                    point and the blade axis in the end-effector frame), the measured outstretched length and the
                    scale that makes it --length metres, and per body the mesh draw groups (colour, byte ranges);
  robot_meshes.bin  Float32 vertex positions + Uint32 indices of every draw group (body frame, metres, unscaled).
The CAD meshes (59 MB of STL) are merged per body and colour and thinned by vertex clustering on a --cell grid.
Outstretched length = the largest distance from the J1 axis point to the sword grip point over random joint angles
(the model has no joint limits).
"""
import argparse
import json
import os
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# RL-SwordNet config/assembly.json (branch a2): the sword mount on end_effector_block
MOUNT_CENTER_EE = [0.02500000011193873, -0.010912236659784129, 0.022492891460853467]
QUAT_EE_FROM_MOUNT = [0.9746003847718205, 0.22395108841579522, -1.1966535252428095e-08, -2.749761477854017e-09]   # wxyz
GRIP_CENTER_MOUNT = [0.022, 0, 0.04]
QUAT_MOUNT_FROM_SWORD = [0.7071067811865476, 0, 0.7071067811865476, 0]                                             # wxyz


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def cluster(V, F, cell):
    """Vertex-clustering simplification: snap to a grid, merge, drop collapsed triangles."""
    key = np.floor(V / cell).astype(np.int64)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    Vn = np.zeros((counts.size, 3)); np.add.at(Vn, inv, V); Vn /= counts[:, None]
    Fn = inv[F]
    ok = (Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])
    Fn = np.unique(np.sort(Fn[ok], axis=1), axis=0, return_index=True)[1]
    Fn = inv[F][ok][Fn]
    return Vn.astype(np.float32), Fn.astype(np.uint32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--robot', default=os.path.join(ROOT, 'external', 'RL-SwordNet', 'robot.xml'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'game', 'robot'))
    ap.add_argument('--length', type=float, default=1.3, help='outstretched length to scale to (m)')
    ap.add_argument('--cell', type=float, default=0.004, help='mesh simplification grid (m)')
    a = ap.parse_args()
    import mujoco
    m = mujoco.MjModel.from_xml_path(a.robot)
    d = mujoco.MjData(m)
    os.makedirs(a.out, exist_ok=True)

    # ---- kinematics
    bodies = []
    for b in range(1, m.nbody):
        j = [k for k in range(m.njnt) if m.jnt_bodyid[k] == b]
        bodies.append({'id': b, 'name': mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b), 'parent': int(m.body_parentid[b]),
                       'pos': m.body_pos[b].tolist(), 'quat': m.body_quat[b].tolist(),
                       'joint': None if not j else {'name': mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j[0]),
                                                    'axis': m.jnt_axis[j[0]].tolist(), 'pos': m.jnt_pos[j[0]].tolist(),
                                                    'qpos_adr': int(m.jnt_qposadr[j[0]])}})
    ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'end_effector_block')
    # the grip point and the blade axis in the end-effector frame
    R_em = qmat(QUAT_EE_FROM_MOUNT); R_ms = qmat(QUAT_MOUNT_FROM_SWORD)
    grip_ee = np.array(MOUNT_CENTER_EE) + R_em @ np.array(GRIP_CENTER_MOUNT)
    axis_ee = R_em @ R_ms @ np.array([0, 0, 1.0])

    # ---- outstretched length: max |J1 point - grip| over random joint angles
    j1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'J1')
    rng = np.random.default_rng(0)
    best = 0.0
    for _ in range(20000):
        d.qpos[:] = rng.uniform(-np.pi, np.pi, m.nq)
        mujoco.mj_kinematics(m, d)
        p1 = d.xanchor[j1]
        g = d.xpos[ee] + d.xmat[ee].reshape(3, 3) @ grip_ee
        best = max(best, float(np.linalg.norm(g - p1)))
    d.qpos[:] = 0; mujoco.mj_kinematics(m, d)
    j0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'J0')
    j0_world = (d.xmat[m.jnt_bodyid[j0]].reshape(3, 3) @ m.jnt_axis[j0]).tolist()
    scale = a.length / best

    # ---- meshes: per body and colour, in the body frame
    groups = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid, b = m.geom_dataid[g], int(m.geom_bodyid[g])
        va, vn, fa, fn = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
        V = m.mesh_vert[va:va + vn] @ qmat(m.geom_quat[g]).T + m.geom_pos[g]
        F = m.mesh_face[fa:fa + fn]
        col = tuple(np.round(m.geom_rgba[g], 3).tolist())
        G = groups.setdefault((b, col), {'V': [], 'F': [], 'n': 0})
        G['V'].append(V); G['F'].append(F + G['n']); G['n'] += vn
    blob, draw, tris_in, tris_out = bytearray(), {}, 0, 0
    for (b, col), G in groups.items():
        V, F = np.concatenate(G['V']), np.concatenate(G['F'])
        tris_in += len(F)
        Vs, Fs = cluster(V, F, a.cell)
        tris_out += len(Fs)
        if not len(Fs):
            continue
        off = len(blob); blob += Vs.tobytes(); voff = off
        ioff = len(blob); blob += Fs.tobytes()
        draw.setdefault(str(b), []).append({'rgba': list(col), 'pos_off': voff, 'pos_n': int(Vs.size), 'idx_off': ioff, 'idx_n': int(Fs.size)})
    open(os.path.join(a.out, 'robot_meshes.bin'), 'wb').write(bytes(blob))
    model = {'source': os.path.relpath(a.robot, ROOT), 'frame': 'MuJoCo (z up, metres, unscaled CAD)', 'bodies': bodies,
             'end_effector': {'body': ee, 'grip_point': grip_ee.tolist(), 'blade_axis': axis_ee.tolist(),
                              'note': 'RL-SwordNet config/assembly.json mount + fixture (grip centre, sword along +z of the sword frame)'},
             'outstretched_m': round(best, 4), 'target_length_m': a.length, 'scale': scale,
             'j0_axis_world_at_zero': j0_world, 'draw': draw, 'triangles': {'cad': int(tris_in), 'exported': int(tris_out)}}
    json.dump(model, open(os.path.join(a.out, 'robot_model.json'), 'w'), indent=1)
    print(f"bodies {len(bodies)}, outstretched {best:.3f} m -> scale {scale:.4f} for {a.length} m; J0 axis at zero {np.round(j0_world, 3).tolist()}; "
          f"triangles {tris_in} -> {tris_out}; meshes {len(blob) / 1e6:.1f} MB")


if __name__ == '__main__':
    main()
