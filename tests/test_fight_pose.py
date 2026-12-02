"""analysis/fight_pose.py: picking the opponent, body-length depth, the arm chain; fight_keyframes.pose_body."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import fight_keyframes as fk  # noqa: E402
import fight_pose as fp  # noqa: E402


def _person(head=True, h=300, x0=300):
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    if not head:
        k[fp.HEAD_KP, 2] = 0.1
    return (0.9, np.array([x0, 100, x0 + 120, 100 + h]), k)


def test_the_opponent_is_the_largest_person_with_a_head():
    arms = _person(head=False, h=500)                      # the wearer's own arms: big, but no head
    far = _person(h=120)
    near = _person(h=300)
    assert fp.pick_opponent([arms, far, near]) is near
    assert fp.pick_opponent([arms]) is None


class _Cal:
    K = [np.array([[500.0, 0, 400], [0, 500.0, 300], [0, 0, 1]])]


def test_body_length_depth_takes_the_nearer_cue():
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[5, :2], k[6, :2] = (380, 200), (420, 200)            # shoulders 40 px: side-on -> 4.75 m (too far)
    k[11, :2], k[12, :2] = (385, 320), (415, 320)          # torso 120 px -> 2.0 m
    assert abs(fp.mono_depth(_Cal, k) - 500 * fp.TORSO_M / 120) < 1e-9
    k[11:13, 2] = 0.1                                      # no hips: the shoulder cue alone
    assert abs(fp.mono_depth(_Cal, k) - 500 * fp.SHOULDER_M / 40) < 1e-9


def test_a_joint_on_its_ray_keeps_the_bone_length_on_the_near_side():
    c = np.array([0.0, 0.0, 2.0])                           # shoulder 2 m in front of the camera
    ray = np.array([0.05, 0.0, 1.0])
    p = fp.on_ray_at_distance(ray, c, 0.3)
    assert abs(np.linalg.norm(p - c) - 0.3) < 1e-9 and p[2] < 2.0     # in front of the shoulder
    assert np.allclose(np.cross(p, ray), 0, atol=1e-12)               # on the ray
    far_ray = np.array([1.0, 0.0, 1.0])                               # cannot reach: the closest point on the ray
    q = fp.on_ray_at_distance(far_ray, c, 0.3)
    u = far_ray / np.linalg.norm(far_ray)
    assert np.allclose(q, u * (u @ c))


def test_pose_body_follows_the_keypoints_and_leaves_gaps_empty():
    t = np.arange(0, 1.0, 0.05)
    n = len(t)
    sh = np.tile([0.1, 2.0, -0.4], (n, 1))
    pose = {'t': t, 'mode': np.array(['mono'] * n), 'hands': sh + [0, -0.5, -0.2], 'head': sh + [0, 0, 0.25],
            'shoulders': sh, 'hips': sh + [0, 0, -0.5]}
    ts = np.array([0.5, 2.0])
    b = fk.pose_body(pose, ts)
    assert b[0]['source'] == 'pose' and np.allclose(b[0]['torso_top'], sh[0]) and np.allclose(b[0]['head'][2], -0.15)
    assert b[1] is None                                      # 1 s after the last keypoints: not invented
