"""ROS 2 output for the sword tracker (rclpy; tested with ROS 2 Jazzy).

Two ways to use it:
  1. Bridge (works with the Python OR the C++ tracker): listen to the UDP JSON stream and republish.
       tracker:  python -m shinai track --udp 127.0.0.1:5005,127.0.0.1:5006      (MuJoCo viewer + bridge)
       bridge:   source /opt/ros/jazzy/setup.bash && python3 -m shinai.ros2_bridge --port 5006
  2. In-process: python -m shinai track --ros2 [--ros2-cloud 3]   (also publishes the dense stereo cloud)

Published (fixed frame "world" = the calibration rig frame once located, else camera 1):
  TF                         world -> camera1, world -> <sword> (base cube, z = blade, y = spine), <sword> -> <sword>_tip
  /shinai/markers            visualization_msgs/MarkerArray   swords (cubes, shaft, handle, spine), velocity arrows,
                                                              labels, camera frustum
  /shinai/<sword>/pose       geometry_msgs/PoseStamped        base cube (point 1) with blade orientation
  /shinai/<sword>/tip        geometry_msgs/PointStamped       tip cube centre (point 2)
  /shinai/<sword>/velocity   geometry_msgs/TwistStamped       linear = v1 (point 1), m/s
  /shinai/<sword>/tip_velocity geometry_msgs/Vector3Stamped   v2 (point 2), m/s
  /shinai/<sword>/state      std_msgs/String                  the full stream message as JSON (head, p1, p2, v1, v2, role)
  /shinai/my_sword/*, /shinai/their_sword/*                   the same five topics again under the ROLE names
                                                              (default my_sword = sword_1, their_sword = sword_2;
                                                              swords.json "roles", or --my-sword sword_2 to swap)
  /shinai/tag_points         sensor_msgs/PointCloud2 (xyz+rgb) tag corners: cyan = triangulated from both eyes,
                                                              magenta = where the fitted pose puts them
  /shinai/cloud              sensor_msgs/PointCloud2 (xyz+rgb) dense stereo cloud (in-process mode, --ros2-cloud)
RViz: rviz2 -d ros2/shinai.rviz
"""
import argparse
import json
import math
import os
import sys

import numpy as np

_inited = False


def rclpy_init():
    global _inited
    import rclpy
    if not _inited:
        rclpy.init()
        _inited = True


def quat_from_R(R):
    """3x3 rotation -> (x, y, z, w)."""
    m = np.asarray(R, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    q[3] = (m[k, j] - m[j, k]) / s
    return tuple(q)


def sword_frame(p1, p2, spine):
    """Rotation with z along the blade (p1 -> p2) and y toward the spine."""
    z = np.asarray(p2, float) - np.asarray(p1, float)
    L = float(np.linalg.norm(z))
    z = z / L if L > 1e-6 else np.array([0, 0, 1.0])
    y = np.asarray(spine, float) - z * (np.asarray(spine, float) @ z)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.9 else np.array([0, 1.0, 0])
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], 1), L


class Ros2Publisher:
    COLORS = {'left': (0.88, 0.63, 0.0), 'right': (0.16, 0.44, 0.84)}

    def __init__(self, model, frame_world='world', node_name='shinai', node=None, my_sword=None):
        import rclpy
        from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped, Vector3Stamped
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String
        from tf2_ros import TransformBroadcaster
        from visualization_msgs.msg import MarkerArray
        self.rclpy = rclpy
        self.node = node or rclpy.create_node(node_name)
        self.model = model
        self.world = frame_world
        self.swords = {s.name: s for s in model.swords}
        self.tf = TransformBroadcaster(self.node)
        q = 10
        self.p_markers = self.node.create_publisher(MarkerArray, '/shinai/markers', q)
        self.p_points = self.node.create_publisher(PointCloud2, '/shinai/tag_points', q)
        self.p_cloud = self.node.create_publisher(PointCloud2, '/shinai/cloud', 2)
        # role names: my_sword / their_sword -> sword names
        self.roles = dict(getattr(model, 'roles', {}))
        names = [s.name for s in model.swords]
        if my_sword:
            if my_sword not in names:
                raise ValueError(f'--my-sword {my_sword}: not one of {names}')
            others = [n for n in names if n != my_sword]
            self.roles = {'my_sword': my_sword, **({'their_sword': others[0]} if others else {})}
        self.role_of = {v: k for k, v in self.roles.items()}

        def topics(prefix):
            return {'pose': self.node.create_publisher(PoseStamped, f'/shinai/{prefix}/pose', q),
                    'tip': self.node.create_publisher(PointStamped, f'/shinai/{prefix}/tip', q),
                    'vel': self.node.create_publisher(TwistStamped, f'/shinai/{prefix}/velocity', q),
                    'tipvel': self.node.create_publisher(Vector3Stamped, f'/shinai/{prefix}/tip_velocity', q),
                    'state': self.node.create_publisher(String, f'/shinai/{prefix}/state', q)}
        self.p = {}                       # sword name -> [publisher sets]: its own name + its role name
        for s in model.swords:
            self.p[s.name] = [topics(s.name)]
            if s.name in self.role_of:
                self.p[s.name].append(topics(self.role_of[s.name]))
        self.node.get_logger().info('roles: ' + ', '.join(f'/shinai/{r}/* = {n}' for r, n in self.roles.items()))
        self.T_world_cam1 = np.eye(4)
        self.count = 0

    # ---------------------------------------------------------------- helpers
    def _header(self, msg, frame):
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = frame
        return msg

    def _tf(self, parent, child, R, t):
        from geometry_msgs.msg import TransformStamped
        m = self._header(TransformStamped(), parent)
        m.child_frame_id = child
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = (float(v) for v in t)
        x, y, z, w = quat_from_R(R)
        m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = x, y, z, w
        return m

    def _marker(self, ns, mid, mtype, frame=None):
        from builtin_interfaces.msg import Duration
        from visualization_msgs.msg import Marker
        m = self._header(Marker(), frame or self.world)
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.lifetime = Duration(sec=0, nanosec=400_000_000)        # vanishes if the stream stops
        m.pose.orientation.w = 1.0
        return m

    @staticmethod
    def _set_pose(m, R, t):
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in t)
        x, y, z, w = quat_from_R(R)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = x, y, z, w

    @staticmethod
    def _color(m, rgb, a=1.0):
        m.color.r, m.color.g, m.color.b, m.color.a = float(rgb[0]), float(rgb[1]), float(rgb[2]), float(a)

    def make_cloud(self, P, C, frame=None):
        """N x 3 float points + N x 3 uint8 RGB -> sensor_msgs/PointCloud2 (x, y, z, rgb as packed float)."""
        from sensor_msgs.msg import PointCloud2, PointField
        P = np.asarray(P, np.float32).reshape(-1, 3)
        C = np.asarray(C, np.uint8).reshape(-1, 3)
        rgb = ((C[:, 0].astype(np.uint32) << 16) | (C[:, 1].astype(np.uint32) << 8) | C[:, 2].astype(np.uint32)).view(np.float32)
        data = np.zeros(len(P), dtype=[('x', np.float32), ('y', np.float32), ('z', np.float32), ('rgb', np.float32)])
        data['x'], data['y'], data['z'], data['rgb'] = P[:, 0], P[:, 1], P[:, 2], rgb
        m = self._header(PointCloud2(), frame or self.world)
        m.height, m.width = 1, len(P)
        m.fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1) for k, n in enumerate(('x', 'y', 'z', 'rgb'))]
        m.is_bigendian = False
        m.point_step, m.row_step = 16, 16 * len(P)
        m.is_dense = True
        m.data = data.tobytes()
        return m

    # ---------------------------------------------------------------- publishing
    def publish(self, msgs, points=None):
        from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped, Vector3Stamped
        from std_msgs.msg import String
        from visualization_msgs.msg import Marker, MarkerArray
        self.count += 1
        tfs, arr = [], MarkerArray()
        if points:
            self.T_world_cam1 = np.asarray(points['T_world_cam1'], float)
            self.publish_points(points)
        Tc = self.T_world_cam1
        tfs.append(self._tf(self.world, 'camera1', Tc[:3, :3], Tc[:3, 3]))
        # camera frustum (OpenCV camera: z forward, x right, y down), 15 cm deep
        fr = self._marker('camera', 0, Marker.LINE_LIST, 'camera1')
        fr.scale.x = 0.004
        self._color(fr, (0.9, 0.9, 0.9))
        from geometry_msgs.msg import Point
        d, w, h = 0.15, 0.09, 0.07
        corners = [(-w, -h, d), (w, -h, d), (w, h, d), (-w, h, d)]
        for c in corners:
            fr.points += [Point(x=0.0, y=0.0, z=0.0), Point(x=c[0], y=c[1], z=c[2])]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            fr.points += [Point(x=a[0], y=a[1], z=a[2]), Point(x=b[0], y=b[1], z=b[2])]
        arr.markers.append(fr)

        for msg in msgs:
            if msg.get('type') == 'points' or 'head' not in msg:
                continue
            h = msg['head']
            name = h['sword']
            s = self.swords.get(name)
            if s is None:
                continue
            pubs = self.p[name]
            state = String(data=json.dumps({**msg, 'role': self.role_of.get(name, '')}))
            for pub in pubs:
                pub['state'].publish(state)
            if not h.get('valid'):
                continue
            p1, p2, v1, v2 = (np.asarray(msg[k], float) for k in ('p1', 'p2', 'v1', 'v2'))
            R, L = sword_frame(p1, p2, h.get('spine', [0, 1, 0]))
            tfs.append(self._tf(self.world, name, R, p1))
            tfs.append(self._tf(name, f'{name}_tip', np.eye(3), [0, 0, L]))
            ps = self._header(PoseStamped(), self.world)
            self._set_pose(ps, R, p1)
            pt = self._header(PointStamped(), self.world)
            pt.point.x, pt.point.y, pt.point.z = (float(v) for v in p2)
            tw = self._header(TwistStamped(), self.world)
            tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z = (float(v) for v in v1)
            vv = self._header(Vector3Stamped(), self.world)
            vv.vector.x, vv.vector.y, vv.vector.z = (float(v) for v in v2)
            for pub in pubs:
                pub['pose'].publish(ps)
                pub['tip'].publish(pt)
                pub['vel'].publish(tw)
                pub['tipvel'].publish(vv)
            col = self.COLORS.get(s.side, (0.8, 0.8, 0.8))
            a, b = s.base_cube / 2, s.tip_cube / 2
            m = self._marker(name, 0, Marker.CUBE)                     # base cube
            self._set_pose(m, R, p1)
            m.scale.x = m.scale.y = m.scale.z = float(s.base_cube)
            self._color(m, (0.08, 0.08, 0.08))
            arr.markers.append(m)
            m = self._marker(name, 1, Marker.CUBE)                     # tip cube
            self._set_pose(m, R, p2)
            m.scale.x = m.scale.y = m.scale.z = float(s.tip_cube)
            self._color(m, (0.08, 0.08, 0.08))
            arr.markers.append(m)
            shaft = max(L - a - b, 0.01)
            m = self._marker(name, 2, Marker.CYLINDER)                 # bamboo shaft
            self._set_pose(m, R, p1 + R[:, 2] * (a + shaft / 2))
            m.scale.x = m.scale.y = 0.03
            m.scale.z = float(shaft)
            self._color(m, (0.85, 0.71, 0.42))
            arr.markers.append(m)
            m = self._marker(name, 3, Marker.CYLINDER)                 # handle
            self._set_pose(m, R, p1 - R[:, 2] * (a + s.handle / 2))
            m.scale.x = m.scale.y = 0.032
            m.scale.z = float(s.handle)
            self._color(m, (0.95, 0.95, 0.95))
            arr.markers.append(m)
            m = self._marker(name, 4, Marker.CUBE)                     # spine stripe (+y side) in the side colour
            self._set_pose(m, R, p1 + R[:, 2] * (a + shaft / 2) + R[:, 1] * 0.017)
            m.scale.x, m.scale.y, m.scale.z = 0.008, 0.004, float(shaft)
            self._color(m, col)
            arr.markers.append(m)
            for mid, p, v in ((5, p1, v1), (6, p2, v2)):               # velocity arrows (0.1 s of motion)
                m = self._marker(name, mid, Marker.ARROW)
                m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])),
                            Point(x=float(p[0] + 0.1 * v[0]), y=float(p[1] + 0.1 * v[1]), z=float(p[2] + 0.1 * v[2]))]
                m.scale.x, m.scale.y, m.scale.z = 0.012, 0.025, 0.03
                self._color(m, (1.0, 0.35, 0.3))
                arr.markers.append(m)
            m = self._marker(name, 7, Marker.TEXT_VIEW_FACING)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(p1[0]), float(p1[1]), float(p1[2] + 0.12)
            m.scale.z = 0.05
            role = self.role_of.get(name, '')
            m.text = f"{name}{' = ' + role if role else ''} ({h['source']}) |v2| {np.linalg.norm(v2):.1f} m/s"
            self._color(m, col)
            arr.markers.append(m)
        self.tf.sendTransform(tfs)
        self.p_markers.publish(arr)

    def publish_points(self, points):
        P, C = [], []
        for key, rgb in (('stereo', (0, 230, 255)), ('fitted', (255, 0, 200))):
            for tag in points.get(key, []):
                for p in tag['xyz']:
                    P.append(p)
                    C.append(rgb)
        self.p_points.publish(self.make_cloud(np.array(P, np.float32).reshape(-1, 3), np.array(C, np.uint8).reshape(-1, 3)))

    def publish_cloud(self, P, C, t=None):
        self.p_cloud.publish(self.make_cloud(P, C))


def main(argv=None):
    ap = argparse.ArgumentParser(description='UDP sword stream -> ROS 2 (TF, markers, poses, point clouds)')
    ap.add_argument('--port', type=int, default=5006, help='UDP port to listen on (tracker: --udp ...,127.0.0.1:5006)')
    ap.add_argument('--model', help='swords.json (default: shinai/config/swords.json)')
    ap.add_argument('--world-frame', default='world')
    ap.add_argument('--my-sword', help='which sword is /shinai/my_sword (the other is /shinai/their_sword); default from swords.json roles')
    a, ros_args = ap.parse_known_args(argv)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    from shinai.model import DEFAULT_CONFIG, Model
    from shinai.stream import UdpReceiver
    import rclpy
    rclpy.init(args=ros_args)
    pub = Ros2Publisher(Model(a.model or DEFAULT_CONFIG), frame_world=a.world_frame, node_name='shinai_bridge', my_sword=a.my_sword)
    rx = UdpReceiver(a.port)
    state = {'swords': {}, 'points': None, 'frame': None, 'n': 0}

    def poll():
        for m in rx.poll():
            if m.get('type') == 'points':
                state['points'] = m
                continue
            if 'head' not in m:
                continue
            f = m['head'].get('frame')
            if state['frame'] is not None and f != state['frame'] and state['swords']:
                pub.publish(list(state['swords'].values()), state['points'])
                state['swords'], state['points'] = {}, None
                state['n'] += 1
            state['frame'] = f
            state['swords'][m['head']['sword']] = m
            if len(state['swords']) == len(pub.swords):
                pub.publish(list(state['swords'].values()), state['points'])
                state['swords'], state['points'], state['frame'] = {}, None, None
                state['n'] += 1

    pub.node.create_timer(0.003, poll)
    pub.node.get_logger().info(f'listening for the sword stream on UDP {a.port}; publishing /shinai/* in frame "{a.world_frame}"')
    try:
        rclpy.spin(pub.node)
    except KeyboardInterrupt:
        pass
    finally:
        pub.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
