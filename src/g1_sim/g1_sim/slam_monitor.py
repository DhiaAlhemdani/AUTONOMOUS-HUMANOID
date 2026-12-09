"""Report graph SLAM evidence; does not subscribe to or feed ground truth."""
import json
import math
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rtabmap_msgs.msg import Info, MapGraph, OdomInfo
from std_msgs.msg import String
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage

from .slam_status import SlamStatus
from .icp_diagnostics import IcpDiagnostics
from .kiss_diagnostics import KissDiagnostics


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class SlamMonitor(Node):
    def __init__(self, *, parameter_overrides=None):
        super().__init__('g1_slam_monitor', parameter_overrides=parameter_overrides)
        self.declare_parameter('mode', 'mapping')
        self.declare_parameter('database_path', '')
        self.declare_parameter('odometry_mode', 'icp')
        self.stats = SlamStatus(self.get_parameter('mode').value, self.get_parameter('database_path').value,
                                self.get_parameter('odometry_mode').value)
        self.last_info_wall = self.last_graph_wall = self.last_icp_wall = self.last_odom_wall = None
        self.icp_diagnostics = IcpDiagnostics()
        self.kiss_diagnostics = KissDiagnostics()
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(String, '/g1/slam/status', qos)
        self.create_subscription(Info, '/rtabmap/info', self.on_info, 50)
        # Volatile subscription matches either latched or unlatched map publishers.
        self.create_subscription(MapGraph, '/rtabmap/mapGraph', self.on_graph, 10)
        self.create_subscription(TFMessage, '/tf', self.on_tf, 100)
        if self.stats.odometry_mode == 'icp':
            self.create_subscription(OdomInfo, '/odom_info_lite', self.on_icp, 10)
            # Best effort can match either reliable or best-effort sensor publishers.
            cloud_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(PointCloud2, '/g1/fusion/geometry', self.on_cloud, cloud_qos)
        elif self.stats.odometry_mode == 'kiss':
            self.create_subscription(Odometry, '/g1/fusion/icp_odom', self.on_kiss_odom, 10)
            cloud_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(PointCloud2, '/g1/fusion/lidar_geometry', self.on_kiss_cloud, cloud_qos)
            self.create_subscription(String, '/g1/lidar/wall_coverage', self.on_kiss_coverage, 10)
        self.create_timer(5.0, self.report)
        self.report()

    def on_info(self, msg):
        self.stats.observe_info(stamp_s(msg.header.stamp), msg.ref_id, msg.loop_closure_id, msg.proximity_detection_id)
        self.last_info_wall = time.monotonic()

    def on_graph(self, msg):
        self.stats.observe_graph(stamp_s(msg.header.stamp), msg.poses_id,
                                 [(link.from_id, link.to_id, link.type) for link in msg.links])
        self.last_graph_wall = time.monotonic()

    def on_icp(self, msg):
        previous = self.stats.icp_lost
        self.stats.observe_icp(stamp_s(msg.header.stamp), msg.lost, msg.interval)
        self.last_icp_wall = time.monotonic()
        event = self.icp_diagnostics.observe_icp(
            msg, stamp_s(msg.header.stamp), self.last_icp_wall,
            previous is not True and self.stats.icp_lost)
        if event is not None:
            self.get_logger().warn('G1_ICP_LOSS_DIAGNOSTIC ' + json.dumps(event, allow_nan=False))
        if previous != self.stats.icp_lost:
            if self.stats.icp_lost:
                self.get_logger().warn('ICP TRACKING LOST: map-frame robot pose unavailable; stop moving. No automatic odometry reset is performed.')
            elif previous is True:
                self.get_logger().warn('ICP tracking resumed; continuity and map accuracy are not verified.')
            self.report()

    def _kiss_event(self, event):
        if event is not None:
            self.get_logger().warn('G1_KISS_DIAGNOSTIC_EVENT ' + json.dumps(event, allow_nan=False))
            self.get_logger().warn('KISS diagnostic warning latched: stop moving; odometry and map continuity are unverified. No automatic reset.')
            self.report()

    def on_kiss_odom(self, msg):
        q, p = msg.pose.pose.orientation, msg.pose.pose.position
        values = (q.x, q.y, q.z, q.w, p.x, p.y, p.z)
        now = time.monotonic()
        qnorm = math.hypot(*values[:4])
        if (msg.header.frame_id == 'odom' and msg.child_frame_id == 'g1_tracking_link'
                and all(math.isfinite(v) for v in values) and math.isfinite(qnorm) and qnorm > 1e-6):
            self.last_odom_wall = now
        self._kiss_event(self.kiss_diagnostics.observe_odom(
            stamp_s(msg.header.stamp), now, msg.header.frame_id, msg.child_frame_id,
            (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))

    def on_kiss_cloud(self, msg):
        # This simulator publishes packed little-endian XYZ float32; do not infer
        # a layout for any different PointCloud2 source.
        points = None
        try:
            layout = [(f.name, f.offset, f.datatype, f.count) for f in msg.fields]
            if (layout == [('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1)]
                    and not msg.is_bigendian and msg.height == 1 and msg.point_step == 12
                    and len(msg.data) == msg.width * 12):
                points = np.frombuffer(msg.data, dtype='<f4').reshape(-1, 3)
        except (ValueError, TypeError, AttributeError):
            pass
        self._kiss_event(self.kiss_diagnostics.observe_scan(
            stamp_s(msg.header.stamp), time.monotonic(), msg.header.frame_id, msg.width, msg.height, points))

    def on_kiss_coverage(self, msg):
        try:
            self.kiss_diagnostics.observe_coverage(json.loads(msg.data), time.monotonic())
        except (ValueError, TypeError):
            pass

    def on_cloud(self, msg):
        self.icp_diagnostics.observe_cloud(stamp_s(msg.header.stamp), time.monotonic(),
                                           msg.header.frame_id, msg.width, msg.height)

    def on_tf(self, msg):
        for tf in msg.transforms:
            self.stats.observe_tf(tf.header.frame_id, tf.child_frame_id)
            if (tf.header.frame_id, tf.child_frame_id) == ('odom', 'g1_tracking_link'):
                self.icp_diagnostics.observe_tracking_tf(stamp_s(tf.header.stamp), time.monotonic())

    def report(self):
        now = time.monotonic()
        result = self.stats.status()
        result['info_wall_age_s'] = None if self.last_info_wall is None else now - self.last_info_wall
        result['graph_wall_age_s'] = None if self.last_graph_wall is None else now - self.last_graph_wall
        result['icp_info_wall_age_s'] = None if self.last_icp_wall is None else now - self.last_icp_wall
        result['odometry_wall_age_s'] = None if self.last_odom_wall is None else now - self.last_odom_wall
        if self.stats.odometry_mode == 'kiss':
            result['odometry_tracking_status'] = 'unknown: KISS-ICP does not report a verified tracking-loss signal'
            result['kiss_diagnostics'] = self.kiss_diagnostics.status()
            trace = {'status': result['kiss_diagnostics'], 'recent_scans': list(self.kiss_diagnostics.scans),
                     'recent_odometry': list(self.kiss_diagnostics.odometry),
                     'recent_coverage': list(self.kiss_diagnostics.coverage_history),
                     'note': 'Bounded receive-order history; compare timestamps, not arrival order. No registration residuals are exposed by this KISS wrapper.'}
            self.get_logger().info('G1_KISS_DIAGNOSTICS ' + json.dumps(trace, allow_nan=False))
        payload = json.dumps(result, allow_nan=False)
        self.pub.publish(String(data=payload))
        self.get_logger().info('G1_SLAM_STATUS ' + payload)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SlamMonitor()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.report()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
