"""Forward IMU attitude after a fixed simulation-time delay, for an ablation."""
import json
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from sensor_msgs.msg import Imu
from std_msgs.msg import String

from .attitude_gate import AttitudeGate


class AttitudeGateNode(Node):
    def __init__(self, *, parameter_overrides=None):
        super().__init__('g1_attitude_gate', parameter_overrides=parameter_overrides)
        self.declare_parameter('delay_seconds', 1.0)
        self.gate = AttitudeGate(self.get_parameter('delay_seconds').value)
        self.imu_pub = self.create_publisher(Imu, '/g1/ablation/delayed_attitude/imu', 100)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, '/g1/ablation/delayed_attitude/gate_status', qos)
        self.create_subscription(Imu, '/g1/fusion/imu', self.callback, 100)
        self._last_report_ns = None
        self._publish_status()

    def _publish_status(self):
        self.status_pub.publish(String(data=json.dumps(self.gate.status())))

    def callback(self, msg):
        stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        q = msg.orientation
        values = (q.w, q.x, q.y, q.z)
        norm = math.sqrt(sum(x*x for x in values)) if all(math.isfinite(x) for x in values) else 0.0
        covariance = msg.orientation_covariance
        valid = (msg.header.frame_id == 'imu_link' and all(math.isfinite(x) for x in covariance)
                 and covariance[0] >= 0.0 and abs(norm - 1.0) <= 0.01)
        was_open, was_failed = self.gate.open_ns is not None, self.gate.failed
        if self.gate.accept(stamp, valid=valid):
            # Message is unchanged; the control EKF consumes only its orientation.
            self.imu_pub.publish(msg)
        if (was_open != (self.gate.open_ns is not None) or was_failed != self.gate.failed
                or self._last_report_ns is None or stamp - self._last_report_ns >= 1_000_000_000):
            self._publish_status()
            self._last_report_ns = stamp
        if not was_failed and self.gate.failed:
            self.get_logger().error('IMU timestamp moved backwards; attitude gate is closed until restart')


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = AttitudeGateNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
