"""Publish exact-timestamp, first-pose-aligned VO versus ground-truth diagnostics."""

import json

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String

from .odometry_analysis import OdometryComparison


class ComparisonNode(Node):
    def __init__(self):
        super().__init__('g1_odometry_comparison')
        self.comparison = OdometryComparison()
        self.create_subscription(PoseStamped, '/g1/ground_truth/rgbd_pose', self.comparison.add_ground_truth, 100)
        self.create_subscription(Odometry, '/g1/visual_odom', self.comparison.add_odometry, 100)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(String, '/g1/visual_odom_comparison', qos)
        self.create_timer(1.0, self.publish_report)
        self.get_logger().info('Comparing VO with timestamp-matched simulation ground truth; '
                               'this reference is not an input to VO or mapping.')

    def publish_report(self):
        self.publisher.publish(String(data=json.dumps(self.comparison.summary(), allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = ComparisonNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
