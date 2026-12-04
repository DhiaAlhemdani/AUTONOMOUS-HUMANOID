"""Publish a clearly named display-only occupancy grid, never a navigation map."""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid

from .grid_visualization import floor_display_copy


class GridVisualization(Node):
    def __init__(self):
        super().__init__('g1_grid_visualization')
        # Nominal torso height above flat ground at the start of the pinned G1
        # scene. The map is normally initialized at that torso pose. Approximate
        # display alignment only: map anchoring and optimization may shift it.
        self.declare_parameter('assumed_floor_z_in_map', -0.834)
        self.offset_z = float(self.get_parameter('assumed_floor_z_in_map').value)
        if not math.isfinite(self.offset_z):
            raise ValueError('assumed_floor_z_in_map must be finite')
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, '/g1/visualization/occupancy_grid', qos)
        self.create_subscription(OccupancyGrid, '/rtabmap/map', self.on_grid, qos)
        self.get_logger().warn(
            f'DISPLAY ONLY: shifting occupancy grid by {self.offset_z:.3f} m, based on an assumed flat floor. '
            'The original map is unchanged; do not use this copy for navigation.')

    def on_grid(self, msg):
        try:
            self.pub.publish(floor_display_copy(msg, self.offset_z))
        except ValueError as exc:
            self.get_logger().error(f'Cannot display occupancy grid: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GridVisualization()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
