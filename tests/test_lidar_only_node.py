"""Exercise the LiDAR-only node path without requiring a ROS installation."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import numpy as np


def message_module(**members):
    return types.SimpleNamespace(**members)


class PoseStamped:
    def __init__(self):
        self.header = types.SimpleNamespace(stamp=None, frame_id='')
        self.pose = types.SimpleNamespace(position=types.SimpleNamespace(),
                                          orientation=types.SimpleNamespace())


class PointCloud2:
    def __init__(self):
        self.header = types.SimpleNamespace(stamp=None, frame_id='')


class PointField:
    FLOAT32 = 7
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class String:
    def __init__(self, data=''):
        self.data = data


class JointState:
    def __init__(self):
        self.header = types.SimpleNamespace(stamp=None)


class Clock:
    def __init__(self):
        self.clock = types.SimpleNamespace(sec=0, nanosec=0)


class LidarOnlyNodeTest(unittest.TestCase):
    def setUp(self):
        fake = {
            'rclpy': message_module(),
            'rclpy.node': message_module(Node=object),
            'rclpy.qos': message_module(QoSProfile=object, DurabilityPolicy=object, ReliabilityPolicy=object),
            'geometry_msgs': message_module(),
            'geometry_msgs.msg': message_module(PoseStamped=PoseStamped, TransformStamped=object, Twist=object),
            'rosgraph_msgs': message_module(),
            'rosgraph_msgs.msg': message_module(Clock=Clock),
            'sensor_msgs': message_module(),
            'sensor_msgs.msg': message_module(CameraInfo=object, Image=object, Imu=object,
                                               JointState=JointState, PointCloud2=PointCloud2,
                                               PointField=PointField),
            'std_msgs': message_module(),
            'std_msgs.msg': message_module(String=String),
            'tf2_ros': message_module(TransformBroadcaster=object),
            'visualization_msgs': message_module(),
            'visualization_msgs.msg': message_module(Marker=object, MarkerArray=object),
        }
        self.patch = patch.dict(sys.modules, fake)
        self.patch.start()
        path = Path(__file__).resolve().parents[1] / 'src/g1_sim/g1_sim/node.py'
        spec = importlib.util.spec_from_file_location('g1_sim._node_lidar_test', path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.addCleanup(self.patch.stop)

    def test_lidar_points_publish_without_images_and_without_truth_tf(self):
        n = self.module.G1SimNode.__new__(self.module.G1SimNode)
        n.sensor_fusion = True; n.rgbd_enabled = False; n.fusion_odometry = 'kiss'; n.fusion_ablation = False
        n.tf_pub = MagicMock(); n.pose_pub = MagicMock(); n.tracking_truth_pub = MagicMock(); n.imu_truth_pub = MagicMock()
        n.imu_pub = None
        n.lidar_pubs = {side: MagicMock() for side in ('left', 'right')}
        n.lidar_combined_pub = MagicMock(); n.lidar_tracking_pub = MagicMock(); n.lidar_coverage_pub = MagicMock()
        n.transform = MagicMock(side_effect=lambda stamp, child, pose, parent='odom': (parent, child))
        q = np.array([1., 0., 0., 0.])
        torso = (np.array([5., 2., 1.]), q)
        samples = {'base': torso, 'torso': torso, 'imu': torso, 'camera': torso}
        lidar = {'left': {'points': np.array([[1., 0., 0.]]), 'pose': (np.array([5., 3., 1.]), q)},
                 'right': {'points': np.array([[2., 0., 0.]]), 'pose': (np.array([5., 1., 1.]), q)},
                 'combined': np.array([[1., 0., 0.], [2., 0., 0.]]), 'coverage': {}}
        stamp = types.SimpleNamespace(sec=1, nanosec=2)
        n.publish_sensors(stamp, samples, None, lidar)
        cloud = n.lidar_tracking_pub.publish.call_args.args[0]
        self.assertEqual(cloud.header.frame_id, 'g1_tracking_link')
        np.testing.assert_allclose(np.frombuffer(cloud.data, dtype='<f4').reshape(-1, 3), [[1, 1, 0], [2, -1, 0]])
        self.assertEqual(cloud.width, 2)
        self.assertEqual(n.lidar_combined_pub.publish.call_args.args[0].header.frame_id, 'base_link')
        self.assertEqual(n.tracking_truth_pub.publish.call_args.args[0].header.frame_id, 'ground_truth_world')
        transforms = n.tf_pub.sendTransform.call_args.args[0]
        self.assertFalse(any(parent == 'ground_truth_world' or child == 'camera_optical_frame' for parent, child in transforms))
        self.assertIn(('g1_tracking_link', 'g1_lidar_left_link'), transforms)

    def test_external_odometry_publishes_tracking_cloud_without_truth_tf(self):
        # Reuse the LiDAR-only publication contract with the external backend.
        original = self.module.G1SimNode.publish_sensors
        def external(node, *args):
            node.fusion_odometry = 'external'
            return original(node, *args)
        with patch.object(self.module.G1SimNode, 'publish_sensors', external):
            self.test_lidar_points_publish_without_images_and_without_truth_tf()

    def test_tick_samples_lidar_without_invoking_renderer(self):
        n = self.module.G1SimNode.__new__(self.module.G1SimNode)
        n._startup_ready = lambda: True
        n.viewer = None; n.rgbd_enabled = False; n.tick_count = 9; n.robot_visuals = None
        n.sim = MagicMock(); n.sim.locomotion = None; n.sim.warp_physics = None
        n.sim.data.time = .1; n.sim.motion_mode = 'physics'; n.sim.physics_profiler = None
        n.sim.state.return_value = (np.array([1.]), np.array([0.]))
        n.sim.names = ['joint']; n.steps_per_tick = 5
        n.sensors = MagicMock(); n.sensors.samples.return_value = {'torso': (None, None)}
        n.lidars = MagicMock(); n.lidars.sample.return_value = {'test': 'sample'}
        n.performance = MagicMock(); n.performance.measure.side_effect = lambda _: nullcontext()
        n.performance.finish_tick.return_value = None
        n.clock_pub = MagicMock(); n.joints_pub = MagicMock(); n.publish_sensors = MagicMock()
        n.tick()
        n.sensors.render.assert_not_called()
        n.lidars.sample.assert_called_once()
        self.assertIsNone(n.publish_sensors.call_args.args[2])
        self.assertEqual(n.publish_sensors.call_args.args[3], {'test': 'sample'})


if __name__ == '__main__':
    unittest.main()
