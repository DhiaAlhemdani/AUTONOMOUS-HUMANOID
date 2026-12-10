"""Exercise the ROS 2 topic interface and command callback in one executor."""

import os

os.environ.setdefault('G1_MARS_SCENE', '0')  # non-Mars test modes; see tests/__init__.py
import time
from unittest.mock import MagicMock, patch
import unittest

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import PoseStamped
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, PointCloud2
from std_msgs.msg import String
import json
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import MarkerArray, Marker
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from g1_sim.node import G1SimNode


class RosIntegrationTest(unittest.TestCase):
    def test_slam_monitor_reports_icp_loss_and_recovery(self):
        from g1_sim.slam_monitor import SlamMonitor
        from rtabmap_msgs.msg import OdomInfo
        rclpy.init()
        monitor = client = None
        executor = SingleThreadedExecutor()
        try:
            monitor = SlamMonitor()
            client = Node('icp_status_test')
            pub = client.create_publisher(OdomInfo, '/odom_info_lite', 10)
            executor.add_node(monitor)
            executor.add_node(client)
            deadline = time.monotonic() + 8
            while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
            self.assertGreater(pub.get_subscription_count(), 0)
            msg = OdomInfo()
            msg.header.stamp.sec = 3
            msg.lost = True
            msg.interval = 2.0
            pub.publish(msg)
            while monitor.stats.icp_lost is not True and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
            self.assertTrue(monitor.stats.icp_lost)
            self.assertEqual(monitor.stats.icp_interval, 2.)
            msg.lost = False
            pub.publish(msg)
            while monitor.stats.icp_lost is not False and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
            self.assertIs(monitor.stats.icp_lost, False)
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if monitor is not None:
                monitor.destroy_node()
            rclpy.shutdown()

    def test_joint_state_clock_and_position_command(self):
        rclpy.init()
        sim_node = None
        client = None
        executor = SingleThreadedExecutor()
        try:
            sim_node = G1SimNode()
            self.assertIsNone(sim_node.viewer)
            client = Node('g1_integration_test')
            states, clocks = [], []
            client.create_subscription(JointState, '/joint_states', states.append, 10)
            client.create_subscription(Clock, '/clock', clocks.append, 10)
            publisher = client.create_publisher(
                JointState, '/g1_sim/joint_position_commands', 10)
            executor.add_node(sim_node)
            executor.add_node(client)
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and (
                not states or not clocks or publisher.get_subscription_count() < 1
            ):
                executor.spin_once(timeout_sec=0.1)
            self.assertTrue(states, 'No joint states received')
            self.assertTrue(clocks, 'No simulation clock received')
            self.assertEqual(len(states[-1].name), 29)
            self.assertEqual(len(states[-1].position), 29)
            self.assertEqual(len(states[-1].velocity), 29)
            self.assertGreater(publisher.get_subscription_count(), 0)
            command = JointState()
            command.name = ['left_elbow_joint']
            command.position = [0.8]
            actuator = sim_node.sim.actuator_indices['left_elbow_joint']
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and abs(sim_node.sim.data.ctrl[actuator] - 0.8) > 1e-8:
                publisher.publish(command)
                executor.spin_once(timeout_sec=0.1)
            self.assertAlmostEqual(sim_node.sim.data.ctrl[actuator], 0.8)
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if sim_node is not None:
                sim_node.destroy_node()
            rclpy.shutdown()

    def test_startup_barrier_publishes_clock_without_stepping_then_resumes(self):
        from g1_sim.startup_readiness import BOOTSTRAP_CLOCK_NS, StartupReadiness
        rclpy.init()
        sim_node = client = None
        executor = SingleThreadedExecutor()
        try:
            # Use the normal no-sensor simulator and install the barrier explicitly,
            # so the startup/clock behavior can be exercised without EGL.
            sim_node = G1SimNode()
            sim_node.startup_readiness = StartupReadiness(settle_seconds=0.05, timeout_seconds=10)
            sim_node.startup_status_pub = MagicMock()
            client = Node('g1_bootstrap_clock_test')
            clocks, joints = [], []
            client.create_subscription(Clock, '/clock', clocks.append, 100)
            client.create_subscription(JointState, '/joint_states', joints.append, 100)
            executor.add_node(sim_node)
            executor.add_node(client)
            with patch('g1_sim.startup_readiness.missing_links', return_value=['missing:test']):
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and len(clocks) < 2:
                    executor.spin_once(timeout_sec=0.05)
                self.assertGreaterEqual(len(clocks), 2)
                self.assertTrue(all(c.clock.sec == 0 and c.clock.nanosec == BOOTSTRAP_CLOCK_NS for c in clocks))
                self.assertEqual(sim_node.sim.data.time, 0.0)
                self.assertEqual(sim_node.tick_count, 0)
                self.assertFalse(joints)
            with patch('g1_sim.startup_readiness.missing_links', return_value=[]):
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and not joints:
                    executor.spin_once(timeout_sec=0.05)
                self.assertEqual(sim_node.startup_readiness.state, 'ready')
                self.assertGreater(sim_node.sim.data.time, 0)
                self.assertTrue(joints)
                while time.monotonic() < deadline and not any(c.clock.nanosec > BOOTSTRAP_CLOCK_NS or c.clock.sec > 0 for c in clocks):
                    executor.spin_once(timeout_sec=0.05)
                stamps = [c.clock.sec * 1_000_000_000 + c.clock.nanosec for c in clocks]
                self.assertGreater(stamps[-1], BOOTSTRAP_CLOCK_NS)
                self.assertEqual(stamps, sorted(stamps))
                self.assertEqual(sim_node.startup_readiness.status()['bootstrap_clock_ns'], 1)
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if sim_node is not None:
                sim_node.destroy_node()
            rclpy.shutdown()

    @unittest.skipUnless(os.environ.get('G1_TEST_RENDER') == '1', 'Needs EGL rendering')
    def test_sensor_topics_and_transforms(self):
        rclpy.init()
        sim_node = None
        client = None
        executor = SingleThreadedExecutor()
        try:
            sim_node = G1SimNode(parameter_overrides=[Parameter('enable_sensors', value=True)])
            client = Node('g1_sensor_test')
            rgb, depth, infos, imu, transforms = [], [], [], [], []
            client.create_subscription(Image, '/g1/camera/rgb/image_raw', rgb.append, 10)
            client.create_subscription(Image, '/g1/camera/depth/image_raw', depth.append, 10)
            client.create_subscription(CameraInfo, '/g1/camera/camera_info', infos.append, 10)
            client.create_subscription(Imu, '/g1/imu', imu.append, 10)
            client.create_subscription(TFMessage, '/tf', transforms.append, 10)
            executor.add_node(sim_node)
            executor.add_node(client)
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline and not all([rgb, depth, infos, imu, transforms]):
                executor.spin_once(timeout_sec=0.1)
            self.assertTrue(all([rgb, depth, infos, imu, transforms]), 'Missing simulated sensor topics')
            self.assertEqual((rgb[-1].width, rgb[-1].height, rgb[-1].encoding), (320, 240, 'rgb8'))
            self.assertEqual((depth[-1].width, depth[-1].height, depth[-1].encoding), (320, 240, '32FC1'))
            self.assertEqual(len(rgb[-1].data), 320 * 240 * 3)
            self.assertEqual(len(depth[-1].data), 320 * 240 * 4)
            self.assertEqual(infos[-1].header.frame_id, 'camera_optical_frame')
            self.assertEqual(imu[-1].orientation_covariance[0], -1.0)
            self.assertEqual({t.child_frame_id for t in transforms[-1].transforms},
                             {'base_link', 'imu_link', 'camera_optical_frame'})
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if sim_node is not None:
                sim_node.destroy_node()
            rclpy.shutdown()

    @patch('g1_sim.sensors.G1Sensors.render')
    def test_sweep_publishes_ground_truth_but_no_imu(self, render):
        render.return_value = (np.zeros((240, 320, 3), dtype=np.uint8),
                               np.ones((240, 320), dtype=np.float32))
        rclpy.init()
        sim_node = None
        client = None
        executor = SingleThreadedExecutor()
        try:
            sim_node = G1SimNode(parameter_overrides=[
                Parameter('enable_sensors', value=True),
                Parameter('motion_mode', value='kinematic_sweep'),
                Parameter('publish_robot_visuals', value=True)])
            self.assertIsNone(sim_node.imu_pub)
            client = Node('g1_sweep_test')
            poses, visuals = [], []
            client.create_subscription(PoseStamped, '/g1/ground_truth/base_pose', poses.append, 10)
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
            client.create_subscription(MarkerArray, '/g1/visual_markers', visuals.append, qos)
            executor.add_node(sim_node)
            executor.add_node(client)
            deadline = time.monotonic() + 10
            while (not poses or not visuals) and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.1)
            self.assertTrue(poses, 'No ground-truth pose received')
            self.assertEqual(poses[-1].header.frame_id, 'odom')
            self.assertGreater(poses[-1].pose.position.z, 0.0)
            self.assertTrue(visuals, 'No visual markers received')
            self.assertGreaterEqual(len(visuals[-1].markers), 30)
            pelvis = next(m for m in visuals[-1].markers if m.mesh_resource.endswith('/pelvis.STL'))
            self.assertEqual(pelvis.header.frame_id, 'odom')
            self.assertEqual(pelvis.type, Marker.MESH_RESOURCE)
            self.assertGreater(pelvis.color.a, 0)
            self.assertTrue(os.path.isfile(pelvis.mesh_resource.removeprefix('file://')))
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if sim_node is not None:
                sim_node.destroy_node()
            rclpy.shutdown()

    @patch('g1_sim.sensors.G1Sensors.render')
    def test_lidar_clouds_share_timestamp_with_rgbd_and_tf(self, render):
        render.return_value = (np.zeros((240, 320, 3), dtype=np.uint8),
                               np.ones((240, 320), dtype=np.float32))
        rclpy.init()
        node = client = None
        executor = SingleThreadedExecutor()
        try:
            node = G1SimNode(parameter_overrides=[Parameter('enable_sensors', value=True),
                                                   Parameter('enable_multi_lidar', value=True),
                                                   Parameter('motion_mode', value='kinematic_sweep')])
            client = Node('g1_lidar_test')
            messages = {name: [] for name in ('left', 'right', 'combined', 'rgb', 'depth', 'info', 'tf', 'coverage')}
            for name in ('left', 'right', 'combined'):
                topic = '/g1/lidar/combined' if name == 'combined' else f'/g1/lidar/{name}/points'
                client.create_subscription(PointCloud2, topic, messages[name].append, 10)
            client.create_subscription(Image, '/g1/camera/rgb/image_raw', messages['rgb'].append, 10)
            client.create_subscription(Image, '/g1/camera/depth/image_raw', messages['depth'].append, 10)
            client.create_subscription(CameraInfo, '/g1/camera/camera_info', messages['info'].append, 10)
            client.create_subscription(TFMessage, '/tf', messages['tf'].append, 10)
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            client.create_subscription(String, '/g1/lidar/wall_coverage', messages['coverage'].append, qos)
            executor.add_node(node)
            executor.add_node(client)
            def time_key(stamp):
                return (stamp.sec, stamp.nanosec)

            def shared_stamps():
                streams = ('left', 'right', 'combined', 'rgb', 'depth', 'info')
                sets = [{time_key(msg.header.stamp) for msg in messages[key]} for key in streams]
                tf_stamps = [{time_key(t.header.stamp) for msg in messages['tf'] for t in msg.transforms
                              if t.child_frame_id == f'g1_lidar_{side}_link'} for side in ('left', 'right')]
                return set.intersection(*(sets + tf_stamps))

            deadline = time.monotonic() + 20
            while (not messages['coverage'] or not shared_stamps()) and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.1)
            self.assertTrue(messages['coverage'], 'No coverage report')
            self.assertTrue(shared_stamps(), 'No shared LiDAR, RGB-D and TF timestamp')
            stamp = next(iter(shared_stamps()))
            for side in ('left', 'right'):
                cloud = next(msg for msg in messages[side] if time_key(msg.header.stamp) == stamp)
                self.assertEqual(cloud.header.frame_id, f'g1_lidar_{side}_link')
                self.assertGreater(cloud.width, 0)
                self.assertEqual(len(cloud.data), cloud.width * 12)
                self.assertTrue(any(t.child_frame_id == f'g1_lidar_{side}_link' and time_key(t.header.stamp) == stamp
                                    for msg in messages['tf'] for t in msg.transforms))
            self.assertEqual(messages['combined'][0].header.frame_id, 'base_link')
            self.assertGreater(json.loads(messages['coverage'][-1].data)['frame_union_wall_cells'], 0)
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()

    @patch('g1_sim.sensors.G1Sensors.render')
    def test_kiss_lidar_only_publishes_scans_without_camera_or_world_tf(self, render):
        rclpy.init()
        node = client = None
        executor = SingleThreadedExecutor()
        try:
            node = G1SimNode(parameter_overrides=[Parameter('enable_sensors', value=True),
                Parameter('enable_rgbd', value=False), Parameter('enable_multi_lidar', value=True),
                Parameter('sensor_fusion', value=True), Parameter('motion_mode', value='tethered_test'),
                Parameter('fusion_odometry', value='kiss')])
            self.assertIsNone(node.rgb_pub)
            self.assertIsNone(node.depth_pub)
            self.assertIsNone(node.info_pub)
            client = Node('g1_kiss_lidar_only_test')
            clouds, combined, transforms, truth, camera = [], [], [], [], []
            client.create_subscription(PointCloud2, '/g1/fusion/lidar_geometry', clouds.append, 10)
            client.create_subscription(PointCloud2, '/g1/lidar/combined', combined.append, 10)
            client.create_subscription(TFMessage, '/tf', transforms.append, 10)
            client.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', truth.append, 10)
            client.create_subscription(Image, '/g1/camera/rgb/image_raw', camera.append, 10)
            executor.add_node(node)
            executor.add_node(client)
            deadline = time.monotonic() + 20
            while not all([clouds, combined, transforms, truth]) and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.1)
            self.assertTrue(all([clouds, combined, transforms, truth]))
            self.assertEqual(clouds[-1].header.frame_id, 'g1_tracking_link')
            self.assertGreater(clouds[-1].width, 0)
            self.assertEqual(combined[-1].header.frame_id, 'base_link')
            self.assertEqual(truth[-1].header.frame_id, 'ground_truth_world')
            self.assertFalse(camera)
            render.assert_not_called()
            for msg in transforms:
                self.assertFalse(any(t.child_frame_id == 'camera_optical_frame' for t in msg.transforms))
                self.assertFalse(any(t.header.frame_id == 'ground_truth_world' for t in msg.transforms))
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()

    @patch('g1_sim.sensors.G1Sensors.render')
    def test_fusion_geometry_and_tf_do_not_expose_world_pose(self, render):
        render.return_value = (np.zeros((240, 320, 3), dtype=np.uint8),
                               np.ones((240, 320), dtype=np.float32))
        rclpy.init()
        node = client = None
        executor = SingleThreadedExecutor()
        try:
            node = G1SimNode(parameter_overrides=[Parameter('enable_sensors', value=True),
                Parameter('enable_multi_lidar', value=True), Parameter('sensor_fusion', value=True),
                Parameter('motion_mode', value='tethered_test'), Parameter('fusion_ablation', value=True),
                Parameter('publish_robot_visuals', value=True)])
            client = Node('g1_fusion_sensor_test')
            clouds, transforms, imu, poses, depth_clouds, lidar_clouds, markers = [], [], [], [], [], [], []
            visual_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            client.create_subscription(MarkerArray, '/g1/visual_markers', markers.append, visual_qos)
            client.create_subscription(PointCloud2, '/g1/fusion/geometry', clouds.append, 10)
            client.create_subscription(PointCloud2, '/g1/ablation/depth_only/geometry', depth_clouds.append, 10)
            client.create_subscription(PointCloud2, '/g1/ablation/lidar_only/geometry', lidar_clouds.append, 10)
            client.create_subscription(TFMessage, '/tf', transforms.append, 10)
            client.create_subscription(Imu, '/g1/imu', imu.append, 10)
            client.create_subscription(PoseStamped, '/g1/ground_truth/base_pose', poses.append, 10)
            executor.add_node(node)
            executor.add_node(client)
            deadline = time.monotonic() + 20
            while not all([clouds, transforms, imu, poses, depth_clouds, lidar_clouds, markers]) and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.1)
            self.assertTrue(all([clouds, transforms, imu, poses, depth_clouds, lidar_clouds, markers]))
            self.assertTrue(markers[-1].markers)
            self.assertTrue(all(marker.header.frame_id == 'g1_tracking_link' for marker in markers[-1].markers))
            self.assertTrue(all(marker.frame_locked and marker.header.stamp.sec == 0 and marker.header.stamp.nanosec == 0
                                for marker in markers[-1].markers))
            matching = [(a, b, c) for a in clouds for b in depth_clouds for c in lidar_clouds
                        if a.header.stamp == b.header.stamp == c.header.stamp]
            self.assertTrue(matching, 'No synchronized baseline and control clouds')
            full, depth_cloud, lidar_cloud = matching[0]
            self.assertEqual(full.width, depth_cloud.width + lidar_cloud.width)
            self.assertEqual(full.header.frame_id, 'g1_tracking_link')
            self.assertEqual(bytes(full.data), bytes(depth_cloud.data) + bytes(lidar_cloud.data))
            self.assertGreater(clouds[-1].width, 4800)
            self.assertEqual(clouds[-1].header.frame_id, 'g1_tracking_link')
            self.assertEqual(poses[-1].header.frame_id, 'ground_truth_world')
            self.assertEqual(imu[-1].orientation_covariance[0], -1.0)
            self.assertGreater(imu[-1].angular_velocity_covariance[0], 0)
            self.assertGreater(imu[-1].linear_acceleration_covariance[0], 0)
            all_transforms = [t for msg in transforms for t in msg.transforms]
            self.assertTrue(any(t.child_frame_id == 'imu_link' and t.header.frame_id == 'g1_tracking_link'
                                for t in all_transforms))
            self.assertFalse(any(t.header.frame_id in ('odom', 'ground_truth_world') for t in all_transforms))
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()

    def test_fusion_rejects_kinematic_imu(self):
        rclpy.init()
        try:
            with self.assertRaisesRegex(ValueError, 'kinematic sweep'):
                G1SimNode(parameter_overrides=[Parameter('enable_sensors', value=True),
                    Parameter('enable_multi_lidar', value=True), Parameter('sensor_fusion', value=True),
                    Parameter('motion_mode', value='kinematic_sweep')])
        finally:
            rclpy.shutdown()

    def test_fusion_evaluator_ros_topics(self):
        import json
        import subprocess
        from nav_msgs.msg import Odometry
        rclpy.init()
        node = Node('fusion_evaluator_input_test')
        process = None
        try:
            truth = node.create_publisher(PoseStamped, '/g1/ground_truth/tracking_pose', 100)
            imu_truth = node.create_publisher(PoseStamped, '/g1/ground_truth/imu_pose', 100)
            imu_filtered = node.create_publisher(Imu, '/g1/fusion/imu', 100)
            gated_imu = node.create_publisher(Imu, '/g1/ablation/delayed_attitude/imu', 100)
            fused = node.create_publisher(Odometry, '/g1/fusion/odometry', 100)
            icp = node.create_publisher(Odometry, '/g1/fusion/icp_odom', 100)
            controls = [node.create_publisher(Odometry, f'/g1/ablation/{name}/odometry', 100)
                        for name in ('depth_only', 'lidar_only', 'no_imu', 'no_imu_attitude', 'delayed_attitude')]
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
            source = node.create_publisher(String, '/g1/odometry_source', qos)
            source.publish(String(data='sensor_fusion'))
            config = node.create_publisher(String, '/g1/fusion/test_config', qos)
            config.publish(String(data=json.dumps({'fixture_profile': 'varied', 'imu_noise_seed': 17,
                                                   'experiment_startup_barrier': True})))
            startup = node.create_publisher(String, '/g1/fusion/startup_status', qos)
            startup.publish(String(data=json.dumps({'state': 'ready', 'missing_links': []})))
            gate_status = node.create_publisher(String, '/g1/ablation/delayed_attitude/gate_status', qos)
            process = subprocess.Popen(['ros2', 'run', 'g1_sim', 'g1_evaluate_fusion',
                                        '--ablation', '--require-startup-ready', '--duration', '2', '--timeout', '30'],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            deadline = time.monotonic() + 25
            publishers = [truth, imu_truth, imu_filtered, gated_imu, fused, icp, *controls]
            while time.monotonic() < deadline and any(pub.get_subscription_count() < 1 for pub in publishers):
                rclpy.spin_once(node, timeout_sec=0.05)
            self.assertTrue(all(pub.get_subscription_count() >= 1 for pub in publishers))
            for i in range(60):
                if process.poll() is not None:
                    break
                stamp = rclpy.time.Time(nanoseconds=i * 50_000_000).to_msg()
                gt = PoseStamped()
                gt.header.stamp, gt.header.frame_id = stamp, 'ground_truth_world'
                gt.pose.position.x = i * 0.001
                gt.pose.orientation.w = 1.0
                odom = Odometry()
                odom.header.stamp, odom.header.frame_id = stamp, 'odom'
                odom.child_frame_id = 'g1_tracking_link'
                odom.pose.pose.position.x = i * 0.001
                odom.pose.pose.orientation.w = 1.0
                truth.publish(gt)
                imu_truth.publish(gt)
                imu = Imu()
                imu.header.stamp, imu.header.frame_id = stamp, 'imu_link'
                imu.orientation.w = 1.0
                imu.orientation_covariance[0] = 0.01
                imu_filtered.publish(imu)
                if i >= 20:
                    gate_status.publish(String(data=json.dumps({'first_stamp_s': 0.0, 'first_forwarded_stamp_s': 1.0,
                                                                'delay_s': 1.0, 'failed': False})))
                    gated_imu.publish(imu)
                fused.publish(odom)
                icp.publish(odom)
                for publisher in controls:
                    publisher.publish(odom)
                rclpy.spin_once(node, timeout_sec=0.05)
            stdout, stderr = process.communicate(timeout=20)
            self.assertEqual(process.returncode, 0, stderr + stdout)
            report = json.loads(stdout)
            self.assertTrue(report['complete_duration'])
            self.assertTrue(report['startup_readiness']['required'])
            self.assertIsNone(report['startup_readiness']['validation_error'])
            self.assertIsNotNone(report['startup_readiness']['first_filtered_imu_stamp_s'])
            self.assertGreater(report['fused']['matched_samples'], 2)
            self.assertGreater(report['icp']['matched_samples'], 2)
            self.assertLess(report['fused']['translation_error_m']['max'], 0.01)
            self.assertEqual(report['test_config']['fixture_profile'], 'varied')
            self.assertGreater(report['imu_orientation_received_samples']['filtered'], 2)
            self.assertNotIn('error', report['initialization_diagnostics']['filtered_imu_orientation'])
            self.assertGreater(report['common_time_ablation']['imu']['common_samples'], 2)
            self.assertGreater(report['common_time_ablation']['geometry']['common_samples'], 2)
            self.assertIsNone(report['attitude_gate']['validation_error'])
            self.assertGreater(report['common_time_ablation']['imu_delayed_post_gate']['common_samples'], 2)
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.communicate()
            node.destroy_node()
            rclpy.shutdown()

    def test_replay_readiness_uses_actual_graph_qos_for_both_subscribers(self):
        from g1_sim.replay_support import input_readiness
        from rclpy.qos import qos_check_compatible, QoSCompatibility
        rclpy.init()
        player = ekf = None
        executor = SingleThreadedExecutor()
        try:
            player, ekf = Node('g1_fusion_replay'), Node('g1_replay_baseline')
            topic = '/g1/replay/baseline/imu'
            publisher = player.create_publisher(Imu, topic, 1000)
            player.create_subscription(Imu, topic, lambda msg: None, 1000)
            ekf.create_subscription(Imu, topic, lambda msg: None, 10)
            executor.add_node(player)
            executor.add_node(ekf)
            def lookup(name):
                return player.get_publishers_info_by_topic(name), player.get_subscriptions_info_by_topic(name)
            def compatible(pub, sub):
                result, reason = qos_check_compatible(pub.qos_profile, sub.qos_profile)
                return result != QoSCompatibility.ERROR, reason
            deadline = time.monotonic() + 15
            missing = ['not checked']
            while time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
                missing = input_readiness({topic: publisher}, lookup, compatible)
                if not missing:
                    break
            self.assertEqual(missing, [])
            self.assertGreaterEqual(publisher.get_subscription_count(), 2)
        finally:
            executor.shutdown()
            if ekf is not None:
                ekf.destroy_node()
            if player is not None:
                player.destroy_node()
            rclpy.shutdown()

    def test_fusion_recorder_captures_complete_cdr_streams(self):
        import subprocess
        import tempfile
        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import Odometry
        from g1_sim.fusion_recording import load_recording
        rclpy.init()
        node = Node('fusion_recorder_input_test')
        process = None
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, 'record.sqlite')
                imu_pub = node.create_publisher(Imu, '/g1/fusion/imu', 1000)
                icp_pub = node.create_publisher(Odometry, '/g1/fusion/icp_odom', 1000)
                truth_pub = node.create_publisher(PoseStamped, '/g1/ground_truth/tracking_pose', 1000)
                tf_pub = node.create_publisher(TFMessage, '/tf', 1000)
                qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
                config = node.create_publisher(String, '/g1/fusion/test_config', qos)
                config.publish(String(data=json.dumps({'experiment_recording': True})))
                process = subprocess.Popen(['ros2', 'run', 'g1_sim', 'g1_record_fusion', '--output', path,
                                            '--duration', '2', '--timeout', '30'],
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                deadline = time.monotonic() + 20
                publishers = (imu_pub, icp_pub, truth_pub, tf_pub, config)
                while time.monotonic() < deadline and any(p.get_subscription_count() < 1 for p in publishers):
                    rclpy.spin_once(node, timeout_sec=0.05)
                self.assertTrue(all(p.get_subscription_count() >= 1 for p in publishers))
                for i in range(1, 202):
                    stamp = rclpy.time.Time(nanoseconds=i * 10_000_000).to_msg()
                    tf = TransformStamped()
                    tf.header.frame_id, tf.child_frame_id, tf.header.stamp = 'g1_tracking_link', 'imu_link', stamp
                    tf.transform.rotation.w = 1.0
                    tf_pub.publish(TFMessage(transforms=[tf]))
                    imu = Imu()
                    imu.header.frame_id, imu.header.stamp = 'imu_link', stamp
                    imu.orientation.w = 1.0
                    imu_pub.publish(imu)
                    truth = PoseStamped()
                    truth.header.frame_id, truth.header.stamp = 'ground_truth_world', stamp
                    truth.pose.orientation.w = 1.0
                    truth_pub.publish(truth)
                    if i % 10 == 0:
                        odom = Odometry()
                        odom.header.frame_id, odom.header.stamp, odom.child_frame_id = 'odom', stamp, 'g1_tracking_link'
                        odom.pose.pose.orientation.w = 1.0
                        icp_pub.publish(odom)
                    rclpy.spin_once(node, timeout_sec=0.005)
                stdout, stderr = process.communicate(timeout=35)
                self.assertEqual(process.returncode, 0, stderr + stdout)
                metadata, events = load_recording(path)
                self.assertEqual(metadata['streams']['imu']['count'], 200)
                self.assertEqual(metadata['streams']['tf']['count'], 200)
                self.assertEqual(metadata['streams']['truth']['count'], 200)
                self.assertEqual(metadata['streams']['icp']['count'], 20)
                self.assertEqual(len(events), 620)
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.communicate()
            node.destroy_node()
            rclpy.shutdown()

    def test_attitude_gate_forwards_unchanged_after_sim_time_delay(self):
        from g1_sim.attitude_gate_node import AttitudeGateNode
        rclpy.init()
        gate = client = None
        executor = SingleThreadedExecutor()
        try:
            gate = AttitudeGateNode(parameter_overrides=[Parameter('delay_seconds', value=1.0)])
            client = Node('gate_client')
            received, statuses = [], []
            client.create_subscription(Imu, '/g1/ablation/delayed_attitude/imu', received.append, 100)
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            client.create_subscription(String, '/g1/ablation/delayed_attitude/gate_status', statuses.append, qos)
            executor.add_node(gate)
            executor.add_node(client)
            deadline = time.monotonic() + 10
            while gate.imu_pub.get_subscription_count() < 1 and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
            self.assertGreater(gate.imu_pub.get_subscription_count(), 0)
            imu = Imu()
            imu.header.frame_id = 'imu_link'
            imu.orientation.w = 1.0
            imu.orientation_covariance[0] = 0.01
            imu.angular_velocity.x = 0.42
            imu.linear_acceleration.z = 9.81
            imu.header.stamp.nanosec = 10_000_000
            gate.callback(imu)
            imu.header.stamp.nanosec = 900_000_000
            gate.callback(imu)
            self.assertEqual(gate.gate.published, 0)
            imu.header.stamp.sec, imu.header.stamp.nanosec = 1, 10_000_000
            gate.callback(imu)
            deadline = time.monotonic() + 10
            while not received and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
            self.assertEqual(gate.gate.published, 1)
            self.assertTrue(received)
            self.assertEqual(received[-1].header.stamp, imu.header.stamp)
            self.assertAlmostEqual(received[-1].angular_velocity.x, .42)
            self.assertAlmostEqual(received[-1].linear_acceleration.z, 9.81)
            np.testing.assert_array_equal(received[-1].orientation_covariance, imu.orientation_covariance)
            self.assertAlmostEqual(gate.gate.status()['first_forwarded_stamp_s'], 1.01)
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if gate is not None:
                gate.destroy_node()
            rclpy.shutdown()

    def test_display_grid_relay_preserves_original_occupancy(self):
        from nav_msgs.msg import OccupancyGrid
        from g1_sim.grid_visualization_node import GridVisualization
        rclpy.init()
        node = client = None
        executor = SingleThreadedExecutor()
        try:
            node = GridVisualization()
            client = Node('g1_display_grid_test')
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
            pub = client.create_publisher(OccupancyGrid, '/rtabmap/map', qos)
            seen = []
            client.create_subscription(OccupancyGrid, '/g1/visualization/occupancy_grid', seen.append, qos)
            executor.add_node(node)
            executor.add_node(client)
            msg = OccupancyGrid()
            msg.header.frame_id = 'map'
            msg.info.width, msg.info.height, msg.info.resolution = 2, 2, .05
            msg.info.origin.orientation.w = 1.
            msg.data = [-1, 0, 20, 100]
            deadline = time.monotonic() + 15
            while not seen and time.monotonic() < deadline:
                pub.publish(msg)
                executor.spin_once(timeout_sec=.1)
            self.assertTrue(seen, 'No display-only map received')
            self.assertAlmostEqual(seen[-1].info.origin.position.z, -.834)
            self.assertAlmostEqual(msg.info.origin.position.z, 0.)
            self.assertEqual(list(seen[-1].data), list(msg.data))
            self.assertEqual(seen[-1].header.frame_id, 'map')
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()

    @unittest.skipUnless(os.environ.get('DISPLAY'), 'Control panel test needs an X display (e.g. xvfb-run)')
    def test_control_panel_publishes_hold_and_stop(self):
        import tkinter as tk
        from geometry_msgs.msg import Twist
        from g1_sim.control_panel import ControlPanel, PanelNode
        rclpy.init()
        node = client = root = None
        executor = SingleThreadedExecutor()
        try:
            node = PanelNode()
            client = Node('g1_panel_listener_test')
            received = []
            client.create_subscription(Twist, '/g1/cmd_vel', received.append, 10)
            executor.add_node(client)
            root = tk.Tk()
            panel = ControlPanel(root, node)
            deadline = time.monotonic() + 10
            while node.pub.get_subscription_count() == 0 and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
            self.assertGreater(node.pub.get_subscription_count(), 0)
            panel.press('left')
            deadline = time.monotonic() + 10
            while not received and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
            self.assertTrue(received)
            self.assertAlmostEqual(received[-1].linear.x, .25)
            self.assertAlmostEqual(received[-1].angular.z, .15)
            panel.release()
            deadline = time.monotonic() + 10
            while (not received or received[-1].linear.x != 0.) and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
            self.assertEqual(received[-1].linear.x, 0.)
            self.assertEqual(received[-1].angular.z, 0.)
            panel.close()
            root = None
        finally:
            executor.shutdown()
            if root is not None:
                root.destroy()
            if client is not None:
                client.destroy_node()
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()

    def test_optional_viewer_respects_refresh_gate(self):
        rclpy.init()
        node = None
        viewer = MagicMock()
        viewer.is_running.return_value = True
        try:
            with patch('g1_sim.isolated_viewer.IsolatedViewer', return_value=viewer) as isolated:
                node = G1SimNode(parameter_overrides=[Parameter('viewer', value=True),
                                                       Parameter('viewer_max_fps', value=30.)])
                isolated.assert_called_once()
                node.viewer_rate.due = MagicMock(side_effect=[True, False, True])
                node.tick()
                node.tick()
                node.tick()
                self.assertEqual(viewer.submit.call_count, 2)
                self.assertEqual(node.viewer_rate.due.call_count, 3)
        finally:
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()

    def test_optional_viewer_sync_and_close(self):
        rclpy.init()
        node = None
        viewer = MagicMock()
        viewer.is_running.return_value = True
        try:
            with patch('g1_sim.isolated_viewer.IsolatedViewer', return_value=viewer) as isolated:
                node = G1SimNode(parameter_overrides=[Parameter('viewer', value=True),
                                                       Parameter('viewer_max_fps', value=30.)])
                isolated.assert_called_once()
                node.tick()
                viewer.submit.assert_called_once()
                command = JointState()
                command.name = ['left_elbow_joint']
                command.position = [0.8]
                node.on_command(command)
                actuator = node.sim.actuator_indices['left_elbow_joint']
                self.assertAlmostEqual(node.sim.data.ctrl[actuator], 0.8)
                viewer.is_running.return_value = False
                node.tick()
                self.assertIsNone(node.viewer)
                viewer.close.assert_called_once()
                node.tick()  # Closing the window leaves the simulation running headless.
        finally:
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
