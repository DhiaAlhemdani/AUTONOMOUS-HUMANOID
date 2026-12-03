"""Slow end-to-end smoke test: RTAB-Map must process a simulated RGB-D frame."""

import os
import signal
import subprocess
import tempfile
import time
import unittest


@unittest.skipUnless(os.environ.get('G1_TEST_MAPPING') == '1', 'Needs ROS, RTAB-Map and EGL')
class MappingIntegrationTest(unittest.TestCase):
    def test_rtabmap_processes_frames(self):
        import rclpy
        from rclpy.node import Node
        from rtabmap_msgs.msg import Info

        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, 'launch.log')
            with open(log_path, 'w+') as log:
                process = subprocess.Popen(
                    ['ros2', 'launch', 'g1_sim', 'mapping.launch.py', 'viewer:=false',
                     'database_path:=' + os.path.join(directory, 'rtabmap.db')],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rclpy.init()
                node = Node('g1_mapping_test')
                infos = []
                node.create_subscription(Info, '/rtabmap/info', infos.append, 10)
                try:
                    deadline = time.monotonic() + 90
                    while not infos and time.monotonic() < deadline and process.poll() is None:
                        rclpy.spin_once(node, timeout_sec=0.2)
                    log.flush()
                    log.seek(0)
                    output = log.read()[-12000:]
                    self.assertTrue(infos, 'No RTAB-Map info received; launch output:\n' + output)
                finally:
                    node.destroy_node()
                    rclpy.shutdown()
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()

    def test_sweep_moves_and_produces_multiple_map_nodes(self):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rtabmap_msgs.msg import MapGraph
        from nav_msgs.msg import OccupancyGrid
        from sensor_msgs.msg import PointCloud2
        from visualization_msgs.msg import MarkerArray
        from collections import deque
        import math
        import struct

        def has_3d_points(cloud):
            z_field = next((field for field in cloud.fields if field.name == 'z'), None)
            if not z_field or z_field.datatype != 7 or not cloud.width or not cloud.height:
                return False
            endian = '>' if cloud.is_bigendian else '<'
            total = cloud.width * cloud.height
            stride = max(1, total // 10000)
            z_values = []
            for i in range(0, total, stride):
                offset = (i // cloud.width) * cloud.row_step + (i % cloud.width) * cloud.point_step + z_field.offset
                if offset + 4 > len(cloud.data):
                    return False
                z = struct.unpack_from(endian + 'f', cloud.data, offset)[0]
                if math.isfinite(z):
                    z_values.append(z)
            return bool(z_values and max(z_values) - min(z_values) > 0.1)

        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, 'sweep.log')
            with open(log_path, 'w+') as log:
                process = subprocess.Popen(
                    ['ros2', 'launch', 'g1_sim', 'mapping.launch.py', 'viewer:=false',
                     'motion_mode:=kinematic_sweep', 'robot_visuals:=true',
                     'database_path:=' + os.path.join(directory, 'sweep.db')],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rclpy.init()
                node = Node('g1_sweep_mapping_test')
                poses, graphs = [], []
                grids, clouds, markers = deque(maxlen=1), deque(maxlen=1), deque(maxlen=1)
                node.create_subscription(PoseStamped, '/g1/ground_truth/base_pose', poses.append, 10)
                graph_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                       reliability=ReliabilityPolicy.RELIABLE)
                node.create_subscription(MapGraph, '/rtabmap/mapGraph', graphs.append, graph_qos)
                node.create_subscription(OccupancyGrid, '/rtabmap/map', grids.append, graph_qos)
                node.create_subscription(PointCloud2, '/rtabmap/cloud_map', clouds.append, graph_qos)
                node.create_subscription(MarkerArray, '/g1/visual_markers', markers.append, graph_qos)
                try:
                    deadline = time.monotonic() + 150
                    while time.monotonic() < deadline and process.poll() is None:
                        rclpy.spin_once(node, timeout_sec=0.2)
                        if (poses and poses[-1].pose.position.x >= 0.6
                                and any(len(graph.poses_id) >= 2 for graph in graphs)
                                and grids and grids[-1].info.width and grids[-1].info.height
                                and any(cell >= 0 for cell in grids[-1].data)
                                and clouds and has_3d_points(clouds[-1]) and markers):
                            break
                    log.flush()
                    log.seek(0)
                    output = log.read()[-12000:]
                    self.assertTrue(poses and poses[-1].pose.position.x >= 0.6,
                                    'Sweep did not reach 0.6 m; launch output:\n' + output)
                    self.assertTrue(any(len(graph.poses_id) >= 2 for graph in graphs),
                                    'RTAB-Map graph did not grow to two nodes; launch output:\n' + output)
                    self.assertTrue(grids and grids[-1].info.width and grids[-1].info.height
                                    and any(cell >= 0 for cell in grids[-1].data),
                                    'No non-empty occupancy grid; launch output:\n' + output)
                    self.assertTrue(clouds and clouds[-1].width * clouds[-1].height > 0,
                                    'No non-empty map cloud; launch output:\n' + output)
                    self.assertEqual(grids[-1].header.frame_id, 'map')
                    cloud = clouds[-1]
                    self.assertEqual(cloud.header.frame_id, 'map')
                    self.assertTrue(has_3d_points(cloud),
                                    'Map cloud lacks meaningful 3D height variation; launch output:\n' + output)
                    self.assertTrue(markers and len(markers[-1].markers) >= 30,
                                    'No G1 visual markers; launch output:\n' + output)
                    self.assertTrue(all(m.header.frame_id == 'odom' for m in markers[-1].markers))
                    evaluation = subprocess.run(['ros2', 'run', 'g1_sim', 'g1_evaluate_map'],
                                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                text=True, timeout=60)
                    self.assertEqual(evaluation.returncode, 0, evaluation.stdout + '\n' + output)
                    self.assertIn('Wall front', evaluation.stdout)
                    self.assertIn('Finite cloud points:', evaluation.stdout)
                finally:
                    node.destroy_node()
                    rclpy.shutdown()
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()

    def test_visual_odometry_sweep_tracks_and_grows_map(self):
        import json
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rtabmap_msgs.msg import MapGraph
        from std_msgs.msg import String
        from visualization_msgs.msg import MarkerArray
        from rclpy.time import Time
        from tf2_ros import Buffer, TransformListener, TransformException

        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, 'visual.log'), 'w+') as log:
                process = subprocess.Popen(
                    ['ros2', 'launch', 'g1_sim', 'mapping.launch.py', 'viewer:=false',
                     'motion_mode:=kinematic_sweep', 'odometry_source:=visual', 'robot_visuals:=true',
                     'database_path:=' + os.path.join(directory, 'vo.db')],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rclpy.init()
                node = Node('g1_vo_integration_test')
                reports, graphs, markers = [], [], []
                tf_buffer = Buffer()
                tf_listener = TransformListener(tf_buffer, node)
                has_robot_tf = False
                qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
                node.create_subscription(String, '/g1/visual_odom_comparison',
                                         lambda msg: reports.append(json.loads(msg.data)), qos)
                node.create_subscription(MapGraph, '/rtabmap/mapGraph', graphs.append, qos)
                node.create_subscription(MarkerArray, '/g1/visual_markers', markers.append, qos)
                try:
                    deadline = time.monotonic() + 240
                    while time.monotonic() < deadline and process.poll() is None:
                        rclpy.spin_once(node, timeout_sec=0.2)
                        metrics = reports[-1]['metrics'] if reports else None
                        try:
                            tf_buffer.lookup_transform('map', 'base_link', Time())
                            has_robot_tf = True
                        except TransformException:
                            pass
                        if (metrics and reports[-1]['matched_samples'] >= 3
                                and metrics['ground_truth_displacement_m'] >= 0.4
                                and metrics['visual_displacement_m'] >= 0.1
                                and any(len(graph.poses_id) >= 2 for graph in graphs)
                                and markers and has_robot_tf):
                            break
                    log.flush()
                    log.seek(0)
                    output = log.read()[-20000:]
                    report = reports[-1] if reports else None
                    self.assertIsNotNone(report, 'No VO comparison; launch output:\n' + output)
                    self.assertGreaterEqual(report['matched_samples'], 3, str(report) + '\n' + output)
                    self.assertIsNotNone(report['metrics'], str(report) + '\n' + output)
                    self.assertGreaterEqual(report['metrics']['ground_truth_displacement_m'], 0.4,
                                            str(report) + '\n' + output)
                    self.assertGreaterEqual(report['metrics']['visual_displacement_m'], 0.1,
                                            str(report) + '\n' + output)
                    self.assertTrue(any(len(graph.poses_id) >= 2 for graph in graphs),
                                    'Visual-odometry map graph did not grow; launch output:\n' + output)
                    self.assertTrue(has_robot_tf, 'No map-to-base TF for RViz; launch output:\n' + output)
                    self.assertTrue(markers and markers[-1].markers, 'No G1 markers; launch output:\n' + output)
                    self.assertTrue(all(m.header.frame_id == 'base_link' and m.frame_locked
                                        for m in markers[-1].markers))
                    evaluation = subprocess.run(['ros2', 'run', 'g1_sim', 'g1_evaluate_map', '--timeout', '20'],
                                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                text=True, timeout=30)
                    self.assertNotEqual(evaluation.returncode, 0, evaluation.stdout)
                    self.assertIn('requires ground-truth odom', evaluation.stdout)
                finally:
                    node.destroy_node()
                    rclpy.shutdown()
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
