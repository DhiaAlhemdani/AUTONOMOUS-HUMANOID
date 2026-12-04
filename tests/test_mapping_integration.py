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
        from std_msgs.msg import String
        import json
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
                     'motion_mode:=kinematic_sweep', 'robot_visuals:=true', 'multi_lidar:=true',
                     'database_path:=' + os.path.join(directory, 'sweep.db')],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rclpy.init()
                node = Node('g1_sweep_mapping_test')
                poses, graphs = [], []
                grids, clouds, markers = deque(maxlen=1), deque(maxlen=1), deque(maxlen=1)
                scans, coverage = deque(maxlen=1), deque(maxlen=1)
                node.create_subscription(PoseStamped, '/g1/ground_truth/base_pose', poses.append, 10)
                graph_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                       reliability=ReliabilityPolicy.RELIABLE)
                node.create_subscription(MapGraph, '/rtabmap/mapGraph', graphs.append, graph_qos)
                node.create_subscription(OccupancyGrid, '/rtabmap/map', grids.append, graph_qos)
                node.create_subscription(PointCloud2, '/rtabmap/cloud_map', clouds.append, graph_qos)
                node.create_subscription(MarkerArray, '/g1/visual_markers', markers.append, graph_qos)
                node.create_subscription(PointCloud2, '/g1/lidar/combined', scans.append, 10)
                node.create_subscription(String, '/g1/lidar/wall_coverage', coverage.append, graph_qos)
                try:
                    deadline = time.monotonic() + 150
                    while time.monotonic() < deadline and process.poll() is None:
                        rclpy.spin_once(node, timeout_sec=0.2)
                        if (poses and poses[-1].pose.position.x >= 0.6
                                and any(len(graph.poses_id) >= 2 for graph in graphs)
                                and grids and grids[-1].info.width and grids[-1].info.height
                                and any(cell >= 0 for cell in grids[-1].data)
                                and clouds and has_3d_points(clouds[-1]) and markers
                                and scans and coverage and node.count_subscribers('/g1/lidar/combined') >= 2):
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
                    self.assertTrue(scans and scans[-1].header.frame_id == 'base_link'
                                    and has_3d_points(scans[-1]), 'No valid combined 3D LiDAR scan; launch output:\n' + output)
                    self.assertTrue(coverage and json.loads(coverage[-1].data)['accumulated_wall_cells']['union'] > 0)
                    self.assertGreaterEqual(node.count_subscribers('/g1/lidar/combined'), 2,
                                            'Mapper did not subscribe to combined LiDAR scan; launch output:\n' + output)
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

    def test_tethered_fusion_pipeline_produces_estimates(self):
        from collections import deque
        import math
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Imu, PointCloud2
        from nav_msgs.msg import Odometry
        from rtabmap_msgs.msg import Info
        from geometry_msgs.msg import PoseStamped

        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, 'fusion.log'), 'w+') as log:
                process = subprocess.Popen(
                    ['ros2', 'launch', 'g1_sim', 'mapping.launch.py', 'viewer:=false',
                     'motion_mode:=tethered_test', 'multi_lidar:=true', 'sensor_fusion:=true',
                     'evaluate_fusion:=true', 'fusion_ablation:=true',
                     'database_path:=' + os.path.join(directory, 'fusion.db')],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rclpy.init()
                node = Node('g1_fusion_pipeline_test')
                data = {name: deque(maxlen=100) for name in ('imu', 'geometry', 'icp', 'ekf', 'map', 'truth', 'delayed')}
                gate_status = deque(maxlen=1)
                startup_status = deque(maxlen=1)
                from std_msgs.msg import String
                from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
                import json
                gate_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
                node.create_subscription(String, '/g1/ablation/delayed_attitude/gate_status', gate_status.append, gate_qos)
                node.create_subscription(String, '/g1/fusion/startup_status', startup_status.append, gate_qos)
                for cls, topic, key in [(Imu, '/g1/fusion/imu', 'imu'),
                    (PointCloud2, '/g1/fusion/geometry', 'geometry'),
                    (Odometry, '/g1/fusion/icp_odom', 'icp'),
                    (Odometry, '/g1/fusion/odometry', 'ekf'),
                    (Odometry, '/g1/ablation/delayed_attitude/odometry', 'delayed'),
                    (Info, '/rtabmap/info', 'map'),
                    (PoseStamped, '/g1/ground_truth/base_pose', 'truth')]:
                    node.create_subscription(cls, topic, data[key].append, 10)
                try:
                    deadline = time.monotonic() + 240
                    while time.monotonic() < deadline and process.poll() is None:
                        rclpy.spin_once(node, timeout_sec=0.2)
                        if (all(data.values()) and len(data['icp']) >= 2 and data['truth'][-1].pose.position.x > 0.1
                                and gate_status and json.loads(gate_status[-1].data)['published'] > 0):
                            break
                    log.flush()
                    log.seek(0)
                    output = log.read()[-16000:]
                    for key in data:
                        self.assertTrue(data[key], f'No {key} from fusion pipeline; log:\n{output}')
                    self.assertGreaterEqual(len(data['icp']), 2, output)
                    for topic in ('/g1/fusion/geometry', '/g1/fusion/imu', '/g1/fusion/icp_odom'):
                        self.assertGreaterEqual(node.count_subscribers(topic), 2,
                                                f'Estimator missing subscription to {topic}; log:\n{output}')
                    self.assertGreater(data['truth'][-1].pose.position.x, 0.1, output)
                    self.assertTrue(startup_status, output)
                    self.assertEqual(json.loads(startup_status[-1].data)['state'], 'ready', output)
                    self.assertEqual(json.loads(startup_status[-1].data)['missing_links'], [], output)
                    self.assertEqual(json.loads(startup_status[-1].data)['bootstrap_clock_ns'], 1, output)
                    self.assertTrue(gate_status, output)
                    status = json.loads(gate_status[-1].data)
                    self.assertGreater(status['published'], 0, output)
                    self.assertGreaterEqual(status['first_forwarded_stamp_s'] + 1e-9, status['first_stamp_s'] + 1.0)
                    self.assertEqual(data['delayed'][-1].child_frame_id, 'g1_tracking_link')
                    self.assertEqual(data['geometry'][-1].header.frame_id, 'g1_tracking_link')
                    self.assertEqual(data['ekf'][-1].header.frame_id, 'odom')
                    self.assertEqual(data['ekf'][-1].child_frame_id, 'g1_tracking_link')
                    pose = data['ekf'][-1].pose.pose.position
                    self.assertTrue(all(math.isfinite(x) for x in (pose.x, pose.y, pose.z)))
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
