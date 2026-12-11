"""Slow end-to-end smoke test: RTAB-Map must process a simulated RGB-D frame."""

import os

os.environ.setdefault('G1_MARS_SCENE', '0')  # non-Mars test modes; see tests/__init__.py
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
                node.create_subscription(OccupancyGrid, '/rtabmap/map', lambda m: grids.append(m), graph_qos)
                node.create_subscription(PointCloud2, '/rtabmap/cloud_map', lambda m: clouds.append(m), graph_qos)
                node.create_subscription(MarkerArray, '/g1/visual_markers', lambda m: markers.append(m), graph_qos)
                node.create_subscription(PointCloud2, '/g1/lidar/combined', lambda m: scans.append(m), 10)
                node.create_subscription(String, '/g1/lidar/wall_coverage', lambda m: coverage.append(m), graph_qos)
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
            recording = os.path.join(directory, 'recording.sqlite')
            with open(os.path.join(directory, 'fusion.log'), 'w+') as log:
                process = subprocess.Popen(
                    ['ros2', 'launch', 'g1_sim', 'mapping.launch.py', 'viewer:=false',
                     'motion_mode:=tethered_test', 'multi_lidar:=true', 'sensor_fusion:=true',
                     'evaluate_fusion:=true', 'fusion_ablation:=true',
                     'fusion_recording_path:=' + recording,
                     'fusion_recording_duration:=12.0',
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
                node.create_subscription(String, '/g1/ablation/delayed_attitude/gate_status', lambda m: gate_status.append(m), gate_qos)
                node.create_subscription(String, '/g1/fusion/startup_status', lambda m: startup_status.append(m), gate_qos)
                for cls, topic, key in [(Imu, '/g1/fusion/imu', 'imu'),
                    (PointCloud2, '/g1/fusion/geometry', 'geometry'),
                    (Odometry, '/g1/fusion/icp_odom', 'icp'),
                    (Odometry, '/g1/fusion/odometry', 'ekf'),
                    (Odometry, '/g1/ablation/delayed_attitude/odometry', 'delayed'),
                    (Info, '/rtabmap/info', 'map'),
                    (PoseStamped, '/g1/ground_truth/base_pose', 'truth')]:
                    node.create_subscription(cls, topic, lambda m, _k=key: data[_k].append(m), 10)
                try:
                    # The recorder must outlive this window (its cap is 1740 s) so a
                    # late write still lands; its own give-up is surfaced via lifelines.
                    deadline = time.monotonic() + 1800
                    while time.monotonic() < deadline and process.poll() is None:
                        rclpy.spin_once(node, timeout_sec=0.2)
                        if (all(data.values()) and len(data['icp']) >= 2 and data['truth'][-1].pose.position.x > 0.1
                                and gate_status and json.loads(gate_status[-1].data)['published'] > 0
                                and os.path.isfile(recording)):
                            break
                        # The recorder never recovers once it rejects the file or
                        # exits - fail fast with its reason instead of burning the
                        # whole 1800 s deadline first. Peek through a separate
                        # handle: seeking the shared fd would move the child's
                        # write offset and corrupt the log.
                        with open(os.path.join(directory, 'fusion.log'), 'rb') as peek:
                            peek.seek(0, os.SEEK_END)
                            peek.seek(max(0, peek.tell() - 16384))
                            tail = peek.read().decode(errors='replace')
                        if 'Fusion recording failed' in tail or (
                                'g1_fusion_recorder' in tail and 'process has died' in tail):
                            break
                    log.flush()
                    log.seek(0)
                    text = log.read()
                    output = text[-16000:]
                    # The tail alone hides anything older than a few seconds of ICP
                    # spam; surface the recorder's fate and how far sim time got.
                    lifelines = [line for line in text.splitlines() if any(key in line for key in (
                        'g1_fusion_recorder', 'Fusion recording failed', 'starting simulation',
                        'ROS graph ready', 'died', 'Traceback'))]
                    stamp = data['truth'][-1].header.stamp if data['truth'] else None
                    reached = stamp.sec + stamp.nanosec * 1e-9 if stamp else -1.0
                    output = (f'sim_truth_reached={reached:.2f}s truths={len(data["truth"])} '
                              f'gate={gate_status[-1].data if gate_status else None} '
                              f'startup={startup_status[-1].data if startup_status else None}\n'
                              f'lifelines({len(lifelines)}):\n' + '\n'.join(lifelines[-25:])
                              + '\n--- tail ---\n' + output)
                    for key in data:
                        self.assertTrue(data[key], f'No {key} from fusion pipeline; log:\n{output}')
                    self.assertGreaterEqual(len(data['icp']), 2, output)
                    for topic in ('/g1/fusion/geometry', '/g1/fusion/imu', '/g1/fusion/icp_odom'):
                        self.assertGreaterEqual(node.count_subscribers(topic), 2,
                                                f'Estimator missing subscription to {topic}; log:\n{output}')
                    self.assertGreater(data['truth'][-1].pose.position.x, 0.1, output)
                    self.assertTrue(os.path.isfile(recording), 'Fusion recording did not finish; log:\n' + output)
                    from g1_sim.fusion_recording import load_recording
                    metadata, recorded_events = load_recording(recording)
                    # Scaled from the 27 s baseline (2000/200/6000) for the 12 s window;
                    # counts are sim-stamped, so laptop and CI see identical numbers.
                    self.assertGreater(metadata['streams']['imu']['count'], 850)
                    self.assertGreater(metadata['streams']['icp']['count'], 85)
                    self.assertGreater(len(recorded_events), 2600)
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


@unittest.skipUnless(os.environ.get('G1_TEST_MAPPING') == '1', 'Needs ROS and robot_localization')
class FusionReplayIntegrationTest(unittest.TestCase):
    def test_replay_four_ekfs_from_identical_synthetic_cdr(self):
        import json
        from rclpy.serialization import serialize_message
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import PoseStamped, TransformStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu
        from tf2_msgs.msg import TFMessage
        from g1_sim.fusion_recording import write_recording

        with tempfile.TemporaryDirectory() as directory:
            path, report = os.path.join(directory, 'input.sqlite'), os.path.join(directory, 'report.json')
            debug_directory = os.path.join(directory, 'debug')
            events = []
            for i in range(1, 201):
                ns = i * 10_000_000
                stamp = Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
                tf = TransformStamped()
                tf.header.frame_id, tf.child_frame_id, tf.header.stamp = 'g1_tracking_link', 'imu_link', stamp
                tf.transform.rotation.w = 1.0
                transform = TFMessage(transforms=[tf])
                gt = PoseStamped()
                gt.header.frame_id, gt.header.stamp = 'ground_truth_world', stamp
                gt.pose.orientation.w = 1.0
                imu = Imu()
                imu.header.frame_id, imu.header.stamp = 'imu_link', stamp
                imu.orientation.w = 1.0
                imu.orientation_covariance[0] = imu.orientation_covariance[4] = imu.orientation_covariance[8] = 0.01
                imu.angular_velocity_covariance[0] = imu.angular_velocity_covariance[4] = imu.angular_velocity_covariance[8] = 0.0001
                imu.linear_acceleration_covariance[0] = imu.linear_acceleration_covariance[4] = imu.linear_acceleration_covariance[8] = 0.01
                imu.linear_acceleration.z = 9.80665
                for kind, msg in [('tf', transform), ('truth', gt), ('imu', imu)]:
                    events.append((kind, ns, bytes(serialize_message(msg))))
                if i % 10 == 0:
                    odom = Odometry()
                    odom.header.frame_id, odom.child_frame_id, odom.header.stamp = 'odom', 'g1_tracking_link', stamp
                    odom.pose.pose.orientation.w = 1.0
                    for j in range(6):
                        odom.pose.covariance[j * 7] = 0.001
                    events.append(('icp', ns, bytes(serialize_message(odom))))
            write_recording(path, events, {'duration_s': 2.0, 'test_config': {'synthetic_test': True}})
            env = dict(os.environ, ROS_DOMAIN_ID='53')
            run = subprocess.run(['ros2', 'launch', 'g1_sim', 'fusion_replay.launch.py',
                                  'recording_path:=' + path, 'report_path:=' + report,
                                  'debug_directory:=' + debug_directory],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=150)
            self.assertTrue(os.path.isfile(report), run.stdout[-25000:])
            with open(report) as stream:
                result = json.load(stream)
            mismatched = {topic: {'sent': v['sent'], 'witness': v['witness']}
                          for topic, v in result['transport_witness'].items() if not v['matches']}
            self.assertTrue(result['valid'], json.dumps(
                {'gate': result['gate'], 'mismatched_topics': mismatched,
                 'cross_route': result['cross_route'], 'output_samples': result['output_samples']},
                indent=2, allow_nan=False) + '\n' + run.stdout[-20000:])
            self.assertTrue(all(v['matches'] for v in result['transport_witness'].values()),
                            f"mismatched: {list(mismatched)}")
            self.assertTrue(all(n > 2 for n in result['output_samples'].values()),
                            f"output_samples: {result['output_samples']}")
            self.assertEqual(result['gate']['first_forwarded_stamp_s'], 1.01,
                             f"gate: {result['gate']}")
            self.assertGreater(result['common_time']['common_samples'], 2)
            from g1_sim.summarize_replay_debug import summarize_lines
            for mode in ('baseline', 'no_imu', 'no_attitude', 'delayed'):
                with open(os.path.join(debug_directory, mode + '.log')) as stream:
                    summary = summarize_lines(stream)
                self.assertTrue(summary['callback_markers'], run.stdout[-25000:])
                self.assertIn('odometryCallback:odom0', summary['callback_markers'])


@unittest.skipUnless(os.environ.get('G1_TEST_KISS_LIDAR') == '1',
                     'Needs ROS, KISS-ICP, RTAB-Map and a slow CPU simulator')
class KissLidarMappingIntegrationTest(unittest.TestCase):
    def test_scan_only_walking_feeds_kiss_and_rtabmap_without_rgbd(self):
        from collections import deque
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image, PointCloud2
        from rtabmap_msgs.msg import Info

        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, 'kiss-lidar.log'), 'w+') as log:
                process = subprocess.Popen(
                    ['ros2', 'launch', 'g1_sim', 'walking_slam.launch.py', 'viewer:=false',
                     'physics_backend:=cpu', 'odometry_backend:=kiss',
                     'run_directory:=' + os.path.join(directory, 'map')],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rclpy.init()
                node = Node('g1_kiss_lidar_mapping_test')
                scans, odoms, infos, images = [], [], [], []
                map_clouds = deque(maxlen=3)
                node.create_subscription(PointCloud2, '/g1/fusion/lidar_geometry', scans.append, 10)
                node.create_subscription(Odometry, '/g1/fusion/icp_odom', odoms.append, 10)
                node.create_subscription(Info, '/rtabmap/info', infos.append, 10)
                qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
                node.create_subscription(PointCloud2, '/rtabmap/cloud_map', map_clouds.append, qos)
                node.create_subscription(Image, '/g1/camera/rgb/image_raw', images.append, 10)
                try:
                    deadline = time.monotonic() + 180
                    while time.monotonic() < deadline and process.poll() is None:
                        rclpy.spin_once(node, timeout_sec=0.2)
                        if scans and odoms and infos and any(c.width * c.height > 0 for c in map_clouds):
                            break
                    log.flush(); log.seek(0)
                    output = log.read()[-20000:]
                    self.assertTrue(scans and scans[-1].header.frame_id == 'g1_tracking_link', output)
                    self.assertTrue(odoms and odoms[-1].child_frame_id == 'g1_tracking_link', output)
                    self.assertTrue(infos, 'RTAB-Map did not process scan-only input:\n' + output)
                    self.assertTrue(any(c.width * c.height > 0 for c in map_clouds),
                                    'No non-empty assembled LiDAR map cloud:\n' + output)
                    self.assertFalse(images, 'Unexpected camera images')
                    self.assertEqual(node.count_publishers('/g1/camera/rgb/image_raw'), 0)
                    self.assertEqual(node.count_publishers('/g1/camera/depth/image_raw'), 0)
                    self.assertGreaterEqual(node.count_subscribers('/g1/fusion/lidar_geometry'), 2)
                finally:
                    node.destroy_node(); rclpy.shutdown()
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL); process.wait()
