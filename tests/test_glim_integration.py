"""Opt-in live smoke test; this is not an accuracy or loop-closure test."""
import os
import importlib.util
import math
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest


def append_callback(target):
    """rclpy validates callback signatures; deque.append has no Python signature."""
    def callback(msg):
        target.append(msg)
    return callback


class MotionStats:
    """Observed displacement; truth is diagnostics only, never passed to SLAM."""
    def __init__(self):
        self.first = None
        self.last = None
        self.max_distance_m = 0.0
        self.count = 0
        self.min_z = None

    def update(self, position):
        xyz = (float(position.x), float(position.y), float(position.z))
        if not all(math.isfinite(v) for v in xyz):
            return
        if self.first is None:
            self.first = xyz
        self.last = xyz
        self.count += 1
        self.min_z = xyz[2] if self.min_z is None else min(self.min_z, xyz[2])
        self.max_distance_m = max(self.max_distance_m, math.dist(self.first, xyz))


def stop_launch(process, timeout=90):
    """Signal noninteractive ROS launch once; it forwards SIGINT to its children."""
    if process.poll() is None:
        try:
            process.send_signal(signal.SIGINT)
        except ProcessLookupError:
            pass  # Parent exited between poll and signal.
    try:
        return process.wait(timeout=timeout), False
    except subprocess.TimeoutExpired:
        # Last resort for a hung launch and descendants started in its new session.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return process.wait(), True


def shutdown_report(log_path, start_offset, returncode, forced):
    """Capture shutdown diagnostics separately from pre-shutdown trace output."""
    from collections import deque
    selected = deque(maxlen=80)
    tail = deque(maxlen=40)
    with open(log_path, 'rb') as stream:
        stream.seek(start_offset)
        for raw in stream:
            line = raw.decode('utf-8', 'replace').rstrip()
            tail.append(line[-2000:])
            lower = line.lower()
            if any(term in lower for term in (
                'waiting for', 'saving', 'saved', 'dump', 'error', 'critical',
                'warning', '[warn]', 'process has died', 'process has finished',
                'escalating', 'sigint', 'sigterm', 'sigkill', 'exception', 'traceback')):
                selected.append(line[-2000:])
    return (f'Launch exit code: {returncode}; forced process-group kill: {forced}\n'
            + ('\n'.join(selected) if selected else '(No matching shutdown log messages)')
            + '\nShutdown log tail:\n' + ('\n'.join(tail) if tail else '(empty)'))


@unittest.skipUnless(os.environ.get('G1_TEST_GLIM') == '1', 'Needs the GLIM overlay, ROS and simulator')
class GlimIntegrationTest(unittest.TestCase):
    def test_live_cloud_imu_odometry_tf_map_and_dump(self):
        from collections import deque
        from geometry_msgs.msg import PoseStamped, Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, PointCloud2
        from rosgraph_msgs.msg import Clock
        from rclpy.time import Time
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        from tf2_ros import Buffer, TransformListener
        import rclpy
        import struct

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = os.path.join(tmp, 'run')
            glim_backend = os.environ.get('G1_TEST_GLIM_BACKEND', 'cpu')
            self.assertIn(glim_backend, ('cpu', 'gpu'))
            physics = os.environ.get('G1_TEST_GLIM_PHYSICS', 'cpu')
            self.assertIn(physics, ('cpu', 'warp_cuda'))
            cuda_graph = os.environ.get('G1_TEST_GLIM_CUDA_GRAPH', 'false')
            self.assertIn(cuda_graph, ('true', 'false'))
            self.assertFalse(cuda_graph == 'true' and physics != 'warp_cuda')
            debug = os.environ.get('G1_TEST_GLIM_DEBUG', 'false')
            self.assertIn(debug, ('true', 'false'))
            log_path = os.path.join(tmp, 'launch.log')
            with open(log_path, 'w') as log:
                process = subprocess.Popen(['ros2', 'launch', 'g1_sim', 'glim_slam.launch.py',
                    'viewer:=false', 'physics_backend:=' + physics, 'cuda_graph:=' + cuda_graph,
                    'glim_debug:=' + debug, 'glim_backend:=' + glim_backend, 'run_directory:=' + output_dir],
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                node = velocity = listener = None
                initialized = False
                try:
                    rclpy.init()
                    initialized = True
                    node = Node('g1_glim_integration_test')
                    scans, imus, odom, maps, clocks = (deque(maxlen=10) for _ in range(5))
                    truth_motion, odom_motion = MotionStats(), MotionStats()
                    def receive_truth(msg):
                        truth_motion.update(msg.pose.position)
                    def receive_odom(msg):
                        odom.append(msg)
                        odom_motion.update(msg.pose.pose.position)
                    node.create_subscription(Clock, '/clock', append_callback(clocks), 10)
                    node.create_subscription(PointCloud2, '/g1/glim/points', append_callback(scans), 10)
                    node.create_subscription(Imu, '/g1/imu', append_callback(imus), 10)
                    node.create_subscription(Odometry, '/glim_ros/odom', receive_odom, 10)
                    node.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', receive_truth, 10)
                    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                     reliability=ReliabilityPolicy.RELIABLE)
                    node.create_subscription(PointCloud2, '/glim_ros/map', append_callback(maps), qos)
                    velocity = node.create_publisher(Twist, '/g1/cmd_vel', 10)
                    tf = Buffer()
                    listener = TransformListener(tf, node)
                    deadline = time.monotonic() + 300
                    last_command = 0
                    tf_ok = False
                    while time.monotonic() < deadline and process.poll() is None:
                        now = time.monotonic()
                        if clocks and clocks[-1].clock.sec >= 5 and now - last_command > 0.2:
                            cmd = Twist()
                            cmd.linear.x = 0.4
                            velocity.publish(cmd)
                            last_command = now
                        rclpy.spin_once(node, timeout_sec=0.1)
                        tf_ok = tf.can_transform('map', 'g1_tracking_link', Time())
                        if (scans and imus and odom and maps and maps[-1].width * maps[-1].height and tf_ok
                                and truth_motion.max_distance_m >= 0.15):
                            break
                    # Use a separate descriptor: seeking the child stdout descriptor
                    # would move its write offset and corrupt an in-progress trace.
                    diagnostic_path = Path(__file__).resolve().parent.parent / 'tools/glim_diagnostics/summarize.py'
                    size = os.path.getsize(log_path)
                    with open(log_path, 'rb') as reader:
                        startup = reader.read(min(size, 16000)).decode('utf-8', 'replace')
                        reader.seek(max(0, size - 16000))
                        tail = reader.read(min(size, 16000)).decode('utf-8', 'replace')
                        if diagnostic_path.is_file():
                            spec = importlib.util.spec_from_file_location('glim_diagnostic_summary', diagnostic_path)
                            module = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(module)
                            summary = module.Summary()
                            reader.seek(0)
                            remaining = size
                            while remaining:
                                line = reader.readline(remaining)
                                if not line:
                                    break
                                remaining -= len(line)
                                summary.consume(line.decode('utf-8', 'replace'))
                            detail = '\nStage summary: ' + str(summary.result())
                        else:
                            detail = '\nStage summary unavailable'
                    observed = (f'\nRecent samples (max 10): scans={len(scans)}, imu={len(imus)}, odom={len(odom)}, '
                                f'map_messages={len(maps)}, map_points={maps[-1].width * maps[-1].height if maps else 0}, '
                                f'latest_clock_sec={clocks[-1].clock.sec if clocks else None}, tf_ok={tf_ok}, '
                                f'truth_count={truth_motion.count}, truth_max_displacement_m={truth_motion.max_distance_m:.3f}, '
                                f'truth_min_tracking_z_m={truth_motion.min_z}, '
                                f'odom_count={odom_motion.count}, odom_max_displacement_m={odom_motion.max_distance_m:.3f}')
                    output = startup + '\n... log tail ...\n' + tail + detail + observed
                    print(detail + observed, flush=True)
                    if glim_backend == 'gpu':
                        self.assertIn('G1_GLIM_CUDA_PROBE', output)
                        self.assertIn('libodometry_estimation_gpu.so', output)
                    self.assertTrue(scans and scans[-1].width > 0, 'No GLIM scan\n' + output)
                    scan = scans[-1]
                    self.assertEqual(scan.header.frame_id, 'g1_tracking_link')
                    self.assertEqual([(f.name, f.offset) for f in scan.fields],
                                     [('x', 0), ('y', 4), ('z', 8), ('time', 12)])
                    self.assertTrue(all(struct.unpack_from('<f', scan.data, i * scan.point_step + 12)[0] == 0
                                        for i in range(scan.width)))
                    self.assertTrue(imus, 'No IMU\n' + output)
                    self.assertTrue(odom, 'No GLIM odometry\n' + output)
                    self.assertTrue(tf_ok, 'No map-to-tracking TF\n' + output)
                    self.assertGreaterEqual(truth_motion.max_distance_m, 0.15, 'Insufficient observed simulator motion\n' + output)
                    self.assertTrue(maps and maps[-1].width * maps[-1].height > 0, 'No global map\n' + output)
                    self.assertEqual(maps[-1].header.frame_id, 'map')
                finally:
                    try:
                        if velocity is not None:
                            velocity.publish(Twist())
                        listener = None
                        if node is not None:
                            node.destroy_node()
                        if initialized:
                            rclpy.shutdown()
                    finally:
                        # stdin=DEVNULL makes ros2 launch noninteractive, so it
                        # forwards our single parent-only SIGINT to its children.
                        # Group SIGINT would signal those children twice.
                        shutdown_offset = os.path.getsize(log_path)
                        returncode, forced = stop_launch(process)
                        shutdown_detail = shutdown_report(log_path, shutdown_offset, returncode, forced)
                        print('\nShutdown diagnostics:\n' + shutdown_detail, flush=True)
                        if forced:
                            self.fail('GLIM did not shut down within 90 seconds\n' + shutdown_detail)
                self.assertTrue(os.path.isdir(os.path.join(output_dir, 'dump')),
                                'GLIM did not save a dump\n' + shutdown_detail)
                dump = Path(output_dir) / 'dump'
                for name in ('graph.bin', 'values.bin', 'graph.txt'):
                    self.assertTrue((dump / name).is_file() and (dump / name).stat().st_size > 0,
                                    f'Missing or empty GLIM {name}\n' + shutdown_detail)
                self.assertTrue((dump / '000000').is_dir(),
                                'Missing first GLIM submap directory\n' + shutdown_detail)
