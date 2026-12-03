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

        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, 'sweep.log')
            with open(log_path, 'w+') as log:
                process = subprocess.Popen(
                    ['ros2', 'launch', 'g1_sim', 'mapping.launch.py', 'viewer:=false',
                     'motion_mode:=kinematic_sweep',
                     'database_path:=' + os.path.join(directory, 'sweep.db')],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rclpy.init()
                node = Node('g1_sweep_mapping_test')
                poses, graphs = [], []
                node.create_subscription(PoseStamped, '/g1/ground_truth/base_pose', poses.append, 10)
                graph_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                       reliability=ReliabilityPolicy.RELIABLE)
                node.create_subscription(MapGraph, '/rtabmap/mapGraph', graphs.append, graph_qos)
                try:
                    deadline = time.monotonic() + 150
                    while time.monotonic() < deadline and process.poll() is None:
                        rclpy.spin_once(node, timeout_sec=0.2)
                        if poses and poses[-1].pose.position.x >= 0.6 and any(
                                len(graph.poses_id) >= 2 for graph in graphs):
                            break
                    log.flush()
                    log.seek(0)
                    output = log.read()[-12000:]
                    self.assertTrue(poses and poses[-1].pose.position.x >= 0.6,
                                    'Sweep did not reach 0.6 m; launch output:\n' + output)
                    self.assertTrue(any(len(graph.poses_id) >= 2 for graph in graphs),
                                    'RTAB-Map graph did not grow to two nodes; launch output:\n' + output)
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
