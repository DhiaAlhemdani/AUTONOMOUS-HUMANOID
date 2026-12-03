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
