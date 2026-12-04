"""Optional ROS/EGL SLAM smoke: graph growth and copied-map startup, not accuracy."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest


@unittest.skipUnless(os.environ.get('G1_TEST_SLAM') == '1', 'Needs ROS, RTAB-Map, EGL and a slow simulator')
class SlamIntegrationTest(unittest.TestCase):
    def test_mapping_then_copied_map_localization(self):
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rclpy.init()
            node = Node('g1_slam_integration_test')
            messages = []
            node.create_subscription(String, '/g1/slam/status', lambda msg: messages.append(json.loads(msg.data)), 10)

            def run(mode, directory, source=None):
                log_path = root / (mode + '.log')
                args = ['ros2', 'launch', 'g1_sim', 'slam.launch.py', 'mode:=' + mode,
                        'run_directory:=' + str(directory), 'viewer:=false']
                if source:
                    args.append('source_map:=' + str(source))
                messages.clear()
                with log_path.open('w+') as log:
                    process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        deadline = time.monotonic() + 300
                        while time.monotonic() < deadline and process.poll() is None:
                            rclpy.spin_once(node, timeout_sec=0.2)
                            if any(s['mode'] == mode and s['info_samples'] > 0 and s['graph_nodes'] >= 2
                                   and s['map_to_odom_tf_ever_seen'] and s['odom_to_tracking_tf_ever_seen']
                                   for s in messages):
                                break
                        log.flush()
                        log.seek(0)
                        output = log.read()[-20000:]
                        self.assertTrue(any(s['mode'] == mode and s['info_samples'] > 0 and s['graph_nodes'] >= 2
                                            and s['map_to_odom_tf_ever_seen'] and s['odom_to_tracking_tf_ever_seen']
                                            for s in messages), f'{mode} status did not become ready:\n{output}')
                    finally:
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGINT)
                        try:
                            process.wait(timeout=45)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                            self.fail(f'{mode} did not shut down gracefully; see {log_path}')
                self.assertEqual(process.returncode, 0, f'{mode} did not shut down cleanly')

            try:
                mapping = root / 'mapping'
                run('mapping', mapping)
                source = mapping / 'map.db'
                before = hashlib.sha256(source.read_bytes()).digest()
                run('localization', root / 'localization', source)
                self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            finally:
                node.destroy_node()
                rclpy.shutdown()
