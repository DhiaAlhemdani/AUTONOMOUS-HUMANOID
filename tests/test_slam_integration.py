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


@unittest.skipUnless(os.environ.get('G1_TEST_SLAM_EVAL') == '1', 'Needs ROS, RTAB-Map, EGL and a long simulator run')
class SlamEvaluationIntegrationTest(unittest.TestCase):
    def test_mapping_calibration_then_offset_localization(self):
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String
        from g1_sim.slam_evaluation import seal_calibration

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rclpy.init()
            node = Node('g1_slam_evaluation_integration_test')
            statuses = []
            node.create_subscription(String, '/g1/slam/status', lambda msg: statuses.append(json.loads(msg.data)), 10)

            def run(mode, directory, source=None):
                statuses.clear()
                args = ['ros2', 'launch', 'g1_sim', 'slam.launch.py', 'mode:=' + mode,
                        'run_directory:=' + str(directory), 'viewer:=false', 'evaluate:=true']
                if source:
                    args += ['source_map:=' + str(source), 'start:=offset']
                with (root / (mode + '.log')).open('w+') as log:
                    process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        deadline = time.monotonic() + 1200
                        while time.monotonic() < deadline and process.poll() is None:
                            rclpy.spin_once(node, timeout_sec=.2)
                            if mode == 'mapping':
                                if ((directory / 'calibration-draft.json').is_file()
                                        and any(s['mode'] == 'mapping' and (s['last_info_stamp_s'] or 0) >= 48
                                                for s in statuses)):
                                    break
                            elif (directory / 'localization-evaluation.json').is_file():
                                break
                        log.flush()
                        log.seek(0)
                        output = log.read()[-20000:]
                        expected = directory / ('calibration-draft.json' if mode == 'mapping' else 'localization-evaluation.json')
                        self.assertTrue(expected.is_file(), f'{mode} evaluation output missing:\n{output}')
                        if mode == 'mapping':
                            self.assertTrue(any(s['mode'] == 'mapping' and (s['last_info_stamp_s'] or 0) >= 48
                                                for s in statuses), 'Mapping did not reach loop end:\n' + output)
                    finally:
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGINT)
                        try:
                            process.wait(timeout=45)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                            self.fail(f'{mode} did not shut down gracefully')
                self.assertEqual(process.returncode, 0)

            try:
                mapping, localization = root / 'mapping', root / 'localization'
                run('mapping', mapping)
                source = mapping / 'map.db'
                before = hashlib.sha256(source.read_bytes()).digest()
                seal_calibration(mapping / 'calibration-draft.json')
                run('localization', localization, source)
                report = json.loads((localization / 'localization-evaluation.json').read_text())
                self.assertTrue(report['valid_for_analysis'], report)
                self.assertEqual(report['test_config']['slam_start'], 'offset')
                self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            finally:
                node.destroy_node()
                rclpy.shutdown()
