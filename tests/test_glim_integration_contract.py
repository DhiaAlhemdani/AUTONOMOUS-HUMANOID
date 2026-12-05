"""Run the GLIM test's ROS setup against Jazzy-like signature validation."""
from collections import deque
from contextlib import redirect_stdout
import importlib.util
import inspect
import io
from pathlib import Path
import signal
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

PATH = Path(__file__).with_name('test_glim_integration.py')
spec = importlib.util.spec_from_file_location('glim_live_test_contract', PATH)
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)


def fake_ros(node):
    rclpy = types.ModuleType('rclpy')
    rclpy.init = MagicMock()
    rclpy.shutdown = MagicMock()
    rclpy.spin_once = MagicMock()
    modules = {'rclpy': rclpy}
    def module(name, **values):
        m = types.ModuleType(name)
        m.__dict__.update(values)
        modules[name] = m
    for name in ('geometry_msgs', 'nav_msgs', 'sensor_msgs', 'rosgraph_msgs'):
        module(name)
    msg = type('Message', (), {})
    module('geometry_msgs.msg', Twist=msg, PoseStamped=msg)
    module('nav_msgs.msg', Odometry=msg)
    module('sensor_msgs.msg', Imu=msg, PointCloud2=msg)
    module('rosgraph_msgs.msg', Clock=msg)
    module('rclpy.node', Node=lambda _: node)
    module('rclpy.time', Time=msg)
    enum = types.SimpleNamespace(TRANSIENT_LOCAL=1, RELIABLE=1)
    module('rclpy.qos', QoSProfile=lambda **kwargs: kwargs, DurabilityPolicy=enum, ReliabilityPolicy=enum)
    module('tf2_ros', Buffer=msg, TransformListener=lambda *_: object())
    return modules, rclpy


class LiveTestStartupContract(unittest.TestCase):
    def test_deque_wrapper_has_signature_and_stores_messages(self):
        values = deque(maxlen=2)
        callback = live.append_callback(values)
        inspect.signature(callback).bind(object())
        callback(1)
        callback(2)
        callback(3)
        self.assertEqual(list(values), [2, 3])

    def test_motion_stats_ignore_nonfinite_and_measure_displacement(self):
        motion = live.MotionStats()
        motion.update(types.SimpleNamespace(x=float('nan'), y=0, z=0))
        self.assertEqual(motion.count, 0)
        motion.update(types.SimpleNamespace(x=1, y=2, z=3))
        motion.update(types.SimpleNamespace(x=1.3, y=2.4, z=3))
        self.assertEqual(motion.count, 2)
        self.assertAlmostEqual(motion.max_distance_m, 0.5)
        self.assertEqual(motion.min_z, 3)

    def test_all_real_subscription_setup_callbacks_pass_signature_validation(self):
        node = MagicMock()
        topics = []
        def subscribe(_type, topic, callback, _qos):
            inspect.signature(callback).bind(object())  # rclpy.subscription.Subscription.callback
            topics.append(topic)
        node.create_subscription.side_effect = subscribe
        process = MagicMock(pid=12345)
        process.poll.return_value = 0  # simulate process exit; avoids a real ROS spin loop
        modules, rclpy = fake_ros(node)
        test = live.GlimIntegrationTest('test_live_cloud_imu_odometry_tf_map_and_dump')
        with patch.dict(sys.modules, modules), patch.dict('os.environ', {'G1_TEST_GLIM_BACKEND': 'cpu', 'G1_TEST_GLIM_PHYSICS': 'cpu',
                                       'G1_TEST_GLIM_CUDA_GRAPH': 'false', 'G1_TEST_GLIM_DEBUG': 'false'}), \
             patch.object(live.subprocess, 'Popen', return_value=process), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(AssertionError, 'No GLIM scan'):
                test.test_live_cloud_imu_odometry_tf_map_and_dump()
        self.assertEqual(topics, ['/clock', '/g1/glim/points', '/g1/imu', '/glim_ros/odom',
                                  '/g1/ground_truth/tracking_pose', '/glim_ros/map'])
        node.destroy_node.assert_called_once()
        rclpy.shutdown.assert_called_once()
        process.wait.assert_called_once_with(timeout=90)

    def test_mocked_end_to_end_test_reaches_map_and_shutdown_checks(self):
        # This exercises the test harness, not GLIM, ROS middleware or mapping.
        node = MagicMock()
        callbacks = {}
        def subscribe(_type, topic, callback, _qos):
            inspect.signature(callback).bind(object())
            callbacks[topic] = callback
        node.create_subscription.side_effect = subscribe
        process = MagicMock(pid=12345)
        process.poll.return_value = None
        modules, rclpy = fake_ros(node)
        class Twist:
            def __init__(self):
                self.linear = types.SimpleNamespace(x=0.0)
        modules['geometry_msgs.msg'].Twist = Twist
        tf = MagicMock()
        tf.can_transform.return_value = True
        modules['tf2_ros'].Buffer = lambda: tf
        spin_count = 0
        def spin(*_args, **_kwargs):
            nonlocal spin_count
            spin_count += 1
            fields = [types.SimpleNamespace(name=n, offset=i * 4) for i, n in enumerate(('x', 'y', 'z', 'time'))]
            scan = types.SimpleNamespace(width=1, point_step=16, data=bytes(16), fields=fields,
                                         header=types.SimpleNamespace(frame_id='g1_tracking_link'))
            point_map = types.SimpleNamespace(width=1, height=1, header=types.SimpleNamespace(frame_id='map'))
            callbacks['/clock'](types.SimpleNamespace(clock=types.SimpleNamespace(sec=6)))
            callbacks['/g1/glim/points'](scan)
            callbacks['/g1/imu'](object())
            position0 = types.SimpleNamespace(x=0., y=0., z=1.)
            position1 = types.SimpleNamespace(x=.4, y=0., z=1.)
            position = position0 if spin_count == 1 else position1
            callbacks['/glim_ros/odom'](types.SimpleNamespace(pose=types.SimpleNamespace(pose=types.SimpleNamespace(position=position))))
            callbacks['/g1/ground_truth/tracking_pose'](types.SimpleNamespace(pose=types.SimpleNamespace(position=position)))
            if spin_count > 1:
                callbacks['/glim_ros/map'](point_map)
        rclpy.spin_once.side_effect = spin
        def launch(command, **_kwargs):
            output = next(arg.split(':=', 1)[1] for arg in command if arg.startswith('run_directory:='))
            dump = Path(output) / 'dump'
            dump.mkdir(parents=True)
            for name in ('graph.bin', 'values.bin', 'graph.txt'):
                (dump / name).write_text('fake data')
            (dump / '000000').mkdir()
            return process
        test = live.GlimIntegrationTest('test_live_cloud_imu_odometry_tf_map_and_dump')
        with patch.dict(sys.modules, modules), patch.dict('os.environ', {'G1_TEST_GLIM_BACKEND': 'cpu', 'G1_TEST_GLIM_PHYSICS': 'cpu',
                                       'G1_TEST_GLIM_CUDA_GRAPH': 'false', 'G1_TEST_GLIM_DEBUG': 'false'}), \
             patch.object(live.subprocess, 'Popen', side_effect=launch) as popen, \
             patch.object(live.os, 'killpg') as kill, redirect_stdout(io.StringIO()):
            test.test_live_cloud_imu_odometry_tf_map_and_dump()
        self.assertEqual(popen.call_args.kwargs['stdin'], live.subprocess.DEVNULL)
        self.assertTrue(popen.call_args.kwargs['start_new_session'])
        self.assertEqual(len(callbacks), 6)
        sent = [call.args[0].linear.x for call in node.create_publisher.return_value.publish.call_args_list]
        self.assertEqual(sent, [0.4, 0.0])
        kill.assert_not_called()
        process.send_signal.assert_called_once_with(signal.SIGINT)
        process.wait.assert_called_once_with(timeout=90)
        rclpy.shutdown.assert_called_once()

    def test_setup_exception_stops_and_reaps_child(self):
        node = MagicMock()
        node.create_subscription.side_effect = ValueError('subscription setup failed')
        process = MagicMock(pid=12345)
        process.poll.return_value = None
        modules, rclpy = fake_ros(node)
        test = live.GlimIntegrationTest('test_live_cloud_imu_odometry_tf_map_and_dump')
        with patch.dict(sys.modules, modules), patch.dict('os.environ', {'G1_TEST_GLIM_BACKEND': 'cpu', 'G1_TEST_GLIM_PHYSICS': 'cpu',
                                       'G1_TEST_GLIM_CUDA_GRAPH': 'false', 'G1_TEST_GLIM_DEBUG': 'false'}), \
             patch.object(live.subprocess, 'Popen', return_value=process), patch.object(live.os, 'killpg') as kill:
            with self.assertRaisesRegex(ValueError, 'subscription setup failed'):
                test.test_live_cloud_imu_odometry_tf_map_and_dump()
        node.destroy_node.assert_called_once()
        rclpy.shutdown.assert_called_once()
        kill.assert_not_called()
        process.send_signal.assert_called_once_with(signal.SIGINT)
        process.wait.assert_called_once_with(timeout=90)


if __name__ == '__main__':
    unittest.main()
