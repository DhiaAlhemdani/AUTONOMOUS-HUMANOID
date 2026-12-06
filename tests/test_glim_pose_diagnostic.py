"""ROS-free geometry and timestamp tests for the live pose diagnostic."""
import importlib.util
import math
import struct
import contextlib
import io
import json
import sys
from unittest.mock import patch
from pathlib import Path
import types
import unittest

path = Path(__file__).resolve().parents[1] / 'tools/glim_diagnostics/compare_poses.py'
spec = importlib.util.spec_from_file_location('compare_poses', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def yaw(angle):
    return (0., 0., math.sin(angle / 2), math.cos(angle / 2))


def transformed(pose, offset, rot):
    p, q = pose
    return tuple(a + b for a, b in zip(m.rotate(rot, p), offset)), m.qmul(rot, q)


class PoseDiagnosticTest(unittest.TestCase):
    def test_rotated_translated_gauge_does_not_count_as_drift(self):
        series = m.PoseSeries()
        gt = [((1., 2., 3.), yaw(.1)), ((2., 3., 3.), yaw(.6)), ((4., 1., 3.), yaw(-1.))]
        est = [transformed(p, (3., -2., .5), yaw(1.)) for p in gt]
        times = [1_000_000_000, 2_000_000_000, 3_000_000_000]
        for t, p in zip(times, est):
            series.add(t, p)
        series.match(times, gt)
        result = series.result()
        self.assertEqual(result['matched'], 3)
        self.assertAlmostEqual(result['matched_sim_duration_s'], 2.)
        self.assertAlmostEqual(result['translation_error_m']['max'], 0., places=7)
        self.assertAlmostEqual(result['rotation_error_deg']['max'], 0., places=5)
        self.assertGreater(result['max_truth_displacement_m'], 3.)

    def test_known_drift_and_quaternion_double_cover(self):
        series = m.PoseSeries()
        identity = yaw(0.)
        times = [1_000_000_000, 2_000_000_000]
        truth = [((0., 0., 0.), identity), ((1., 0., 0.), identity)]
        series.add(times[0], truth[0])
        series.add(times[1], ((1.5, 0., 0.), tuple(-v for v in yaw(.2))))
        series.match(times, truth)
        result = series.result()
        self.assertAlmostEqual(result['translation_error_m']['last'], .5)
        self.assertAlmostEqual(result['rotation_error_deg']['last'], math.degrees(.2))

    def test_nearest_timestamp_is_bounded_and_late_truth_is_waited_for(self):
        series = m.PoseSeries(max_delta_ns=20)
        pose = ((0., 0., 0.), yaw(0.))
        series.add(101, pose)
        series.add(200, pose)
        series.add(0, pose)
        series.match([100], [pose])
        self.assertEqual(len(series.pending), 2)
        series.match([100, 110, 230], [pose, pose, pose])
        result = series.result()
        self.assertEqual(result['matched'], 1)
        self.assertEqual(result['unmatched'], 1)
        self.assertEqual(result['invalid'], 1)
        self.assertEqual(result['max_timestamp_difference_ms'], 0.000001)

    def test_matched_samples_include_raw_and_aligned_poses_and_signed_stamps(self):
        rows = []
        series = m.PoseSeries(max_delta_ns=20, on_match=rows.append)
        q = yaw(0.)
        truth = [((2., 0., 0.), q), ((3., 0., 0.), q)]
        series.add(100, ((7., 0., 0.), q))
        series.add(201, ((8.5, 0., 0.), q))
        series.match([102, 200, 210], [truth[0], truth[1], truth[1]])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['estimate_stamp_ns'], 100)
        self.assertEqual(rows[0]['truth_stamp_ns'], 102)
        self.assertEqual(rows[0]['truth_minus_estimate_stamp_ns'], 2)
        self.assertEqual(rows[1]['truth_minus_estimate_stamp_ns'], -1)
        self.assertEqual(rows[1]['truth_position_m'], (3., 0., 0.))
        self.assertEqual(rows[1]['estimate_position_m'], (8.5, 0., 0.))
        self.assertEqual(rows[1]['aligned_position_m'], (3.5, 0., 0.))
        self.assertEqual(rows[1]['translation_residual_m'], (.5, 0., 0.))
        self.assertEqual(rows[1]['translation_error_m'], .5)
        self.assertEqual(rows[1]['aligned_quaternion_xyzw'], q)

    def test_sample_sink_only_receives_matches(self):
        rows = []
        series = m.PoseSeries(max_delta_ns=5, on_match=rows.append)
        pose = ((0., 0., 0.), yaw(0.))
        series.add(100, pose)
        series.add(200, pose)
        series.match([90], [pose])
        self.assertEqual(rows, [])
        series.match([90, 101, 220], [pose, pose, pose])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['estimate_stamp_ns'], 100)
        self.assertEqual(series.result()['unmatched'], 1)

    def test_invalid_pose_and_quaternion_normalization(self):
        pos = types.SimpleNamespace(x=1., y=2., z=3.)
        quat = types.SimpleNamespace(x=0., y=0., z=0., w=2.)
        pose = types.SimpleNamespace(position=pos, orientation=quat)
        self.assertEqual(m.pose_from_ros(pose)[1], yaw(0.))
        quat.w = 0.
        with self.assertRaises(ValueError):
            m.pose_from_ros(pose)
        quat.w = float('nan')
        with self.assertRaises(ValueError):
            m.pose_from_ros(pose)

    def test_ros_wiring_uses_imu_truth_and_both_glim_streams(self):
        class Node:
            def __init__(self, name):
                self.callbacks = {}
                self.destroyed = False
            def create_subscription(self, kind, topic, callback, depth):
                self.callbacks[topic] = callback
            def destroy_node(self):
                self.destroyed = True
        node = Node('unused')
        stamp = types.SimpleNamespace(sec=1, nanosec=0)
        pos = types.SimpleNamespace(x=0., y=0., z=0.)
        quat = types.SimpleNamespace(x=0., y=0., z=0., w=1.)
        pose = types.SimpleNamespace(position=pos, orientation=quat)
        def msg(frame):
            return types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp, frame_id=frame), pose=pose)
        def spin_once(node, timeout_sec):
            node.callbacks['/g1/ground_truth/imu_pose'](msg('ground_truth_world'))
            node.callbacks['/glim_ros/pose'](msg('map'))
            odom = msg('odom')
            odom.child_frame_id = 'imu_link'
            odom.pose = types.SimpleNamespace(pose=pose)
            node.callbacks['/glim_ros/odom'](odom)
            active[0] = False
        active = [True]
        rclpy = types.ModuleType('rclpy')
        rclpy.init = lambda: None
        rclpy.shutdown = lambda: None
        rclpy.ok = lambda: active[0]
        rclpy.spin_once = spin_once
        mods = {'rclpy': rclpy, 'rclpy.node': types.SimpleNamespace(Node=lambda name: node),
                'geometry_msgs': types.ModuleType('geometry_msgs'),
                'geometry_msgs.msg': types.SimpleNamespace(PoseStamped=object),
                'nav_msgs': types.ModuleType('nav_msgs'),
                'nav_msgs.msg': types.SimpleNamespace(Odometry=object)}
        output = io.StringIO()
        with patch.dict(sys.modules, mods), patch.object(sys, 'argv', ['diagnostic', '--seconds', '1']), \
             contextlib.redirect_stdout(output):
            m.main()
        result = json.loads(output.getvalue().split('\n', 1)[1])
        self.assertEqual(result['local_odom_imu']['matched'], 1)
        self.assertEqual(result['global_pose_imu']['matched'], 1)
        self.assertTrue(node.destroyed)
        self.assertEqual(set(node.callbacks), {'/g1/ground_truth/imu_pose', '/glim_ros/odom', '/glim_ros/pose'})

    def test_jsonl_mode_emits_samples_and_final_without_map_subscription(self):
        class Node:
            def __init__(self): self.callbacks = {}; self.destroyed = False
            def create_subscription(self, kind, topic, callback, depth): self.callbacks[topic] = callback
            def destroy_node(self): self.destroyed = True
        for interrupted in (False, True):
            node, active = Node(), [True]
            stamp = types.SimpleNamespace(sec=1, nanosec=0)
            pose = types.SimpleNamespace(position=types.SimpleNamespace(x=1., y=2., z=3.),
                orientation=types.SimpleNamespace(x=0., y=0., z=0., w=1.))
            def msg(frame):
                return types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp, frame_id=frame), pose=pose)
            def spin_once(node, timeout_sec):
                node.callbacks['/g1/ground_truth/imu_pose'](msg('ground_truth_world'))
                node.callbacks['/glim_ros/pose'](msg('map'))
                odom = msg('odom')
                odom.child_frame_id = 'imu_link'
                odom.pose = types.SimpleNamespace(pose=pose)
                node.callbacks['/glim_ros/odom'](odom)
                if interrupted:
                    raise KeyboardInterrupt()
                active[0] = False
            rclpy = types.ModuleType('rclpy')
            rclpy.init = lambda: None
            rclpy.shutdown = lambda: None
            rclpy.ok = lambda: active[0]
            rclpy.spin_once = spin_once
            mods = {'rclpy': rclpy, 'rclpy.node': types.SimpleNamespace(Node=lambda name: node),
                    'geometry_msgs': types.ModuleType('geometry_msgs'),
                    'geometry_msgs.msg': types.SimpleNamespace(PoseStamped=object),
                    'nav_msgs': types.ModuleType('nav_msgs'),
                    'nav_msgs.msg': types.SimpleNamespace(Odometry=object)}
            output = io.StringIO()
            with patch.dict(sys.modules, mods), patch.object(sys, 'argv',
                    ['diagnostic', '--seconds', '1', '--samples-jsonl']), contextlib.redirect_stdout(output):
                m.main()
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(rows[0]['kind'], 'start')
            self.assertEqual(rows[0]['schema'], 'g1-glim-pose-samples-v1')
            samples = [row for row in rows if row['kind'] == 'sample']
            self.assertEqual({row['stream'] for row in samples}, {'local_odom_imu', 'global_pose_imu'})
            self.assertEqual(samples[0]['estimate_stamp_ns'], 1_000_000_000)
            self.assertEqual(rows[-1]['kind'], 'final')
            self.assertEqual(rows[-1]['capture_status'], 'interrupted' if interrupted else 'ros_shutdown')
            self.assertEqual(rows[-1]['local_odom_imu']['matched'], 1)
            self.assertNotIn('/glim_ros/map', node.callbacks)
            self.assertTrue(node.destroyed)

    def test_stream_stats_nonmonotonic_and_empty(self):
        stats = m.StreamStats()
        self.assertIsNone(stats.result(0)['received_hz_wall'])
        for stamp in (0, 10, 20, 20, 15):
            stats.add(stamp, 'imu_link')
        result = stats.result(2.)
        self.assertEqual(result['messages'], 5)
        self.assertEqual(result['invalid_stamp'], 1)
        self.assertEqual(result['nonincreasing_stamp'], 2)
        self.assertEqual(result['frames'], ['imu_link'])
        self.assertEqual(result['received_hz_wall'], 2.5)

    def test_point_time_sampler_handles_organized_cloud_padding_and_endianness(self):
        cloud = types.SimpleNamespace(width=2, height=2, point_step=8, row_step=20,
            is_bigendian=True, fields=[types.SimpleNamespace(name='time', datatype=7, count=1, offset=4)],
            data=bytearray(40))
        for idx, value in enumerate((0., .25, float('nan'), 0.)):
            struct.pack_into('>f', cloud.data, (idx // 2) * 20 + (idx % 2) * 8 + 4, value)
        result = m.sample_point_times(cloud)
        self.assertEqual(result['sampled'], 4)
        self.assertEqual(result['nonzero'], 1)
        self.assertEqual(result['nonfinite'], 1)
        self.assertEqual(result['max'], .25)
        cloud.data = cloud.data[:8]
        self.assertEqual(m.sample_point_times(cloud)['status'], 'empty_or_invalid_layout')
        cloud.fields = []
        self.assertEqual(m.sample_point_times(cloud)['status'], 'missing_or_not_float32')

    def test_telemetry_clock_rate_and_input_metadata(self):
        telemetry = m.Telemetry()
        def stamp(ns): return types.SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
        with patch.object(m.time, 'monotonic', side_effect=[10., 14.]):
            telemetry.clock_cb(types.SimpleNamespace(clock=stamp(1_000_000_000)))
            telemetry.clock_cb(types.SimpleNamespace(clock=stamp(3_000_000_000)))
        imu = types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp(2_000_000_000), frame_id='imu_link'),
            linear_acceleration=types.SimpleNamespace(x=0., y=0., z=9.81))
        telemetry.imu_cb(imu)
        cloud = types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp(2_000_000_000), frame_id='g1_tracking_link'),
            width=1, height=1, point_step=4, row_step=4, is_bigendian=False,
            fields=[types.SimpleNamespace(name='time', datatype=7, count=1, offset=0)], data=struct.pack('<f', 0.))
        telemetry.lidar_cb(cloud)
        result = telemetry.result(4., 0)
        self.assertEqual(result['real_time_factor_between_clock_samples'], .5)
        self.assertEqual(result['lidar']['sampled_point_times']['nonzero'], 0)
        self.assertAlmostEqual(result['imu']['first_finite_acceleration']['norm_m_s2'], 9.81)

    def test_telemetry_global_map_is_only_measured_when_subscribed(self):
        telemetry = m.Telemetry(False)
        result = telemetry.result(2., 0)
        self.assertFalse(result['global_map']['diagnostic_subscribed'])
        self.assertIsNone(result['global_map']['last_points'])
        self.assertIsNone(result['real_time_factor_between_clock_samples'])
        telemetry = m.Telemetry(True)
        stamp = types.SimpleNamespace(sec=1, nanosec=0)
        msg = types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp, frame_id='map'),
                                    width=10, height=1, data=bytes(160))
        telemetry.map_cb(msg)
        msg.width = 20
        telemetry.map_cb(msg)
        result = telemetry.result(1., 1)['global_map']
        self.assertEqual(result['first_points'], 10)
        self.assertEqual(result['last_points'], 20)
        self.assertEqual(result['max_points'], 20)
        self.assertEqual(result['last_payload_bytes'], 160)
        self.assertEqual(result['nonincreasing_stamp'], 1)

    def test_telemetry_wiring_optional_map_subscriber(self):
        class Node:
            def __init__(self): self.callbacks = {}
            def create_subscription(self, kind, topic, callback, qos): self.callbacks[topic] = callback
            def count_subscribers(self, topic): return int(topic in self.callbacks)
            def destroy_node(self): pass
        for subscribe_map in (False, True):
            node = Node()
            active = [True]
            def spin_once(node, timeout_sec): active[0] = False
            rclpy = types.ModuleType('rclpy')
            rclpy.init = lambda: None
            rclpy.shutdown = lambda: None
            rclpy.ok = lambda: active[0]
            rclpy.spin_once = spin_once
            qos = types.SimpleNamespace(qos_profile_sensor_data=object(), QoSProfile=lambda **kwargs: kwargs,
                 DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
                 ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1))
            mods = {'rclpy': rclpy, 'rclpy.node': types.SimpleNamespace(Node=lambda name: node),
                    'rclpy.qos': qos, 'geometry_msgs': types.ModuleType('geometry_msgs'),
                    'geometry_msgs.msg': types.SimpleNamespace(PoseStamped=object),
                    'nav_msgs': types.ModuleType('nav_msgs'), 'nav_msgs.msg': types.SimpleNamespace(Odometry=object),
                    'sensor_msgs': types.ModuleType('sensor_msgs'),
                    'sensor_msgs.msg': types.SimpleNamespace(Imu=object, PointCloud2=object),
                    'rosgraph_msgs': types.ModuleType('rosgraph_msgs'),
                    'rosgraph_msgs.msg': types.SimpleNamespace(Clock=object)}
            argv = ['diagnostic', '--seconds', '1', '--telemetry'] + (['--subscribe-map'] if subscribe_map else [])
            output = io.StringIO()
            with patch.dict(sys.modules, mods), patch.object(sys, 'argv', argv), contextlib.redirect_stdout(output):
                m.main()
            result = json.loads(output.getvalue().split('\n', 1)[1])
            self.assertEqual('/glim_ros/map' in node.callbacks, subscribe_map)
            self.assertEqual(result['telemetry']['global_map']['diagnostic_subscribed'], subscribe_map)
            self.assertEqual(result['telemetry']['global_map']['observed_subscribers_including_this_node'], int(subscribe_map))
            self.assertIn('/clock', node.callbacks)
            self.assertIn('/g1/glim/points', node.callbacks)
            self.assertIn('/g1/imu', node.callbacks)

    def test_empty_result_reports_no_metrics(self):
        result = m.PoseSeries().result()
        self.assertEqual(result['matched'], 0)
        self.assertIsNone(result['translation_error_m'])
        self.assertIsNone(result['rotation_error_deg'])


if __name__ == '__main__':
    unittest.main()
