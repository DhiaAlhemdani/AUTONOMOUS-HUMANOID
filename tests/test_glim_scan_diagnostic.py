"""ROS-free tests for timestamped adapter scans and conditional predictions."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / 'tools/glim_diagnostics/compare_poses.py'
spec = importlib.util.spec_from_file_location('scan_compare_poses', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def cloud(points):
    fields = [types.SimpleNamespace(name=n, datatype=7, count=1, offset=i*4)
              for i, n in enumerate(('x', 'y', 'z', 'time'))]
    data = b''.join(struct.pack('<ffff', *p, 0.) for p in points)
    return types.SimpleNamespace(width=len(points), height=1, point_step=16,
        row_step=16*len(points), is_bigendian=False, fields=fields, data=data,
        header=types.SimpleNamespace(frame_id='g1_tracking_link',
                 stamp=types.SimpleNamespace(sec=1, nanosec=2)))


def config():
    return {'status': 'loaded', 'distance_near_thresh': .5, 'distance_far_thresh': 100.,
            'random_downsample_target': 10000, 'random_downsample_rate': .1,
            'use_random_grid_downsampling': True}


class ScanDiagnosticTest(unittest.TestCase):
    def test_real_repository_config_and_missing_file(self):
        conf = m.read_scan_config(str(path.parents[2] / 'src/g1_sim/glim_config/config_preprocess.json'))
        self.assertEqual(conf['status'], 'loaded')
        self.assertEqual(conf['random_downsample_target'], 10000)
        self.assertTrue(conf['use_random_grid_downsampling'])
        self.assertEqual(len(conf['sha256']), 64)
        self.assertEqual(m.read_scan_config('/missing/config.json')['status'], 'unavailable')
        with tempfile.NamedTemporaryFile(mode='w') as f:
            f.write('{"preprocess": {"distance_near_thresh": 1}}'); f.flush()
            self.assertEqual(m.read_scan_config(f.name)['status'], 'unavailable')

    def test_pass_through_count_and_strict_range_boundaries(self):
        msg = cloud([(0., 0., 0.), (.5, 0., 0.), (.75, 0., 0.),
                     (100., 0., 0.), (101., 0., 0.), (math.nan, 0., 0.)])
        r = m.scan_counts(msg, config())
        self.assertEqual(r['observed_input_points'], 6)
        self.assertEqual(r['finite_xyz_points'], 5)
        self.assertEqual(r['nonfinite_xyz_points'], 1)
        self.assertEqual(r['input_points_at_or_inside_near'], 2)
        self.assertEqual(r['input_points_at_or_beyond_far'], 2)
        self.assertEqual(r['input_points_within_range'], 1)
        self.assertEqual(r['predicted_downsampled_points'], 6)
        self.assertEqual(r['predicted_filtered_points'], 1)
        self.assertEqual(r['prediction_status'], 'random_grid_passthrough_assuming_config_and_delivery')

    def test_sampling_threshold_and_unavailable_config_do_not_claim_glim_counts(self):
        for count, predicted in ((5760, 5760), (10101, 10101), (10102, None)):
            msg = cloud([(1., 0., 0.)] * count)
            self.assertEqual(m.scan_counts(msg, config())['predicted_downsampled_points'], predicted)
        cfg = config(); cfg['use_random_grid_downsampling'] = False
        self.assertIsNone(m.scan_counts(cloud([(1., 0., 0.)]), cfg)['predicted_filtered_points'])
        cfg = config(); cfg['random_downsample_target'] = 0; cfg['random_downsample_rate'] = .99
        self.assertEqual(m.scan_counts(cloud([(1., 0., 0.)]), cfg)['predicted_filtered_points'], 1)
        r = m.scan_counts(cloud([(1., 0., 0.)]), {'status': 'unavailable'})
        self.assertEqual(r['observed_input_points'], 1)
        self.assertNotIn('input_points_within_range', r)
        self.assertIsNone(r['predicted_filtered_points'])
        self.assertIsNone(m.scan_counts(cloud([]), config())['predicted_downsampled_points'])

    def test_layout_mismatch_fails_closed(self):
        for change in ('bad_fields', 'bigendian', 'short', 'height', 'rowstep'):
            msg = cloud([(1., 2., 3.)])
            if change == 'bad_fields': msg.fields[-1].offset = 8
            if change == 'bigendian': msg.is_bigendian = True
            if change == 'short': msg.data = msg.data[:-1]
            if change == 'height': msg.height = 2
            if change == 'rowstep': msg.row_step = 17
            with self.assertRaises(ValueError, msg=change): m.scan_counts(msg, config())

    def test_subscriber_emits_records_and_counts_without_map(self):
        class Node:
            def __init__(self): self.callbacks = {}; self.destroyed = False
            def create_subscription(self, kind, topic, callback, qos): self.callbacks[topic] = callback
            def destroy_node(self): self.destroyed = True
        node = Node(); active = [True]
        def spin_once(n, timeout_sec):
            n.callbacks['/g1/glim/points'](cloud([(1., 0., 0.), (.25, 0., 0.)]))
            bad = cloud([(1., 0., 0.)]); bad.is_bigendian = True
            n.callbacks['/g1/glim/points'](bad)
            active[0] = False
        rclpy = types.ModuleType('rclpy')
        rclpy.init = lambda: None
        rclpy.shutdown = lambda: None
        rclpy.ok = lambda: active[0]
        rclpy.spin_once = spin_once
        mods = {'rclpy': rclpy, 'rclpy.node': types.SimpleNamespace(Node=lambda name: node),
                'rclpy.qos': types.SimpleNamespace(qos_profile_sensor_data=object()),
                'geometry_msgs': types.ModuleType('geometry_msgs'),
                'geometry_msgs.msg': types.SimpleNamespace(PoseStamped=object),
                'nav_msgs': types.ModuleType('nav_msgs'),
                'nav_msgs.msg': types.SimpleNamespace(Odometry=object),
                'sensor_msgs': types.ModuleType('sensor_msgs'),
                'sensor_msgs.msg': types.SimpleNamespace(PointCloud2=object)}
        args = ['compare_poses.py', '--samples-jsonl', '--scan-stats', '--scan-config',
                str(path.parents[2] / 'src/g1_sim/glim_config/config_preprocess.json')]
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(sys.modules, mods), patch.object(sys, 'argv', args), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            m.main()
        records = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(records[0]['scan_config_snapshot']['status'], 'loaded')
        scans = [r for r in records if r['kind'] == 'scan']
        self.assertEqual(len(scans), 2)
        self.assertEqual(scans[0]['stamp_ns'], 1000000002)
        self.assertEqual(scans[0]['predicted_filtered_points'], 1)
        self.assertIn('observer_wall_time_ns', scans[0])
        self.assertIn('error', scans[1])
        self.assertEqual(records[-1]['scan_counters']['valid_layout'], 1)
        self.assertEqual(records[-1]['scan_counters']['nonincreasing_stamp'], 1)
        self.assertEqual(records[-1]['scan_counters']['invalid_layout'], 1)
        self.assertNotIn('/glim_ros/map', node.callbacks)
        self.assertTrue(node.destroyed)
        self.assertIn('SCAN READY', err.getvalue())

    def test_requires_jsonl(self):
        with patch.object(sys, 'argv', ['compare_poses.py', '--scan-stats']), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            m.main()


if __name__ == '__main__': unittest.main()
