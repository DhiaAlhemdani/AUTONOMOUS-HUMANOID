"""Evaluation-only trajectory reports preserve evidence of invalid/lost samples."""
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io
import json
import sys
from types import SimpleNamespace as NS

from g1_sim.evaluate_walking_icp import make_report, pose_sample, compare_exact_samples


class WalkingIcpEvaluationTest(unittest.TestCase):
    def test_report_excludes_null_odometry_and_exposes_gaps(self):
        truth = [(t, (t, 0, 0), (1, 0, 0, 0)) for t in (0., .1, .2, 1., 1.1)]
        odom = [(0., (0, 0, 0), (1, 0, 0, 0)),
                (.1, (.1, 0, 0), (1, 0, 0, 0)),
                (.2, (0, 0, 0), (0, 0, 0, 0)),
                (1., (1, 0, 0), (1, 0, 0, 0)),
                (1.1, (1.1, 0, 0), (1, 0, 0, 0))]
        report = make_report(truth, odom, complete=False, duration=120, lost_updates=1,
                             loss_transitions=1, frame_rejections={'truth': 0, 'odom': 0})
        self.assertFalse(report['complete_duration'])
        self.assertEqual(report['icp_loss_transitions'], 1)
        self.assertEqual(report['icp']['matched_samples'], 4)
        self.assertEqual(report['icp']['rejected_estimate_samples'], 1)
        self.assertEqual(report['icp']['gaps_over_0_5s'], 1)
        self.assertLess(report['icp']['translation_error_m']['max'], 1e-8)

    def test_lidar_comparison_only_uses_identical_valid_stamps(self):
        q = (1, 0, 0, 0)
        truth = [(t, (t, 0, 0), q) for t in (0., .1, .2, .3, .4)]
        combined = [(0., (0., 0, 0), q), (.1, (.1, 0, 0), q),
                    (.2, (0, 0, 0), (0, 0, 0, 0)), (.3, (.3, 0, 0), q)]
        lidar = [(0., (5., 0, 0), q), (.1, (5.1, 0, 0), q),
                 (.2, (5.2, 0, 0), q), (.4, (5.4, 0, 0), q)]
        result = compare_exact_samples(truth, combined, lidar)
        self.assertEqual(result['common_samples'], 2)
        self.assertEqual(result['combined_invalid'], 1)
        for name in ('combined', 'lidar_only'):
            self.assertEqual(result['streams'][name]['matched_samples'], 2)
            self.assertEqual(result['streams'][name]['first_stamp_s'], 0.)
            self.assertLess(result['streams'][name]['translation_error_m']['max'], 1e-8)
        self.assertIn('error', compare_exact_samples(truth, combined, lidar[1:2]))

    def test_kiss_tracking_loss_is_unknown_not_zero(self):
        report = make_report([], [], complete=False, duration=120, lost_updates=0,
                             loss_transitions=0, frame_rejections={'truth': 0, 'odom': 0}, backend='kiss')
        self.assertFalse(report['tracking_loss_signal_available'])
        self.assertIsNone(report['icp_info_lost_updates'])
        self.assertIsNone(report['icp_loss_transitions'])

    def test_first_truth_error_threshold_is_reported(self):
        q = (1, 0, 0, 0)
        truth = [(0., (0, 0, 0), q), (.1, (.1, 0, 0), q), (.2, (.2, 0, 0), q)]
        odom = [(0., (0, 0, 0), q), (.1, (.1, 0, 0), q), (.2, (1., 0, 0), q)]
        report = make_report(truth, odom, complete=False, duration=120, lost_updates=0,
                             loss_transitions=0, frame_rejections={'truth': 0, 'odom': 0}, backend='kiss')
        first = report['icp']['first_error_threshold_exceedance']
        self.assertEqual(first['translation_0_5m']['stamp_s'], .2)
        self.assertIsNone(first['rotation_10deg'])

    def test_insufficient_data_is_reported_not_invented(self):
        report = make_report([], [], complete=False, duration=120, lost_updates=0,
                             loss_transitions=0, frame_rejections={'truth': 0, 'odom': 0})
        self.assertIn('error', report['icp'])
        self.assertEqual(report['odometry_messages'], 0)

    def test_node_collects_and_reports_without_publishing(self):
        from g1_sim import evaluate_walking_icp as mod
        callbacks = {}
        def make_pose(t, frame):
            p = NS(position=NS(x=t, y=0., z=0.), orientation=NS(w=1., x=0., y=0., z=0.))
            return NS(header=NS(stamp=NS(sec=0, nanosec=int(t * 1e9)), frame_id=frame), pose=p)
        def truth(t):
            callbacks['/g1/ground_truth/tracking_pose'](make_pose(t, 'ground_truth_world'))
        def odom(t, topic='/g1/fusion/icp_odom'):
            m = make_pose(t, 'odom')
            m.child_frame_id = 'g1_tracking_link'
            m.pose = NS(pose=m.pose)
            callbacks[topic](m)
        def info(lost, topic='/odom_info_lite'):
            callbacks[topic](NS(lost=lost))
        lidar_topic = '/g1/evaluation/lidar_icp_odom'
        events = iter([lambda: truth(0.), lambda: odom(0.), lambda: odom(0., lidar_topic), lambda: info(False),
                       lambda: truth(.1), lambda: odom(.1), lambda: odom(.1, lidar_topic), lambda: info(True),
                       lambda: info(True, '/g1/evaluation/lidar_icp/odom_info_lite'),
                       lambda: truth(.2), lambda: odom(.2), lambda: odom(.2, lidar_topic),
                       lambda: info(False), lambda: truth(.3)])
        class Node:
            def __init__(self, name): pass
            def create_subscription(self, typ, topic, callback, qos): callbacks[topic] = callback
            def destroy_node(self): pass
        ros = NS(init=lambda **kwargs: None, ok=lambda: True, shutdown=lambda: None,
                 spin_once=lambda node, timeout_sec: next(events)())
        fake_modules = {'rclpy': ros, 'rclpy.node': NS(Node=Node),
                        'geometry_msgs': NS(), 'geometry_msgs.msg': NS(PoseStamped=object),
                        'nav_msgs': NS(), 'nav_msgs.msg': NS(Odometry=object),
                        'rtabmap_msgs': NS(), 'rtabmap_msgs.msg': NS(OdomInfo=object)}
        out = io.StringIO()
        with patch.dict(sys.modules, fake_modules), patch.object(sys, 'argv',
                ['test', '--duration', '.3', '--report-period', '.15', '--compare-lidar', 'true', '--ros-args', '-r', '__node:=test']), redirect_stdout(out):
            mod.main()
        reports = [json.loads(line.split(' ', 1)[1]) for line in out.getvalue().splitlines()]
        self.assertGreaterEqual(len(reports), 2)
        final = reports[-1]
        self.assertTrue(final['complete_duration'])
        self.assertEqual(final['icp_loss_transitions'], 1)
        self.assertEqual(final['icp']['matched_samples'], 3)
        self.assertEqual(final['lidar_odometry_messages'], 3)
        self.assertEqual(final['lidar_loss_transitions'], 1)
        self.assertEqual(final['lidar_icp']['matched_samples'], 3)
        self.assertEqual(final['common_time_geometry_comparison']['common_samples'], 3)
        self.assertNotIn('rotation_components_by_fixture_phase_deg', final['icp'])

    def test_pose_stamp_and_quaternion_order(self):
        msg = NS(header=NS(stamp=NS(sec=3, nanosec=500_000_000)))
        pose = NS(position=NS(x=1., y=2., z=3.), orientation=NS(w=1., x=0., y=0., z=0.))
        self.assertEqual(pose_sample(msg, pose), (3.5, (1., 2., 3.), (1., 0., 0., 0.)))


if __name__ == '__main__':
    unittest.main()
