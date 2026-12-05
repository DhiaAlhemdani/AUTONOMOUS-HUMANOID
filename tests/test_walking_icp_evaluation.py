"""Evaluation-only trajectory reports preserve evidence of invalid/lost samples."""
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io
import json
import sys
from types import SimpleNamespace as NS

from g1_sim.evaluate_walking_icp import make_report, pose_sample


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
        def odom(t):
            m = make_pose(t, 'odom')
            m.child_frame_id = 'g1_tracking_link'
            m.pose = NS(pose=m.pose)
            callbacks['/g1/fusion/icp_odom'](m)
        def info(lost):
            callbacks['/odom_info_lite'](NS(lost=lost))
        events = iter([lambda: truth(0.), lambda: odom(0.), lambda: info(False),
                       lambda: truth(.1), lambda: odom(.1), lambda: info(True),
                       lambda: truth(.2), lambda: odom(.2), lambda: info(False), lambda: truth(.3)])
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
                ['test', '--duration', '.3', '--report-period', '.15', '--ros-args', '-r', '__node:=test']), redirect_stdout(out):
            mod.main()
        reports = [json.loads(line.split(' ', 1)[1]) for line in out.getvalue().splitlines()]
        self.assertGreaterEqual(len(reports), 2)
        final = reports[-1]
        self.assertTrue(final['complete_duration'])
        self.assertEqual(final['icp_loss_transitions'], 1)
        self.assertEqual(final['icp']['matched_samples'], 3)
        self.assertNotIn('rotation_components_by_fixture_phase_deg', final['icp'])

    def test_pose_stamp_and_quaternion_order(self):
        msg = NS(header=NS(stamp=NS(sec=3, nanosec=500_000_000)))
        pose = NS(position=NS(x=1., y=2., z=3.), orientation=NS(w=1., x=0., y=0., z=0.))
        self.assertEqual(pose_sample(msg, pose), (3.5, (1., 2., 3.), (1., 0., 0., 0.)))


if __name__ == '__main__':
    unittest.main()
