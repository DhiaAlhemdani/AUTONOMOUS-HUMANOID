import math
from types import SimpleNamespace as S
import unittest

from g1_sim.odometry_analysis import OdometryComparison


def pose(x, y=0, z=0, yaw=0):
    return S(position=S(x=x, y=y, z=z),
             orientation=S(x=0., y=0., z=math.sin(yaw / 2), w=math.cos(yaw / 2)))


def gt(t, x, y=0, z=0, yaw=0):
    return S(header=S(stamp=S(sec=t, nanosec=0), frame_id='ground_truth'),
             pose=pose(x, y, z, yaw))


def vo(t, x, y=0, z=0, yaw=0, lost=False):
    covariance = [0.0] * 36
    if lost:
        covariance[0] = 9999.
    return S(header=S(stamp=S(sec=t, nanosec=0), frame_id='odom'),
             child_frame_id='base_link', pose=S(pose=pose(x, y, z, yaw), covariance=covariance))


class OdometryComparisonTest(unittest.TestCase):
    def test_exact_pairs_and_coordinate_alignment(self):
        c = OdometryComparison()
        # Different world origins and yaw are removed by the matched initial poses.
        c.add_odometry(vo(10, 50, 60, 0, math.pi / 2))
        c.add_ground_truth(gt(10, 1, 2))
        c.add_ground_truth(gt(11, 2, 2))
        c.add_odometry(vo(11, 50, 61, 0, math.pi / 2))
        report = c.summary()
        self.assertEqual(report['matched_samples'], 2)
        self.assertAlmostEqual(report['metrics']['ground_truth_displacement_m'], 1.)
        self.assertAlmostEqual(report['metrics']['visual_displacement_m'], 1.)
        self.assertAlmostEqual(report['metrics']['latest_translation_error_m'], 0., places=7)
        self.assertAlmostEqual(report['metrics']['latest_rotation_error_deg'], 0., places=5)
        c.add_odometry(vo(12, 50, 61.2, yaw=math.pi / 2 + 0.2))
        c.add_ground_truth(gt(12, 2.2, 2))
        self.assertAlmostEqual(c.summary()['metrics']['latest_rotation_error_deg'], math.degrees(0.2))

    def test_lost_frames_do_not_become_successful_pairs(self):
        c = OdometryComparison()
        c.add_ground_truth(gt(1, 0))
        c.add_odometry(vo(1, 0, lost=True))
        self.assertEqual(c.summary()['lost_frames'], 1)
        self.assertEqual(c.summary()['matched_samples'], 0)
        self.assertIsNone(c.summary()['metrics'])
        self.assertEqual(c.summary()['last_vo_status'], 'lost or invalid covariance')
        c.add_odometry(vo(0, 0))  # older data cannot overwrite the latest loss status
        self.assertEqual(c.summary()['last_vo_status'], 'lost or invalid covariance')

    def test_unmatched_and_invalid_are_never_aligned(self):
        c = OdometryComparison(max_pending=2)
        c.add_ground_truth(gt(1, 0))
        c.add_ground_truth(gt(2, 0))
        c.add_ground_truth(gt(3, 0))
        self.assertEqual(c.summary()['unmatched_evicted'], 1)
        c.add_odometry(vo(1, 0))
        self.assertEqual(c.summary()['matched_samples'], 0)
        bad = vo(3, 0)
        bad.pose.pose.orientation.w = 0
        c.add_odometry(bad)
        self.assertEqual(c.summary()['invalid_messages'], 1)
        self.assertEqual(c.summary()['matched_samples'], 0)

    def test_out_of_order_pair_does_not_move_baseline(self):
        c = OdometryComparison()
        c.add_ground_truth(gt(2, 2)); c.add_odometry(vo(2, 0))
        c.add_ground_truth(gt(1, 1)); c.add_odometry(vo(1, 0))
        self.assertEqual(c.summary()['out_of_order_pairs'], 1)
        self.assertEqual(c.summary()['matched_samples'], 1)
        self.assertEqual(c.summary()['metrics']['start_sim_s'], 2)
