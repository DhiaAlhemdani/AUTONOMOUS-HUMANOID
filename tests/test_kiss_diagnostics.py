"""KISS warnings are bounded, heuristic, subscriber-only and never reset pose."""
import json
import math
import unittest

import numpy as np

from g1_sim.kiss_diagnostics import KissDiagnostics


class KissDiagnosticsTest(unittest.TestCase):
    def odom(self, d, stamp, x=0., yaw=0.):
        return d.observe_odom(stamp, 100. + stamp, 'odom', 'g1_tracking_link', (x, 0., 0.),
                              (0., 0., math.sin(yaw / 2), math.cos(yaw / 2)))

    def test_scan_coverage_and_safety_warning_latches(self):
        d = KissDiagnostics(history_size=2)
        points = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0]] * 20 + [[float('nan'), 0, 0]])
        d.observe_scan(1., 10., 'g1_tracking_link', 61, 1, points)
        self.assertEqual(d.scans[-1]['point_slots'], 61)
        self.assertEqual(d.scans[-1]['finite_points'], 60)
        self.assertEqual(d.scans[-1]['azimuth_sectors_occupied'], 3)
        d.observe_coverage({'sim_time_s': 1., 'rays_per_lidar': 2880,
            'returns': {'left': {'published_points': 24, 'self_blocked_rays': 5},
                        'right': {'published_points': 36, 'self_blocked_rays': 9}},
            'frame_wall_cells': {'left': 3, 'right': 4}}, 10.1)
        event = d.observe_scan(1.1, 10.1, 'g1_tracking_link', 0, 1, np.empty((0, 3)))
        self.assertEqual(event['reason'], 'sparse_input_cloud')
        self.assertEqual(event['latest_coverage']['published_points']['left'], 24)
        json.dumps(event, allow_nan=False)
        self.assertIsNone(d.observe_scan(1.2, 10.2, 'g1_tracking_link', 1, 1))
        self.assertEqual(d.warning, 'sparse_input_cloud')
        self.assertEqual(len(d.scans), 2)

    def test_increments_quaternion_sign_and_motion_anomaly(self):
        d = KissDiagnostics()
        self.assertIsNone(self.odom(d, 1., x=0.))
        self.assertIsNone(d.observe_odom(1.1, 101.1, 'odom', 'g1_tracking_link', (.1, 0., 0.), (0., 0., 0., -1.)))
        self.assertAlmostEqual(d.odometry[-1]['speed_m_s'], 1.)
        self.assertAlmostEqual(d.odometry[-1]['rotation_rad'], 0.)
        event = self.odom(d, 1.2, x=1.)
        self.assertEqual(event['reason'], 'implausible_odometry_increment')
        self.assertGreater(event['trigger']['speed_m_s'], 3.)
        json.dumps(event, allow_nan=False)
        self.assertIsNone(self.odom(d, 1.3, x=1.))
        self.assertEqual(d.warning, 'implausible_odometry_increment')

    def test_bad_stamps_invalid_pose_and_gaps(self):
        for mode in ('gap', 'duplicate', 'invalid', 'rotation'):
            with self.subTest(mode=mode):
                d = KissDiagnostics()
                self.odom(d, 1.)
                if mode == 'gap': event = self.odom(d, 2.)
                elif mode == 'duplicate': event = self.odom(d, 1.)
                elif mode == 'invalid':
                    event = d.observe_odom(1.1, 10., 'odom', 'g1_tracking_link', (0., 0., 0.), (0., 0., 0., 0.))
                else: event = self.odom(d, 1.1, yaw=.4)
                self.assertIn(event['reason'], ('odometry_time_gap', 'non_increasing_odometry_stamp',
                                                'invalid_odometry', 'implausible_odometry_increment'))
                json.dumps(event, allow_nan=False)

    def test_overflow_and_invalid_coverage_do_not_break_json(self):
        d = KissDiagnostics()
        d.observe_coverage({'sim_time_s': float('nan')}, 1.)
        self.assertIsNone(d.coverage)
        event = d.observe_odom(float('nan'), 1., 'odom', 'g1_tracking_link', (0., 0., 0.), (0., 0., 0., 1.))
        json.dumps(event, allow_nan=False)
        self.assertEqual(event['reason'], 'invalid_odometry')


if __name__ == '__main__':
    unittest.main()
