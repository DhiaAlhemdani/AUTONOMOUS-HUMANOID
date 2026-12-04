"""Calibration, immutable map binding, and absolute error tests without ROS."""
import math
from pathlib import Path
import tempfile
import unittest

from g1_sim.slam_evaluation import calibration_from_pair, evaluate_absolute, matches_test_config, seal_calibration, validate_calibration, write_new_json

Q = (1, 0, 0, 0)


class SlamEvaluationTest(unittest.TestCase):
    def test_configuration_checks_identify_offset_and_odometry(self):
        config = {'motion_mode': 'tethered_test', 'slam_landmarks': True,
                  'slam_start': 'offset', 'fusion_odometry': 'icp'}
        self.assertTrue(matches_test_config(config, 'offset', 'icp'))
        self.assertFalse(matches_test_config(config, 'origin', 'icp'))
        self.assertFalse(matches_test_config(config, 'offset', 'fused'))
        self.assertFalse(matches_test_config(None, 'offset', 'icp'))

    def test_absolute_error_does_not_align_away_offset(self):
        calibration = calibration_from_pair(1., ((0, 0, 0), Q), ((10, 0, 0), Q), '/tmp/map.db')
        truth = [(t, (10 + t, 0, 0), Q) for t in (0., .1, .2, .3)]
        # A perfect trajectory in map coordinates, shifted by 0.4 m in localization.
        poses = [(t, (t + .4, 0, 0), Q) for t in (.1, .2, .3)]
        stats = evaluate_absolute(truth, poses, [(0.2, 12, 0)], calibration)
        self.assertEqual(stats['matched_samples'], 3)
        self.assertAlmostEqual(stats['all_map_pose_errors']['translation_error_m']['rmse'], .4)
        self.assertAlmostEqual(stats['event_timestamp_errors']['translation_error_m']['max'], .4)
        self.assertEqual(stats['post_first_event_pose_samples'], 2)
        self.assertEqual(stats['event_stamp_matched_pose_samples'], 1)

    def test_rotated_calibration_no_extrapolation_and_missing_events(self):
        q90 = (math.sqrt(.5), 0, 0, math.sqrt(.5))
        calibration = calibration_from_pair(1., ((0, 0, 0), Q), ((3, 4, 0), q90), '/tmp/map.db')
        truth = [(0., (3, 4, 0), q90), (1., (3, 5, 0), q90), (2., (3, 6, 0), q90)]
        poses = [(-1., (-1, 0, 0), Q), (.5, (.5, 0, 0), Q), (1.5, (1.5, 0, 0), Q), (3., (3, 0, 0), Q)]
        stats = evaluate_absolute(truth, poses, [], calibration, max_truth_gap=1.1)
        self.assertEqual(stats['unmatched_pose_samples'], 2)
        self.assertLess(stats['all_map_pose_errors']['translation_error_m']['max'], 1e-12)
        self.assertLess(stats['all_map_pose_errors']['rotation_error_deg']['max'], 1e-5)
        self.assertIsNone(stats['event_timestamp_errors']['translation_error_m'])
        self.assertIsNone(stats['first_reported_event_stamp_s'])

    def test_calibration_binding_detects_modified_or_wrong_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'map.db'
            db.write_bytes(b'map content')
            draft = calibration_from_pair(1., ((0, 0, 0), Q), ((0, 0, 0), Q), db)
            draft_path = Path(tmp) / 'calibration-draft.json'
            write_new_json(draft_path, draft)
            path = seal_calibration(draft_path)
            self.assertEqual(validate_calibration(path, db)['stamp_s'], 1.)
            with self.assertRaises(FileExistsError):
                seal_calibration(draft_path)
            db.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                validate_calibration(path, db)

    def test_invalid_calibration_and_unmatched_data_rejected(self):
        for t in (0, 5, -1, float('nan')):
            with self.assertRaises(ValueError):
                calibration_from_pair(t, ((0, 0, 0), Q), ((0, 0, 0), Q), '/tmp/map.db')
        calibration = calibration_from_pair(1., ((0, 0, 0), Q), ((0, 0, 0), Q), '/tmp/map.db')
        with self.assertRaisesRegex(ValueError, 'No map poses matched'):
            evaluate_absolute([(0., (0, 0, 0), Q), (1., (0, 0, 0), Q)], [(5., (0, 0, 0), Q)], [], calibration)
        calibration['world_from_map_rotation'][0][0] = 2
        with self.assertRaisesRegex(ValueError, 'Invalid calibration transform'):
            evaluate_absolute([], [], [], calibration)


if __name__ == '__main__':
    unittest.main()
