import math
import unittest

import numpy as np

from g1_sim.trajectory_analysis import analyze

Q = (1, 0, 0, 0)


def sample(t, xyz, q=Q):
    return t, xyz, q


class TrajectoryAnalysisTest(unittest.TestCase):
    def test_rotation_translation_alignment_and_time_interpolation(self):
        # Estimate frame rotated 90 degrees and translated relative to truth.
        q = (math.sqrt(.5), 0, 0, -math.sqrt(.5))
        truth = [sample(t, (t, 0, 2)) for t in (0, 1, 2, 3)]
        est = [sample(t, (10, -t, 8), q) for t in (.5, 1.5, 2.5)]
        result = analyze(truth, est, max_truth_gap=1.1)
        self.assertEqual(result['matched_samples'], 3)
        self.assertAlmostEqual(result['truth_displacement_m'], 2)
        self.assertLess(result['translation_error_m']['max'], 1e-7)
        self.assertLess(result['rotation_error_deg']['max'], 1e-5)
        self.assertEqual(result['moving_translation_error_m'], None)  # >0.5 s gaps excluded

    def test_no_extrapolation_and_truth_gaps(self):
        truth = [sample(t, (t, 0, 0)) for t in (0, .01, .02, 1, 1.01)]
        est = [sample(t, (t, 0, 0)) for t in (-1, 0, .005, .5, 1.005, 2)]
        result = analyze(truth, est, max_truth_gap=.05)
        self.assertEqual(result['matched_samples'], 3)
        self.assertEqual(result['unmatched_estimate_samples'], 3)
        self.assertEqual(result['gaps_over_0_5s'], 1)
        self.assertAlmostEqual(result['trailing_unmatched_s'], .005)

    def test_stationary_samples_do_not_dominate_moving_summary(self):
        truth = [sample(i*.1, (max(0, i-10)*.01, 0, 0)) for i in range(21)]
        est = [sample(i*.1, (max(0, i-10)*.02, 0, 0)) for i in range(21)]
        result = analyze(truth, est)
        self.assertEqual(result['matched_samples'], 21)
        self.assertEqual(result['moving_translation_error_m']['samples'], 10)
        self.assertGreater(result['moving_translation_error_m']['rmse'], result['translation_error_m']['rmse'])
        self.assertAlmostEqual(result['translation_error_m']['final'], .1)

    def test_invalid_out_of_order_rejected_and_short_trajectory(self):
        truth = [sample(0, (0, 0, 0)), sample(.01, (0, 0, 0)), sample(.02, (0, 0, 0))]
        est = [sample(0, (0, 0, 0)), sample(.01, (1, 0, 0)), sample(.01, (1, 0, 0)),
               sample(.02, (float('nan'), 0, 0)), sample(.02, (2, 0, 0), (0, 0, 0, 0))]
        result = analyze(truth, est)
        self.assertEqual(result['rejected_estimate_samples'], 3)
        with self.assertRaises(ValueError):
            analyze(truth, [sample(0, (0, 0, 0))])
        with self.assertRaises(ValueError):
            analyze(truth, est, max_truth_gap=float('nan'))

    def test_quaternion_sign_equivalence(self):
        truth = [sample(0, (0, 0, 0), Q), sample(1, (0, 0, 0), (-1, 0, 0, 0))]
        est = [sample(.5, (0, 0, 0)), sample(1, (0, 0, 0))]
        stats = analyze(truth, est, max_truth_gap=2)
        self.assertAlmostEqual(stats['rotation_error_deg']['max'], 0)
