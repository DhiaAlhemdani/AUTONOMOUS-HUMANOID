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


class CommonComparisonTest(unittest.TestCase):
    def test_compares_at_same_times_without_extrapolation(self):
        from g1_sim.trajectory_analysis import compare_common
        truth = [sample(i * .1, (i * .1, 0, 0)) for i in range(21)]
        reference = [sample(i * .2, (i * .2, 0, 0)) for i in range(11)]
        delayed = [sample(i * .2 + .1, (i * .2 + .1, 0, 0)) for i in range(9)]
        report = compare_common(truth, {'icp': reference, 'delayed': delayed}, max_truth_gap=.11)
        self.assertEqual(report['common_samples'], 8)
        self.assertEqual(report['reference_samples_excluded'], 3)
        for result in report['streams'].values():
            self.assertEqual(result['matched_samples'], 8)
            self.assertLess(result['translation_error_m']['max'], 1e-8)

    def test_control_gap_excluded_and_missing_control_fails(self):
        from g1_sim.trajectory_analysis import compare_common
        truth = [sample(i * .1, (i * .1, 0, 0)) for i in range(11)]
        control = [truth[0], truth[1], truth[9], truth[10]]
        report = compare_common(truth, {'icp': truth, 'control': control}, max_estimate_gap=.3)
        self.assertEqual(report['common_samples'], 4)
        self.assertEqual(report['reference_samples_excluded'], 7)
        self.assertEqual(report['streams']['icp']['gaps_over_0_5s'], 1)
        with self.assertRaises(ValueError):
            compare_common(truth, {'icp': truth, 'missing': []})

    def test_phase_and_signed_pitch_error(self):
        truth = [sample(t, (0, 0, 0)) for t in (0., 1., 6., 26.)]
        angle = math.radians(2)
        q = (math.cos(angle/2), 0, math.sin(angle/2), 0)
        est = [sample(0., (0, 0, 0)), sample(1., (0, 0, 0), q),
               sample(6., (0, 0, 0), q), sample(26., (0, 0, 0), q)]
        result = analyze(truth, est)
        phases = result['rotation_components_by_fixture_phase_deg']
        self.assertAlmostEqual(phases['motion_5_25s']['pitch']['mean_signed'], 2)
        self.assertAlmostEqual(phases['post_motion_25s_plus']['roll']['rmse'], 0)
        self.assertEqual(phases['settling_0_5s']['samples'], 2)


class InitializationDiagnosticTest(unittest.TestCase):
    def test_early_rotation_transient_and_anchor_sensitivity(self):
        from g1_sim.trajectory_analysis import initialization_diagnostic
        q = (math.cos(math.radians(10)/2), math.sin(math.radians(10)/2), 0, 0)
        truth = [sample(i * .05, (0, 0, 0)) for i in range(81)]
        est = [sample(i * .05, (0, 0, 0), q if i < 4 else Q) for i in range(1, 81)]
        result = initialization_diagnostic(truth, est, max_truth_gap=.051)
        trace = {entry['target_stamp_s']: entry['sample'] for entry in result['orientation_trace']}
        self.assertAlmostEqual(trace[.05]['angle_deg'], 0)
        self.assertAlmostEqual(trace[.2]['roll_deg'], -10)
        anchors = {entry['requested_anchor_s']: entry for entry in result['anchor_sensitivity']}
        self.assertGreater(anchors[0.0]['rotation_rmse_deg'], 9)
        self.assertLess(anchors[.2]['rotation_rmse_deg'], 1e-6)
        self.assertEqual(anchors[.2]['actual_anchor_s'], .2)

    def test_missing_data_does_not_extrapolate(self):
        from g1_sim.trajectory_analysis import initialization_diagnostic
        truth = [sample(t, (0, 0, 0)) for t in (1., 1.01, 1.02)]
        report = initialization_diagnostic(truth, truth)
        self.assertIsNone(report['orientation_trace'][0]['sample'])
        self.assertAlmostEqual(report['trace_alignment_stamp_s'], 1.0)
        self.assertIn('error', report['anchor_sensitivity'][-1])
