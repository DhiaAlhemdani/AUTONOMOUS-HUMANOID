"""Loss snapshots remain bounded and don't invent an estimate."""
import json
import math
from types import SimpleNamespace as NS
import unittest

from g1_sim.icp_diagnostics import IcpDiagnostics


def sample(lost=False, interval=.1, ratio=.8):
    return NS(lost=lost, interval=interval, icp_inliers_ratio=ratio,
              icp_correspondences=35, local_scan_map_size=100,
              guess=NS(translation=NS(x=1., y=2., z=3.),
                       rotation=NS(x=0., y=0., z=0., w=1.)))


class IcpDiagnosticsTest(unittest.TestCase):
    def test_bounded_history_and_loss_snapshot(self):
        diag = IcpDiagnostics(history_size=2)
        diag.observe_cloud(3., 10., 'g1_tracking_link', 4, 5)
        diag.observe_tracking_tf(2.9, 10.1)
        for stamp in (1., 2., 3.):
            self.assertIsNone(diag.observe_icp(sample(), stamp, 10., False))
        event = diag.observe_icp(sample(True, interval=math.inf, ratio=math.nan), 4., 11., True)
        self.assertEqual([s['stamp_s'] for s in event['prior_icp_samples']], [2., 3.])
        self.assertIsNone(event['lost_sample']['interval'])
        self.assertIsNone(event['lost_sample']['icp_inliers_ratio'])
        self.assertEqual(event['lost_sample']['guess']['translation'], [1., 2., 3.])
        self.assertEqual(event['latest_observed_cloud']['point_slots'], 20)
        self.assertEqual(event['latest_observed_tracking_tf']['stamp_s'], 2.9)
        json.dumps(event, allow_nan=False)
        self.assertIsNone(diag.observe_icp(sample(True), 5., 12., False))
        self.assertEqual(diag.observe_icp(sample(True), 6., 13., True)['loss_event'], 2)

    def test_loss_can_be_first_message_without_cloud_or_tf(self):
        event = IcpDiagnostics().observe_icp(sample(True), 1., 1., True)
        self.assertEqual(event['prior_icp_samples'], [])
        self.assertIsNone(event['latest_observed_cloud'])
        self.assertIsNone(event['latest_observed_tracking_tf'])


if __name__ == '__main__':
    unittest.main()
