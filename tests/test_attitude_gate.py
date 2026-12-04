import unittest
from g1_sim.attitude_gate import AttitudeGate, validate_gate_report


class AttitudeGateTest(unittest.TestCase):
    def test_fixed_delay_validity_and_boundary(self):
        gate = AttitudeGate(1.0)
        self.assertFalse(gate.accept(10_000_000, valid=False))
        self.assertFalse(gate.accept(20_000_000))
        self.assertFalse(gate.accept(1_019_999_999))
        self.assertTrue(gate.accept(1_020_000_000))
        self.assertTrue(gate.accept(1_030_000_000))
        self.assertEqual(gate.status()['published'], 2)
        self.assertEqual(gate.status()['rejected'], 1)
        self.assertIsNone(validate_gate_report(gate.status(), [1.02, 1.03]))
        self.assertIn('precedes', validate_gate_report(gate.status(), [1.019]))

    def test_bad_times_duplicates_and_clock_reset_fail_closed(self):
        gate = AttitudeGate(.1)
        for x in (-1, True, 0.1):
            self.assertFalse(gate.accept(x))
        self.assertFalse(gate.accept(10))
        self.assertFalse(gate.accept(10))
        self.assertFalse(gate.accept(9))
        self.assertTrue(gate.failed)
        self.assertFalse(gate.accept(200_000_000))
        self.assertIn('failed closed', validate_gate_report(gate.status(), [1.0]))

    def test_unavailable_and_malformed_reports(self):
        self.assertIn('No gate', validate_gate_report(None, []))
        status = {'first_stamp_s': 1., 'first_forwarded_stamp_s': 1.5, 'delay_s': 1., 'failed': False}
        self.assertIn('before', validate_gate_report(status, [1.5]))
        status['first_forwarded_stamp_s'] = 2.
        self.assertIn('No gated', validate_gate_report(status, []))
        self.assertIsNone(validate_gate_report(status, [2.0, 2.1], expected_delay=1.0))
        self.assertIn('differs', validate_gate_report(status, [2.0], expected_delay=2.0))
        for delay in (-1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                AttitudeGate(delay)
