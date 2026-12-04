"""Tests for wall-time viewer throttling and simulated-time progress reports."""
import unittest

from g1_sim.performance import PerformanceMeter, ViewerRate


class Clock:
    def __init__(self):
        self.now = 0.
    def __call__(self):
        return self.now


class PerformanceTest(unittest.TestCase):
    def test_viewer_throttle_uses_wall_time_and_first_refresh_is_immediate(self):
        rate = ViewerRate(20.)
        self.assertTrue(rate.due(0.))
        self.assertFalse(rate.due(.02))
        self.assertTrue(rate.due(.05))
        self.assertFalse(rate.due(.06))
        self.assertTrue(rate.due(.2))
        self.assertTrue(rate.due(.251))
        unlimited = ViewerRate(0.)
        self.assertTrue(all(unlimited.due(1.) for _ in range(3)))
        for value in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                ViewerRate(value)

    def test_reports_rtf_and_per_tick_stage_costs_and_resets(self):
        clock = Clock()
        meter = PerformanceMeter(True, 0., window=1., clock=clock)
        with meter.measure('physics'):
            clock.now += .2
        self.assertIsNone(meter.finish_tick(0., .1))
        clock.now = 1.0
        with meter.measure('render'):
            clock.now += .2
        report = meter.finish_tick(1., .4)
        self.assertAlmostEqual(report['real_time_factor'], .333, places=3)
        self.assertEqual(report['ticks'], 2)
        self.assertEqual(report['stage_ms_per_tick'], {'physics': 100., 'render': 100.})
        self.assertEqual(report['max_tick_ms'], 200.)
        clock.now = 2.4
        report = meter.finish_tick(2.4, .6)
        self.assertEqual(report['ticks'], 1)
        self.assertEqual(report['stage_ms_per_tick'], {})

    def test_disabled_meter_does_not_report(self):
        clock = Clock()
        meter = PerformanceMeter(False, 0., window=1., clock=clock)
        with meter.measure('physics'):
            clock.now += 2.
        self.assertIsNone(meter.finish_tick(0., 1.))
        self.assertEqual(meter.stage_seconds, {})


if __name__ == '__main__':
    unittest.main()
