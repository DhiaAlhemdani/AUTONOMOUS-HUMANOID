import types
import unittest

from g1_sim.startup_readiness import (REQUIRED_LINKS, StartupReadiness, missing_links,
                                      validate_startup_status)


def endpoint(name, namespace='/', qos=True):
    return types.SimpleNamespace(node_name=name, node_namespace=namespace, qos=qos)


def graph():
    return {topic: ([endpoint(pub)], [endpoint(s) for s in subs])
            for topic, (pub, subs) in REQUIRED_LINKS.items()}


class StartupReadinessTest(unittest.TestCase):
    def test_requires_named_endpoints_and_compatible_qos(self):
        links = graph()
        lookup = lambda topic: links[topic]
        compatible = lambda p, s: p.qos and s.qos
        self.assertEqual(missing_links(lookup, compatible), [])
        topic = '/g1/fusion/imu'
        links[topic][0].clear()
        links[topic][1][0].node_namespace = '/other'
        missing = missing_links(lookup, compatible)
        self.assertIn(topic + ':publisher:g1_imu_filter', missing)
        self.assertIn(topic + ':subscriber:g1_fusion_ekf', missing)
        links[topic][0].append(endpoint('g1_imu_filter'))
        links[topic][1][0].node_namespace = '/'
        links[topic][1][0].qos = False
        self.assertIn(topic + ':incompatible:g1_imu_filter->g1_fusion_ekf', missing_links(lookup, compatible))

    def test_continuous_settle_and_timeout_fail_closed(self):
        gate = StartupReadiness(settle_seconds=1, timeout_seconds=5)
        self.assertEqual(gate.update(10, ['missing']), 'waiting')
        self.assertEqual(gate.update(11, []), 'waiting')
        self.assertEqual(gate.update(11.9, ['lost']), 'waiting')
        self.assertEqual(gate.update(12, []), 'waiting')
        self.assertEqual(gate.update(12.99, []), 'waiting')
        self.assertEqual(gate.update(13, []), 'ready')
        self.assertEqual(gate.update(14, ['lost']), 'ready')
        failed = StartupReadiness(settle_seconds=1, timeout_seconds=5)
        failed.update(10, ['missing'])
        self.assertEqual(failed.update(15, []), 'failed')
        self.assertEqual(failed.update(16, []), 'failed')
        with self.assertRaises(ValueError):
            StartupReadiness(settle_seconds=0)
        with self.assertRaises(ValueError):
            StartupReadiness(settle_seconds=5, timeout_seconds=5)
        with self.assertRaises(ValueError):
            failed.update(9, [])

    def test_report_validation_fails_closed(self):
        ready = {'state': 'ready', 'missing_links': []}
        config = {'experiment_startup_barrier': True}
        self.assertIsNone(validate_startup_status(True, ready, config))
        self.assertIsNone(validate_startup_status(False, None, None))
        for status, cfg in [(None, config), ({'state': 'waiting'}, config),
                            ({'state': 'ready', 'missing_links': ['bad']}, config),
                            (ready, None), (ready, {'experiment_startup_barrier': False})]:
            self.assertIsNotNone(validate_startup_status(True, status, cfg))
