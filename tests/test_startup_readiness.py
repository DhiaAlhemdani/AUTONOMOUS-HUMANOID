import types
import unittest

from g1_sim.startup_readiness import (BOOTSTRAP_CLOCK_NS, REQUIRED_LINKS, StartupReadiness, missing_links,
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

    def test_optional_recorder_is_required_before_start(self):
        links = graph()
        links['/tf'] = ([endpoint('g1_sim')], [])
        links['/g1/fusion/test_config'] = ([endpoint('g1_sim')], [])
        lookup = lambda topic: links[topic]
        compatible = lambda p, s: p.qos and s.qos
        missing = missing_links(lookup, compatible, recorder=True)
        self.assertTrue(any('g1_fusion_recorder' in item for item in missing))
        for topic in ('/tf', '/g1/fusion/test_config', '/g1/fusion/imu',
                      '/g1/fusion/icp_odom', '/g1/ground_truth/tracking_pose'):
            links[topic][1].append(endpoint('g1_fusion_recorder'))
        self.assertEqual(missing_links(lookup, compatible, recorder=True), [])

    def test_continuous_settle_and_timeout_fail_closed(self):
        gate = StartupReadiness(settle_seconds=1, timeout_seconds=5)
        self.assertEqual(gate.update(10, ['missing']), 'waiting')
        self.assertEqual(gate.update(11, []), 'waiting')
        self.assertEqual(gate.update(11.9, ['lost']), 'waiting')
        self.assertEqual(gate.update(12, []), 'waiting')
        self.assertEqual(gate.update(12.99, []), 'waiting')
        self.assertEqual(gate.update(13, []), 'ready')
        self.assertEqual(BOOTSTRAP_CLOCK_NS, 1)
        self.assertEqual(gate.status()['bootstrap_clock_ns'], 1)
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


class StartupNodeLogicTest(unittest.TestCase):
    """Run the real readiness methods against fakes without installing ROS."""
    def test_bootstrap_clock_unblocks_graph_without_physics_steps(self):
        import ast
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        import sys

        path = Path(__file__).resolve().parents[1] / 'src/g1_sim/g1_sim/node.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'G1SimNode')
        functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('_startup_ready', 'tick')]
        module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
        now = [10.0]
        class Clock:
            def __init__(self):
                self.clock = types.SimpleNamespace(sec=0, nanosec=0)
        qos = types.ModuleType('rclpy.qos')
        qos.QoSCompatibility = types.SimpleNamespace(ERROR='error')
        qos.qos_check_compatible = lambda pub, sub: ('ok', '')
        ros = types.ModuleType('rclpy')
        ros.qos = qos
        env = {'__package__': 'g1_sim', 'time': types.SimpleNamespace(monotonic=lambda: now[0]), 'Clock': Clock}
        exec(compile(module, str(path), 'exec'), env)
        subject = types.SimpleNamespace(startup_readiness=StartupReadiness(settle_seconds=1, timeout_seconds=10),
                                        _startup_last_check=0.0, _startup_last_report=0.0, experiment_recording=False,
                                        clock_pub=MagicMock(), get_logger=MagicMock(),
                                        _publish_startup_status=MagicMock())
        subject._startup_ready = lambda: env['_startup_ready'](subject)
        with patch.dict(sys.modules, {'rclpy': ros, 'rclpy.qos': qos}), \
             patch('g1_sim.startup_readiness.missing_links', return_value=['ekf']) as missing:
            # No sim attribute is provided: tick would fail if it stepped physics.
            env['tick'](subject)
            self.assertEqual(subject.startup_readiness.state, 'waiting')
            first_clock = subject.clock_pub.publish.call_args.args[0].clock
            self.assertEqual((first_clock.sec, first_clock.nanosec), (0, 1))
            now[0] = 10.25
            env['tick'](subject)
            self.assertEqual(subject.clock_pub.publish.call_count, 2)
            missing.return_value = []
            now[0] = 10.5
            self.assertFalse(subject._startup_ready())
            now[0] = 11.5
            self.assertTrue(subject._startup_ready())
            count = subject.clock_pub.publish.call_count
            self.assertTrue(subject._startup_ready())
            self.assertEqual(subject.clock_pub.publish.call_count, count)
            self.assertEqual(subject.startup_readiness.state, 'ready')
