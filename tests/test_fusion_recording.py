import os
import sqlite3
import tempfile
import unittest

from g1_sim.fusion_recording import load_recording, summarize, validate_coverage, write_recording
from g1_sim.replay_support import StreamAudit
from g1_sim.summarize_replay_debug import summarize_lines


def events():
    result = []
    # Deliberately record TF after IMU; replay must sort TF first at equal stamps.
    for i in range(1, 201):
        stamp = i * 10_000_000
        for kind in ('imu', 'truth', 'tf'):
            result.append((kind, stamp, (kind + str(i)).encode()))
        if i % 10 == 0:
            result.append(('icp', stamp, ('icp' + str(i)).encode()))
    return result


class FusionRecordingTest(unittest.TestCase):
    def test_round_trip_order_checksums_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'run ? 1.sqlite')
            result = write_recording(path, events(), {'duration_s': 2.0, 'test_config': {}})
            meta, loaded = load_recording(path)
            self.assertEqual(result, meta)
            self.assertEqual(meta['streams']['imu']['count'], 200)
            self.assertEqual(meta['streams']['icp']['count'], 20)
            self.assertEqual([x[0] for x in loaded[:3]], ['tf', 'truth', 'imu'])
            self.assertEqual(len(loaded), len(events()))
            with self.assertRaises(FileExistsError):
                write_recording(path, events(), {'duration_s': 2.0})
            con = sqlite3.connect(path)
            con.execute("UPDATE events SET data = x'00' WHERE seq = 1")
            con.commit()
            con.close()
            with self.assertRaisesRegex(ValueError, 'hashes'):
                load_recording(path)

    def test_rejects_missing_duplicate_backwards_gaps_and_late_start(self):
        for broken in [events()[:-1] + [('imu', 1, b'x')],
                       events() + [('imu', 2_000_000_000, b'dup')],
                       [x for x in events() if x[0] != 'tf']]:
            with self.assertRaises(ValueError):
                summarize(broken)
        # A single dropped 100 Hz sample (20 ms gap) is tolerated; three
        # consecutive (40 ms) still fail the 30 ms coverage rule.
        broken = [x for x in events() if not (x[0] == 'imu' and x[1] in (100_000_000, 110_000_000, 120_000_000))]
        with self.assertRaisesRegex(ValueError, 'imu'):
            validate_coverage(summarize(broken), 2.0)
        broken = [x for x in events() if not (x[0] == 'imu' and x[1] < 100_000_000)]
        with self.assertRaisesRegex(ValueError, 'imu'):
            validate_coverage(summarize(broken), 2.0)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'invalid.sqlite')
            with self.assertRaises(ValueError):
                write_recording(path, broken, {'duration_s': 2.0})
            self.assertEqual(os.listdir(root), [])

    def test_robot_localization_debug_markers(self):
        logs = [
            '------ RosFilter<T>::imuCallback (imu0) ------\n',
            '------ RosFilter<T>::imuCallback (imu0) ------\n',
            '------ RosFilter<T>::odometryCallback (odom0) ------\n',
            '----- /RosFilter<T>::imuCallback (imu0) ------\n',
            'Enqueued new measurement for imu0_pose\n',
            'Did *not* enqueue measurement for imu0_pose\n',
            'Last message time for imu0_pose is now 0.01\n',
            'Last message time for imu0_pose is now 0.02\n']
        summary = summarize_lines(logs)
        self.assertEqual(summary['callback_markers']['imuCallback:imu0'], 2)
        self.assertEqual(summary['callback_markers']['odometryCallback:odom0'], 1)
        self.assertEqual(summary['enqueue_markers']['imu0_pose'], {'enqueued': 1, 'not_enqueued': 1})
        self.assertEqual(summary['last_message_time_markers']['imu0_pose'], {'count': 2, 'first_s': .01, 'last_s': .02})

    def test_transport_audit_detects_changed_or_missing_messages(self):
        a, b = StreamAudit(), StreamAudit()
        for stamp in (1, 2, 3):
            a.add(stamp, str(stamp).encode())
            b.add(stamp, str(stamp).encode())
        self.assertEqual(a.status(), b.status())
        b.add(2, b'too late')
        self.assertEqual(b.status()['out_of_order'], 1)
        self.assertNotEqual(a.status(), b.status())


class ReplayReadinessTest(unittest.TestCase):
    def test_uses_resolved_qos_from_graph_and_requires_real_matches(self):
        from types import SimpleNamespace
        from g1_sim.replay_support import input_readiness
        topic = '/g1/replay/baseline/imu'
        # Configured publisher profile is deliberately not comparable to resolved
        # graph profiles (as with DDS default/infinite deadline representations).
        publisher = SimpleNamespace(qos_profile='unresolved', get_subscription_count=lambda: 2)
        def ep(name, profile='resolved', namespace='/'):
            return SimpleNamespace(node_name=name, node_namespace=namespace, qos_profile=profile)
        pubs = [ep('g1_fusion_replay')]
        subs = [ep('g1_fusion_replay'), ep('g1_replay_baseline')]
        lookup = lambda name: (pubs, subs)
        compatible = lambda p, s: (p.qos_profile == s.qos_profile, 'deadline mismatch')
        self.assertEqual(input_readiness({topic: publisher}, lookup, compatible), [])
        subs[1].qos_profile = 'different'
        self.assertIn('incompatible QoS (deadline mismatch)', ' '.join(input_readiness({topic: publisher}, lookup, compatible)))
        subs[1].qos_profile = 'resolved'
        subs[1].node_namespace = '/other'
        self.assertIn('subscriber g1_replay_baseline not discovered', ' '.join(input_readiness({topic: publisher}, lookup, compatible)))
        subs[1].node_namespace = '/'
        pubs.clear()
        self.assertIn('publisher g1_fusion_replay not discovered', ' '.join(input_readiness({topic: publisher}, lookup, compatible)))
        pubs.append(ep('g1_fusion_replay'))
        publisher.get_subscription_count = lambda: 1
        self.assertIn('only 1 matched subscribers', ' '.join(input_readiness({topic: publisher}, lookup, compatible)))
