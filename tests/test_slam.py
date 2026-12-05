"""Standalone safety and SLAM status tests (no ROS required)."""
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

from g1_sim.slam_database import prepare_slam_database
from g1_sim.slam_status import SlamStatus


def make_map(path, nodes=1):
    with sqlite3.connect(path) as db:
        db.executescript('CREATE TABLE Admin(version TEXT); CREATE TABLE Node(id INTEGER); CREATE TABLE Data(id INTEGER);')
        db.executemany('INSERT INTO Node VALUES (?)', [(i + 1,) for i in range(nodes)])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SlamDatabaseTest(unittest.TestCase):
    def test_mapping_is_new_directory_with_nonexistent_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'run'
            path = prepare_slam_database('mapping', str(directory))
            self.assertEqual(path, str(directory / 'map.db'))
            self.assertTrue(directory.is_dir())
            self.assertFalse(Path(path).exists())
            with self.assertRaises(FileExistsError):
                prepare_slam_database('mapping', str(directory))

    def test_localization_copies_source_and_does_not_modify_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source #1.db'
            make_map(source, 2)
            before = digest(source)
            target = prepare_slam_database('localization', str(Path(tmp) / 'run'), str(source))
            with sqlite3.connect(target) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM Node').fetchone()[0], 2)
                db.execute('DELETE FROM Node')
            self.assertEqual(digest(source), before)

    def test_bad_sources_and_paths_leave_no_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            for source in ('', str(Path(tmp) / 'missing')):
                with self.assertRaises(ValueError):
                    prepare_slam_database('localization', str(run), source)
                self.assertFalse(run.exists())
            invalid = Path(tmp) / 'invalid.db'
            invalid.write_text('not sqlite')
            with self.assertRaises(sqlite3.DatabaseError):
                prepare_slam_database('localization', str(run), str(invalid))
            self.assertFalse(run.exists())
            empty = Path(tmp) / 'empty.db'
            make_map(empty, 0)
            with self.assertRaisesRegex(ValueError, 'no mapping nodes'):
                prepare_slam_database('localization', str(run), str(empty))
            self.assertFalse(run.exists())
            for mode, directory, source in [('bad', str(run), ''), ('mapping', 'relative', ''),
                                            ('mapping', '/', ''), ('mapping', str(run), str(empty))]:
                with self.assertRaises(ValueError):
                    prepare_slam_database(mode, directory, source)
                self.assertFalse(run.exists())

    def test_existing_directory_and_symlink_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'existing'
            directory.mkdir()
            (directory / 'keep').write_text('safe')
            link = Path(tmp) / 'link'
            link.symlink_to(directory, target_is_directory=True)
            for run in (directory, link):
                with self.assertRaises(FileExistsError):
                    prepare_slam_database('mapping', str(run))
            self.assertEqual((directory / 'keep').read_text(), 'safe')


class SlamStatusTest(unittest.TestCase):
    def test_graph_deduplication_and_info_samples(self):
        status = SlamStatus('mapping', '/tmp/map.db', 'icp')
        status.observe_graph(1.0, [1, 2, 2, -1], [(1, 2, 1), (2, 1, 1), (1, 2, 2),
                                                   (1, 1, 3), (-1, 2, 4), (1, 2, 0)])
        status.observe_info(2.0, 1, 2, 0)
        status.observe_info(3.0, 1, 2, 3)
        status.observe_info(4.0, 0, 2, 0)
        status.observe_tf('map', 'odom')
        s = status.status()
        self.assertEqual(s['graph_nodes'], 2)
        self.assertEqual(s['graph_loop_links_by_type'], {'global': 1, 'spatial': 1, 'temporal': 0, 'user': 0})
        self.assertEqual(s['unique_global_loop_id_pairs'], 1)
        self.assertEqual(s['info_samples_with_global_loop_id'], 3)
        self.assertTrue(s['map_to_odom_tf_ever_seen'])
        self.assertFalse(s['odom_to_tracking_tf_ever_seen'])
        self.assertFalse(s['localization_event_ever_reported'])
        status.observe_graph(5.0, [7], [])
        self.assertEqual(status.status()['graph_nodes'], 1)

    def test_icp_tracking_state_and_nonfinite_values(self):
        status = SlamStatus('mapping', '/tmp/map.db', 'icp')
        self.assertIsNone(status.status()['icp_lost'])
        status.observe_icp(719.5, True, 634.8)
        self.assertTrue(status.status()['icp_lost'])
        self.assertEqual(status.status()['icp_interval_s'], 634.8)
        status.observe_icp(float('nan'), False, float('inf'))
        self.assertFalse(status.status()['icp_lost'])
        self.assertIsNone(status.status()['icp_info_stamp_s'])
        self.assertIsNone(status.status()['icp_interval_s'])

    def test_localization_report_is_not_a_confidence_claim(self):
        status = SlamStatus('localization', 'copy.db', 'icp')
        self.assertFalse(status.status()['localization_event_ever_reported'])
        status.observe_info(1., 0, 12, 0)
        self.assertTrue(status.status()['localization_event_ever_reported'])
        self.assertIn('not verified', status.status()['interpretation'])


if __name__ == '__main__':
    unittest.main()
