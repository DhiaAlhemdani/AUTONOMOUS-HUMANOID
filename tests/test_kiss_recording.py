import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from g1_sim.kiss_recording import Writer, open_recording, export_binary, scan_payload


class RecordingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'scans.sqlite'

    def create(self):
        w = Writer(self.path)
        for i in range(4):
            stamp = (i + 1) * 100_000_000
            w.scan(stamp, np.array([[1., 2., 3.], [4., 5., 6.]], dtype='<f4').tobytes())
            w.truth(stamp, (0., -0., 0., 1., 0., 0., 0.))
        return w

    def test_roundtrip_and_exclusive(self):
        w = self.create()
        meta = w.close(clean=True)
        with self.assertRaises(FileExistsError):
            Writer(self.path)
        db, loaded = open_recording(self.path)
        truth, stamps = export_binary(db, loaded, Path(self.tmp.name) / 'data.bin')
        db.close()
        self.assertEqual(stamps, [100_000_000, 200_000_000, 300_000_000, 400_000_000])
        self.assertEqual(len(truth), 4)
        self.assertEqual(meta['streams']['scan']['max_gap_ns'], 100_000_000)
        self.assertEqual((Path(self.tmp.name) / 'data.bin').read_bytes()[:8], b'G1KISS01')

    def test_failed_and_interrupted_not_replayable(self):
        w = self.create()
        with self.assertRaisesRegex(ValueError, 'Non-increasing'):
            w.scan(100_000_000, b'')
        w.close(clean=False)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            open_recording(self.path)

    def test_corruption_rejected(self):
        w = self.create(); w.close(clean=True)
        db = sqlite3.connect(self.path)
        db.execute('UPDATE scans SET xyz=? WHERE stamp_ns=100000000', (bytes(24),)); db.commit(); db.close()
        db, meta = open_recording(self.path)
        with self.assertRaisesRegex(ValueError, 'hash'):
            export_binary(db, meta, Path(self.tmp.name) / 'data.bin')
        db.close()

    @unittest.skipUnless(os.environ.get('G1_KISS_REPLAY_RUNNER'), 'Set G1_KISS_REPLAY_RUNNER to exercise compiled KISS')
    def test_compiled_pipeline_same_scans(self):
        rng = np.random.default_rng(7)
        points = rng.uniform([-4, -4, -1], [4, 4, 3], size=(1000, 3)).astype('<f4').tobytes()
        writer = Writer(self.path)
        for i in range(5):
            stamp = (i + 1) * 100_000_000
            writer.scan(stamp, points)
            writer.truth(stamp, (0., 0., 0., 1., 0., 0., 0.))
        writer.close(clean=True)
        output = Path(self.tmp.name) / 'output'
        run = subprocess.run([sys.executable, '-m', 'g1_sim.replay_kiss', str(self.path), '--output', str(output),
                              '--runner', os.environ['G1_KISS_REPLAY_RUNNER']], check=True, text=True, capture_output=True)
        self.assertIn('Verified 5 scans and 5 evaluation truth poses', run.stdout)
        self.assertIn('Starting baseline:', run.stdout)
        self.assertIn('Starting threshold_100:', run.stdout)
        report = json.loads((output / 'report.json').read_text())
        self.assertEqual(len(report['configs']), 4)
        for config in report['configs'].values():
            self.assertEqual(config['processed_scans'], 5)
            self.assertLess(config['evaluation']['translation_error_m']['rmse'], 1e-6)
        with self.assertRaises(subprocess.CalledProcessError):
            subprocess.run([sys.executable, '-m', 'g1_sim.replay_kiss', str(self.path), '--output', str(output),
                            '--runner', os.environ['G1_KISS_REPLAY_RUNNER']], check=True, capture_output=True)

    @unittest.skipUnless(os.environ.get('G1_KISS_REPLAY_RUNNER'), 'Set G1_KISS_REPLAY_RUNNER to exercise compiled KISS')
    def test_runner_reports_progress_during_long_configuration(self):
        import struct
        rng = np.random.default_rng(8)
        points = rng.uniform([-3, -3, -1], [3, 3, 2], size=(300, 3)).astype('<f4').tobytes()
        path = Path(self.tmp.name) / 'frames.bin'
        with path.open('wb') as f:
            f.write(b'G1KISS01')
            for i in range(100):
                f.write(struct.pack('<qI', (i + 1) * 100_000_000, 300))
                f.write(points)
        run = subprocess.run([os.environ['G1_KISS_REPLAY_RUNNER'], str(path),
                              str(Path(self.tmp.name) / 'poses.csv'), '0.1', '2'],
                             check=True, text=True, capture_output=True)
        self.assertIn('Replay processed 100 scans', run.stdout)
        self.assertIn('Processed 100 scans', run.stdout)

    def test_rejects_unexpected_layout(self):
        class Msg: pass
        msg = Msg(); msg.header = Msg(); msg.header.frame_id = 'wrong'
        msg.fields = []; msg.is_bigendian = False; msg.height = 1
        msg.point_step = 12; msg.width = 1; msg.row_step = 12
        msg.data = bytes(12)
        with self.assertRaisesRegex(ValueError, 'layout'):
            scan_payload(msg)


if __name__ == '__main__':
    unittest.main()
