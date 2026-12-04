"""Evaluation report output checks, without starting a simulation."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parent.parent / 'scripts/evaluate_locomotion.py'
spec = importlib.util.spec_from_file_location('evaluation_cli_test', path)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class ReportCliTest(unittest.TestCase):
    def test_existing_output_fails_before_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.json'
            path.write_text('existing report')
            err = io.StringIO()
            with patch.object(sys, 'argv', ['eval', '--output', str(path)]), \
                    patch.object(cli, 'G1Simulation') as simulation, contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as result:
                    cli.main()
            self.assertEqual(result.exception.code, 2)
            simulation.assert_not_called()
            self.assertEqual(path.read_text(), 'existing report')
            self.assertIn('no simulation was run', err.getvalue())

    def test_new_report_printed_and_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'new' / 'report.json'
            output = io.StringIO()
            with patch.object(sys, 'argv', ['eval', '--output', str(path)]), \
                    patch.object(cli, 'G1Simulation'), patch.object(cli, 'evaluate', return_value={'passed': True}), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(cli.main(), 0)
            self.assertEqual(json.loads(output.getvalue()), {'passed': True})
            self.assertEqual(json.loads(path.read_text()), {'passed': True})

    def test_race_preserves_existing_file_and_prints_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.json'
            def evaluate(_):
                path.write_text('created concurrently')
                return {'passed': False}
            output, error = io.StringIO(), io.StringIO()
            with patch.object(sys, 'argv', ['eval', '--output', str(path)]), \
                    patch.object(cli, 'G1Simulation'), patch.object(cli, 'evaluate', side_effect=evaluate), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
                self.assertEqual(cli.main(), 2)
            self.assertEqual(json.loads(output.getvalue()), {'passed': False})
            self.assertEqual(path.read_text(), 'created concurrently')
            self.assertIn('report was printed above', error.getvalue())


if __name__ == '__main__':
    unittest.main()
