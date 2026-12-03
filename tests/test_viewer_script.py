"""Exercise the host viewer script without starting Docker or an X client."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent.parent / 'docker/run-viewer.sh'


@unittest.skipUnless(SCRIPT.is_file() and Path('/tmp/.X11-unix').is_dir(),
                     'Host viewer script and X11 socket directory required')
class ViewerScriptTest(unittest.TestCase):
    def run_viewer(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            xauth = directory / 'xauth'
            xauth.write_text('''#!/bin/sh
case "$*" in
  "nlist "*) echo '1234567890abcdef' ;;
  *" nmerge "*) cat >/dev/null ;;
  *" list") echo 'test cookie' ;;
esac
''')
            docker = directory / 'docker'
            docker.write_text('''#!/usr/bin/env python3
import json, sys
print(json.dumps(sys.argv[1:]))
''')
            xauth.chmod(0o755)
            docker.chmod(0o755)
            env = {**os.environ, 'DISPLAY': ':0', 'PATH': tmp + ':' + os.environ['PATH']}
            return subprocess.run([str(SCRIPT), *args], env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_default_keeps_isolated_ipc(self):
        result = self.run_viewer('--mapping-sweep', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertNotIn('--ipc=host', args)
        self.assertIn('motion_mode:=kinematic_sweep', args)
        self.assertIn('map_viewer:=true', args)

    def test_host_ipc_is_opt_in(self):
        result = self.run_viewer('--host-ipc', '--mapping-sweep', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertEqual(args.count('--ipc=host'), 1)
        self.assertIn('motion_mode:=kinematic_sweep', args)
        self.assertIn('map_viewer:=true', args)
        self.assertIn('reduces container isolation', result.stderr)

    def test_visual_odometry_is_opt_in(self):
        result = self.run_viewer('--mapping-sweep', '--visual-odometry', '--map-viewer')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertIn('motion_mode:=kinematic_sweep', args)
        self.assertIn('odometry_source:=visual', args)
        self.assertIn('map_viewer:=true', args)
        self.assertNotEqual(self.run_viewer('--visual-odometry').returncode, 0)
        self.assertNotEqual(self.run_viewer('--mapping', '--visual-odometry').returncode, 0)

    def test_invalid_combinations_are_rejected(self):
        for options in [('--map-viewer',), ('--mapping', '--mapping-sweep'), ('--invalid',)]:
            with self.subTest(options=options):
                self.assertNotEqual(self.run_viewer(*options).returncode, 0)
