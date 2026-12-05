"""Regression for an incompatible libgtsam with the same SONAME.

Opt in with G1_GLIM_NATIVE_PREFIX pointing to the native GTSAM/gtsam_points
install and G1_GLIM_NATIVE_LD_PATH containing its other runtime dependencies.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PREFIX = os.environ.get('G1_GLIM_NATIVE_PREFIX')


@unittest.skipUnless(PREFIX, 'Needs a native GTSAM/gtsam_points build')
class GlimLinkageTest(unittest.TestCase):
    def test_rejects_competing_soname_and_accepts_private_library(self):
        lib = Path(PREFIX) / 'lib'
        script = ROOT / 'docker/verify-glim-linkage.sh'
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / 'libgtsam.so.4'
            subprocess.run(['cc', '-shared', '-fPIC', '-Wl,-soname,libgtsam.so.4',
                            '-x', 'c', '-', '-o', str(fake)],
                           input='int not_gtsam(void) { return 0; }\n', text=True, check=True)
            deps = os.environ.get('G1_GLIM_NATIVE_LD_PATH', '')
            cmd = [str(script), str(lib), str(lib / 'libgtsam_points.so')]
            wrong = os.environ.copy()
            wrong['LD_LIBRARY_PATH'] = os.pathsep.join((tmp, str(lib), deps))
            rejected = subprocess.run(cmd, env=wrong, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            right = os.environ.copy()
            right['LD_LIBRARY_PATH'] = os.pathsep.join((str(lib), tmp, deps))
            accepted = subprocess.run(cmd, env=right, text=True, capture_output=True)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
