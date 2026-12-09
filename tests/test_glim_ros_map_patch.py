"""Test the pinned GLIM ROS map callback patch with ROS-free C++ doubles.

The fixture is the exact callback from glim_ros2 commit dc567a1 (MIT). These
checks cannot replace compiling or exercising the real CUDA/ROS image.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures'
PATCH = ROOT / 'docker' / 'patches' / 'glim_ros2-map-snapshot.patch'


@unittest.skipUnless(shutil.which('g++') and shutil.which('git'), 'requires g++ and git')
class GlimMapSnapshotPatchTest(unittest.TestCase):
    def test_pinned_callback_patch_and_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'src/glim_ros/rviz_viewer.cpp'
            source.parent.mkdir(parents=True)
            shutil.copyfile(FIXTURES / 'glim_ros2_rviz_callback.cpp', source)
            subprocess.run(['git', 'apply', '--check', str(PATCH)], cwd=root, check=True)
            subprocess.run(['git', 'apply', str(PATCH)], cwd=root, check=True)
            shutil.copyfile(source, root / 'rviz_callback.inc')
            shutil.copyfile(FIXTURES / 'glim_ros2_callback_harness.cpp', root / 'harness.cpp')
            subprocess.run(['g++', '-std=c++17', '-D_GLIBCXX_ASSERTIONS', '-O1',
                            'harness.cpp', '-o', 'harness'], cwd=root, check=True)
            result = subprocess.run([str(root / 'harness')], cwd=root, check=True,
                                    text=True, capture_output=True)
            self.assertIn('snapshots, throttle, re-subscribe and updates passed', result.stdout)

    def test_original_callback_fails_with_repeated_updates(self):
        # Checked vector indexing catches the pinned callback's out-of-range
        # pose access after a repeated same-submap update. Disable core dumps.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copyfile(FIXTURES / 'glim_ros2_rviz_callback.cpp', root / 'rviz_callback.inc')
            shutil.copyfile(FIXTURES / 'glim_ros2_callback_harness.cpp', root / 'harness.cpp')
            subprocess.run(['g++', '-std=c++17', '-D_GLIBCXX_ASSERTIONS', '-O1',
                            'harness.cpp', '-o', 'harness'], cwd=root, check=True)
            result = subprocess.run(['bash', '-c', 'ulimit -c 0; exec ./harness'],
                                    cwd=root, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('__n < this->size()', result.stderr)

if __name__ == '__main__':
    unittest.main()
