"""The standalone KISS replay must not be rediscovered by the ROS build."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools/kiss_replay'


class ReplayBuildDiscoveryTest(unittest.TestCase):
    def test_docker_builds_tool_separately_and_copies_ignore_marker(self):
        self.assertTrue((TOOL / 'COLCON_IGNORE').is_file())
        dockerfile = (ROOT / 'Dockerfile').read_text()
        self.assertIn('COPY tools/kiss_replay /workspace/tools/kiss_replay', dockerfile)
        self.assertIn('cmake -S /workspace/tools/kiss_replay', dockerfile)
        self.assertLess(dockerfile.index('cmake -S /workspace/tools/kiss_replay'),
                        dockerfile.index('colcon build --merge-install'))
        self.assertNotIn('COLCON_IGNORE', (ROOT / '.dockerignore').read_text())

    @unittest.skipUnless(shutil.which('colcon'), 'colcon is not installed')
    def test_actual_colcon_discovery_skips_standalone_tool(self):
        # Verify that a CMake project would be detected, then confirm the marker
        # prevents colcon from attempting the second, incorrectly configured build.
        with tempfile.TemporaryDirectory() as tmp:
            tool = Path(tmp) / 'tool'
            shutil.copytree(TOOL, tool)
            def discover():
                return subprocess.run(['colcon', '--log-base', str(Path(tmp) / 'logs'), 'list',
                                       '--base-paths', str(tool)], check=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout
            self.assertNotIn('g1_kiss_replay', discover())
            (tool / 'COLCON_IGNORE').unlink()
            self.assertIn('g1_kiss_replay', discover())


if __name__ == '__main__':
    unittest.main()
