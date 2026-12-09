"""Check the pinned-source patch and (when available) compiled core diagnostics."""
import json
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / 'docker/patches/kiss-icp-registration-diagnostics.patch'


class KissRegistrationPatchTest(unittest.TestCase):
    def test_docker_applies_pinned_patch_and_runtime_is_opt_in(self):
        docker = (ROOT / 'Dockerfile').read_text()
        patch = PATCH.read_text()
        self.assertIn('1ffa7d7512f10bfc8b1185095011fa31184019e3', docker)
        self.assertIn('git -C /workspace/src/kiss-icp apply --check', docker)
        self.assertIn('git -C /workspace/src/kiss-icp apply /tmp/kiss-icp-registration-diagnostics.patch', docker)
        self.assertIn('declare_parameter<bool>("registration.diagnostics", false)', patch)
        self.assertIn('G1_KISS_REGISTRATION', patch)
        self.assertIn('last_pre_update', patch)

    @unittest.skipUnless(os.environ.get('G1_KISS_PRISTINE_SOURCE'), 'Pinned pristine KISS checkout unavailable')
    def test_patch_applies_to_pinned_source(self):
        source = os.environ['G1_KISS_PRISTINE_SOURCE']
        commit = subprocess.check_output(['git', '-C', source, 'rev-parse', 'HEAD'], text=True).strip()
        self.assertEqual(commit, '1ffa7d7512f10bfc8b1185095011fa31184019e3')
        subprocess.run(['git', '-C', source, 'apply', '--check', str(PATCH)], check=True)

    @unittest.skipUnless(os.environ.get('G1_KISS_TEST_BINARY'), 'Compiled KISS core test unavailable')
    def test_compiled_core_and_json(self):
        output = subprocess.check_output([os.environ['G1_KISS_TEST_BINARY']], text=True)
        lines = {line.split(' ', 1)[0]: line.split(' ', 1)[1]
                 for line in output.splitlines() if line.startswith(('BOOTSTRAP ', 'REGISTERED '))}
        first, registered = json.loads(lines['BOOTSTRAP']), json.loads(lines['REGISTERED'])
        self.assertTrue(first['map_empty'])
        self.assertIsNone(first['initial']['rmse_m'])
        self.assertEqual((first['stamp_sec'], first['stamp_nanosec']), (7, 123))
        self.assertFalse(registered['map_empty'])
        self.assertGreater(registered['last_pre_update']['correspondences'], 0)
        self.assertIsNotNone(registered['last_pre_update']['rmse_m'])
        self.assertIn('pose equivalence passed', output)


if __name__ == '__main__':
    unittest.main()
