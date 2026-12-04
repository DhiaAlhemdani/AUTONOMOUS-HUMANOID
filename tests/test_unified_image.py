"""Regression checks for one image with explicit CPU and GPU runtime modes."""
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]


class UnifiedImageTest(unittest.TestCase):
    def test_compose_services_use_same_image_and_only_gpu_service_requests_gpu(self):
        compose = yaml.safe_load((ROOT / 'docker-compose.yml').read_text())
        gpu, cpu = compose['services']['humanoid'], compose['services']['humanoid-cpu']
        self.assertEqual(gpu['image'], 'autonomous-humanoid:sim')
        self.assertEqual(cpu['image'], gpu['image'])
        self.assertEqual(gpu['build']['context'], '.')
        self.assertEqual(cpu['build']['context'], '.')
        self.assertEqual(cpu['environment']['G1_PHYSICS_BACKEND'], 'cpu')
        self.assertNotIn('deploy', cpu)
        devices = gpu['deploy']['resources']['reservations']['devices']
        self.assertIn('gpu', devices[0]['capabilities'])

    def test_one_dockerfile_keeps_pinned_warp_and_integrity_checks(self):
        dockerfile = (ROOT / 'Dockerfile').read_text()
        self.assertFalse((ROOT / 'docker/Dockerfile.gpu').exists())
        self.assertIn('G1_PHYSICS_BACKEND=warp_cuda', dockerfile)
        self.assertIn('source=gpu-wheelhouse', dockerfile)
        self.assertIn('sha256sum -c -', dockerfile)
        for dependency in ('mujoco-mjx==3.3.7', 'warp-lang==1.9.1', 'jax==0.5.3', 'jaxlib==0.5.3'):
            self.assertIn(dependency, dockerfile)

    @unittest.skipUnless((ROOT / '.github/workflows/docker.yml').exists(), 'CI workflow is not shipped in image')
    def test_ci_explicitly_selects_cpu_for_ros_integration(self):
        workflow = yaml.safe_load((ROOT / '.github/workflows/docker.yml').read_text())
        steps = workflow['jobs']['container']['steps']
        test_step = next(s for s in steps if s.get('name') == 'Test G1 MuJoCo simulation and ROS bridge')
        self.assertIn('-e G1_PHYSICS_BACKEND=cpu', test_step['run'])


if __name__ == '__main__':
    unittest.main()
