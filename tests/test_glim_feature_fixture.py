"""Optional fixture: isolation, collision, ray visibility and offline proxy."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from g1_sim.scene import FEATURE_RICH_BOXES, MAPPING_BOXES
from g1_sim.simulation import G1Simulation

MODEL = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')
ROOT = Path(__file__).resolve().parents[1]
SCIPY_AVAILABLE = importlib.util.find_spec('scipy') is not None


def load_probe():
    spec = importlib.util.spec_from_file_location('fixture_probe', ROOT / 'tools/glim_diagnostics/fixture_probe.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FeatureFixtureContractTest(unittest.TestCase):
    def test_shapes_are_named_static_and_outside_start_area(self):
        if not FEATURE_RICH_BOXES:
            self.skipTest('FEATURE_RICH_BOXES is empty; fixtures are off in the Mars scene')
        self.assertEqual(len(FEATURE_RICH_BOXES), 6)
        names = [item[0] for item in FEATURE_RICH_BOXES]
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(set(names) & {item[0] for item in MAPPING_BOXES})
        for _, position, half, rgba in FEATURE_RICH_BOXES:
            self.assertTrue(all(np.isfinite(position)))
            self.assertTrue(all(x > 0 for x in half))
            self.assertAlmostEqual(position[2], half[2])
            self.assertEqual(len(rgba), 4)
            self.assertGreater(max(abs(position[0]) - half[0], abs(position[1]) - half[1]), 4.)

    def test_fixture_requires_both_sensors_and_lidar(self):
        for sensors, lidar in [(False, False), (True, False)]:
            with self.assertRaises(ValueError):
                G1Simulation(MODEL, with_sensors=sensors, with_lidar=lidar, feature_rich_fixture=True)
        with self.assertRaises(ValueError):
            G1Simulation(MODEL, with_sensors=True, with_lidar=True, feature_rich_fixture='false')

    def test_mars_scene_rejects_the_feature_fixture_flag(self):
        # The Mars probe guard must keep rejecting the fixture overlay while
        # G1_MARS_SCENE=1 (its default outside this suite).
        with patch.dict(os.environ, {'G1_MARS_SCENE': '1'}):
            with self.assertRaisesRegex(ValueError, 'Mars probe requires'):
                G1Simulation(MODEL, with_sensors=True, with_lidar=True,
                             feature_rich_fixture=True)

    def test_overlay_inherits_existing_gpu_image(self):
        text = (ROOT / 'docker/Dockerfile.glim-fixture').read_text()
        self.assertIn('ARG BASE_IMAGE=autonomous-humanoid:glim-gpu', text)
        self.assertIn('FROM ${BASE_IMAGE}', text)
        self.assertIn('assert len(p)==1', text)
        self.assertNotIn('colcon build', text)
        self.assertNotIn('git clone', text)
        ignore = (ROOT / 'docker/Dockerfile.glim-fixture.dockerignore').read_text()
        self.assertIn('**', ignore)
        for filename in ('scene.py', 'simulation.py', 'node.py', 'glim_slam.launch.py'):
            self.assertIn(filename, ignore)

    @unittest.skipUnless(SCIPY_AVAILABLE, 'SciPy is needed for the optional offline probe')
    def test_normal_proxy_and_route_validation(self):
        probe = load_probe()
        xx, yy = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 25))
        floor = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
        score = probe.normal_proxy(floor)
        self.assertIsNotNone(score)
        self.assertAlmostEqual(sum(score['normalized_eigenvalues']), 1.)
        self.assertLess(score['y_normal_fraction'], 1e-8)
        self.assertIsNone(probe.normal_proxy(np.zeros((3, 3))))
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl') as f:
            for t in (1, 2, 3):
                f.write(json.dumps({'kind': 'sample', 'stream': 'local_odom_imu',
                                    'truth_stamp_ns': t * 1000000000, 'truth_position_m': [0, 0, 1],
                                    'truth_quaternion_xyzw': [0, 0, 0, 1]}) + '\n')
            f.flush()
            self.assertEqual(len(probe.load_route(f.name, 1, 3, 1)), 3)
            with self.assertRaises(ValueError): probe.load_route(f.name, 1, 3, 0)
            with self.assertRaises(ValueError): probe.load_route(f.name, 1, 4, 1)


@unittest.skipUnless(Path(MODEL).is_file(), 'Requires pinned Menagerie scene')
class NativeFeatureFixtureTest(unittest.TestCase):
    def setUp(self):
        # The fixture overlay predates the Mars probe guard, which rejects
        # feature_rich_fixture while G1_MARS_SCENE=1; the overlay's own
        # runs (docker/Dockerfile.glim-fixture) disable the Mars scene.
        env = patch.dict(os.environ, {'G1_MARS_SCENE': '0'})
        env.start()
        self.addCleanup(env.stop)

    def test_default_off_and_enabled_static_collidable_geoms(self):
        if not FEATURE_RICH_BOXES:
            self.skipTest('FEATURE_RICH_BOXES is empty; fixtures are off in the Mars scene')
        plain = G1Simulation(MODEL, with_sensors=True, with_lidar=True, slam_landmarks=True)
        rich = G1Simulation(MODEL, with_sensors=True, with_lidar=True, slam_landmarks=True,
                            feature_rich_fixture=True)
        for name, center, half, _ in FEATURE_RICH_BOXES:
            self.assertEqual(mujoco.mj_name2id(plain.model, mujoco.mjtObj.mjOBJ_GEOM, name), -1)
            i = mujoco.mj_name2id(rich.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.assertGreaterEqual(i, 0)
            self.assertEqual(rich.model.geom_bodyid[i], 0)
            self.assertEqual(rich.model.geom_group[i], 0)
            self.assertNotEqual(rich.model.geom_contype[i], 0)
            self.assertNotEqual(rich.model.geom_conaffinity[i], 0)
            np.testing.assert_allclose(rich.model.geom_pos[i], center)
            np.testing.assert_allclose(rich.model.geom_size[i], half)
        self.assertFalse(plain.feature_rich_fixture)
        self.assertTrue(rich.feature_rich_fixture)

    @unittest.skipUnless(SCIPY_AVAILABLE, 'SciPy is needed for the optional offline probe')
    def test_raycast_improves_weak_y_proxy_at_a_controlled_pose(self):
        if not FEATURE_RICH_BOXES:
            self.skipTest('FEATURE_RICH_BOXES is empty; fixtures are off in the Mars scene')
        probe = load_probe()
        baseline, rich = probe.create_sim(MODEL, False), probe.create_sim(MODEL, True)
        position = np.array([6.7, 0.8, 0.98]); quat = np.array([0., 0., 0., 1.])
        a, b = probe.evaluate(baseline, position, quat), probe.evaluate(rich, position, quat)
        self.assertEqual(sum(a['fixture_first_returns'].values()), 0)
        self.assertGreater(sum(b['fixture_first_returns'].values()), 50)
        self.assertGreater(b['normal_proxy']['y_normal_fraction'], a['normal_proxy']['y_normal_fraction'] + .01)
        site = rich[0].model.site('imu_in_torso').id
        np.testing.assert_allclose(rich[0].data.site_xpos[site], position, atol=1e-7)


if __name__ == '__main__': unittest.main()
