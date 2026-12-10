import os

os.environ.setdefault('G1_MARS_SCENE', '0')  # non-Mars test modes; see tests/__init__.py
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from g1_sim.scene import MAPPING_BOXES
from g1_sim.sensors import G1Sensors
from g1_sim.simulation import G1Simulation


MODEL_PATH = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')


class G1SensorTest(unittest.TestCase):
    def setUp(self):
        self.sim = G1Simulation(MODEL_PATH, with_sensors=True)
        self.sensors = G1Sensors(self.sim)

    def tearDown(self):
        self.sensors.close()

    def test_already_refreshed_mirror_matches_normal_samples(self):
        self.sim.step(5)
        mujoco.mj_forward(self.sim.model, self.sim.data)
        with patch('g1_sim.sensors.mujoco.mj_forward', wraps=mujoco.mj_forward) as forward:
            cached = self.sensors.samples(refresh=False)
            forward.assert_not_called()
            normal = self.sensors.samples()
            forward.assert_called_once()
        for key in cached:
            if isinstance(cached[key], tuple):
                for actual, expected in zip(cached[key], normal[key]):
                    np.testing.assert_allclose(actual, expected, atol=1e-12)
            else:
                np.testing.assert_allclose(cached[key], normal[key], atol=1e-12)

    def test_imu_and_frames(self):
        self.assertEqual(len(self.sim.names), 29)
        samples = self.sensors.samples()
        for name in ['gyro', 'accel']:
            self.assertEqual(samples[name].shape, (3,))
            self.assertTrue(np.isfinite(samples[name]).all())
        for name in ['base', 'imu', 'camera']:
            pos, quat = samples[name]
            self.assertEqual(pos.shape, (3,))
            self.assertAlmostEqual(np.linalg.norm(quat), 1.0)
        # At the stand pose, camera optical axes are right=-Y, down=-Z, forward=+X.
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, samples['camera'][1])
        np.testing.assert_allclose(rotation.reshape(3, 3),
            [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], atol=1e-7)
        self.assertGreater(samples['camera'][0][2], samples['base'][0][2])
        self.sim.step(5)
        self.assertTrue(np.isfinite(self.sensors.samples()['accel']).all())

    def test_intrinsics(self):
        fx, fy, cx, cy = self.sensors.camera_intrinsics()
        self.assertAlmostEqual(fx, fy)
        self.assertAlmostEqual(fy, 207.8460969)
        self.assertEqual((cx, cy), (160.0, 120.0))

    def test_sweep_updates_base_and_camera_ground_truth(self):
        sim = G1Simulation(MODEL_PATH, with_sensors=True, motion_mode='kinematic_sweep')
        sensors = G1Sensors(sim)
        initial = sensors.samples()
        sim.step(5000)
        moved = sensors.samples()
        np.testing.assert_allclose(moved['base'][0] - initial['base'][0], [0.6, 0, 0], atol=1e-7)
        np.testing.assert_allclose(moved['camera'][0] - initial['camera'][0], [0.6, 0, 0], atol=1e-7)
        np.testing.assert_allclose(moved['imu'][0] - initial['imu'][0], [0.6, 0, 0], atol=1e-7)
        sensors.close()

    @unittest.skipUnless(os.environ.get('G1_TEST_RENDER') == '1', 'Needs EGL rendering')
    def test_registered_rgb_and_metric_depth(self):
        self.sensors.samples()
        rgb, depth = self.sensors.render()
        self.assertEqual(rgb.shape, (240, 320, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(depth.shape, (240, 320))
        self.assertEqual(depth.dtype, np.dtype('<f4'))
        self.assertTrue(np.isfinite(depth).all())
        self.assertGreater(np.count_nonzero(depth > 0), depth.size // 2)
        self.assertGreater(np.ptp(rgb), 0)
        # Straight-ahead ray (cx=160, cy=120): floor sanity at 0.5 m, and the
        # near face of the mapping wall bounds the far end (derived from the
        # live scene instead of a stale hardcoded distance).
        wall = next(box for box in MAPPING_BOXES if box[0] == 'mapping_wall')
        wall_front_m = wall[1][0] - wall[2][0]
        center_depth = float(depth[120, 160])
        self.assertTrue(0.5 < center_depth < wall_front_m + 0.5,
                        f'center depth {center_depth:.3f} m; mapping wall near face at {wall_front_m:.2f} m')


if __name__ == '__main__':
    unittest.main()
