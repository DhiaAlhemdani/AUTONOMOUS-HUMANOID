import os
import unittest

import mujoco
import numpy as np

from g1_sim.sensors import G1Sensors
from g1_sim.simulation import G1Simulation


MODEL_PATH = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')


class G1SensorTest(unittest.TestCase):
    def setUp(self):
        self.sim = G1Simulation(MODEL_PATH, with_sensors=True)
        self.sensors = G1Sensors(self.sim)

    def tearDown(self):
        self.sensors.close()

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

    def test_visual_odom_extrinsics_are_base_relative_and_motion_invariant(self):
        from g1_sim.pose_math import relative_pose, rotation_matrix
        sim = G1Simulation(MODEL_PATH, with_sensors=True, motion_mode='kinematic_sweep',
                           sweep_delay=5.0, textured_scene=True)
        sensors = G1Sensors(sim)
        initial = sensors.samples()
        relative_camera = relative_pose(initial['base'], initial['camera'])
        relative_imu = relative_pose(initial['base'], initial['imu'])
        sim.step(2500)  # VO warmup: no movement for first 5 simulated seconds
        self.assertAlmostEqual(sim.data.qpos[sim._base_qpos_index], 0)
        sim.step(5000)
        moved = sensors.samples()
        self.assertAlmostEqual(moved['base'][0][0] - initial['base'][0][0], 0.6)
        for reference, frame in [(relative_camera, 'camera'), (relative_imu, 'imu')]:
            measured = relative_pose(moved['base'], moved[frame])
            np.testing.assert_allclose(reference[0], measured[0], atol=1e-8)
            np.testing.assert_allclose(rotation_matrix(reference[1]), rotation_matrix(measured[1]), atol=1e-8)
        self.assertGreaterEqual(sim.model.ntex, 5)
        # Keep VO landmarks in their original red, blue and gray color families.
        texture_means = []
        for name in ('mapping_box_left', 'mapping_box_right', 'mapping_wall'):
            tex_id = sim.model.texture(name + '_vo_texture').id
            start = sim.model.tex_adr[tex_id]
            n = sim.model.tex_width[tex_id] * sim.model.tex_height[tex_id] * 3
            rgb = sim.model.tex_data[start:start + n].reshape(-1, 3)
            texture_means.append(rgb.mean(axis=0))
            self.assertGreater(float(rgb.std(axis=0).max()), 10)
        self.assertGreater(texture_means[0][0], texture_means[0][2] * 3)
        self.assertGreater(texture_means[1][2], texture_means[1][0] * 3)
        np.testing.assert_allclose(texture_means[2], texture_means[2][0], atol=0.1)
        sensors.close()

    def test_plain_visual_scene_matches_original_landmarks(self):
        plain = G1Simulation(MODEL_PATH, with_sensors=True, motion_mode='kinematic_sweep',
                             sweep_delay=5.0, textured_scene=False)
        for name in ('mapping_box_left', 'mapping_box_right', 'mapping_wall'):
            actual, original = plain.model.geom(name), self.sim.model.geom(name)
            np.testing.assert_allclose(actual.pos, original.pos)
            np.testing.assert_allclose(actual.size, original.size)
            np.testing.assert_allclose(actual.rgba, original.rgba)
            self.assertEqual(int(actual.matid[0]), int(original.matid[0]))
        self.assertEqual(plain.model.ntex, self.sim.model.ntex)

    @unittest.skipUnless(os.environ.get('G1_TEST_RENDER') == '1', 'Needs EGL rendering')
    def test_textured_visual_scene_renders_differently(self):
        self.sensors.samples()
        original, _ = self.sensors.render()
        textured_sim = G1Simulation(MODEL_PATH, with_sensors=True,
                                    motion_mode='kinematic_sweep', textured_scene=True)
        textured_sensor = G1Sensors(textured_sim)
        try:
            textured_sensor.samples()
            textured, depth = textured_sensor.render()
            self.assertEqual(textured.shape, original.shape)
            self.assertGreater(np.count_nonzero(np.any(textured != original, axis=2)), 1000)
            self.assertGreater(np.count_nonzero(depth > 0), depth.size // 2)
        finally:
            textured_sensor.close()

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
        # A wall/box directly ahead is roughly 1-5 metres from the camera.
        self.assertTrue(0.5 < float(depth[120, 160]) < 6.0)


if __name__ == '__main__':
    unittest.main()
