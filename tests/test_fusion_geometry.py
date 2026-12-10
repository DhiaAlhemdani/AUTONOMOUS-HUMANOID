"""Geometry and physical-IMU checks without ROS or a display."""
import math
import os

os.environ.setdefault('G1_MARS_SCENE', '0')  # non-Mars test modes; see tests/__init__.py
import unittest

import numpy as np

from g1_sim.fusion_geometry import depth_points, relative_pose, rotation, tracking_cloud, tracking_cloud_parts, tracking_lidar_cloud, transform_points
from g1_sim.simulation import G1Simulation
from g1_sim.sensors import G1Sensors
from g1_sim.lidar import MultiLidar

MODEL_PATH = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')


class FusionGeometryTest(unittest.TestCase):
    def test_depth_projection_and_invalid_pixels(self):
        depth = np.array([[2., np.nan, 0.], [1., 11., .05]])
        projected = depth_points(depth, (2., 2., 1., 0.), stride=1)
        np.testing.assert_allclose(projected, [[-1, 0, 2], [-.5, .5, 1]])
        with self.assertRaises(ValueError):
            depth_points(depth, (0, 2, 1, 0))

    def test_relative_pose_rotation_and_world_translation_invariance(self):
        q = np.array([math.sqrt(.5), 0, 0, math.sqrt(.5)])
        identity = np.array([1., 0, 0, 0])
        parent = (np.array([5., 2, 1]), q)
        child = (np.array([5., 3, 1]), identity)
        pos, quat = relative_pose(parent, child)
        np.testing.assert_allclose(pos, [1, 0, 0], atol=1e-7)
        np.testing.assert_allclose(transform_points(np.array([[1., 0, 0]]), (pos, quat)), [[1, -1, 0]], atol=1e-7)
        delta = np.array([123., -456, 99])
        shifted = relative_pose((parent[0] + delta, q), (child[0] + delta, identity))
        np.testing.assert_allclose(shifted[0], pos)
        np.testing.assert_allclose(rotation(shifted[1]), rotation(quat))

    def test_combines_depth_and_both_lidars(self):
        sim = G1Simulation(MODEL_PATH, with_sensors=True, with_lidar=True, motion_mode='tethered_test')
        sensors = G1Sensors(sim)
        sample = sensors.samples()
        scans = MultiLidar(sim).sample()
        depth = np.ones((240, 320), dtype=np.float32)
        result = tracking_cloud(depth, sensors.camera_intrinsics(), sample['torso'], sample['camera'], scans)
        self.assertEqual(len(result), 60 * 80 + len(scans['left']['points']) + len(scans['right']['points']))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(np.ptp(result[:, 2]), 1)
        camera, lidar = tracking_cloud_parts(depth, sensors.camera_intrinsics(), sample['torso'], sample['camera'], scans)
        np.testing.assert_allclose(np.concatenate((camera, lidar)), result)
        self.assertEqual(len(camera), 60 * 80)
        self.assertEqual(len(lidar), len(scans['left']['points']) + len(scans['right']['points']))
        np.testing.assert_array_equal(tracking_lidar_cloud(sample['torso'], scans), lidar)

    def test_tethered_fixture_uses_dynamics_and_real_imu(self):
        sim = G1Simulation(MODEL_PATH, with_sensors=True, motion_mode='tethered_test')
        sensors = G1Sensors(sim)
        sim.step(1500)
        before = sensors.samples()
        self.assertTrue(8 < np.linalg.norm(before['accel']) < 12)
        sim.step(8500)
        after = sensors.samples()
        self.assertGreater(after['base'][0][0] - before['base'][0][0], 0.35)
        self.assertTrue(np.isfinite(after['accel']).all())
        self.assertGreater(np.linalg.norm(sim.data.qvel), 1e-6)
        self.assertEqual(sim.model.neq > 0, True)


class FixtureProfileTest(unittest.TestCase):
    def test_loop_fixture_returns_physically_and_has_opt_in_landmarks(self):
        sim = G1Simulation(MODEL_PATH, with_sensors=True, with_lidar=True, motion_mode='tethered_test',
                           fixture_profile='loop', slam_landmarks=True)
        start = sim.fixture_start.copy()
        sim.step(11250)  # 22.5 s: near the far end
        self.assertGreater(sim.data.mocap_pos[sim.fixture_id, 0] - start[0], .5)
        self.assertTrue(np.isfinite(sim.data.qvel).all())
        self.assertGreater(np.max(np.abs(sim.data.qvel)), 0)
        sim.step(13750)  # 50 s: returned and settled
        np.testing.assert_allclose(sim.data.mocap_pos[sim.fixture_id], start, atol=1e-6)
        self.assertLess(np.linalg.norm(sim.data.body('pelvis').xpos[:2] - start[:2]), .10)
        self.assertTrue(np.isfinite(sim.data.qpos).all())
        from g1_sim.scene import SLAM_WALL_TILES
        if SLAM_WALL_TILES:
            tile = sim.model.geom('slam_tile_0_0')
            self.assertEqual(int(tile.contype[0]), 0)
        else:
            # The current scene defines no SLAM wall tiles; landmarks stay opt-in.
            with self.assertRaises(KeyError):
                sim.model.geom('slam_tile_0_0')
        with self.assertRaisesRegex(ValueError, 'sensor scene'):
            G1Simulation(MODEL_PATH, slam_landmarks=True)

    def test_offset_slam_start_translates_fixture_and_robot_without_impulse(self):
        sims = [G1Simulation(MODEL_PATH, with_sensors=True, with_lidar=True, motion_mode='tethered_test',
                             fixture_profile='loop', slam_landmarks=True, slam_start=start)
                for start in ('origin', 'offset')]
        origin, offset = sims
        delta = np.array([.35, -.25, 0.])
        np.testing.assert_allclose(offset.data.body('pelvis').xpos - origin.data.body('pelvis').xpos, delta)
        np.testing.assert_allclose(offset.fixture_start - origin.fixture_start, delta)
        origin.step(2500)
        offset.step(2500)
        np.testing.assert_allclose(offset.data.body('pelvis').xpos - origin.data.body('pelvis').xpos, delta, atol=1e-5)
        self.assertTrue(np.isfinite(offset.data.qvel).all())
        with self.assertRaisesRegex(ValueError, 'Offset start'):
            G1Simulation(MODEL_PATH, slam_start='offset')

    def test_varied_fixture_changes_lateral_and_yaw_without_teleporting_body(self):
        sims = [G1Simulation(MODEL_PATH, with_sensors=True, motion_mode='tethered_test', fixture_profile=profile)
                for profile in ('straight', 'varied')]
        for sim in sims:
            sim.step(5000)
        straight, varied = sims
        self.assertGreater(abs(varied.data.mocap_pos[varied.fixture_id, 1]), .01)
        self.assertGreater(abs(varied.data.mocap_quat[varied.fixture_id, 3]), .01)
        self.assertAlmostEqual(straight.data.mocap_pos[straight.fixture_id, 1], 0.0)
        self.assertGreater(abs(varied.data.body('pelvis').xpos[1] - straight.data.body('pelvis').xpos[1]), .01)
        self.assertTrue(np.isfinite(varied.data.qvel).all())
        self.assertGreater(np.linalg.norm(varied.data.qvel), 0.001)
        with self.assertRaisesRegex(ValueError, 'requires tethered_test'):
            G1Simulation(MODEL_PATH, with_sensors=True, fixture_profile='varied')
