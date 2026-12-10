"""Real MuJoCo raycasting tests for the idealized LiDAR simulation."""

import os

os.environ.setdefault('G1_MARS_SCENE', '0')  # non-Mars test modes; see tests/__init__.py
import unittest

import mujoco
import numpy as np

from g1_sim.lidar import MultiLidar
from g1_sim.scene import MAPPING_BOXES
from g1_sim.simulation import G1Simulation

MODEL_PATH = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')


class MultiLidarTest(unittest.TestCase):
    def setUp(self):
        self.sim = G1Simulation(MODEL_PATH, with_sensors=True, with_lidar=True,
                                motion_mode='kinematic_sweep')
        self.lidar = MultiLidar(self.sim)

    def test_two_3d_clouds_and_real_frame_transforms(self):
        result = self.lidar.sample()
        self.assertEqual(len(self.lidar.directions), 16 * 180)
        self.assertEqual(result['combined'].shape[1], 3)
        self.assertEqual(len(result['combined']), len(result['left']['points']) + len(result['right']['points']))
        self.assertGreater(len(result['left']['points']), 100)
        self.assertGreater(len(result['right']['points']), 100)
        self.assertGreater(np.ptp(result['combined'][:, 2]), 0.5)
        self.assertTrue(np.isfinite(result['combined']).all())
        for side, site in self.lidar.ids.items():
            cloud = result[side]['points']
            lengths = np.linalg.norm(cloud, axis=1)
            self.assertTrue(np.all((lengths >= self.lidar.MIN_RANGE) & (lengths <= self.lidar.MAX_RANGE)))
            origin = self.sim.data.site_xpos[site]
            R = self.sim.data.site_xmat[site].reshape(3, 3)
            base = self.sim.data.xpos[self.lidar.base_id]
            base_R = self.sim.data.xmat[self.lidar.base_id].reshape(3, 3)
            np.testing.assert_allclose(result[side]['base_points'], (origin + cloud @ R.T - base) @ base_R, atol=1e-8)
            self.assertGreater(result['coverage']['returns'][side]['self_blocked_rays'], 0)

    def test_nearest_return_does_not_see_through_box(self):
        site = self.lidar.ids['left']
        origin = self.sim.data.site_xpos[site].copy()
        # Aim through the centre of mapping_box_left from the current scene so
        # the nearest return is the box itself, never the wall behind it.
        box = next(b for b in MAPPING_BOXES if b[0] == 'mapping_box_left')
        through_box = np.array(box[1])
        direction = through_box - origin
        direction /= np.linalg.norm(direction)
        geom = np.zeros(1, np.int32)
        distance = mujoco.mj_ray(self.sim.model, self.sim.data, origin, direction,
                                 self.lidar.geom_group, 1, -1, geom)
        self.assertGreater(distance, 0)
        self.assertEqual(self.sim.model.geom(int(geom[0])).name, 'mapping_box_left')
        self.assertLess(distance, np.linalg.norm(through_box - origin))

    def test_wall_coverage_is_union_of_actual_returns(self):
        result = self.lidar.sample()
        report = result['coverage']
        left = report['frame_wall_cells']['left']
        right = report['frame_wall_cells']['right']
        union = report['frame_union_wall_cells']
        self.assertGreater(left, 0)
        self.assertGreater(right, 0)
        self.assertGreater(union, max(left, right))
        self.assertLessEqual(union, left + right)
        wall = next(b for b in MAPPING_BOXES if b[0] == 'mapping_wall')
        ny = round(2 * wall[2][1] / self.lidar.WALL_CELL)
        nz = round(2 * wall[2][2] / self.lidar.WALL_CELL)
        self.assertEqual(report['wall_total_cells'], ny * nz)
        previous = report['accumulated_wall_cells']['union']
        self.sim.step(5000)
        self.assertGreaterEqual(self.lidar.sample()['coverage']['accumulated_wall_cells']['union'], previous)

    def test_sensor_sites_follow_kinematic_sweep(self):
        before = self.lidar.sample()
        self.sim.step(5000)
        after = self.lidar.sample()
        for side in ('left', 'right'):
            np.testing.assert_allclose(after[side]['pose'][0] - before[side]['pose'][0], [0.6, 0, 0], atol=1e-7)
        self.assertEqual(after['coverage']['scan_count'], 2)

    def test_opt_in_does_not_change_existing_modes(self):
        sim = G1Simulation(MODEL_PATH, with_sensors=True)
        self.assertEqual(mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, 'g1_lidar_left'), -1)
        with self.assertRaisesRegex(ValueError, 'requires'):
            G1Simulation(MODEL_PATH, with_sensors=False, with_lidar=True)
