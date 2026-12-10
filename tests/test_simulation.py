import os

os.environ.setdefault('G1_MARS_SCENE', '0')  # non-Mars test modes; see tests/__init__.py
import unittest

import numpy as np

from g1_sim.simulation import G1Simulation


MODEL_PATH = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')


class G1SimulationTest(unittest.TestCase):
    def setUp(self):
        self.sim = G1Simulation(MODEL_PATH)

    def test_load_and_advance_simulation(self):
        self.assertEqual(len(self.sim.names), 29)
        self.assertEqual(len(set(self.sim.names)), 29)
        pos, vel = self.sim.state()
        self.assertEqual(pos.shape, (29,))
        self.assertEqual(vel.shape, (29,))
        self.assertTrue(np.isfinite(pos).all())
        initial_time = self.sim.data.time
        self.sim.step(5)
        self.assertAlmostEqual(self.sim.data.time - initial_time, 5 * self.sim.model.opt.timestep)
        self.assertTrue(np.isfinite(self.sim.state()[0]).all())

    def test_position_command_by_name_and_partial_update(self):
        before = self.sim.data.ctrl.copy()
        idx = self.sim.actuator_indices['left_elbow_joint']
        self.sim.set_positions(['left_elbow_joint'], [0.8])
        self.assertAlmostEqual(self.sim.data.ctrl[idx], 0.8)
        before[idx] = 0.8
        np.testing.assert_array_equal(self.sim.data.ctrl, before)

    def test_gpu_backend_rejects_incompatible_modes_before_initializing_cuda(self):
        for mode in ('kinematic_sweep', 'tethered_test'):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'GPU physics'):
                G1Simulation(MODEL_PATH, motion_mode=mode, physics_backend='warp_cuda')
        with self.assertRaisesRegex(ValueError, 'Unknown physics backend'):
            G1Simulation(MODEL_PATH, physics_backend='unknown')

    def test_bad_messages_are_atomic(self):
        original = self.sim.data.ctrl.copy()
        for names, values in [
            ([], []),
            (['left_elbow_joint'], []),
            (['left_elbow_joint', 'left_elbow_joint'], [0.4, 0.5]),
            (['left_elbow_joint', 'not_a_joint'], [0.4, 0.5]),
            (['left_elbow_joint'], [float('nan')]),
            (['left_elbow_joint'], [float('inf')]),
            (['left_elbow_joint'], [100.0]),
        ]:
            with self.subTest(names=names, values=values):
                with self.assertRaises(ValueError):
                    self.sim.set_positions(names, values)
                np.testing.assert_array_equal(self.sim.data.ctrl, original)


class G1KinematicSweepTest(unittest.TestCase):
    def test_sweep_follows_bounded_path_and_freezes_joints(self):
        sim = G1Simulation(MODEL_PATH, motion_mode='kinematic_sweep')
        base_index = sim._base_qpos_index
        start_qpos = sim.data.qpos.copy()
        sim.step(2500)  # five simulated seconds
        self.assertAlmostEqual(sim.data.time, 5.0)
        self.assertAlmostEqual(sim.data.qpos[base_index], start_qpos[base_index] + 0.1875)
        np.testing.assert_allclose(sim.data.qpos[sim.qpos_indices], start_qpos[sim.qpos_indices])
        np.testing.assert_allclose(sim.data.qvel, 0.0)
        sim.step(2500)  # halfway through 20-second sweep
        self.assertAlmostEqual(sim.data.qpos[base_index], start_qpos[base_index] + 0.6)
        sim.step(5000)
        self.assertAlmostEqual(sim.data.qpos[base_index], start_qpos[base_index] + 1.2)
        final_pose = sim.data.qpos.copy()
        sim.step(2500)
        np.testing.assert_allclose(sim.data.qpos, final_pose)
        self.assertEqual(len(sim.names), 29)

    def test_sweep_rejects_joint_commands(self):
        sim = G1Simulation(MODEL_PATH, motion_mode='kinematic_sweep')
        before = sim.data.ctrl.copy()
        with self.assertRaisesRegex(ValueError, 'disabled'):
            sim.set_positions(['left_elbow_joint'], [0.8])
        np.testing.assert_array_equal(sim.data.ctrl, before)

    def test_invalid_motion_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown simulation motion_mode'):
            G1Simulation(MODEL_PATH, motion_mode='teleport')


if __name__ == '__main__':
    unittest.main()
