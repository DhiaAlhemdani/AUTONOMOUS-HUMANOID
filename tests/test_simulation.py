import os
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


if __name__ == '__main__':
    unittest.main()
