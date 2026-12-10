"""Policy contract, scheduling and optional model-based qualification."""
import hashlib
import importlib.util
import os

os.environ.setdefault('G1_MARS_SCENE', '0')  # non-Mars test modes; see tests/__init__.py
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from g1_sim.locomotion import CommandWatchdog, DEFAULT, JOINTS, ORDER, POLICY_PATH, POLICY_SHA256, VelocityPolicy
from g1_sim.simulation import G1Simulation

MODEL = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')


class PolicyAssetTest(unittest.TestCase):
    def test_pinned_policy_and_joint_order(self):
        self.assertEqual(hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest(), POLICY_SHA256)
        self.assertEqual(len(JOINTS), 29)
        self.assertEqual(len(set(JOINTS)), 29)
        self.assertEqual(set(ORDER), set(range(29)))
        self.assertEqual([JOINTS[i] for i in ORDER[:4]],
                         ['left_hip_pitch_joint', 'right_hip_pitch_joint', 'waist_yaw_joint', 'left_hip_roll_joint'])

    def test_command_watchdog_zeroes_only_after_timeout(self):
        for invalid in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                CommandWatchdog(invalid)
        watchdog = CommandWatchdog(1.0)
        self.assertFalse(watchdog.expired(5))
        watchdog.accepted(5)
        self.assertFalse(watchdog.expired(6))
        self.assertTrue(watchdog.expired(6.01))
        self.assertFalse(watchdog.expired(7))
        watchdog.accepted(10)
        watchdog.accepted(10.8)
        self.assertFalse(watchdog.expired(11.1))

    def test_periodic_scheduler_does_not_reset_on_small_steps(self):
        from types import SimpleNamespace
        sim = G1Simulation.__new__(G1Simulation)
        sim.physics_profiler = None
        updates, steps = [], []
        sim.locomotion = SimpleNamespace(steps_since_update=0, period_steps=10, update=lambda: updates.append(1))
        sim._step_physics = lambda count: steps.append(count)
        sim.step(5)
        sim.step(5)
        sim.step(23)
        self.assertEqual(steps, [5, 5, 10, 10, 3])
        self.assertEqual(len(updates), 4)
        self.assertEqual(sim.locomotion.steps_since_update, 3)
        from g1_sim.performance import PhysicsProfiler
        sim.physics_profiler = PhysicsProfiler()
        sim.step(7)
        sim.step(5)
        self.assertEqual(len(updates), 5)
        self.assertEqual(sim.physics_profiler.report_and_reset(2)['counts']['policy_update'], 1)
        with self.assertRaises(ValueError):
            sim.step(0)


@unittest.skipUnless(Path(MODEL).is_file(), 'Requires pinned G1 model')
class G1LocomotionTest(unittest.TestCase):
    def setUp(self):
        self.sim = G1Simulation(MODEL, locomotion=True)
        self.ctrl = self.sim.locomotion

    def test_pose_gain_and_joint_target_order(self):
        np.testing.assert_allclose(self.sim.data.qpos[self.ctrl.qadr], DEFAULT)
        self.assertAlmostEqual(self.sim.model.actuator_gainprm[self.sim.actuator_indices['left_knee_joint'], 0], 150)
        self.assertAlmostEqual(self.sim.model.actuator_biasprm[self.sim.actuator_indices['left_knee_joint'], 2], -4)
        self.assertEqual(self.ctrl.period_steps, 10)
        self.sim.step(5)
        self.assertTrue(np.isfinite(self.sim.data.ctrl).all())
        with self.assertRaisesRegex(ValueError, 'disabled'):
            self.sim.set_positions(['left_elbow_joint'], [0.])

    def test_changed_policy_is_rejected_before_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'policy.onnx'
            path.write_bytes(b'not the pinned policy')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                VelocityPolicy(self.sim.model, self.sim.data, self.sim.names,
                               self.sim.qpos_indices, self.sim.dof_indices, policy_path=path)

    def test_command_ranges_are_atomic(self):
        self.sim.set_velocity_command(.4, 0., 1.)
        for cmd in [(float('nan'), 0, 0), (0, .31, 0), (0, 0, 1.01), (0, 0, -1.01), (2, 0, 0)]:
            with self.assertRaises(ValueError):
                self.sim.set_velocity_command(*cmd)
            np.testing.assert_allclose(self.ctrl.command, [.4, 0, 1.])

    def test_observation_history_is_term_major_oldest_first(self):
        class Session:
            def __init__(self):
                self.observations = []
            def run(self, _, feed):
                self.observations.append(next(iter(feed.values())).copy()[0])
                return [np.full((1, 29), .4, dtype=np.float32)]
        mock = Session()
        self.ctrl.session = mock
        self.sim.set_velocity_command(.4, 0., 0.)
        self.ctrl.update()
        first = mock.observations[-1]
        self.assertEqual(first.shape, (480,))
        np.testing.assert_allclose(first[15:30].reshape(5, 3), [[0, 0, -1]] * 5)
        np.testing.assert_allclose(first[30:45].reshape(5, 3), [[.4, 0, 0]] * 5)
        np.testing.assert_allclose(first[-145:], 0)
        self.sim.set_velocity_command(0, 0, .2)
        self.ctrl.update()
        second = mock.observations[-1]
        np.testing.assert_allclose(second[30:45].reshape(5, 3)[-1], [0, 0, .2])
        np.testing.assert_allclose(second[30:45].reshape(5, 3)[-2], [.4, 0, 0])
        np.testing.assert_allclose(second[-29:], .4)
        np.testing.assert_allclose(self.sim.data.ctrl[self.ctrl.act], DEFAULT + .1, atol=1e-7)

    def test_bad_policy_output_fails_closed_with_diagnostics(self):
        self.sim.set_velocity_command(.4, 0., .2)
        original = self.sim.data.ctrl.copy()
        previous = self.ctrl.previous_action.copy()
        for action in (np.full((1, 29), np.nan), np.full((1, 29), 21.0), np.zeros((1, 28))):
            with self.subTest(shape=action.shape, first=action[0, 0]), patch.object(self.ctrl, 'session') as session:
                session.run.return_value = [action]
                with self.assertRaisesRegex(RuntimeError, 'invalid action') as error:
                    self.ctrl.update()
                for field in ('shape=', 'nonfinite=', 'peak_abs_action=', 'limit=20.0', 'sim_time=',
                              'command=', 'base_z=', 'gravity_z=', 'peak_abs_qvel=', 'peak_abs_observation='):
                    self.assertIn(field, str(error.exception))
                np.testing.assert_array_equal(self.sim.data.ctrl, original)
                np.testing.assert_array_equal(self.ctrl.previous_action, previous)

    def test_nonfinite_robot_state_fails_before_inference(self):
        self.sim.data.qvel[self.ctrl.base_dadr] = np.nan
        with patch.object(self.ctrl, 'session') as session:
            with self.assertRaisesRegex(RuntimeError, 'nonfinite_qvel=1'):
                self.ctrl.update()
            session.run.assert_not_called()

    def test_nonfinite_observation_rejected_before_inference(self):
        self.sim.data.qvel[self.ctrl.base_dadr + 3] = 1e100
        original = self.sim.data.ctrl.copy()
        with patch.object(self.ctrl, 'session') as session:
            with self.assertRaisesRegex(RuntimeError, 'non-finite observation') as error:
                self.ctrl.update()
            self.assertIn('peak_abs_qvel=', str(error.exception))
            session.run.assert_not_called()
        np.testing.assert_array_equal(self.sim.data.ctrl, original)

    def test_untethered_walking_slam_sensor_scene(self):
        import mujoco
        from g1_sim.sensors import G1Sensors
        from g1_sim.lidar import MultiLidar
        from g1_sim.fusion_geometry import tracking_cloud_parts
        sim = G1Simulation(MODEL, with_sensors=True, with_lidar=True, slam_landmarks=True, locomotion=True)
        self.assertEqual(mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, 'g1_test_fixture'), -1)
        self.assertGreaterEqual(mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, 'slam_tile_0_0'), 0)
        sim.set_velocity_command(.3, 0., 0.)
        sim.step(10)
        sensor = G1Sensors(sim)
        samples = sensor.samples()
        scans = MultiLidar(sim).sample()
        self.assertGreater(len(scans['left']['points']), 0)
        self.assertGreater(len(scans['right']['points']), 0)
        self.assertTrue(np.isfinite(samples['gyro']).all())
        camera, lidar = tracking_cloud_parts(np.ones((16, 16)), sensor.camera_intrinsics(),
                                              samples['torso'], samples['camera'], scans)
        self.assertTrue(np.isfinite(camera).all())
        self.assertTrue(np.isfinite(lidar).all())
        self.assertGreater(len(lidar), 0)

    def test_tethered_and_sweep_rejected(self):
        for mode in ('kinematic_sweep', 'tethered_test'):
            with self.assertRaisesRegex(ValueError, 'untethered'):
                G1Simulation(MODEL, motion_mode=mode, locomotion=True)

    @unittest.skipUnless(os.environ.get('G1_TEST_LOCOMOTION_CPU') == '1', 'Optional CPU reference qualification')
    def test_qualifying_sequence_reference(self):
        script = Path(__file__).resolve().parent.parent / 'scripts/evaluate_locomotion.py'
        spec = importlib.util.spec_from_file_location('evaluate_locomotion_test', script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        report = mod.evaluate(self.sim)
        self.assertTrue(report['passed'], report)
        self.assertEqual([p['phase'] for p in report['phases']], ['stand', 'forward', 'turn', 'stop'])


if __name__ == '__main__':
    unittest.main()
