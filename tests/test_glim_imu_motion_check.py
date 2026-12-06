"""ROS-free tests for the passive IMU-to-motion consistency check."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / 'tools/glim_diagnostics/imu_motion_check.py'
spec = importlib.util.spec_from_file_location('imu_motion_check', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def sample(i, accel=(0., 0., 9.81), orientation=(0., 0., 0., 1.), x_accel=0.):
    t = i * .01
    return (1_000_000_000 + i * 10_000_000, (.5*x_accel*t*t, 0., 0.), orientation, accel)


class MotionCheckTest(unittest.TestCase):
    def test_stationary_and_constant_acceleration(self):
        stationary = [sample(i) for i in range(101)]
        result = m.calculate_window(stationary)
        self.assertAlmostEqual(result['residual_norm_m_s'], 0., places=10)
        accelerated = [sample(i, accel=(2., 0., 9.81), x_accel=2.) for i in range(101)]
        result = m.calculate_window(accelerated)
        self.assertAlmostEqual(result['effective_integration_s'], .8)
        self.assertAlmostEqual(result['truth_delta_velocity_m_s'][0], 1.6)
        self.assertAlmostEqual(result['imu_delta_velocity_m_s'][0], 1.6)
        self.assertAlmostEqual(result['residual_norm_m_s'], 0., places=9)

    def test_tilted_stationary_sensor_rotates_gravity_correctly(self):
        q = (math.sin(math.pi/4), 0., 0., math.cos(math.pi/4))
        samples = [sample(i, accel=(0., 9.81, 0.), orientation=q) for i in range(101)]
        self.assertLess(m.calculate_window(samples)['residual_norm_m_s'], 1e-10)

    def test_changing_acceleration_weight_matches_average_velocity_difference(self):
        samples = []
        for i in range(101):
            t = i * .01
            samples.append((1_000_000_000 + i*10_000_000, (t**3, 0., 0.),
                            (0., 0., 0., 1.), (6.*t, 0., 9.81)))
        result = m.calculate_window(samples)
        self.assertAlmostEqual(result['truth_delta_velocity_m_s'][0], 2.4)
        self.assertAlmostEqual(result['imu_delta_velocity_m_s'][0], 2.4, places=8)
        self.assertAlmostEqual(result['residual_norm_m_s'], 0., places=8)

    def test_detects_injected_specific_force_error_and_rotates_frame(self):
        q = (0., 0., math.sin(math.pi/4), math.cos(math.pi/4))
        # +Y in the sensor frame is -X in the world frame after a +90deg yaw.
        samples = [sample(i, accel=(0., -2.5, 9.81), orientation=q, x_accel=2.) for i in range(101)]
        result = m.calculate_window(samples)
        self.assertAlmostEqual(result['residual_m_s'][0], .4, places=8)
        self.assertAlmostEqual(result['residual_m_s'][1], 0., places=8)
        self.assertAlmostEqual(result['residual_m_s'][2], 0., places=8)

    def test_rejects_incomplete_out_of_order_and_gap(self):
        samples = [sample(i) for i in range(101)]
        with self.assertRaises(ValueError): m.calculate_window(samples[:10])
        broken = list(samples)
        broken[40] = broken[39]
        with self.assertRaises(ValueError): m.calculate_window(broken)
        with self.assertRaises(ValueError): m.calculate_window(samples[:40] + samples[45:])

    def test_pairing_exact_frames_and_bounded_pending(self):
        emitted = []
        check = m.Check(emit=emitted.append)
        s = sample(0)
        check.add('truth', s[0], 'wrong', (s[1], s[2]))
        check.add('imu', s[0], 'wrong', s[3])
        self.assertEqual(check.counters['wrong_truth_frame'], 1)
        self.assertEqual(check.counters['wrong_imu_frame'], 1)
        for i in range(101):
            t, p, q, a = sample(i, accel=(2., 0., 9.81), x_accel=2.)
            # Both possible callback orders must pair correctly.
            if i % 2:
                check.add('imu', t, 'imu_link', a)
                check.add('truth', t, 'ground_truth_world', (p, q))
            else:
                check.add('truth', t, 'ground_truth_world', (p, q))
                check.add('imu', t, 'imu_link', a)
        result = check.result()
        self.assertEqual(result['counters']['paired'], 101)
        self.assertEqual(result['counters']['windows'], 1)
        self.assertAlmostEqual(result['max_truth_displacement_m'], 1.)
        self.assertAlmostEqual(result['truth_sampled_path_length_m'], 1.)
        self.assertEqual(result['truth_path_gap_segments_excluded'], 0)
        self.assertEqual(len(emitted), 1)
        self.assertAlmostEqual(result['rms_window_residual_m_s'], 0., places=9)
        for i in range(513): check.add('imu', 5_000_000_000+i, 'imu_link', (0., 0., 9.81))
        self.assertEqual(check.counters['pending_dropped'], 1)
        self.assertEqual(len(check.pending_imu), 512)

    def test_pair_gap_clears_partial_window_and_duplicate_is_counted(self):
        check = m.Check()
        t, p, q, a = sample(0)
        check.add('truth', t, 'ground_truth_world', (p, q))
        check.add('truth', t, 'ground_truth_world', (p, q))
        check.add('imu', t, 'imu_link', a)
        t, p, q, a = sample(5)
        check.add('imu', t, 'imu_link', a)
        check.add('truth', t, 'ground_truth_world', (p, q))
        self.assertEqual(check.counters['duplicate_stamp'], 1)
        self.assertEqual(check.counters['gap_resets'], 1)
        self.assertEqual(check.result()['truth_path_gap_segments_excluded'], 1)
        self.assertEqual(check.result()['partial_window_samples'], 1)
        self.assertIsNone(check.result()['rms_window_residual_m_s'])

    def test_ros_subscriptions_and_final_summary(self):
        class Node:
            def __init__(self): self.callbacks = {}; self.destroyed = False
            def create_subscription(self, kind, topic, callback, qos): self.callbacks[topic] = callback
            def destroy_node(self): self.destroyed = True
        node = Node()
        active = [True]
        def spin_once(node, timeout_sec):
            stamp = types.SimpleNamespace(sec=1, nanosec=0)
            header = lambda frame: types.SimpleNamespace(stamp=stamp, frame_id=frame)
            v = lambda x, y, z: types.SimpleNamespace(x=x, y=y, z=z)
            pose = types.SimpleNamespace(position=v(0.,0.,0.), orientation=types.SimpleNamespace(x=0.,y=0.,z=0.,w=1.))
            node.callbacks['/g1/ground_truth/imu_pose'](types.SimpleNamespace(header=header('ground_truth_world'), pose=pose))
            node.callbacks['/g1/imu'](types.SimpleNamespace(header=header('imu_link'), linear_acceleration=v(0.,0.,9.81)))
            active[0] = False
        rclpy = types.ModuleType('rclpy')
        rclpy.init = lambda: None
        rclpy.shutdown = lambda: None
        rclpy.ok = lambda: active[0]
        rclpy.spin_once = spin_once
        mods = {'rclpy': rclpy, 'rclpy.node': types.SimpleNamespace(Node=lambda name: node),
                'rclpy.qos': types.SimpleNamespace(qos_profile_sensor_data=object()),
                'geometry_msgs': types.ModuleType('geometry_msgs'), 'geometry_msgs.msg': types.SimpleNamespace(PoseStamped=object),
                'sensor_msgs': types.ModuleType('sensor_msgs'), 'sensor_msgs.msg': types.SimpleNamespace(Imu=object)}
        out = io.StringIO()
        with patch.dict(sys.modules, mods), patch.object(sys, 'argv', ['imu-check', '--seconds', '1']), contextlib.redirect_stdout(out):
            m.main()
        result = json.loads(out.getvalue().split('\n', 1)[1])
        self.assertEqual(result['counters']['paired'], 1)
        self.assertEqual(result['counters']['windows'], 0)
        self.assertTrue(node.destroyed)
        self.assertEqual(set(node.callbacks), {'/g1/ground_truth/imu_pose', '/g1/imu'})

@unittest.skipUnless(__import__('importlib').util.find_spec('mujoco'), 'MuJoCo unavailable')
class NativeMuJoCoCheckTest(unittest.TestCase):
    def test_free_body_sensors_match_finite_difference(self):
        import mujoco
        model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.01" gravity="0 0 -9.81"/>
          <worldbody><body name="body" pos="0 0 10"><freejoint/>
          <geom type="sphere" size="0.1" mass="1"/><site name="imu"/></body></worldbody>
          <sensor><accelerometer name="acc" site="imu"/></sensor></mujoco>''')
        data = mujoco.MjData(model)
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'body')
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'imu')
        data.xfrc_applied[body, 0] = 2.
        samples = []
        for i in range(101):
            mujoco.mj_forward(model, data)
            samples.append((1_000_000_000 + i*10_000_000, tuple(map(float, data.site_xpos[site])),
                            (0., 0., 0., 1.), tuple(map(float, data.sensordata[:3]))))
            mujoco.mj_step(model, data)
        result = m.calculate_window(samples)
        self.assertLess(result['residual_norm_m_s'], 1e-7, result)


if __name__ == '__main__': unittest.main()
