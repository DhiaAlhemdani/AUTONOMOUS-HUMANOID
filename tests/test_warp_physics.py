"""Backend policy tests; optional real CUDA smoke requires NVIDIA runtime."""
import os
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from g1_sim.warp_physics import WarpPhysics


class Array:
    def __init__(self, values):
        self.values = np.asarray(values)
    def assign(self, values):
        self.values = np.asarray(values).copy()
    def numpy(self):
        return self.values


class FakeStepper:
    def step(self, model, data):
        data.time.values[0] += .002
        data.qpos.values[0, 0] += .1


def fake_backend():
    b = WarpPhysics.__new__(WarpPhysics)
    b.host = SimpleNamespace(ctrl=np.array([.75]), qpos=np.zeros(2), qvel=np.zeros(2), time=0.)
    b.wp = SimpleNamespace(ScopedDevice=lambda device: nullcontext())
    b.mjw = FakeStepper()
    b.model, b.device, b.gpu_model = object(), 'fake', object()
    b.cuda_graph = None
    b.profiler = None
    b.gpu_data = SimpleNamespace(ctrl=Array([[0.]]), time=Array([0.]), qpos=Array([[0., 0.]]),
                                 qvel=Array([[0., 0.]]), ncollision=Array([0]), nacon=Array([0]), nefc=Array([0]))
    b.capacity_probe = SimpleNamespace(reached=lambda d: (
        d.ncollision.values[0] >= b.CONTACT_CAPACITY or d.nacon.values[0] >= b.CONTACT_CAPACITY
        or d.nefc.values[0] >= b.CONSTRAINT_CAPACITY))
    return b


class WarpBackendLogicTest(unittest.TestCase):
    def test_step_mirrors_state_and_control(self):
        b = fake_backend()
        with patch('g1_sim.warp_physics.mujoco.mj_forward') as forward:
            b.step(5)
        self.assertAlmostEqual(b.host.time, .01)
        self.assertAlmostEqual(b.host.qpos[0], .5)
        self.assertEqual(b.gpu_data.ctrl.values.tolist(), [[.75]])
        forward.assert_called_once_with(b.model, b.host)

    def test_buffers_and_nonfinite_state_fail_closed(self):
        for name, maximum in [('ncollision', WarpPhysics.CONTACT_CAPACITY),
                              ('nacon', WarpPhysics.CONTACT_CAPACITY),
                              ('nefc', WarpPhysics.CONSTRAINT_CAPACITY)]:
            b = fake_backend()
            getattr(b.gpu_data, name).values[0] = maximum
            with patch('g1_sim.warp_physics.mujoco.mj_forward') as forward:
                with self.assertRaisesRegex(RuntimeError, 'capacity'):
                    b.step(1)
                forward.assert_not_called()
        b = fake_backend()
        b.gpu_data.qvel.values[0, 1] = np.nan
        with self.assertRaisesRegex(RuntimeError, 'non-finite'):
            b.step(1)
        with self.assertRaises(ValueError):
            b.step(0)

    def test_capacity_is_checked_after_every_step_and_aborts_before_another(self):
        from unittest.mock import MagicMock
        b = fake_backend()
        b.capacity_probe.reached = MagicMock(side_effect=[False, True])
        with patch('g1_sim.warp_physics.mujoco.mj_forward') as forward:
            with self.assertRaisesRegex(RuntimeError, 'capacity'):
                b.step(5)
        self.assertEqual(b.capacity_probe.reached.call_count, 2)
        self.assertAlmostEqual(b.gpu_data.time.values[0], .004)
        forward.assert_not_called()

    def test_graph_replay_checks_capacity_after_each_launch(self):
        from unittest.mock import MagicMock
        b = fake_backend()
        b.cuda_graph = object()
        b.wp.capture_launch = MagicMock(side_effect=lambda graph: b.mjw.step(b.gpu_model, b.gpu_data))
        b.capacity_probe.reached = MagicMock(side_effect=[False, True])
        with patch('g1_sim.warp_physics.mujoco.mj_forward') as forward:
            with self.assertRaisesRegex(RuntimeError, 'capacity'):
                b.step(5)
        self.assertEqual(b.wp.capture_launch.call_count, 2)
        self.assertEqual(b.capacity_probe.reached.call_count, 2)
        self.assertAlmostEqual(b.gpu_data.time.values[0], .004)
        forward.assert_not_called()

    def test_profiled_step_events_follow_capacity_sync(self):
        from g1_sim.performance import PhysicsProfiler
        order = []
        class FakeWarp:
            def Event(self, device, enable_timing=False):
                return object()
            def record_event(self, event):
                order.append('event')
            def get_event_elapsed_time(self, start, end, synchronize=True):
                order.append('elapsed')
                self.sync_flag = synchronize
                return 1.5
        wp = FakeWarp()
        b = fake_backend()
        b.profiler = PhysicsProfiler(wp=wp, device='fake')
        b.capacity_probe.reached = lambda d: order.append('capacity') or False
        with patch('g1_sim.warp_physics.mujoco.mj_forward'):
            b.step(2)
        self.assertEqual(order, ['event', 'event', 'capacity', 'elapsed'] * 2)
        self.assertFalse(wp.sync_flag)
        report = b.profiler.report_and_reset(1)
        self.assertEqual(report['cuda_step_stream_ms_per_tick'], 3.)
        self.assertEqual(report['counts']['physics_dispatch'], 2)
        self.assertEqual(report['counts']['capacity_check_and_wait'], 2)
        self.assertEqual(report['counts']['cpu_mirror_forward'], 1)

    def test_profiled_overflow_still_aborts_before_next_step(self):
        from g1_sim.performance import PhysicsProfiler
        wp = SimpleNamespace(Event=lambda *a, **kw: object(), record_event=lambda e: None)
        b = fake_backend()
        b.profiler = PhysicsProfiler(wp=wp, device='fake')
        b.capacity_probe.reached = lambda d: True
        with patch('g1_sim.warp_physics.mujoco.mj_forward') as forward:
            with self.assertRaisesRegex(RuntimeError, 'capacity'):
                b.step(5)
        self.assertAlmostEqual(b.gpu_data.time.values[0], .002)
        forward.assert_not_called()

    def test_requested_gpu_never_falls_back_to_cpu(self):
        import sys
        from types import ModuleType
        warp = ModuleType('warp')
        warp.init = lambda: None
        warp.get_cuda_devices = lambda: []
        third_party = ModuleType('mujoco.mjx.third_party')
        third_party.mujoco_warp = object()
        with patch.dict(sys.modules, {'warp': warp, 'mujoco.mjx.third_party': third_party}):
            with self.assertRaisesRegex(RuntimeError, 'no CUDA device'):
                WarpPhysics(object(), object())


@unittest.skipUnless(__import__('importlib').util.find_spec('warp'), 'Warp dependency required')
class CapacityKernelTest(unittest.TestCase):
    def test_cpu_warp_checks_each_counter_at_exact_limit(self):
        import warp as wp
        from g1_sim.warp_capacity import CapacityProbe
        wp.init()
        device = wp.get_device('cpu')
        def data(collision, contacts, constraints):
            return SimpleNamespace(**{name: wp.array([value], dtype=wp.int32, device=device)
                                      for name, value in [('ncollision', collision), ('nacon', contacts),
                                                          ('nefc', constraints)]})
        probe = CapacityProbe(wp, device, 1024, 2048)
        for values, expected in [((0, 0, 0), False), ((1023, 1023, 2047), False),
                                 ((1024, 0, 0), True), ((0, 1024, 0), True),
                                 ((0, 0, 2048), True), ((0, 0, 0), False)]:
            with self.subTest(values=values):
                self.assertEqual(probe.reached(data(*values)), expected)


@unittest.skipUnless(os.environ.get('G1_TEST_GPU') == '1', 'Requires CUDA and the NVIDIA container runtime')
class WarpCudaIntegrationTest(unittest.TestCase):
    def test_graph_capture_replay_matches_uncaptured_steps(self):
        from g1_sim.simulation import G1Simulation
        path = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')
        normal = G1Simulation(path, physics_backend='warp_cuda', locomotion=True)
        graph = G1Simulation(path, physics_backend='warp_cuda', locomotion=True, cuda_graph=True)
        self.assertIsNotNone(graph.warp_physics.cuda_graph)
        # Capture itself must not execute a step on the device.
        self.assertAlmostEqual(float(graph.warp_physics.gpu_data.time.numpy()[0]), 0., places=7)
        np.testing.assert_allclose(graph.warp_physics.gpu_data.qpos.numpy()[0], graph.data.qpos, atol=1e-6)
        for command in [(0., 0., 0.), (.3, 0., 0.), (.2, 0., .2), (0., 0., 0.)]:
            normal.set_velocity_command(*command)
            graph.set_velocity_command(*command)
            for _ in range(5):
                normal.step(5)
                graph.step(5)
                self.assertAlmostEqual(graph.data.time, normal.data.time, places=6)
                np.testing.assert_allclose(graph.data.qpos, normal.data.qpos, atol=1e-3, rtol=1e-3)
                np.testing.assert_allclose(graph.data.qvel, normal.data.qvel, atol=2e-2, rtol=2e-2)

    def test_profiled_cuda_step_keeps_state_and_reports_events(self):
        from g1_sim.simulation import G1Simulation
        path = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')
        normal = G1Simulation(path, physics_backend='warp_cuda', locomotion=True)
        profiled = G1Simulation(path, physics_backend='warp_cuda', locomotion=True)
        profiled.enable_physics_profiling()
        for _ in range(4):
            normal.step(5)
            profiled.step(5)
        np.testing.assert_allclose(profiled.data.qpos, normal.data.qpos, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(profiled.data.qvel, normal.data.qvel, atol=2e-2, rtol=2e-2)
        self.assertAlmostEqual(profiled.data.time, normal.data.time, places=6)
        report = profiled.physics_profiler.report_and_reset(4)
        self.assertEqual(report['counts']['cuda_step_events'], 20)
        self.assertEqual(report['counts']['capacity_check_and_wait'], 20)
        self.assertGreaterEqual(report['cuda_step_stream_ms_per_tick'], 0.)
        self.assertGreaterEqual(report['wall_ms_per_tick']['physics_dispatch'], 0.)

    def test_real_cuda_step_and_command(self):
        from g1_sim.simulation import G1Simulation
        path = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')
        sim = G1Simulation(path, physics_backend='warp_cuda')
        self.assertTrue(sim.warp_physics.device.is_cuda)
        before = sim.data.qpos.copy()
        sim.set_positions(['left_elbow_joint'], [.8])
        sim.step(5)
        self.assertAlmostEqual(sim.data.time, .01, places=6)
        self.assertTrue(np.isfinite(sim.data.qpos).all())
        self.assertTrue(np.isfinite(sim.data.qvel).all())
        self.assertGreater(np.linalg.norm(sim.data.qpos - before), 0.)
        self.assertAlmostEqual(float(sim.warp_physics.gpu_data.ctrl.numpy()[0, sim.actuator_indices['left_elbow_joint']]), .8, places=5)
        print('GPU PHYSICS VERIFIED DEVICE:', sim.warp_physics.device_name, sim.warp_physics.description, flush=True)


@unittest.skipUnless(os.environ.get('G1_TEST_WARP_CPU') == '1', 'Optional Warp CPU compatibility probe')
class WarpCpuCompatibilityTest(unittest.TestCase):
    def test_original_g1_short_step_against_native_mujoco(self):
        from g1_sim.simulation import G1Simulation
        path = os.environ.get('G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml')
        native, mirror = G1Simulation(path), G1Simulation(path)
        # The test-only internal hook uses Warp CPU solely for compatibility
        # checking; the public warp_cuda backend never falls back to CPU.
        mirror.warp_physics = WarpPhysics(mirror.model, mirror.data, _test_device='cpu')
        native.set_positions(['left_elbow_joint'], [.8])
        mirror.set_positions(['left_elbow_joint'], [.8])
        native.step(5)
        mirror.step(5)
        np.testing.assert_allclose(mirror.data.qpos, native.data.qpos, atol=1e-3, rtol=1e-3)
        self.assertTrue(np.isfinite(mirror.data.qvel).all())
        self.assertAlmostEqual(mirror.data.time, native.data.time, places=6)
