"""Experimental single-world MuJoCo Warp physics with a host-side mirror.

Only the stepper runs on CUDA. Existing viewer, LiDAR raycasts, rendering and
sensor extraction consume a CPU MuJoCo mirror, reconstructed from GPU state.
This is not a claim of bitwise-equivalent physics or accelerated sensors.
"""
from contextlib import nullcontext

import numpy as np
import mujoco


class WarpPhysics:
    # Conservative fixed buffers for this small single-world model. Abort if
    # broadphase, contact or constraint capacity is reached, rather than silently
    # use an incomplete contact set. These are not a proof of physical validity.
    CONTACT_CAPACITY = 1024
    CONSTRAINT_CAPACITY = 2048

    def __init__(self, model, data, *, cuda_graph=False, _test_device=None):
        try:
            import warp as wp
            from mujoco.mjx.third_party import mujoco_warp as mjw
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError('GPU physics requires MuJoCo MJX and Warp in the simulation image.') from exc
        self.wp, self.mjw, self.model, self.host = wp, mjw, model, data
        wp.init()
        if _test_device is None:
            devices = wp.get_cuda_devices()
            if not devices:
                raise RuntimeError('GPU physics requested, but Warp found no CUDA device. Check Docker --gpus and the NVIDIA runtime.')
            self.device = devices[0]
            if not self.device.is_cuda:
                raise RuntimeError('GPU physics requires a CUDA device; CPU fallback is disabled.')
        else:
            # Not exposed to ROS or the CLI; used only for isolated compatibility tests.
            self.device = wp.get_device(_test_device)
        if cuda_graph and not self.device.is_cuda:
            raise ValueError('CUDA graph mode requires a CUDA device')
        with wp.ScopedDevice(self.device):
            self.gpu_model = mjw.put_model(model)
            self.gpu_data = mjw.put_data(model, data, njmax=self.CONSTRAINT_CAPACITY,
                                         naconmax=self.CONTACT_CAPACITY)
        from .warp_capacity import CapacityProbe
        self.capacity_probe = CapacityProbe(wp, self.device, self.CONTACT_CAPACITY, self.CONSTRAINT_CAPACITY)
        self.device_name = str(self.device)
        self.description = str(self.device.name)
        self.profiler = None
        self.cuda_graph = None
        if cuda_graph:
            # Warp's upstream viewer uses the same single-step graph capture.
            # Capture records work but does not advance the simulation; controls
            # are uploaded into the same device array before each replay.
            try:
                with wp.ScopedDevice(self.device), wp.ScopedCapture(device=self.device) as capture:
                    mjw.step(self.gpu_model, self.gpu_data)
                if capture.graph is None:
                    raise RuntimeError('CUDA graph capture returned no graph')
                self.cuda_graph = capture.graph
            except Exception as exc:
                raise RuntimeError('CUDA graph capture failed; graph mode does not fall back silently') from exc

    def step(self, steps):
        if not isinstance(steps, int) or steps < 1:
            raise ValueError('GPU step count must be a positive integer')
        with self.wp.ScopedDevice(self.device):
            profiler = self.profiler
            measure = profiler.measure if profiler else lambda label: nullcontext()
            with measure('control_upload_submit'):
                self.gpu_data.ctrl.assign(np.asarray(self.host.ctrl, dtype=np.float32)[None, :])
            for _ in range(steps):
                if profiler:
                    with measure('cuda_event_bookkeeping'):
                        profiler.begin_cuda_step()
                with measure('physics_dispatch'):
                    if self.cuda_graph is None:
                        self.mjw.step(self.gpu_model, self.gpu_data)
                    else:
                        self.wp.capture_launch(self.cuda_graph)
                if profiler:
                    with measure('cuda_event_bookkeeping'):
                        profiler.end_cuda_step()
                # Read after each step, and never run another after overflow.
                with measure('capacity_check_and_wait'):
                    capacity_reached = self.capacity_probe.reached(self.gpu_data)
                if capacity_reached:
                    raise RuntimeError('GPU collision/constraint buffer capacity reached; simulation stopped.')
                if profiler:
                    with measure('cuda_event_bookkeeping'):
                        profiler.collect_cuda_step()
            with measure('state_download_and_validation'):
                self.host.qpos[:] = self.gpu_data.qpos.numpy()[0]
                self.host.qvel[:] = self.gpu_data.qvel.numpy()[0]
                self.host.time = float(self.gpu_data.time.numpy()[0])
                if not (np.isfinite(self.host.qpos).all() and np.isfinite(self.host.qvel).all()
                        and np.isfinite(self.host.time)):
                    raise RuntimeError('GPU simulation produced a non-finite state; simulation stopped.')
            # CPU mirror provides rendering, articulated frames, raycasts and
            # recomputed sensor samples; GPU state remains the integration source.
            with measure('cpu_mirror_forward'):
                mujoco.mj_forward(self.model, self.host)
