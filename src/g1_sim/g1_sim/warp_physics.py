"""Experimental single-world MuJoCo Warp physics with a host-side mirror.

Only the stepper runs on CUDA. Existing viewer, LiDAR raycasts, rendering and
sensor extraction consume a CPU MuJoCo mirror, reconstructed from GPU state.
This is not a claim of bitwise-equivalent physics or accelerated sensors.
"""
import numpy as np
import mujoco


class WarpPhysics:
    # Conservative fixed buffers for this small single-world model. Abort if
    # broadphase, contact or constraint capacity is reached, rather than silently
    # use an incomplete contact set. These are not a proof of physical validity.
    CONTACT_CAPACITY = 1024
    CONSTRAINT_CAPACITY = 2048

    def __init__(self, model, data, *, _test_device=None):
        try:
            import warp as wp
            from mujoco.mjx.third_party import mujoco_warp as mjw
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError('GPU physics requires the optional GPU image (MuJoCo MJX and Warp).') from exc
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
        with wp.ScopedDevice(self.device):
            self.gpu_model = mjw.put_model(model)
            self.gpu_data = mjw.put_data(model, data, njmax=self.CONSTRAINT_CAPACITY,
                                         naconmax=self.CONTACT_CAPACITY)
        self.device_name = str(self.device)
        self.description = str(self.device.name)

    def step(self, steps):
        if not isinstance(steps, int) or steps < 1:
            raise ValueError('GPU step count must be a positive integer')
        with self.wp.ScopedDevice(self.device):
            self.gpu_data.ctrl.assign(np.asarray(self.host.ctrl, dtype=np.float32)[None, :])
            for _ in range(steps):
                self.mjw.step(self.gpu_model, self.gpu_data)
                # Read after each step: each count can exceed its capacity even
                # if the array writes are guarded by the backend.
                if (int(self.gpu_data.ncollision.numpy()[0]) >= self.CONTACT_CAPACITY
                        or int(self.gpu_data.nacon.numpy()[0]) >= self.CONTACT_CAPACITY
                        or int(self.gpu_data.nefc.numpy()[0]) >= self.CONSTRAINT_CAPACITY):
                    raise RuntimeError('GPU collision/constraint buffer capacity reached; simulation stopped.')
            self.host.qpos[:] = self.gpu_data.qpos.numpy()[0]
            self.host.qvel[:] = self.gpu_data.qvel.numpy()[0]
            self.host.time = float(self.gpu_data.time.numpy()[0])
            if not (np.isfinite(self.host.qpos).all() and np.isfinite(self.host.qvel).all()
                    and np.isfinite(self.host.time)):
                raise RuntimeError('GPU simulation produced a non-finite state; simulation stopped.')
            # CPU mirror provides rendering, articulated frames, raycasts and
            # recomputed sensor samples; GPU state remains the integration source.
            mujoco.mj_forward(self.model, self.host)
