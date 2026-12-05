"""Simulation-only IMU, ground-truth poses and registered RGB-D camera."""

import math

import mujoco
import numpy as np


class G1Sensors:
    WIDTH = 320
    HEIGHT = 240
    CAMERA_NAME = 'g1_rgbd_camera'

    def __init__(self, simulation):
        self.sim = simulation
        self.model = simulation.model
        self.data = simulation.data
        self.camera_id = self._id(mujoco.mjtObj.mjOBJ_CAMERA, self.CAMERA_NAME)
        self.base_id = self._id(mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
        self.torso_id = self._id(mujoco.mjtObj.mjOBJ_BODY, 'torso_link')
        self.imu_id = self._id(mujoco.mjtObj.mjOBJ_SITE, 'imu_in_torso')
        self.gyro_id = self._id(mujoco.mjtObj.mjOBJ_SENSOR, 'imu-torso-angular-velocity')
        self.accel_id = self._id(mujoco.mjtObj.mjOBJ_SENSOR, 'imu-torso-linear-acceleration')
        self.renderer = None

    def _id(self, kind, name):
        idx = mujoco.mj_name2id(self.model, kind, name)
        if idx < 0:
            raise ValueError(f'Model is missing required sensor or frame: {name}')
        return idx

    def _sensor(self, sensor_id):
        start = self.model.sensor_adr[sensor_id]
        count = self.model.sensor_dim[sensor_id]
        return self.data.sensordata[start:start + count].copy()

    @staticmethod
    def _quat(matrix):
        result = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(result, np.ascontiguousarray(matrix).reshape(9))
        return result  # MuJoCo order w, x, y, z

    def samples(self, *, refresh=True):
        # Standalone callers and CPU integration must refresh post-step derived
        # values. The Warp host mirror has already run mj_forward this tick.
        if refresh:
            mujoco.mj_forward(self.model, self.data)
        camera_rotation = self.data.cam_xmat[self.camera_id].reshape(3, 3)
        # MuJoCo camera: x right, y up, -z forward. ROS optical: x right, y down, z forward.
        optical_rotation = camera_rotation @ np.diag([1., -1., -1.])
        return {
            'base': (self.data.xpos[self.base_id].copy(), self.data.xquat[self.base_id].copy()),
            'torso': (self.data.xpos[self.torso_id].copy(), self.data.xquat[self.torso_id].copy()),
            'imu': (self.data.site_xpos[self.imu_id].copy(),
                    self._quat(self.data.site_xmat[self.imu_id])),
            'camera': (self.data.cam_xpos[self.camera_id].copy(), self._quat(optical_rotation)),
            'gyro': self._sensor(self.gyro_id),
            'accel': self._sensor(self.accel_id),
        }

    def camera_intrinsics(self):
        fovy = math.radians(self.model.cam_fovy[self.camera_id])
        focal = self.HEIGHT / (2.0 * math.tan(fovy / 2.0))
        return focal, focal, self.WIDTH / 2.0, self.HEIGHT / 2.0

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.HEIGHT, width=self.WIDTH)
        self.renderer.update_scene(self.data, camera=self.CAMERA_NAME)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        # ROS 32FC1 registered depth is optical-axis distance in metres.
        depth = np.asarray(depth, dtype='<f4')
        depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
        return np.ascontiguousarray(rgb), np.ascontiguousarray(depth)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
