"""Validate the fixed GLIM profile against the actual simulated IMU mount."""
import mujoco
import numpy as np

# T_tracking_imu in the GLIM profile, using TUM order x,y,z,qx,qy,qz,qw.
TRACKING_TO_IMU = np.array([-0.03959, -0.00224, 0.14792, 0., 0., 0., 1.])


def validate_model_extrinsics(model_path):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'imu_in_torso')
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'torso_link')
    if site < 0 or torso < 0 or model.site_bodyid[site] != torso:
        raise ValueError('GLIM profile requires an imu_in_torso site fixed to torso_link')
    quat = model.site_quat[site]  # MuJoCo wxyz
    actual = np.r_[model.site_pos[site], quat[1:], quat[0]]
    if not (np.allclose(actual, TRACKING_TO_IMU, atol=1e-8, rtol=0)
            or np.allclose(actual, np.r_[TRACKING_TO_IMU[:3], -TRACKING_TO_IMU[3:]], atol=1e-8, rtol=0)):
        raise ValueError('GLIM profile IMU extrinsic does not match this model')
