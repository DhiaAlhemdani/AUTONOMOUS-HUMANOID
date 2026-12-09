"""Geometry for a synchronized depth and multi-LiDAR ICP input.

All transforms are relative to the torso tracking frame, never a world pose.
"""
import mujoco
import numpy as np


def rotation(quaternion):
    matrix = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(matrix, np.ascontiguousarray(quaternion, dtype=np.float64))
    return matrix.reshape(3, 3)


def relative_pose(parent, child):
    p, q = parent
    cp, cq = child
    parent_R = rotation(q)
    relative_R = parent_R.T @ rotation(cq)
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(relative_R).reshape(9))
    return parent_R.T @ (cp - p), quat


def transform_points(points, pose):
    translation, quat = pose
    return np.asarray(points) @ rotation(quat).T + translation


def depth_points(depth, intrinsics, stride=4, max_depth=8.0):
    """Project registered axial depth to the optical frame, excluding invalid values."""
    depth = np.asarray(depth)
    if depth.ndim != 2 or stride < 1 or max_depth <= 0:
        raise ValueError('Invalid depth image, stride or range')
    fx, fy, cx, cy = intrinsics
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
        raise ValueError('Invalid camera intrinsics')
    y, x = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0.1) & (z <= max_depth)
    x, y, z = x[valid], y[valid], z[valid].astype(np.float64)
    return np.column_stack(((x - cx) * z / fx, (y - cy) * z / fy, z))


def tracking_lidar_cloud(torso_pose, lidar_sample):
    """Transform both instantaneous LiDAR scans into the torso tracking frame."""
    lidar = []
    for side in ('left', 'right'):
        sensor = lidar_sample[side]
        lidar.append(transform_points(sensor['points'], relative_pose(torso_pose, sensor['pose'])))
    return np.concatenate(lidar, axis=0)


def tracking_cloud_parts(depth, intrinsics, torso_pose, camera_pose, lidar_sample):
    camera_points = depth_points(depth, intrinsics)
    camera = transform_points(camera_points, relative_pose(torso_pose, camera_pose))
    return camera, tracking_lidar_cloud(torso_pose, lidar_sample)


def tracking_cloud(depth, intrinsics, torso_pose, camera_pose, lidar_sample):
    return np.concatenate(tracking_cloud_parts(depth, intrinsics, torso_pose, camera_pose, lidar_sample), axis=0)
