"""Rigid transforms with MuJoCo-order quaternions (w, x, y, z)."""

import mujoco
import numpy as np


def rotation_matrix(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('Invalid quaternion')
    q = q / np.linalg.norm(q)
    matrix = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(matrix, q)
    return matrix.reshape(3, 3)


def relative_pose(parent, child):
    """Child world pose expressed relative to a parent world pose."""
    p, q = parent
    c, cq = child
    R = rotation_matrix(q)
    child_R = rotation_matrix(cq)
    relative_R = R.T @ child_R
    relative_q = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(relative_q, np.ascontiguousarray(relative_R).reshape(9))
    return R.T @ (np.asarray(c) - np.asarray(p)), relative_q
