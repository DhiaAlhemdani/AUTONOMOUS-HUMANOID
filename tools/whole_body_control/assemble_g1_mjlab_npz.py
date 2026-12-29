"""Assemble a 7-key mjlab motion npz from joint angles + root pose.

Bridges retargeters that output joint angles only (GMR / HumanoidIL /
guma retargeter: joint_pos + root_pos + root_quat) to the mjlab/PMT
motion contract our trainer and eval consume:

  fps, joint_pos (T,29), joint_vel (T,29), body_pos_w (T,30,3),
  body_quat_w (T,30,4), body_lin_vel_w (T,30,3), body_ang_vel_w (T,30,3)

Forward kinematics runs on the menagerie g1.xml, so body order == the
compiled model's body order (BODIES_MJ, 30 bodies) and joint order ==
MJCF order (LL6 RL6 waist3 LA7 RA7 == Unitree official 29). Velocities
are finite differences; body angular velocity comes from consecutive
quaternion ratios. Output resampled to --fps-out (default 50).

Run (laptop, mjlab venv has mujoco):

  ~/mjlab-venv/bin/python ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/
      assemble_g1_mjlab_npz.py --in ref.npz --model ~/g1_pmt/g1_model/g1.xml \\
      --quat-order xyzw --out ~/g1_pmt/newclip_mjlab.npz

Input auto-detects keys: joint_pos|dof_pos|joints, root_pos|pos,
root_quat|root_rot|quat (T,3 / T,4). Pass --in-fps if no fps key.
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def _pick(d, names, what):
    for n in names:
        if n in d:
            return np.asarray(d[n])
    raise SystemExit(f"input missing {what} (looked for {names})")


def _resample(x: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    if abs(src_fps - dst_fps) < 1e-6:
        return x.astype(np.float32)
    T = x.shape[0]
    T2 = int(np.floor((T - 1) * dst_fps / src_fps)) + 1
    u = np.arange(T2) * (src_fps / dst_fps)
    u0 = np.clip(np.floor(u).astype(np.int64), 0, T - 1)
    u1 = np.clip(u0 + 1, 0, T - 1)
    w = (u - u0).astype(np.float32).reshape((-1,) + (1,) * (x.ndim - 1))
    return ((1.0 - w) * x[u0] + w * x[u1]).astype(np.float32)


def _resample_quat(q: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    if abs(src_fps - dst_fps) < 1e-6:
        return q.astype(np.float32)
    T = q.shape[0]
    T2 = int(np.floor((T - 1) * dst_fps / src_fps)) + 1
    u = np.arange(T2) * (src_fps / dst_fps)
    u0 = np.clip(np.floor(u).astype(np.int64), 0, T - 1)
    u1 = np.clip(u0 + 1, 0, T - 1)
    w = (u - u0).astype(np.float32)
    q0, q1 = q[u0], q[u1]
    flip = (np.sum(q0 * q1, axis=-1, keepdims=True) < 0.0).astype(np.float32)
    q1 = q1 * (1.0 - 2.0 * flip)
    out = (1.0 - w[:, None]) * q0 + w[:, None] * q1
    return (out / np.linalg.norm(out, axis=-1, keepdims=True)).astype(np.float32)


def _quat_diff_angvel(q: np.ndarray, fps: float) -> np.ndarray:
    """(...,4) wxyz (time axis 0) -> (...,3) angular velocity.

    Flattens to (N,4) tracks so quaternion component slicing is always
    on axis 1 (a naive q[:, 1:] on (T,B,4) would slice bodies instead).
    """
    shape = q.shape
    T = shape[0]
    n_track = int(np.prod(shape[1:-1])) if len(shape) > 2 else 1
    flat = q.reshape(T, n_track, 4).reshape(-1, 4)

    nxt = np.empty_like(flat)
    nxt[:-n_track] = flat[n_track:]
    nxt[-n_track:] = flat[-n_track:]

    q_inv = flat.copy()
    q_inv[:, 1:] *= -1.0
    a, b = nxt, q_inv
    rel = np.empty_like(flat)
    rel[:, 0] = a[:, 0] * b[:, 0] - np.sum(a[:, 1:] * b[:, 1:], axis=1)
    for i in range(3):
        rel[:, i + 1] = (
            a[:, 0] * b[:, i + 1]
            + b[:, 0] * a[:, i + 1]
            + a[:, 1 + ((i + 1) % 3)] * b[:, 1 + ((i + 2) % 3)]
            - a[:, 1 + ((i + 2) % 3)] * b[:, 1 + ((i + 1) % 3)]
        )
    rel[rel[:, 0] < 0.0] *= -1.0
    w_part = np.clip(rel[:, 0], -1.0, 1.0)
    theta = 2.0 * np.arccos(w_part)
    s = np.sqrt(np.maximum(1.0 - w_part**2, 1e-12))
    axis = rel[:, 1:] / s[:, None]
    ang = axis * theta[:, None] * fps
    ang[theta < 1e-8] = 0.0
    return ang.reshape(shape[:-1] + (3,)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--model", required=True, help="menagerie g1.xml (with meshes)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--in-fps", type=float, default=None, help="if input has no fps key")
    ap.add_argument("--fps-out", type=float, default=50.0)
    ap.add_argument("--quat-order", choices=("wxyz", "xyzw"), default="wxyz")
    args = ap.parse_args()

    import mujoco

    d = np.load(args.inp)
    joint = _pick(d, ("joint_pos", "dof_pos", "joints"), "joint angles")
    root_p = _pick(d, ("root_pos", "root_position", "pos"), "root position")
    root_q = _pick(d, ("root_quat", "root_rot", "quat"), "root quaternion")
    fps_in = float(d["fps"][0]) if "fps" in d.files else args.in_fps
    if fps_in is None:
        raise SystemExit("no fps key in input; pass --in-fps")
    if args.quat_order == "xyzw":
        root_q = np.concatenate([root_q[:, 3:4], root_q[:, :3]], axis=1)

    if joint.shape[1] != 29:
        raise SystemExit(f"expected 29 joints, got {joint.shape[1]}")

    # resample to output fps
    joint = _resample(joint, fps_in, args.fps_out)
    root_p = _resample(root_p, fps_in, args.fps_out)
    root_q = _resample_quat(root_q, fps_in, args.fps_out)
    fps = args.fps_out
    T = joint.shape[0]

    m = mujoco.MjModel.from_xml_path(os.path.expanduser(args.model))
    data = mujoco.MjData(m)
    nbody = m.nbody
    if nbody != 31:  # world + 30
        raise SystemExit(f"expected 31 bodies (world+30), model has {nbody}")

    body_pos = np.zeros((T, 30, 3), np.float32)
    body_quat = np.zeros((T, 30, 4), np.float32)
    for t in range(T):
        data.qpos[0:3] = root_p[t]
        data.qpos[3:7] = root_q[t]
        data.qpos[7 : 7 + 29] = joint[t]
        mujoco.mj_forward(m, data)
        body_pos[t] = data.xpos[1:31]
        body_quat[t] = data.xquat[1:31]  # wxyz

    dt = 1.0 / fps
    joint_vel = np.gradient(joint, dt, axis=0).astype(np.float32)
    body_lin = np.gradient(body_pos, dt, axis=0).astype(np.float32)
    body_ang = _quat_diff_angvel(body_quat, fps)

    out = {
        "fps": np.asarray([fps], np.float32),
        "joint_pos": joint.astype(np.float32),
        "joint_vel": joint_vel,
        "body_pos_w": body_pos,
        "body_quat_w": body_quat,
        "body_lin_vel_w": body_lin,
        "body_ang_vel_w": body_ang,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **out)
    pelvis = body_pos[:, 0, 2]
    print(f"frames {T} @ {fps:g} Hz = {T / fps:.1f}s -> {args.out}")
    print(f"pelvis z [{pelvis.min():.3f}, {pelvis.max():.3f}] (expect ~0.6-0.9)")
    print(f"body0 x {body_pos[0,0,0]:.2f} -> {body_pos[-1,0,0]:.2f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
