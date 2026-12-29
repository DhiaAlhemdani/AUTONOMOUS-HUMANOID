"""D4b term-math verification: numpy mirror of mjlab_train_vision.py's
transcribed formulas vs g1_sim pmt_policy._teacher_windows (the D4 parity
contract). Torch is unavailable in the sandbox, so the formulas are ported
1:1 (same indices, same einsum contractions) and checked against ground
truth on synthetic clips including clamp edges."""

import sys

import numpy as np

sys.path.insert(0, "/home/user/AUTONOMOUS-HUMANOID/src")
sys.path.insert(0, "/home/user/AUTONOMOUS-HUMANOID/src/g1_sim")

from g1_sim import pmt_policy as P  # noqa: E402


# --- numpy ports of the tool's formulas (torch -> np, otherwise identical) --


def mat_from_quat(q: np.ndarray) -> np.ndarray:
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    w, x, y, z = (q[..., i] for i in range(4))
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - w * z)
    m[..., 0, 2] = 2 * (x * z + w * y)
    m[..., 1, 0] = 2 * (x * y + w * z)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - w * x)
    m[..., 2, 0] = 2 * (x * z - w * y)
    m[..., 2, 1] = 2 * (y * z + w * x)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def command_window(motion, ts, anchor_i, half=10, stride=1):
    steps = motion["joint_pos"].shape[0]
    k = np.arange(-half, half + 1) * stride
    idx = np.clip(ts + k, 0, steps - 1)
    aq = motion["body_quat_w"][idx, anchor_i]
    rmat = mat_from_quat(aq)
    v_w = motion["body_lin_vel_w"][idx, anchor_i]
    w_w = motion["body_ang_vel_w"][idx, anchor_i]
    v_b = np.einsum("ij,ikj->ik", v_w, rmat)
    w_b = np.einsum("ij,ikj->ik", w_w, rmat)
    g_w = np.zeros_like(v_w)
    g_w[:, 2] = -1.0
    g_b = np.einsum("ij,ikj->ik", g_w, rmat)
    cmd = np.concatenate([v_b, w_b, g_b, motion["joint_pos"][idx]], axis=-1)
    pos = motion["body_pos_w"][idx, anchor_i]
    c = half
    delta = (pos - pos[c]) @ rmat[c]
    return cmd, delta, idx


def sonic_window(motion, ts):
    steps = motion["joint_pos"].shape[0]
    sidx = np.clip(ts + np.arange(10) * 5, 0, steps - 1)
    return (
        np.concatenate([motion["joint_pos"][sidx], motion["joint_vel"][sidx]], axis=-1)
        .reshape(-1)
    )


# --- synthetic clip -------------------------------------------------------

rng = np.random.default_rng(0)
T, NB, NJ = 123, 14, 7  # 14 tracked bodies (G1), 7 for cheap random rot
anchor_i = 7

q = rng.normal(size=(T, NB, 4))
q /= np.linalg.norm(q, axis=-1, keepdims=True)
motion = {
    "joint_pos": rng.normal(size=(T, NJ)) * 0.5,
    "joint_vel": rng.normal(size=(T, NJ)),
    "body_quat_w": q,
    "body_lin_vel_w": rng.normal(size=(T, NB, 3)),
    "body_ang_vel_w": rng.normal(size=(T, NB, 3)),
    "body_pos_w": rng.normal(size=(T, NB, 3)),
}
clip = dict(motion)
clip["steps"] = T
clip["joint_pos"] = motion["joint_pos"][:, :29] if NJ >= 29 else None

# _teacher_windows expects full 29-dim joints and raw arrays; rebuild with 29.
NJ29 = 29
motion["joint_pos"] = rng.normal(size=(T, NJ29)) * 0.5
motion["joint_vel"] = rng.normal(size=(T, NJ29))
clip["joint_pos"] = motion["joint_pos"]
clip["joint_vel"] = motion["joint_vel"]
# pmt_policy TEACHER_HIST=10, TEACHER_CMD_LEN=21

frames = [0, 1, 10, 60, T - 11, T - 1]
worst = 0.0
for f in frames:
    ref_cmd, ref_delta, ref_sonic = P._teacher_windows(clip, f, anchor_i)
    my_cmd, my_delta, _ = command_window(motion, f, anchor_i)
    my_sonic = sonic_window(motion, f)
    e_cmd = np.abs(ref_cmd - my_cmd).max()
    e_delta = np.abs(ref_delta - my_delta).max()
    e_sonic = np.abs(ref_sonic - my_sonic).max()
    worst = max(worst, e_cmd, e_delta, e_sonic)
    print(
        f"frame {f:4d}: cmd {e_cmd:.3e} delta {e_delta:.3e} sonic {e_sonic:.3e} "
        f"shapes {ref_cmd.shape} {ref_delta.shape} {ref_sonic.shape}"
    )
    assert ref_cmd.shape == (21, 38)
    assert ref_delta.shape == (21, 3)
    assert ref_sonic.shape == (580,)

# dims audit for the obs groups
policy = 58 * 10 + 580 + 3 * 10 + 29 * 10 + 29 * 10 + 29 * 10
critic = 58 + 580 + 3 + 6 + 14 * 3 + 14 * 6 + 3 + 3 + 29 + 29 + 29
proprio = 3 + 3 + 29 + 29 + 29
print(f"dims: policy={policy} (want 2060) critic={critic} (want 866) "
      f"proprio={proprio} (want 93)")
assert policy == 2060 and critic == 866 and proprio == 93

# mat_from_quat vs ground truth
qs = q[:50]
e_mat = np.abs(mat_from_quat(qs) - P.mat_from_quat(qs)).max()
print(f"mat_from_quat max err {e_mat:.3e}")
worst = max(worst, e_mat)

print(f"WORST {worst:.3e}")
assert worst < 1e-9, worst
print("ALL TERM-MATH CHECKS PASSED")
