"""PMT (Perceptive BFM) whole-body tracking adapter for g1_sim.

Phase: docs/whole_body_control/whole-body-control-phase.md (D2, decision 2-6).
Selected policy: Mondo-Robotics/PMT @1a92390 (arXiv 2606.08059, BSD-3).

What it does
------------
Plays a PMT motion clip (npz, 50 fps) as the reference and, every control
period (0.02 s = 50 Hz, same as the locomotion policy), builds the 286-dim
observation the policy was trained on, runs the ONNX-exported actor, and
applies the 29 actions as position targets through PD — entirely in-loop,
like VelocityPolicy (not via /g1_sim/joint_position_commands).

286-dim observation layout (mjlab critic terms == PMT training layout;
source: mjlab 1.6.1 tasks/tracking/tracking_env_cfg.py + mdp/observations.py,
PMT scripts/mjlab_eval_pmt_ckpt.py layout comment):

    [0:58]    command        = ref joint_pos(29) ++ joint_vel(29), BFS order
    [58:61]   anchor_pos     = motion anchor pos in robot-anchor frame
    [61:67]   anchor_ori     = motion anchor ori relative to robot anchor, 6D
                               (first two columns of R, row-major 3x2 flatten)
    [67:109]  body_pos       = ROBOT's 14 tracked bodies in robot-anchor frame
    [109:193] body_ori       = same, 6D (14 x 6)
    [193:196] base_lin_vel   = root linear velocity, base (local) frame
    [196:199] base_ang_vel   = root angular velocity, base (local) frame
    [199:228] joint_pos      = robot joint_pos - default (KNEES_BENT), BFS
    [228:257] joint_vel      = robot joint_vel, BFS
    [257:286] actions        = previous policy action, BFS

The eval script permutes joint-indexed slices from mjlab's joint order into
BFS before the actor; this adapter builds every slice directly in BFS order
(mapped by joint NAME), so no permutation exists here and the ONNX graph is
the raw trained actor with the normalizer baked in.

Actuator gains (design decision: locomotion.py pattern)
-------------------------------------------------------
Default = the TRAINING plant: mjlab/PMT actuator constants (stiffness =
armature * (2*pi*10Hz)^2 = 14.26/40.31/99.34/16.85, damping = 2*zeta*armature*
2pi*10 with zeta=2, armatures, effort limits) — bit-for-bit the configuration
in PMT's own pmt_tasks/robots/g1.py, i.e. what the checkpoint was trained on.
gainprm[0]=kp, biasprm[1]=-kp, biasprm[2]=-kd (AFFINE), ctrllimited off
(setpoints may leave the joint range), forcerange = +/- effort_limit,
dof_armature = reflected rotor inertia (formulas inlined below with source
references to mjlab 1.6.1 g1_constants.py).

G1_PMT_GAINS_MODE=stock leaves Menagerie's shipped gains alone (kp=500,
dampratio=1, armature=0.01): static holds stand rock-solid (E4) but the
policy cannot run on them — see the ctor comment for the two measured
failure modes. The action scale is computed from the LIVE gains
(0.25 * forcerange / kp), which equals the training scale in port mode.

CAVEATS (engine / actuator drift — recorded per phase doc D2):
  * Menagerie scene.xml and mjlab's g1.xml are different models (inertias,
    transmissions, geometry, contact). Porting mjlab's actuator constants
    improves fidelity but cannot equalise the dynamics.
  * PMT was trained in Isaac Lab and evaluated in mjlab; this engine is a
    third one. Expect drift — acceptance is qualitative tracking without
    falling (phase doc D2), not metric parity with mjlab.
  * Sim-only warnings stay intact; nothing here reaches hardware.
"""

from __future__ import annotations

import hashlib
import math
import os

import mujoco
import numpy as np

OBS_DIM = 286
ACT_DIM = 29
FUTURE_FRAMES = 10   # plan-C lookahead frames in the student input
FUTURE_DIM = FUTURE_FRAMES * (ACT_DIM + 3)  # joint_pos + anchor pos

# --- teacher (TransformerActorCritic) layout ------------------------------
# Full contract + per-number sources: tools/whole_body_control/
# export_pmt_teacher_onnx.py. Dims verified against walkdance_bigmap_teacher
# (PMT pmt_tasks/agent_cfgs/transformer.py G1SteppingStonePPORunnerCfg +
# env_cfgs/pmt/stepping_stone.py observation groups).
TEACHER_HIST = 10            # history_length of PolicyCfg / ProprioHistoryCfg
TEACHER_CMD_LEN = 21         # 2 * command half_window(10) + 1
TEACHER_INPUT_DIMS = {
    "policy": (1, 3440),
    "proprio": (1, 93),
    "proprio_history": (1, TEACHER_HIST, 93),
    "command_window": (1, TEACHER_CMD_LEN, 38),
    "motion_anchor_delta_window": (1, TEACHER_CMD_LEN, 3),
    "anchor_body_pose": (1, 126),
}
# Per-frame flat-286 slice map (layout of build_obs) — the teacher cuts its
# per-term history stacks out of the same per-frame vector.
_FLAT_SLICES = {
    "command": slice(0, 58),      # clip joint_pos + joint_vel
    "anchor_pos": slice(58, 61),  # motion anchor pos (robot anchor frame)
    "anchor_ori": slice(61, 67),  # 6D
    "body_pos": slice(67, 109),   # 14 tracked bodies rel anchor
    "body_ori": slice(109, 193),  # 6D
    "lin": slice(193, 196),       # base_lin_vel_b
    "ang": slice(196, 199),       # base_ang_vel_b
    "jp": slice(199, 228),
    "jv": slice(228, 257),
    "act": slice(257, 286),
}
# PolicyCfg term order with per-term history_length (stepping_stone.py);
# robot_motion is the SONIC future window (hist=1, 580 dims internal).
_POLICY_TERMS = (
    ("command", 10),
    ("robot_motion", 1),
    ("anchor_pos", 10),
    ("anchor_ori", 10),
    ("body_pos", 10),
    ("body_ori", 10),
    ("lin", 10),
    ("ang", 10),
    ("jp", 10),
    ("jv", 10),
    ("act", 10),
)
# Vision-transformer policy terms (D4; TransformerDistillSteppingStone
# ObservationsCfg.PolicyCfg): command, robot_motion, base_ang_vel,
# joint_pos, joint_vel, actions - hist 10 except robot_motion (hist 1).
# Sums to 2060 = ckpt policy_metadata.obs_schema policy shape.
_POLICY_TERMS_VISION = (
    ("command", 10),
    ("robot_motion", 1),
    ("ang", 10),
    ("jp", 10),
    ("jv", 10),
    ("act", 10),
)
# Six-input VisionTransformerActorCritic ONNX contract
# (export_pmt_vision_onnx.py; dims pinned by ckpt introspection).
VISION_INPUT_DIMS = {
    "policy": (1, 2060),
    "proprio": (1, 93),
    "proprio_history": (1, 10, 93),
    "command_window": (1, 21, 38),
    "motion_anchor_delta_window": (1, 21, 3),
    "vision": (1, 374),
}
VISION_MAP_H = 17
VISION_MAP_W = 11
VISION_RAYS = VISION_MAP_H * VISION_MAP_W  # 187 heights + 187 mask

POLICY_PERIOD = 0.02  # 50 Hz — matches locomotion.VelocityPolicy
TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)  # mjlab unitree_g1_flat_tracking_env_cfg order (anchor torso_link first-class)
ANCHOR_BODY = "torso_link"

# BFS joint/body order of PMT motion npz files. Verbatim from
# Mondo-Robotics/PMT @1a92390 scripts/pmt_npz_to_mjlab.py (BFS_JOINTS,
# BFS_BODIES). The npz joint/body arrays are stored in exactly these orders.
BFS_JOINTS = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)
BFS_BODIES = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
    "left_knee_link", "right_knee_link",
    "left_shoulder_pitch_link", "right_shoulder_pitch_link",
    "left_ankle_pitch_link", "right_ankle_pitch_link",
    "left_shoulder_roll_link", "right_shoulder_roll_link",
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_elbow_link", "right_elbow_link",
    "left_wrist_roll_link", "right_wrist_roll_link",
    "left_wrist_pitch_link", "right_wrist_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
)

# mjlab KNEES_BENT_KEYFRAME (asset_zoo/robots/unitree_g1/g1_constants.py) —
# also the default_joint_pos offset the JointPositionAction adds.
def default_joint_pos_vec() -> np.ndarray:
    """KNEES_BENT keyframe as a (29,) vector in BFS_JOINTS order."""
    out = np.zeros(ACT_DIM, dtype=np.float64)
    for i, j in enumerate(BFS_JOINTS):
        if j.endswith("_hip_pitch_joint"):
            out[i] = -0.312
        elif j.endswith("_knee_joint"):
            out[i] = 0.669
        elif j.endswith("_ankle_pitch_joint"):
            out[i] = -0.363
        elif j.endswith("_elbow_joint"):
            out[i] = 0.6
        elif j == "left_shoulder_roll_joint":
            out[i] = 0.2
        elif j == "left_shoulder_pitch_joint":
            out[i] = 0.2
        elif j == "right_shoulder_roll_joint":
            out[i] = -0.2
        elif j == "right_shoulder_pitch_joint":
            out[i] = 0.2
    return out


def _reflected_inertia(rotor: tuple[float, float, float],
                       gears: tuple[float, float, float]) -> float:
    """mjlab.utils.actuator.reflected_inertia_from_two_stage_planetary."""
    assert gears[0] == 1.0, gears
    return (rotor[0] * (gears[1] * gears[2]) ** 2
            + rotor[1] * gears[2] ** 2
            + rotor[2])


# mjlab g1_constants.py: NATURAL_FREQ = 10 Hz, DAMPING_RATIO = 2.0,
# STIFFNESS = armature * w^2, DAMPING = 2 * ratio * armature * w.
_OMEGA = 10.0 * 2.0 * math.pi
_DAMPING_RATIO = 2.0

_J5020 = _reflected_inertia(
    (0.139e-4, 0.017e-4, 0.169e-4), (1.0, 1.0 + 46.0 / 18.0, 1.0 + 56.0 / 16.0))
_J7520_14 = _reflected_inertia(
    (0.489e-4, 0.098e-4, 0.533e-4), (1.0, 4.5, 1.0 + 48.0 / 22.0))
_J7520_22 = _reflected_inertia(
    (0.489e-4, 0.109e-4, 0.738e-4), (1.0, 4.5, 5.0))
_J4010 = _reflected_inertia((0.068e-4, 0.0, 0.0), (1.0, 5.0, 5.0))


def actuator_constants(joint: str) -> tuple[float, float, float, float]:
    """(kp, kd, effort_limit, armature) for one G1 joint, mjlab semantics.

    Group membership mirrors mjlab's target_names_expr patterns in
    g1_constants.py; effort limits are the ElectricActuator specs; waist and
    ankles are 4-bar linkages driven by two 5020 motors (2x everything).
    """
    if joint.endswith(("_elbow_joint", "_shoulder_pitch_joint",
                       "_shoulder_roll_joint", "_shoulder_yaw_joint",
                       "_wrist_roll_joint")):
        j, effort = _J5020, 25.0
    elif joint.endswith(("_hip_pitch_joint", "_hip_yaw_joint")) or \
            joint == "waist_yaw_joint":
        j, effort = _J7520_14, 88.0
    elif joint.endswith(("_hip_roll_joint", "_knee_joint")):
        j, effort = _J7520_22, 139.0
    elif joint.endswith(("_wrist_pitch_joint", "_wrist_yaw_joint")):
        j, effort = _J4010, 5.0
    elif joint in ("waist_pitch_joint", "waist_roll_joint"):
        j, effort = 2.0 * _J5020, 50.0
    elif joint.endswith(("_ankle_pitch_joint", "_ankle_roll_joint")):
        j, effort = 2.0 * _J5020, 50.0
    else:
        raise ValueError(f"no mjlab actuator group for joint {joint!r}")
    kp = j * _OMEGA ** 2
    kd = 2.0 * _DAMPING_RATIO * j * _OMEGA
    return kp, kd, effort, j


def action_scale_vec() -> np.ndarray:
    """mjlab G1_ACTION_SCALE = 0.25 * effort_limit / stiffness, BFS order."""
    return np.array([
        0.25 * actuator_constants(j)[2] / actuator_constants(j)[0]
        for j in BFS_JOINTS
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Pure math helpers (unit-tested without a MuJoCo model)
# ---------------------------------------------------------------------------

def mat_from_quat(q: np.ndarray) -> np.ndarray:
    """Rotation matrix from wxyz quaternions (scalar first); (...,4)->(...,3,3)."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"expected (...,4) quaternion, got {q.shape}")
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if (n < 1e-12).any():
        raise ValueError("zero-norm quaternion")
    qn = q / n
    w, x, y, z = (qn[..., i] for i in range(4))
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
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


def quat_inv(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def _rel_pos(ref_pos: np.ndarray, anchor_pos: np.ndarray,
             anchor_mat: np.ndarray) -> np.ndarray:
    """Points relative to the anchor frame: R_a^T (p - p_a).  (...,3)"""
    return (ref_pos - anchor_pos) @ anchor_mat


def _rel_mat(ref_mat: np.ndarray, anchor_mat: np.ndarray) -> np.ndarray:
    """Rotations relative to the anchor frame: R_a^T R.  (...,3,3)"""
    return np.einsum("ji,...jl->...il", anchor_mat, ref_mat)


def _six_d(mat: np.ndarray) -> np.ndarray:
    """6D orientation: first two columns of R, row-major 3x2 flatten.

    Matches torch `matrix_from_quat(...)[..., :2].reshape(n, -1)` used by
    mjlab's motion_anchor_ori_b / robot_body_ori_b.
    """
    return np.asarray(mat)[..., :, :2].reshape(*mat.shape[:-2], 6)


def stack_obs_history(frames: list, k: int) -> np.ndarray:
    """Concatenate up to k obs frames oldest-first, repeating the earliest.

    Used by the D2 history student: while the ring is filling (first k-1
    steps after a reset) the earliest available frame is repeated, which is
    exactly what train_blind_student.py --hist does for the first steps of
    every reset segment. `frames` is ordered oldest -> newest.
    """
    if not frames:
        raise ValueError("stack_obs_history needs at least one frame")
    if len(frames) > k:
        raise ValueError(f"stack_obs_history got {len(frames)} > k={k}")
    pad = [frames[0]] * (k - len(frames))
    return np.concatenate(pad + list(frames))


def build_obs(
    *,
    ref_joint_pos: np.ndarray,       # (29,) BFS, clip current frame
    ref_joint_vel: np.ndarray,       # (29,) BFS
    ref_anchor_pos: np.ndarray,      # (3,) world
    ref_anchor_quat: np.ndarray,     # (4,) wxyz world
    robot_anchor_pos: np.ndarray,    # (3,) world
    robot_anchor_quat: np.ndarray,   # (4,) wxyz world
    robot_body_pos: np.ndarray,      # (14, 3) world
    robot_body_quat: np.ndarray,     # (14, 4) wxyz world
    base_lin_vel_b: np.ndarray,      # (3,) base frame
    base_ang_vel_b: np.ndarray,      # (3,) base frame
    robot_joint_pos_rel: np.ndarray, # (29,) qpos - default, BFS
    robot_joint_vel: np.ndarray,     # (29,) BFS
    prev_action: np.ndarray,         # (29,)
) -> np.ndarray:
    """Assemble the 286-dim PMT observation (layout table in the module doc)."""
    a_mat = mat_from_quat(robot_anchor_quat)
    ref_a_pos = _rel_pos(ref_anchor_pos, robot_anchor_pos, a_mat)
    ref_a_mat = _rel_mat(mat_from_quat(ref_anchor_quat), a_mat)
    rob_b_pos = _rel_pos(robot_body_pos, robot_anchor_pos, a_mat)
    rob_b_mat = _rel_mat(mat_from_quat(robot_body_quat), a_mat)

    parts = (
        np.asarray(ref_joint_pos, dtype=np.float64),
        np.asarray(ref_joint_vel, dtype=np.float64),
        ref_a_pos,
        _six_d(ref_a_mat),
        rob_b_pos.reshape(-1),
        _six_d(rob_b_mat).reshape(-1),
        np.asarray(base_lin_vel_b, dtype=np.float64),
        np.asarray(base_ang_vel_b, dtype=np.float64),
        np.asarray(robot_joint_pos_rel, dtype=np.float64),
        np.asarray(robot_joint_vel, dtype=np.float64),
        np.asarray(prev_action, dtype=np.float64),
    )
    obs = np.concatenate(parts)
    if obs.shape != (OBS_DIM,):
        raise ValueError(f"obs has shape {obs.shape}, expected ({OBS_DIM},)")
    if not np.isfinite(obs).all():
        raise RuntimeError("non-finite observation")
    return obs


def load_clip(path: str) -> dict:
    """Load and validate a PMT motion npz at the control rate (50 fps)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"motion clip not found: {path}")
    data = np.load(path)
    for key in ("fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w"):
        if key not in data:
            raise ValueError(f"clip {path}: missing key {key!r}")
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    expected_fps = 1.0 / POLICY_PERIOD
    if abs(fps - expected_fps) > 1e-6:
        raise ValueError(
            f"clip {path}: fps {fps} != control rate {expected_fps} Hz "
            "(the adapter plays one clip frame per policy step)")
    jp = np.asarray(data["joint_pos"], dtype=np.float64)
    jv = np.asarray(data["joint_vel"], dtype=np.float64)
    bp = np.asarray(data["body_pos_w"], dtype=np.float64)
    bq = np.asarray(data["body_quat_w"], dtype=np.float64)
    steps = jp.shape[0] if jp.ndim == 2 else 0
    if steps < 2:
        raise ValueError(f"clip {path}: needs >= 2 frames, got {steps}")
    if jp.shape != (steps, ACT_DIM) or jv.shape != (steps, ACT_DIM):
        raise ValueError(
            f"clip {path}: joint arrays must be (T,{ACT_DIM}), got "
            f"{jp.shape} / {jv.shape}")
    n_bodies = len(BFS_BODIES)
    if bp.shape != (steps, n_bodies, 3) or bq.shape != (steps, n_bodies, 4):
        raise ValueError(
            f"clip {path}: body arrays must be (T,{n_bodies},3/4), got "
            f"{bp.shape} / {bq.shape}")
    if not all(np.isfinite(a).all() for a in (jp, jv, bp, bq)):
        raise ValueError(f"clip {path}: non-finite values")
    norms = np.linalg.norm(bq, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"clip {path}: body quaternions are not unit norm")
    # Optional on the flat path, required by the teacher adapter (PMT's
    # command windows read the clip anchor's linear/angular velocity).
    blv = np.asarray(data["body_lin_vel_w"]) if "body_lin_vel_w" in data else None
    bav = np.asarray(data["body_ang_vel_w"]) if "body_ang_vel_w" in data else None
    for name, arr in (("body_lin_vel_w", blv), ("body_ang_vel_w", bav)):
        if arr is None:
            continue
        if arr.shape != (steps, n_bodies, 3):
            raise ValueError(
                f"clip {path}: {name} must be (T,{n_bodies},3), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"clip {path}: non-finite values in {name}")
    return {"fps": fps, "joint_pos": jp, "joint_vel": jv,
            "body_pos_w": bp, "body_quat_w": bq,
            "body_lin_vel_w": blv, "body_ang_vel_w": bav, "steps": steps}


def _projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Isaac ``asset.data.projected_gravity_b`` = R_base^T @ [0,0,-1]."""
    return mat_from_quat(quat_wxyz).T @ np.array([0.0, 0.0, -1.0])


def _zero_teacher_record() -> dict:
    return {
        "flat": np.zeros(OBS_DIM, dtype=np.float64),
        "g": np.zeros(3, dtype=np.float64),
        "cmd": np.zeros((TEACHER_CMD_LEN, 38), dtype=np.float64),
        "delta": np.zeros((TEACHER_CMD_LEN, 3), dtype=np.float64),
        "sonic": np.zeros(580, dtype=np.float64),
    }


class _TeacherHistory:
    """Per-policy-step history ring, Isaac CircularBuffer semantics.

    Index 0 = oldest, newest last. Isaac's CircularBuffer RESET zeroes the
    buffer and arms ``_need_reset``; the FIRST append then backfills every
    slot with that observation (``torch.where(is_first_push, data, buffer)``,
    circular_buffer.py) — so a fresh history is ``[x0, x0, ..., x0]``, never
    zeros. Before the first push this ring returns zero records (state the
    adapter never reads: it pushes before building the feed).
    """

    def __init__(self, depth: int = TEACHER_HIST):
        self.depth = depth
        self._recs: list[dict] = []

    def push(self, rec: dict) -> None:
        if not self._recs:
            # Isaac first-push backfill: replicate the first observation
            # across the whole window, then shift normally.
            self._recs = [rec] * self.depth
            return
        self._recs.append(rec)
        if len(self._recs) > self.depth:
            del self._recs[: len(self._recs) - self.depth]

    def frames(self) -> list[dict]:
        if not self._recs:
            return [_zero_teacher_record()] * self.depth
        return list(self._recs)


def _teacher_windows(clip: dict, frame: int, anchor_i: int):
    """Clip-side teacher windows for the current frame.

    Mirrors MultiMotionCommandV2.get_command_window (:1819),
    get_motion_anchor_delta_window (:1884) and get_sonic_robot_window
    (:1747) of pmt_tasks/mdp/commands/multi_motion_command.py: centered
    window t-10..t+10 (stride 1) and future SONIC window t+0,t+5,..,t+45,
    all clamped to [0, steps-1].

    Returns (cmd (21,38), delta (21,3), sonic (580,)).
    """
    steps = clip["steps"]
    k = np.arange(-TEACHER_HIST, TEACHER_HIST + 1)  # -10..10 (21)
    idx = np.clip(frame + k, 0, steps - 1)
    aq = clip["body_quat_w"][idx, anchor_i]                   # (21,4)
    rmat = mat_from_quat(aq)                                  # (21,3,3)
    v_w = clip["body_lin_vel_w"][idx, anchor_i]
    w_w = clip["body_ang_vel_w"][idx, anchor_i]
    # Express each window frame's vector in THAT frame's anchor frame:
    # R^T v, row-vector form v @ R.
    v_b = np.einsum("ij,ikj->ik", v_w, rmat)
    w_b = np.einsum("ij,ikj->ik", w_w, rmat)
    g_w = np.tile(np.array([0.0, 0.0, -1.0]), (len(idx), 1))
    g_b = np.einsum("ij,ikj->ik", g_w, rmat)
    cmd = np.concatenate([v_b, w_b, g_b, clip["joint_pos"][idx]], axis=-1)
    # delta: R_center^T (p_k - p_center); center == current frame.
    pos = clip["body_pos_w"][idx, anchor_i]
    c = TEACHER_HIST  # index of k=0 in the 21-frame window
    delta = (pos - pos[c]) @ rmat[c]
    # SONIC future window (hist=1 term): 10 frames, stride 5, clamped.
    sidx = np.clip(frame + np.arange(10) * 5, 0, steps - 1)
    sonic = np.concatenate(
        [clip["joint_pos"][sidx], clip["joint_vel"][sidx]], axis=-1
    ).reshape(-1)
    if cmd.shape != (TEACHER_CMD_LEN, 38) or delta.shape != (TEACHER_CMD_LEN, 3) \
            or sonic.shape != (580,):
        raise RuntimeError(
            f"teacher window shapes wrong: {cmd.shape} {delta.shape} {sonic.shape}")
    return cmd, delta, sonic


def build_teacher_feed(recs: list[dict]) -> dict:
    """Assemble the six teacher ONNX inputs from history records.

    ``recs`` is oldest-first (Isaac CircularBuffer semantics: index 0 =
    oldest, newest last; zero records pad the start of a fresh history).
    Layout per module docstring of export_pmt_teacher_onnx.py: the
    'policy' vector is PolicyCfg with per-term history stacks flattened
    time-major (index 0 = oldest, Isaac
    ObservationTermCfg.history_newest_first=False).
    """
    if len(recs) != TEACHER_HIST:
        raise RuntimeError(f"teacher history must be {TEACHER_HIST} records")
    flats = np.stack([r["flat"] for r in recs])          # (10,286)
    cur = flats[-1]
    cur_rec = recs[-1]
    parts = []
    for name, _hist_len in _POLICY_TERMS:
        if name == "robot_motion":
            # history_length=1: only the current frame's SONIC window.
            parts.append(cur_rec["sonic"])
        else:
            parts.append(flats[:, _FLAT_SLICES[name]].reshape(-1))
    policy = np.concatenate(parts)
    if policy.shape != (TEACHER_INPUT_DIMS["policy"][1],):
        raise RuntimeError(f"teacher policy obs shape {policy.shape}")
    proprio = np.concatenate([
        cur_rec["g"], cur[_FLAT_SLICES["ang"]], cur[_FLAT_SLICES["jp"]],
        cur[_FLAT_SLICES["jv"]], cur[_FLAT_SLICES["act"]],
    ])
    proprio_history = np.stack([
        np.concatenate([
            r["g"], f[_FLAT_SLICES["ang"]], f[_FLAT_SLICES["jp"]],
            f[_FLAT_SLICES["jv"]], f[_FLAT_SLICES["act"]],
        ])
        for r, f in zip(recs, flats)
    ])
    anchor_body_pose = np.concatenate([
        cur[_FLAT_SLICES["body_pos"]], cur[_FLAT_SLICES["body_ori"]],
    ])
    out = {
        "policy": policy.reshape(TEACHER_INPUT_DIMS["policy"]),
        "proprio": proprio.reshape(TEACHER_INPUT_DIMS["proprio"]),
        "proprio_history": proprio_history.reshape(
            TEACHER_INPUT_DIMS["proprio_history"]),
        "command_window": cur_rec["cmd"].reshape(
            TEACHER_INPUT_DIMS["command_window"]),
        "motion_anchor_delta_window": cur_rec["delta"].reshape(
            TEACHER_INPUT_DIMS["motion_anchor_delta_window"]),
        "anchor_body_pose": anchor_body_pose.reshape(
            TEACHER_INPUT_DIMS["anchor_body_pose"]),
    }
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def _torso_pos_yaw(data: mujoco.MjData, torso_id: int):
    """Torso world position + yaw heading (vision_scan's ray frame)."""
    pos = np.asarray(data.xpos[torso_id], dtype=np.float64)
    rmat = mat_from_quat(np.asarray(data.xquat[torso_id], dtype=np.float64))
    yaw = float(np.arctan2(rmat[1, 0], rmat[0, 0]))
    return pos, yaw


def _rigid_anchor_pos(clip_pos, clip_root0, spawn_pos, yaw_off, dz=None):
    """Apply the spawn rigid transform T to a clip world position.

    T(p) = spawn_xy + R_yaw(yaw_off) @ (p_xy - clip_root0_xy) in xy, and
    p_z + dz in z (dz=None: spawn_z + (p_z - clip_root0_z), i.e. pelvis-
    height matching; dz given: feet-clearance matching, see ctor).
    The SAME T must be applied to every clip-world quantity the policy
    sees (root qpos AND the reference anchor in the observation):
    anchoring only the qpos left build_obs comparing the robot at the
    spawn point against absolute clip coordinates (windowed
    # clips start wherever the source trajectory had reached; the ctor
    # prints clip_root0 so the offset size is visible in the log), so the
    policy saturated on step 1 (instant collapse, both vision sources,
    2027-01-02 -- the first fix anchored qpos only and the rerun still
    fell instantly; this completes the anchoring).
    """
    rel = np.asarray(clip_pos, dtype=np.float64) \
        - np.asarray(clip_root0, dtype=np.float64)
    c, s = float(np.cos(yaw_off)), float(np.sin(yaw_off))
    spawn = np.asarray(spawn_pos, dtype=np.float64)
    out = np.empty(3, dtype=np.float64)
    out[0] = spawn[0] + c * rel[0] - s * rel[1]
    out[1] = spawn[1] + s * rel[0] + c * rel[1]
    out[2] = float(np.asarray(clip_pos, dtype=np.float64)[2] + dz) \
        if dz is not None else spawn[2] + rel[2]
    return out


def _anchor_root_pose(clip_pos, clip_quat, clip_root0, spawn_pos, yaw_off,
                      dz=None):
    """Rigidly anchor a clip root pose to the sim spawn pose.

    pos = _rigid_anchor_pos(...) (see there); quat = R_yaw @ clip_R.
    With dz=None the first frame returns spawn_pos exactly; with a
    feet-clearance dz it returns spawn_xy/yaw with the stance foot
    planted at the spawn ground (pelvis heights of stand vs walking
    poses differ by centimetres, which otherwise sinks/floats the feet).
    """
    out = _rigid_anchor_pos(clip_pos, clip_root0, spawn_pos, yaw_off, dz=dz)
    c, s = float(np.cos(yaw_off)), float(np.sin(yaw_off))
    R_off = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    R = R_off @ mat_from_quat(np.asarray(clip_quat, dtype=np.float64))
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(R).reshape(9))
    return out, quat


def _foot_min_z(model: mujoco.MjModel, data: mujoco.MjData):
    """Lowest foot-sphere bottom (world z) over both ankle_roll links.

    Sphere geoms only: the G1 foot contact spheres (4 per ankle; the
    Mars scene enlarges them in place, bottom preserved). Returns None
    if the model has no such geoms (caller falls back to pelvis-z dz).
    """
    best = None
    for bname in ("left_ankle_roll_link", "right_ankle_roll_link"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0:
            continue
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != bid:
                continue
            if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_SPHERE):
                continue
            bottom = float(data.geom_xpos[g, 2] - model.geom_size[g, 0])
            best = bottom if best is None else min(best, bottom)
    return best


def _terrain_z_below_lowest_foot(model: mujoco.MjModel,
                                 data: mujoco.MjData):
    """Terrain surface z below the lowest foot sphere at the spawn pose.

    Same geom selection as _foot_min_z; raycast straight down with the
    construction-time group split (terrain = group 0, cf. vision_scan).
    Returns None on miss (caller keeps the foot-height dz rule).
    """
    best_xy = None
    best_bottom = None
    for bname in ("left_ankle_roll_link", "right_ankle_roll_link"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0:
            continue
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != bid:
                continue
            if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_SPHERE):
                continue
            bottom = float(data.geom_xpos[g, 2] - model.geom_size[g, 0])
            if best_bottom is None or bottom < best_bottom:
                best_bottom = bottom
                best_xy = (float(data.geom_xpos[g, 0]),
                           float(data.geom_xpos[g, 1]))
    if best_xy is None:
        return None
    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[0] = 1  # terrain group (construction-time split)
    origin = np.array([best_xy[0], best_xy[1], best_bottom + 1.0])
    gid = np.zeros(1, dtype=np.int32)
    dist = float(mujoco.mj_ray(model, data, origin,
                               np.array([0.0, 0.0, -1.0]), geomgroup, 1, -1, gid))
    if dist < 0.0 or dist > 2.0:
        return None
    return float(best_bottom + 1.0 - dist)


def vision_scan(model: mujoco.MjModel, data: mujoco.MjData, torso_id: int,
                blind: bool = False) -> np.ndarray:
    """PMT ``height_scan_for_vision`` replica -> flat float32 [374].

    D4 contract (phase doc): GridPatternCfg(resolution 0.1, size (1.6, 1.0))
    yaw-aligned on torso_link; flat order y-major (IsaacLab ordering="xy":
    outer loop y over 11 samples, inner loop x over 17). Per cell:
    ray from (torso_xy + R_yaw.(x, y), torso_z + 20) straight down against
    terrain geoms only (geom groups are split at construction: robot = 1,
    terrain = 0); rel_h = torso_z - hit_z = dist - 20, clip +-3; validity =
    hit within max_distance 30 (no hit -> fill hit_z=30, mask 0).
    ``blind=True`` = ``zero_height_scan_for_vision`` (heights 0, mask 1).
    """
    n = VISION_RAYS
    if blind:
        return np.concatenate(
            [np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)]
        ).astype(np.float32)
    xs = (np.arange(VISION_MAP_H, dtype=np.float64)
          - (VISION_MAP_H - 1) / 2.0) * 0.1
    ys = (np.arange(VISION_MAP_W, dtype=np.float64)
          - (VISION_MAP_W - 1) / 2.0) * 0.1
    pos, yaw = _torso_pos_yaw(data, torso_id)
    c, s = np.cos(yaw), np.sin(yaw)
    origin_z = float(pos[2]) + 20.0
    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[0] = 1  # terrain group (robot geoms are group 1)
    heights = np.empty(n, dtype=np.float64)
    mask = np.ones(n, dtype=np.float64)
    pnt = np.zeros(3, dtype=np.float64)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomid = np.zeros(1, dtype=np.int32)
    k = 0
    for j in range(VISION_MAP_W):        # y-major: outer loop y
        y = float(ys[j])
        for i in range(VISION_MAP_H):    # inner loop x
            x = float(xs[i])
            pnt[0] = pos[0] + c * x - s * y
            pnt[1] = pos[1] + s * x + c * y
            pnt[2] = origin_z
            # flg_static=1: INCLUDE static geoms (terrain is static; 0
            # tests dynamic geoms only and misses the floor entirely).
            dist = float(mujoco.mj_ray(model, data, pnt, vec, geomgroup,
                                       1, -1, geomid))
            if dist < 0.0 or dist > 30.0:
                heights[k] = float(pos[2]) - 30.0  # invalid fill hit_z=30
                mask[k] = 0.0
            else:
                heights[k] = dist - 20.0  # rel = torso_z - hit_z
            k += 1
    np.clip(heights, -3.0, 3.0, out=heights)
    return np.concatenate([heights, mask]).astype(np.float32)


def build_vision_feed(recs: list[dict], scan: np.ndarray) -> dict:
    """Assemble the six vision ONNX inputs from history records + scan.

    Same history/window semantics as build_teacher_feed (oldest-first
    records, time-major per-term stacks) with the D4 policy term subset
    (no anchor/body/lin terms; ``base_ang_vel`` instead) and no
    anchor_body_pose - the scan replaces the privileged pose input.
    """
    if len(recs) != TEACHER_HIST:
        raise RuntimeError(f"vision history must be {TEACHER_HIST} records")
    flats = np.stack([r["flat"] for r in recs])          # (10,286)
    cur = flats[-1]
    cur_rec = recs[-1]
    parts = []
    for name, _hist_len in _POLICY_TERMS_VISION:
        if name == "robot_motion":
            parts.append(cur_rec["sonic"])
        else:
            parts.append(flats[:, _FLAT_SLICES[name]].reshape(-1))
    policy = np.concatenate(parts)
    if policy.shape != (VISION_INPUT_DIMS["policy"][1],):
        raise RuntimeError(f"vision policy obs shape {policy.shape}")
    proprio = np.concatenate([
        cur_rec["g"], cur[_FLAT_SLICES["ang"]], cur[_FLAT_SLICES["jp"]],
        cur[_FLAT_SLICES["jv"]], cur[_FLAT_SLICES["act"]],
    ])
    proprio_history = np.stack([
        np.concatenate([
            r["g"], f[_FLAT_SLICES["ang"]], f[_FLAT_SLICES["jp"]],
            f[_FLAT_SLICES["jv"]], f[_FLAT_SLICES["act"]],
        ])
        for r, f in zip(recs, flats)
    ])
    out = {
        "policy": policy.reshape(VISION_INPUT_DIMS["policy"]),
        "proprio": proprio.reshape(VISION_INPUT_DIMS["proprio"]),
        "proprio_history": proprio_history.reshape(
            VISION_INPUT_DIMS["proprio_history"]),
        "command_window": cur_rec["cmd"].reshape(
            VISION_INPUT_DIMS["command_window"]),
        "motion_anchor_delta_window": cur_rec["delta"].reshape(
            VISION_INPUT_DIMS["motion_anchor_delta_window"]),
        "vision": np.asarray(scan, dtype=np.float32).reshape(
            VISION_INPUT_DIMS["vision"]),
    }
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def vision_action_target(default_joint_pos: np.ndarray, scale: np.ndarray,
                         action: np.ndarray) -> np.ndarray:
    """ABSOLUTE action target for the mjlab-finetuned vision policy:
    ``q_target = default + G1_ACTION_SCALE * action`` (per-joint scale
    from the live plant, ``self._scale``).

    Verified against mjlab source (tasks/tracking/config/g1/env_cfgs.py):
    ``joint_pos_action.scale = G1_ACTION_SCALE`` (0.25*effort/stiffness)
    on top of tracking_env_cfg's ``use_default_offset=True`` -- the env
    grafted_a was finetuned in (mjlab_train_vision, stock
    Mjlab-Tracking-Flat-Unitree-G1). The residual ``q_ref + a`` mapping
    used here previously is the PMT-Isaac stepping-stone TEACHER's
    contract (see teacher_action_target) -- applying it to grafted_a
    amplified every joint by 1/scale (wrist pitch: x13) and threw the
    robot within 0.1 s on flat ground (laptop diag 2027-01-02:
    action0 absmax 3.88 wrist_pitch, step-5 absmax 9.78, fall 0.30 s).
    """
    target = np.asarray(default_joint_pos, dtype=np.float64) \
        + np.asarray(scale, dtype=np.float64) \
        * np.asarray(action, dtype=np.float64)
    if target.shape != (ACT_DIM,):
        raise ValueError(f"vision target shape {target.shape}, expected ({ACT_DIM},)")
    if not np.isfinite(target).all():
        raise RuntimeError("non-finite vision action target")
    return target


def teacher_action_target(ref_joint_pos: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Residual action target for the transformer teacher.

    PMT trains the stepping-stone/teacher family with a RESIDUAL action:
    ``q_target = q_ref + 1.0 * action`` (PMTSteppingStoneEnvCfg.__post_init__:
    ``actions.joint_pos.scale = 1.0`` + ``update_action_offset_with_ref =
    True``, "residual action: q_target = q_ref + a, scale 1.0"). The flat
    family instead uses ``q_target = default + G1_ACTION_SCALE * action``
    (absolute) — the two mappings must not be mixed.
    """
    target = np.asarray(ref_joint_pos, dtype=np.float64) + \
        np.asarray(action, dtype=np.float64)
    if target.shape != (ACT_DIM,):
        raise ValueError(f"teacher target shape {target.shape}, expected ({ACT_DIM},)")
    if not np.isfinite(target).all():
        raise RuntimeError("non-finite teacher action target")
    return target


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PmtTrackingPolicy:
    """In-loop PMT whole-body tracker: clip -> obs(286) -> ONNX -> PD targets.

    Mirrors locomotion.VelocityPolicy's integration contract:
    `period_steps`, `steps_since_update`, `update()` called by
    G1Simulation.step() every `period_steps` physics steps.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 clip_path: str, onnx_path: str,
                 expected_sha256: str | None = None) -> None:
        # Free base = 7 qpos / 6 dof, plus 29 hinge joints: 36/35/29.
        if model.nq != 36 or model.nv != 35 or model.nu != 29:
            raise ValueError(
                f"expected the 29-DoF G1 model with a free base "
                f"(nq=36, nv=35, nu=29), got "
                f"nq={model.nq}, nv={model.nv}, nu={model.nu}")
        self.model = model
        self.data = data
        self.clip = load_clip(clip_path)

        # Match PMT's mjlab tracking environment solver exactly
        # (pmt_tasks/tracking/tracking_env_cfg.py: mujoco timestep=0.005,
        # iterations=10, ls_iterations=20; mjlab SimCfg default
        # integrator="implicitfast"). The container scene pins a 2 ms Euler
        # solver with default iterations (100/50); the same impedance gains
        # discretise differently there — implicitfast + 5 ms during training
        # vs Euler + 2 ms here — and 100-iteration contacts are much firmer
        # than the 10-iteration contacts the policy was trained against.
        # Both flat and teacher policies are trained under mjlab's solver, so
        # this runs before the 20 ms policy-ratio check (0.02/0.005 = 4).
        model.opt.timestep = 0.005
        model.opt.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
        model.opt.iterations = 10
        model.opt.ls_iterations = 20

        timestep = float(model.opt.timestep)
        ratio = POLICY_PERIOD / timestep
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(
                f"policy period {POLICY_PERIOD} s is not a multiple of the "
                f"timestep {timestep} s")
        self.period_steps = int(round(ratio))
        self.steps_since_update = 0

        # --- name maps (fail loudly if the model vocabulary differs) -------
        # MjModel has no joint->actuator table; scan the transmissions the
        # same way G1Simulation builds its actuator_indices.
        joint_actuator: dict[int, int] = {}
        for act in range(model.nu):
            if model.actuator_trntype[act] != mujoco.mjtTrn.mjTRN_JOINT:
                raise ValueError("expected joint actuator transmissions only")
            jid_t = int(model.actuator_trnid[act, 0])
            if jid_t in joint_actuator:
                raise ValueError("multiple actuators target the same joint")
            joint_actuator[jid_t] = act
        self._qpos_index = np.zeros(ACT_DIM, dtype=np.int64)
        self._dof_index = np.zeros(ACT_DIM, dtype=np.int64)
        self._act_index = np.zeros(ACT_DIM, dtype=np.int64)
        for i, name in enumerate(BFS_JOINTS):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"model is missing joint {name!r}")
            if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"joint {name!r} is not a hinge")
            aid = joint_actuator.get(jid, -1)
            if aid < 0:
                raise ValueError(f"joint {name!r} has no actuator")
            self._qpos_index[i] = model.jnt_qposadr[jid]
            self._dof_index[i] = model.jnt_dofadr[jid]
            self._act_index[i] = aid

        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                 "floating_base_joint")
        if base < 0 or model.jnt_type[base] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("model must contain the free floating_base_joint")
        self._base_qpos = int(model.jnt_qposadr[base])
        self._base_dof = int(model.jnt_dofadr[base])

        self._anchor_id = self._body_id(model, ANCHOR_BODY)
        self._track_ids = np.array(
            [self._body_id(model, b) for b in TRACKED_BODIES], dtype=np.int64)
        # BFS_BODIES.index raises if a tracked body is absent from the npz
        # vocabulary, so this also validates the clip body list.
        self._clip_anchor_i = int(BFS_BODIES.index(ANCHOR_BODY))
        self._clip_track_i = np.array(
            [BFS_BODIES.index(b) for b in TRACKED_BODIES], dtype=np.int64)

        # --- actuator gains: TRAINING plant (mjlab/PMT constants) default -
        # Full diagnosis 2026-12-13 (E1-E4 + stock2, phase doc):
        #   * these constants ARE PMT's training plant (pmt_tasks/robots/
        #     g1.py: same armature*(2pi*10Hz)^2 stiffness, zeta=2 damping,
        #     armatures, effort limits, action scale) -> port = in-
        #     distribution for the policy; stock kp=500 is 5-30x off it.
        #   * stock static holds stand (E4, 10 s) while the transplant sags
        #     (E2/E3) -- but the policy cannot run on stock: baked scale
        #     slams 12x too much torque (fell 0.75 s), live scale gives 12x
        #     too little excursion, arms never leave DEFAULT (fell 1.75 s).
        #   * forcerange matches stock exactly either way (same G1 limits).
        # G1_PMT_GAINS_MODE=stock keeps the E2-E4 probe configuration.
        self._default = default_joint_pos_vec()
        mode = os.environ.get("G1_PMT_GAINS_MODE", "port")
        if os.environ.get("G1_PMT_STOCK_GAINS", "0") == "1":
            mode = "stock"
        self.gains_mode = mode
        for i, name in enumerate(BFS_JOINTS) if mode != "stock" else ():
            kp, kd, effort, armature = actuator_constants(name)
            aid = int(self._act_index[i])
            dof = int(self._dof_index[i])
            model.actuator_gaintype[aid] = mujoco.mjtGain.mjGAIN_FIXED
            model.actuator_biastype[aid] = mujoco.mjtBias.mjBIAS_AFFINE
            model.actuator_dyntype[aid] = mujoco.mjtDyn.mjDYN_NONE
            model.actuator_gainprm[aid, 0] = kp
            model.actuator_biasprm[aid, 0] = 0.0
            model.actuator_biasprm[aid, 1] = -kp
            model.actuator_biasprm[aid, 2] = -kd
            model.actuator_ctrllimited[aid] = 0  # setpoints may leave range
            model.actuator_forcelimited[aid] = 1
            model.actuator_forcerange[aid, 0] = -effort
            model.actuator_forcerange[aid, 1] = effort
            # Armature is stored per DOF in mjModel (mjlab sets it on the
            # joint in the spec; hinges map 1:1 to their dof).
            model.dof_armature[dof] = armature
            # Dry joint friction: the URDF/MJCF ships frictionloss=0.3 Nm on
            # all 29 joints, but training (Isaac USD) and mjlab both have
            # NONE -- stiction in a position loop creates stick-slip limit
            # cycles (observed as growing ankle-target oscillation, D2-④
            # 2026-12-14 contacts audit). Zero it with the rest of the plant.
            model.dof_frictionloss[dof] = 0.0

        if mode != "stock":
            # Foot contact friction: mjlab's proven MuJoCo replication of
            # this policy sets CollisionCfg friction=(0.6,) on the feet;
            # our g1.xml foot mesh ships 1.0. The closed loop diverges
            # exactly when ground reaction loads (D2-④ obsdiff audit:
            # clean through free-fall, jv gap 3.1 -> 8.8 after contact).
            for g in range(model.ngeom):
                bname = model.body(model.geom_bodyid[g]).name or ""
                if bname in ("left_ankle_roll_link", "right_ankle_roll_link"):
                    model.geom_friction[g, 0] = 0.6

        # --- action scale from the LIVE plant ----------------------------
        # mjlab's G1_ACTION_SCALE = 0.25 * effort / stiffness converts a
        # unit action into the intended torque fraction. Evaluate it on the
        # gains the model actually runs (stock kp=500 by default, mjlab
        # values in port mode) so the mapping stays torque-faithful in both
        # modes. Using the mjlab table on stock kp=500 moved setpoints
        # 5-30x too far and thrashed the robot down in 0.75 s (2026-12-13).
        self._scale = np.array([
            0.25
            * float(model.actuator_forcerange[int(self._act_index[i]), 1])
            / float(model.actuator_gainprm[int(self._act_index[i]), 0])
            for i in range(ACT_DIM)
        ], dtype=float)

        # --- ONNX actor (normalizer baked in by export_pmt_onnx.py) -------
        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"policy ONNX not found: {onnx_path}")
        self.onnx_sha256 = sha256_of(onnx_path)
        if expected_sha256 and self.onnx_sha256 != expected_sha256:
            raise ValueError(
                f"ONNX sha256 mismatch for {onnx_path}: got "
                f"{self.onnx_sha256}, expected {expected_sha256}")
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(outputs) != 1:
            raise ValueError("policy ONNX must have exactly one output")
        if outputs[0].name != "action" or list(outputs[0].shape) != [1, ACT_DIM]:
            raise ValueError(
                f"policy ONNX output must be 'action' [1,{ACT_DIM}], got "
                f"{outputs[0].name} {outputs[0].shape}")
        self._future = False
        self._vision = False
        self._vision_blind = os.environ.get("G1_PMT_VISION_BLIND", "0") == "1"
        # D4 vision source: scan (sim raycast, default) | blind (zeroed
        # grid) | glim (provider fed from GLIM aligned points by the ROS
        # node; see glim_elevation.py). The provider is duck-typed:
        # callable(torso_pos_sim(3,), torso_yaw_sim) -> float32[374] | None,
        # assigned post-construction by node.py; None (no GLIM data yet)
        # falls back to the blind scan and counts frames. The legacy
        # G1_PMT_VISION_BLIND=1 forces blind (back-compat).
        _src = os.environ.get("G1_PMT_VISION_SOURCE", "scan").strip().lower()
        if self._vision_blind:
            _src = "blind"
        if _src not in ("scan", "blind", "glim"):
            raise ValueError(
                f"G1_PMT_VISION_SOURCE must be scan|blind|glim, got {_src!r}")
        self.vision_source = _src
        self._vision_blind = _src == "blind"
        self.glim_vision_provider = None
        self._glim_fallback_frames = 0
        self._glim_warned = False
        if len(inputs) == 1:
            # flat MLP contract (export_pmt_onnx.py): obs [1,286]. The D2
            # history student (train_blind_student.py --hist K) uses
            # obs [1,286*K]: K frames, oldest first — same frames the
            # trainer stacks, padded by repeating the earliest frame.
            if inputs[0].name != "obs":
                raise ValueError(
                    f"policy ONNX input must be named 'obs', got "
                    f"{inputs[0].name}")
            shape = list(inputs[0].shape)
            k, fut = 0, False
            if len(shape) == 2 and shape[0] == 1 and \
                    isinstance(shape[1], int):
                D = shape[1]
                if D == OBS_DIM:
                    k = 1
                elif (D - FUTURE_DIM) % OBS_DIM == 0:
                    kk = (D - FUTURE_DIM) // OBS_DIM
                    if 1 <= kk <= 10:
                        k, fut = kk, True   # plan-C hist + lookahead
                if k == 0 and D % OBS_DIM == 0:
                    kk = D // OBS_DIM
                    if 2 <= kk <= 10:
                        k = kk             # legacy hist-only
            if k == 0:
                raise ValueError(
                    f"policy ONNX input must be 'obs' [1,{OBS_DIM}], "
                    f"[1,{OBS_DIM}*K], or [1,{OBS_DIM}*K+{FUTURE_DIM}] "
                    f"(K<=10), got {shape}")
            self._input_name = inputs[0].name
            self._teacher = False
            self._hist_k = k
            self._future = fut
            self._obs_ring: list[np.ndarray] = []
        else:
            # transformer contracts: teacher (export_pmt_teacher_onnx.py)
            # or vision (export_pmt_vision_onnx.py) - six named inputs each,
            # fixed shapes (batch dim may be dynamic).
            got = {i.name: tuple(i.shape) for i in inputs}
            if set(got) == set(TEACHER_INPUT_DIMS):
                want, kind = TEACHER_INPUT_DIMS, "teacher"
            elif set(got) == set(VISION_INPUT_DIMS):
                want, kind = VISION_INPUT_DIMS, "vision"
            else:
                raise ValueError(
                    f"transformer ONNX inputs must be teacher "
                    f"{sorted(TEACHER_INPUT_DIMS)} or vision "
                    f"{sorted(VISION_INPUT_DIMS)}, got {sorted(got)}")
            for name, wshape in want.items():
                gshape = got[name]
                if len(gshape) != len(wshape) or tuple(gshape[1:]) != wshape[1:]:
                    raise ValueError(
                        f"{kind} ONNX input {name!r} must have shape "
                        f"{wshape}, got {gshape}")
            self._input_name = None
            self._teacher = kind == "teacher"
            self._vision = kind == "vision"
            if self._vision:
                # Terrain-only raycasts: split geom groups like IsaacLab
                # mesh_prim_paths=["/World/terrain"] - robot bodies group 1,
                # everything else (floor/terrain) group 0. Render/collision
                # unaffected (contype/conaffinity untouched).
                # Visual/render geoms (group >= 2, e.g. Menagerie visual
                # meshes picked by robot_visual.RobotVisuals) keep their
                # group: the raycast masks admit only group 0, so they are
                # excluded either way - overwriting them broke RobotVisuals
                # ("No visual mesh geoms in G1 model" at node startup).
                # Terrain in group 0 (not 1) also keeps the simulated
                # LiDAR raycast mask {0, 2} (lidar.py) working: terrain=1
                # made every LiDAR scan empty and starved GLIM in viz
                # runs (sandbox raycast check: lidar hits 0/50 with
                # terrain=1, 50/50 with terrain=0; vision 50/50 either
                # way with its mask following the terrain group).
                robot_bodies = set(BFS_BODIES)
                for g in range(model.ngeom):
                    if int(model.geom_group[g]) >= 2:
                        continue
                    bname = model.body(model.geom_bodyid[g]).name or ""
                    model.geom_group[g] = 1 if bname in robot_bodies else 0

        self._frame = 0
        self._last_frame = 0
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        self._hist: _TeacherHistory | None = None
        if self._teacher or self._vision:
            if self.clip.get("body_lin_vel_w") is None or \
                    self.clip.get("body_ang_vel_w") is None:
                raise ValueError(
                    "teacher/vision ONNX needs a clip with body_lin_vel_w/"
                    "body_ang_vel_w (the 7-key PMT npz format)")
            self._hist = _TeacherHistory()

        # --- reset pose + reference anchor: clip rigidly anchored to ----
        # the sim spawn pose. G1Simulation placed the robot (stand
        # keyframe; install_mars_scene returns None, so NO pad raise)
        # BEFORE constructing us, at world origin. The clip's absolute
        # coordinates are a different world: walkwin_bfs is a windowed slice whose frame-0 root
        # sits wherever the source walk had reached. Two halves, BOTH required:
        #  (a) qpos: _apply_clip_pose writes anchored root poses (xy/yaw
        #      relative to spawn, z by feet clearance below);
        #  (b) observations: every ref_anchor_pos/quat fed to the policy
        #      is passed through _anchored_ref (same T). Fix (a) alone
        #      (3597167) still collapsed instantly on the laptop rerun:
        #      build_obs compared robot-at-spawn vs absolute clip anchor
        #      -> metres of phantom anchor error -> saturated action.
        # Yaw offset aligns clip heading to spawn heading. dz plants the
        # clip frame-0 stance foot at the spawn pose's foot height
        # (stand pelvis height != walking pelvis height by cm; matching
        # pelvis z sinks/floats the walking pose's feet).
        _pelvis_i = BFS_BODIES.index("pelvis")
        self._clip_root0 = np.asarray(
            self.clip["body_pos_w"][0, _pelvis_i], dtype=np.float64).copy()
        self._spawn_root_pos = np.asarray(
            self.data.qpos[self._base_qpos:self._base_qpos + 3],
            dtype=np.float64).copy()
        _spawn_R = mat_from_quat(np.asarray(
            self.data.qpos[self._base_qpos + 3:self._base_qpos + 7],
            dtype=np.float64))
        _clip0_R = mat_from_quat(np.asarray(
            self.clip["body_quat_w"][0, _pelvis_i], dtype=np.float64))
        self._root_yaw_off = float(
            np.arctan2(_spawn_R[1, 0], _spawn_R[0, 0])
            - np.arctan2(_clip0_R[1, 0], _clip0_R[0, 0]))
        mujoco.mj_forward(model, self.data)
        _feet_spawn = _foot_min_z(model, self.data)
        _terrain_spawn = _terrain_z_below_lowest_foot(model, self.data)
        # FK the raw clip frame-0 pose to measure its stance-foot height
        # (temporary qpos overwrite; _apply_clip_pose below rewrites all
        # of qpos/qvel before anything steps).
        self.data.qpos[self._base_qpos:self._base_qpos + 3] = \
            self._clip_root0
        self.data.qpos[self._base_qpos + 3:self._base_qpos + 7] = \
            self.clip["body_quat_w"][0, _pelvis_i]
        for i in range(ACT_DIM):
            self.data.qpos[int(self._qpos_index[i])] = \
                self.clip["joint_pos"][0, i]
        mujoco.mj_forward(model, self.data)
        _feet_clip = _foot_min_z(model, self.data)
        if _feet_spawn is not None and _feet_clip is not None:
            self._root_dz = float(_feet_spawn - _feet_clip)
            # Terrain-aware spawn: the stand-keyframe feet sit at z~=0,
            # but Mars terrain at the origin is ~9 cm lower, so the
            # feet-level rule spawned the robot airborne (Mars diag
            # t=0 ncon=0 vs flat ncon=5) and it dropped onto the
            # heightfield. Plant the clip stance foot on the terrain
            # instead -- only when terrain deviates >1 cm from the
            # stand foot level, so the proven flat anchor is unchanged.
            if (_terrain_spawn is not None
                    and abs(_terrain_spawn - _feet_spawn) > 0.01):
                self._root_dz = float(_terrain_spawn - _feet_clip)
        else:
            self._root_dz = float(self._spawn_root_pos[2]
                                  - self._clip_root0[2])
        print(f"[pmt] spawn anchor: spawn_root="
              f"{np.round(self._spawn_root_pos, 3).tolist()} clip_root0="
              f"{np.round(self._clip_root0, 3).tolist()} yaw_off="
              f"{np.degrees(self._root_yaw_off):.1f}deg dz="
              f"{self._root_dz:+.3f} (foot_min spawn={_feet_spawn} "
              f"clip0={_feet_clip} terrain_spawn={_terrain_spawn})", flush=True)
        self._apply_clip_pose(0)
        if self._vision:
            # mjlab reset phase: MotionCommand resamples the robot at
            # frame s, then CommandManager.compute(dt=0) increments
            # time_steps to s+1 BEFORE the reset observation is built.
            # The finetuned vision policy therefore always sees command /
            # SONIC / window terms one clip frame ahead of the nominal
            # reset sample. Mirror that here: the robot stays at frame 0
            # (above), but the first vision update uses frame 1. The
            # laptop parity run confirmed the consequence: frame-0 dumps
            # matched proprio/joint slices to ~1e-8 while command/SONIC
            # differed by up to ~2.9 solely from this one-frame offset.
            self._frame = 1 % self.clip["steps"]
        for i, aid in enumerate(self._act_index):
            # Teacher targets are q_ref+action: hold q_ref(0) until the
            # first update(). Vision/flat targets are default+scale*a:
            # hold the stand default (first update overwrites anyway).
            self.data.ctrl[int(aid)] = (
                self.clip["joint_pos"][0, i]
                if self._teacher else self._default[i])
        mujoco.mj_forward(model, self.data)

    @staticmethod
    def _body_id(model: mujoco.MjModel, name: str) -> int:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise ValueError(f"model is missing body {name!r}")
        return bid

    def _apply_clip_pose(self, frame: int) -> None:
        """Set qpos to the clip frame (root from pelvis, joints by name)."""
        # A reset breaks obs continuity: drop any history-student ring so
        # the K-frame stack refills from this pose (matches the trainer's
        # segment boundaries, which are exactly these resets).
        if getattr(self, "_obs_ring", None):
            self._obs_ring.clear()
        qpos = self.data.qpos
        qvel = self.data.qvel
        pelvis = BFS_BODIES.index("pelvis")
        _root_pos, _root_quat = _anchor_root_pose(
            self.clip["body_pos_w"][frame, pelvis],
            self.clip["body_quat_w"][frame, pelvis],
            self._clip_root0, self._spawn_root_pos, self._root_yaw_off,
            dz=getattr(self, "_root_dz", None))
        qpos[self._base_qpos:self._base_qpos + 3] = _root_pos
        qpos[self._base_qpos + 3:self._base_qpos + 7] = _root_quat
        for i in range(ACT_DIM):
            qpos[int(self._qpos_index[i])] = self.clip["joint_pos"][frame, i]
        qvel[:] = 0.0
        # Free-joint qvel layout is NOT [ang, lin]: MuJoCo stores
        # [0:3] = linear velocity of the joint origin in the WORLD frame
        # and [3:6] = angular velocity in the BODY frame (verified
        # empirically on a minimal free body; locomotion.py likewise
        # reads angular velocity from +3:+6). Joint velocities take the
        # clip frame's values (training does the same).
        for i in range(ACT_DIM):
            qvel[int(self._dof_index[i])] = self.clip["joint_vel"][frame, i]
        # Root velocity: training's _reset_robot_state writes the REFERENCE
        # root velocities (body_lin_vel_w / body_ang_vel_w at the reset frame,
        # plus noise) — not zero. Per the layout above: world linear
        # velocity goes straight into qvel[0:3] (after the anchored yaw
        # rotation); angular velocity is rotated world -> body with the
        # just-written root quaternion into qvel[3:6]. (Previously the
        # two were written swapped with R.T applied to both -- decision-5
        # comment was wrong; spawn parity could not see it because the
        # same slots were read back, but physics integrated the swapped
        # vectors from step 1: trajectory compare showed g1 root motion
        # opposite the reference while joints still matched.)
        blv, bav = self.clip.get("body_lin_vel_w"), self.clip.get("body_ang_vel_w")
        if blv is not None and bav is not None:
            R = mat_from_quat(qpos[self._base_qpos + 3:self._base_qpos + 7])
            _lv = np.asarray(blv[frame, pelvis], dtype=np.float64).copy()
            _av = np.asarray(bav[frame, pelvis], dtype=np.float64).copy()
            if self._root_yaw_off:
                # World velocities follow the anchored heading: rotate
                # xy by the yaw offset (R above already includes it, so
                # R.T @ v_rotated == clip-local velocity, as before).
                _c, _s = float(np.cos(self._root_yaw_off)), \
                    float(np.sin(self._root_yaw_off))
                for _v in (_lv, _av):
                    _x, _y = float(_v[0]), float(_v[1])
                    _v[0] = _c * _x - _s * _y
                    _v[1] = _s * _x + _c * _y
            bd = self._base_dof
            qvel[bd:bd + 3] = _lv            # world-frame linear velocity
            qvel[bd + 3:bd + 6] = R.T @ _av  # body-frame angular velocity

    def _anchored_ref(self, frame: int):
        """(pos, quat) of the clip anchor body at `frame`, through the
        spawn rigid transform T (same T as _apply_clip_pose's root).
        This is the ONLY form in which clip anchor poses may enter the
        observation: build_obs's ref_a_pos is robot-relative, so an
        absolute clip anchor reads as a large phantom tracking error
        whenever spawn != clip origin (always, for windowed clips)."""
        i = self._clip_anchor_i
        return _anchor_root_pose(
            self.clip["body_pos_w"][frame, i],
            self.clip["body_quat_w"][frame, i],
            self._clip_root0, self._spawn_root_pos, self._root_yaw_off,
            dz=getattr(self, "_root_dz", None))

    # -- state extraction ---------------------------------------------------

    def _robot_state(self) -> dict:
        data, model = self.data, self.model
        # Refresh derived quantities (xpos/xquat) from the current
        # qpos/qvel before reading body poses: mj_step leaves them lagging
        # one physics substep behind qpos, while mjlab calls sim.forward()
        # once before computing observations. Without this the anchor/body
        # slices are 5 ms stale relative to jp/jv every policy step.
        mujoco.mj_forward(model, data)
        qpos_j = data.qpos[self._qpos_index]
        qvel_j = data.qvel[self._dof_index]
        # MuJoCo free-joint qvel: [0:3] linear velocity in the WORLD frame,
        # [3:6] angular velocity in the BODY frame (see _apply_clip_pose).
        # mjlab's root_link_lin_vel_b = R_root^T @ v_world and
        # root_link_ang_vel_b = body angular velocity, so lin needs the
        # rotation and ang reads directly from +3:+6. (The previous
        # reading swapped the two -- decision-5 comment was wrong.)
        base = self._base_dof
        root_R = mat_from_quat(
            data.qpos[self._base_qpos + 3:self._base_qpos + 7])
        return {
            "robot_joint_pos_rel": qpos_j - self._default,
            "robot_joint_vel": qvel_j,
            "base_ang_vel_b": data.qvel[base + 3:base + 6],
            "base_lin_vel_b": root_R.T @ data.qvel[base:base + 3],
            "robot_anchor_pos": data.xpos[self._anchor_id],
            "robot_anchor_quat": data.xquat[self._anchor_id],
            "robot_body_pos": data.xpos[self._track_ids],
            "robot_body_quat": data.xquat[self._track_ids],
        }

    # -- main entry points --------------------------------------------------

    def _update_teacher(self) -> None:
        """One policy step on the 6-input TransformerActorCritic ONNX."""
        frame = self._frame
        anchor_i = self._clip_anchor_i
        robot = self._robot_state()
        _ref_pos, _ref_quat = self._anchored_ref(frame)
        flat = build_obs(
            ref_joint_pos=self.clip["joint_pos"][frame],
            ref_joint_vel=self.clip["joint_vel"][frame],
            ref_anchor_pos=_ref_pos,
            ref_anchor_quat=_ref_quat,
            prev_action=self._prev_action,
            **robot,
        )
        # Isaac asset.data.projected_gravity_b from the free-joint base quat.
        g = _projected_gravity(
            self.data.qpos[self._base_qpos + 3: self._base_qpos + 7])
        cmd, delta, sonic = _teacher_windows(self.clip, frame, anchor_i)
        self._hist.push({"flat": flat, "g": g, "cmd": cmd,
                         "delta": delta, "sonic": sonic})
        feed = build_teacher_feed(self._hist.frames())
        action = self._session.run(
            [self._session.get_outputs()[0].name], feed)[0].reshape(-1)
        if action.shape != (ACT_DIM,) or not np.isfinite(action).all():
            raise RuntimeError(f"bad policy action: shape {action.shape}")
        # RESIDUAL: q_target = q_ref + action (scale 1.0) — NOT the flat
        # default+scale mapping. See teacher_action_target().
        target = teacher_action_target(self.clip["joint_pos"][frame], action)
        for i, aid in enumerate(self._act_index):
            self.data.ctrl[int(aid)] = target[i]
        self._prev_action = action
        self._last_frame = frame
        self._frame = (frame + 1) % self.clip["steps"]

    def _update_vision(self) -> None:
        """One policy step on the 6-input VisionTransformerActorCritic ONNX."""
        frame = self._frame
        anchor_i = self._clip_anchor_i
        robot = self._robot_state()
        _ref_pos, _ref_quat = self._anchored_ref(frame)
        flat = build_obs(
            ref_joint_pos=self.clip["joint_pos"][frame],
            ref_joint_vel=self.clip["joint_vel"][frame],
            ref_anchor_pos=_ref_pos,
            ref_anchor_quat=_ref_quat,
            prev_action=self._prev_action,
            **robot,
        )
        g = _projected_gravity(
            self.data.qpos[self._base_qpos + 3: self._base_qpos + 7])
        cmd, delta, sonic = _teacher_windows(self.clip, frame, anchor_i)
        if self.vision_source == "glim":
            scan = None
            if self.glim_vision_provider is not None:
                _pos, _yaw = _torso_pos_yaw(self.data, self._anchor_id)
                scan = self.glim_vision_provider(_pos, _yaw)
            if scan is None:
                self._glim_fallback_frames += 1
                if not self._glim_warned:
                    self._glim_warned = True
                    print("[pmt] GLIM vision: no aligned data yet - "
                          "feeding blind scan (fallback frames counted)")
                scan = vision_scan(self.model, self.data, self._anchor_id,
                                   blind=True)
            else:
                scan = np.asarray(scan, dtype=np.float32).reshape(-1)
                if scan.shape != (2 * VISION_RAYS,) or \
                        not np.isfinite(scan).all():
                    raise RuntimeError(
                        f"bad GLIM vision scan shape/finite: {scan.shape}")
        else:
            scan = vision_scan(self.model, self.data, self._anchor_id,
                               blind=self._vision_blind)
        self._hist.push({"flat": flat, "g": g, "cmd": cmd,
                         "delta": delta, "sonic": sonic})
        feed = build_vision_feed(self._hist.frames(), scan)
        action = self._session.run(
            [self._session.get_outputs()[0].name], feed)[0].reshape(-1)
        if action.shape != (ACT_DIM,) or not np.isfinite(action).all():
            raise RuntimeError(f"bad policy action: shape {action.shape}")
        # ABSOLUTE (mjlab finetune env semantics): default + scale*a.
        # NOT the teacher residual mapping -- see vision_action_target.
        target = vision_action_target(self._default, self._scale, action)
        for i, aid in enumerate(self._act_index):
            self.data.ctrl[int(aid)] = target[i]
        self._prev_action = action
        self._last_frame = frame
        self._frame = (frame + 1) % self.clip["steps"]

    def _future_ref(self, frame: int) -> np.ndarray:
        """Next FUTURE_FRAMES reference samples, oldest first:
        joint_pos (BFS) ++ anchor world pos per frame (plan C)."""
        steps = self.clip["steps"]
        out = np.empty(FUTURE_FRAMES * (ACT_DIM + 3), dtype=np.float64)
        for j in range(1, FUTURE_FRAMES + 1):
            idx = (frame + j) % steps
            s = (j - 1) * (ACT_DIM + 3)
            out[s:s + ACT_DIM] = self.clip["joint_pos"][idx]
            # Same spawn transform as the obs anchor (plan-C feed must be
            # in the sim world the robot actually inhabits).
            _p, _q = self._anchored_ref(idx)
            out[s + ACT_DIM:s + ACT_DIM + 3] = _p
        return out

    def update(self) -> None:
        """One policy step: obs from the current frame, action applied."""
        if not np.isfinite(self.data.qpos).all() or \
                not np.isfinite(self.data.qvel).all():
            raise RuntimeError("non-finite qpos/qvel; aborting PMT update")
        if self._teacher:
            self._update_teacher()
            return
        if self._vision:
            self._update_vision()
            return
        frame = self._frame
        anchor_i = self._clip_anchor_i
        robot = self._robot_state()
        _ref_pos, _ref_quat = self._anchored_ref(frame)
        obs = build_obs(
            ref_joint_pos=self.clip["joint_pos"][frame],
            ref_joint_vel=self.clip["joint_vel"][frame],
            ref_anchor_pos=_ref_pos,
            ref_anchor_quat=_ref_quat,
            prev_action=self._prev_action,
            **robot,
        )
        if self._hist_k > 1:
            # D2 history student: ring of the last K frames, oldest first,
            # earliest frame repeats while the ring fills (trainer does the
            # same for the first steps of every reset segment).
            self._obs_ring.append(obs)
            del self._obs_ring[:-self._hist_k]
            feed = stack_obs_history(self._obs_ring, self._hist_k)
        else:
            feed = obs
        if self._future:
            feed = np.concatenate([feed, self._future_ref(frame)])
        action = self._session.run(
            [self._session.get_outputs()[0].name],
            {self._input_name: feed.astype(np.float32).reshape(1, -1)},
        )[0].reshape(-1)
        if action.shape != (ACT_DIM,) or not np.isfinite(action).all():
            raise RuntimeError(f"bad policy action: shape {action.shape}")
        target = self._default + self._scale * action
        for i, aid in enumerate(self._act_index):
            self.data.ctrl[int(aid)] = target[i]
        self._prev_action = action
        self._last_frame = frame
        self._frame = (frame + 1) % self.clip["steps"]

    def tracking_errors(self) -> dict:
        """Sanity metrics vs the last-update reference frame.

        Same definitions as PMT scripts/mjlab_eval_pmt_ckpt.py:
        joint L2 (rad), anchor L2 (m), and root-relative body L2 (m).
        """
        f = self._last_frame
        robot = self._robot_state()
        ref_jp = self.clip["joint_pos"][f]
        q_abs = robot["robot_joint_pos_rel"] + self._default
        joint_err = float(np.linalg.norm(q_abs - ref_jp))
        ref_a, _ref_a_quat = self._anchored_ref(f)
        anchor_err = float(np.linalg.norm(
            robot["robot_anchor_pos"] - ref_a))
        # Reference body cloud re-anchored to the robot root (eval's
        # body_pos_relative_w): robot xy, reference z, robot heading.
        # (ref_b-ref_a is translation invariant, so the absolute cloud
        # stays unanchored and delta_ori uses the RAW clip quat: it maps
        # clip-frame relative vectors onto the robot. ref_a above is the
        # anchored anchor -- used for anchor_err and the z datum only.)
        ref_b = self.clip["body_pos_w"][f, self._clip_track_i]
        delta_pos = robot["robot_anchor_pos"].copy()
        delta_pos[2] = ref_a[2]
        delta_ori = quat_mul(robot["robot_anchor_quat"],
                             quat_inv(self.clip["body_quat_w"][f,
                                                               self._clip_anchor_i]))
        body_rel = (ref_b - ref_a) @ mat_from_quat(delta_ori).T + delta_pos
        body_err = float(np.mean(np.linalg.norm(
            body_rel - robot["robot_body_pos"], axis=-1)))
        return {"joint": joint_err, "anchor": anchor_err, "body": body_err,
                "frame": f, "joint_abs": np.abs(q_abs - ref_jp)}
