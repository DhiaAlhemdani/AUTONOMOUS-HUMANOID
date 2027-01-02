#!/usr/bin/env python3
"""D4b self-rescue: train PMT's perceptive policy in mjlab with OPEN gates.

Why this exists (phase doc, D4/D4b): every public perceptive checkpoint is
structurally blind - distill/ppoft ship alpha=0 AND all-zero residual heads
(the ReZero deadlock vtac.py:252-254 warns about). The paper's own recipe is
"gates alpha=0 while the residual MLPs retain standard initialization".
This wrapper reproduces that recipe in mjlab:

  * obs  = PMT's six-input contract (policy 2060 / proprio 93 /
           proprio_history 10x93 / command_window 21x38 /
           motion_anchor_delta_window 21x3 / vision 374) plus the privileged
           critic group 866 (stock tracking critic + SONIC window 580);
  * sensor = TerrainHeightSensor, torso frame, GridPattern 1.6x1.0 @0.1,
           yaw-aligned, y-major (k = j*17 + i), max_distance 30, terrain
           geoms only (spec_fn regroups terrain -> geom group 1);
           vision term = clip(frame_z - hit_z, +-3) + validity mask,
           miss fill = frame_z - 30 (identical to the g1_sim adapter);
  * network = pmt_vision_models wrappers around VisionTransformerActorCritic
           (exact POLICY_CFG, strict-load gate on the warm start);
  * warm start = ppoft_vision_bigmap_walkdance.pt with the four zero head
           tensors reinitialized to standard Linear init; alpha stays 0.

Runbook (laptop, from ~/PMT):

  # M2/M3 smoke on flat ground first (wiring + gate-movement check, ~2 min):
  G1_PMT_WARM_START=~/PMT/checkpoints/pretrained/ppoft_vision_bigmap_walkdance.pt \
  G1_PMT_VISION_TERRAIN=0 \
  WANDB_MODE=offline ~/mjlab-venv/bin/python \
    ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/mjlab_train_vision.py \
    Mjlab-Tracking-Flat-Unitree-G1 \
    --env.commands.motion.motion-file ~/g1_pmt/walk1_mjlab.npz \
    --env.scene.num-envs 512 --agent.logger tensorboard \
    --agent.experiment-name d4b_vision --agent.run-name smoke \
    --agent.max-iterations 100 --agent.algorithm.entropy-coef 0.001

  # M4 terrain fine-tune (drop G1_PMT_VISION_TERRAIN=0; resume rounds via
  # --agent.resume True --agent.load-run <run> --agent.load-checkpoint ...):

Environment variables:
  G1_PMT_WARM_START   path to the PMT .pt to warm-start (fresh runs only;
                      skipped when agent.resume=True)
  G1_PMT_VISION_TERRAIN  1 (default) = low generator terrain
                      (flat 50% + 8 cm random grid 50%, 16x8 m patches,
                      20 m flat border); 0 = stock plane
  G1_PMT_ROOT         PMT checkout (default ~/PMT)
"""

from __future__ import annotations

import os
import sys

import torch
import tyro

import mjlab
import mjlab.tasks  # noqa: F401  - populates the task registry
import mjlab.scripts.train as train_mod
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.sensor.builtin_sensor import ObjRef
from mjlab.sensor.raycast_sensor import GridPatternCfg
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensorCfg
from mjlab.tasks.registry import list_tasks
from mjlab.tasks.tracking import mdp
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import box_random_grid, flat
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from pmt_vision_models import PmtVisionActor, PmtVisionCritic, warm_start_pmt

SCAN_NAME = "terrain_scan"
ELEV_SCAN_NAME = "elev_scan"


# ---------------------------------------------------------------------------
# Custom observation terms (D4 contract; math mirrors g1_sim/pmt_policy.py)
# ---------------------------------------------------------------------------


def _motion(env, command_name: str):
    return env.command_manager.get_term(command_name)


def pmt_sonic_robot_motion(env, command_name: str = "motion") -> torch.Tensor:
    """SONIC future window -> (B, 580): ref joint_pos/vel at t+0,+5,..,+45,
    clamped to the clip (pmt_policy._teacher_windows, sidx stride 5)."""
    cmd = _motion(env, command_name)
    motion = cmd.motion
    ts = cmd.time_steps
    steps = motion.time_step_total
    sidx = ts[:, None] + torch.arange(10, device=ts.device, dtype=ts.dtype)[None, :] * 5
    sidx = sidx.clamp(0, steps - 1)  # (B, 10)
    jp = motion.joint_pos[sidx]  # (B, 10, 29)
    jv = motion.joint_vel[sidx]
    return torch.cat([jp, jv], dim=-1).reshape(ts.shape[0], 580)


def _mat_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrix from wxyz quaternions; (...,4) -> (...,3,3).
    Verbatim expansion of pmt_policy.mat_from_quat."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    m = torch.empty(q.shape[:-1] + (3, 3), dtype=q.dtype, device=q.device)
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


def _clip_window(cmd, half_window: int, stride: int):
    """Centered clip window indices (B, L), clamped; plus anchor-frame
    quantities for the current anchor body. L = 2*half_window+1."""
    motion = cmd.motion
    ts = cmd.time_steps
    steps = motion.time_step_total
    k = torch.arange(
        -half_window, half_window + 1, device=ts.device, dtype=ts.dtype
    ) * stride
    idx = (ts[:, None] + k[None, :]).clamp(0, steps - 1)  # (B, L)
    a = cmd.motion_anchor_body_index
    return (
        idx,
        motion.body_quat_w[:, a],   # (T, 4)
        motion.body_lin_vel_w[:, a],  # (T, 3)
        motion.body_ang_vel_w[:, a],
        motion.body_pos_w[:, a],    # (T, 3)
        motion.joint_pos,           # (T, 29)
    )


def pmt_command_window(
    env, command_name: str = "motion", half_window: int = 10, stride: int = 1
) -> torch.Tensor:
    """Reference command window -> (B, 21, 38) = [v_ref3, w_ref3, g_ref3,
    q_ref29], each frame expressed in THAT frame's anchor frame
    (pmt_policy._teacher_windows cmd branch, verbatim)."""
    cmd = _motion(env, command_name)
    idx, aq, vw, ww, _pw, jp_all = _clip_window(cmd, half_window, stride)
    rmat = _mat_from_quat(aq[idx])  # (B, L, 3, 3)
    v_w = vw[idx]
    w_w = ww[idx]
    # Row-vector form: out[b,i,k] = sum_j v[b,i,j] * R[b,i,k,j]  (v @ R).
    v_b = torch.einsum("bij,bikj->bik", v_w, rmat)
    w_b = torch.einsum("bij,bikj->bik", w_w, rmat)
    g_w = torch.zeros_like(v_w)
    g_w[..., 2] = -1.0
    g_b = torch.einsum("bij,bikj->bik", g_w, rmat)
    out = torch.cat([v_b, w_b, g_b, jp_all[idx]], dim=-1)
    expected = 2 * half_window + 1
    assert out.shape[1] == expected and out.shape[2] == 38, out.shape
    return out


def pmt_anchor_delta_window(
    env, command_name: str = "motion", half_window: int = 10, stride: int = 1
) -> torch.Tensor:
    """Anchor delta window -> (B, 21, 3): R_center^T (p_k - p_center),
    center = current frame (pmt_policy._teacher_windows delta branch)."""
    cmd = _motion(env, command_name)
    idx, aq, _vw, _ww, pw, _jp = _clip_window(cmd, half_window, stride)
    pos = pw[idx]  # (B, L, 3)
    rmat = _mat_from_quat(aq[idx])  # (B, L, 3, 3)
    c = half_window
    delta = torch.matmul(pos - pos[:, c : c + 1, :], rmat[:, c])
    assert delta.shape[1] == 2 * half_window + 1 and delta.shape[2] == 3, delta.shape
    return delta


def pmt_proprio(env) -> torch.Tensor:
    """Current proprio -> (B, 93) = [projected_gravity3, base_ang_vel3,
    joint_pos_rel29, joint_vel_rel29, last_action29] (export contract)."""
    return torch.cat(
        [
            mdp.projected_gravity(env),
            mdp.base_ang_vel(env),
            mdp.joint_pos_rel(env),
            mdp.joint_vel_rel(env),
            mdp.last_action(env),
        ],
        dim=-1,
    )


def pmt_vision(env, sensor_name: str = SCAN_NAME) -> torch.Tensor:
    """Height-map vision -> (B, 2N) = [rel_heightsN, validity_maskN].

    rel = clip(frame_z - hit_z, -3, 3) on hit, fill frame_z - max_distance
    (= torso_z - 30) on miss, mask = hit within max_distance. Grid order is
    the sensor's y-major flatten (k = j*nx + i) - the D4 feed contract.
    Default scan: N=187 (17x11) -> 374, the PMT checkpoint contract.
    Enlarged scans (G1_PMT_SCAN_SIZE_*) change N: PMT's ViTAC vision
    reshape in ~/PMT must derive spatial dims from the tensor (verify
    before use; see phase doc 2027-01-01 elevation audit).
    """
    sensor = env.scene[sensor_name]
    data = sensor.data
    h = data.heights.squeeze(1)  # (B, 1, N) -> (B, N), reduction="none"
    dist = data.distances  # (B, N), -1 on miss
    frame_z = data.frame_pos_w[:, 0, 2]  # (B,)
    mask = (dist >= 0).to(h.dtype)
    fill = (frame_z - sensor.cfg.max_distance).unsqueeze(-1)
    rel = torch.where(mask > 0, h, fill).clamp(-3.0, 3.0)
    # Forward window shift (G1_PMT_SCAN_OFFSET_X): the pinned mjlab's
    # GridPatternCfg has no offset field, so shift the (ny, nx) grid
    # (y-major flatten k = j*nx + i; x = last dim) here instead.
    # Shifted-in cells take miss semantics (rel = clamped fill, mask 0).
    # Offset snapped to whole cells; default 0 = exact old behavior.
    _sx, _sy, _sres, _ox = _scan_window_spec()
    _k = int(round(_ox / _sres)) if _ox else 0
    if _k:
        _nx = int(round(_sx / _sres)) + 1
        _ny = int(round(_sy / _sres)) + 1
        if rel.shape[1] != _nx * _ny:
            raise RuntimeError(
                f"[scan] spec {_nx}x{_ny}={_nx * _ny} != sensor N={rel.shape[1]}"
            )
        _B = rel.shape[0]
        _rg = rel.view(_B, _ny, _nx)
        _mg = mask.view(_B, _ny, _nx)
        _a = min(abs(_k), _nx)
        _fill = fill.clamp(-3.0, 3.0).view(_B, 1, 1)
        if _k > 0:
            _rg = torch.cat([_rg[..., _a:], _fill.expand(_B, _ny, _a)], dim=-1)
            _mg = torch.cat(
                [_mg[..., _a:], _mg.new_zeros(_B, _ny, _a)], dim=-1
            )
        else:
            _rg = torch.cat(
                [_fill.expand(_B, _ny, _a), _rg[..., : _nx - _a]], dim=-1
            )
            _mg = torch.cat(
                [_mg.new_zeros(_B, _ny, _a), _mg[..., : _nx - _a]], dim=-1
            )
        rel = _rg.reshape(_B, -1)
        mask = _mg.reshape(_B, -1)
    out = torch.cat([rel, mask], dim=-1)
    assert out.shape[1] % 2 == 0, out.shape
    return out


def _yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def pmt_vision_elevmap(env, sensor_name: str = ELEV_SCAN_NAME) -> torch.Tensor:
    """Persistent robot-centric elevation map -> policy vision window.

    The Layer-0/D4-required input (roadmap: "local elevation map
    centered on the robot"; WBC plan D4: "torso-centered elevation
    grid"): hits from the wide accumulator scan are integrated into a
    torso-yaw-frame grid (G1_PMT_ELEVMAP_SIZE m @ G1_PMT_ELEVMAP_RES),
    ego-motion-compensated every step (rotate+shift warp), cleared on
    episode reset, and the PMT-contract policy window (scan spec:
    size/offset/res env vars) is sampled from the accumulated grid.
    Output = (B, 2N) [rel_heights, validity] with the same semantics as
    pmt_vision (rel = torso_frame_z - hit_z clipped +-3; unknown cells
    fill frame_z-30 + mask 0). Cells keep their last observed height
    until re-observed or reset — memory the per-step scan lacks.
    """
    _size = float(os.environ.get("G1_PMT_ELEVMAP_SIZE", "4.0"))
    _res = float(os.environ.get("G1_PMT_ELEVMAP_RES", "0.1"))
    _n = int(round(_size / _res)) + 1
    _sent = -1000.0
    es = env.scene[sensor_name]
    edata = es.data
    frame_pos = edata.frame_pos_w[:, 0, :]  # (B,3) torso world pos
    frame_z = frame_pos[:, 2]
    B = frame_pos.shape[0]
    device = frame_pos.device
    st = getattr(env, "_pmt_elev_state", None)
    if st is None or st["grid"].shape != (B, _n, _n):
        st = {
            "grid": torch.full((B, _n, _n), _sent, device=device),
            "pos": frame_pos.detach().clone(),
            "yaw": torch.zeros(B, device=device),
            "printed": False,
        }
        env._pmt_elev_state = st
    grid = st["grid"]
    # Torso yaw (fallback: root yaw) for the ego-motion warp.
    try:
        robot = env.scene["robot"]
        _tidx = robot.body_names.index("torso_link")
        torso_quat = robot.data.body_link_quat_w[:, _tidx]
    except Exception:
        torso_quat = robot.data.root_link_quat_w
    yaw = _yaw_from_quat_wxyz(torso_quat)
    if not st["printed"]:
        st["yaw"] = yaw.detach().clone()
        st["printed"] = True
    # Warp previous grid into the current torso frame:
    # p_prev = R(dyaw) p_cur + R(yaw_prev)^T (pos_cur - pos_prev).
    dyaw = torch.atan2(
        torch.sin(yaw - st["yaw"]), torch.cos(yaw - st["yaw"])
    )
    dpos = frame_pos[:, :2] - st["pos"][:, :2]
    cp, sp = torch.cos(st["yaw"]), torch.sin(st["yaw"])
    tx = cp * dpos[:, 0] + sp * dpos[:, 1]
    ty = -sp * dpos[:, 0] + cp * dpos[:, 1]
    cd, sd = torch.cos(dyaw), torch.sin(dyaw)
    theta = torch.zeros(B, 2, 3, device=device)
    theta[:, 0, 0] = cd
    theta[:, 0, 1] = -sd
    theta[:, 0, 2] = tx / (_size / 2.0)
    theta[:, 1, 0] = sd
    theta[:, 1, 1] = cd
    theta[:, 1, 2] = ty / (_size / 2.0)
    grid = torch.nn.functional.grid_sample(
        grid.unsqueeze(1),
        torch.nn.functional.affine_grid(
            theta, size=(B, 1, _n, _n), align_corners=True
        ),
        mode="nearest",
        padding_mode="constant",
        align_corners=True,
        padding_value=_sent,
    ).squeeze(1)
    # Clear reset envs (episode_length_buf is zeroed by _reset_idx).
    _ep_buf = getattr(env, "episode_length_buf", None)
    if _ep_buf is not None:
        grid[_ep_buf == 0] = _sent
    # Splat accumulator hits: pattern points are already in the grid
    # (torso-yaw) frame; hit_z = frame_z - rel_height.
    eh = edata.heights.squeeze(1)
    edist = edata.distances
    _ssize = float(os.environ.get("G1_PMT_ELEVMAP_SCAN_SIZE", "4.0"))
    _sres = float(os.environ.get("G1_PMT_ELEVMAP_SCAN_RES", "0.2"))
    _xs = torch.arange(
        -_ssize / 2.0, _ssize / 2.0 + _sres * 0.5, _sres, device=device
    )
    _gx, _gy = torch.meshgrid(_xs, _xs, indexing="xy")
    _px = _gx.flatten()
    _py = _gy.flatten()
    if _px.numel() != eh.shape[1]:
        raise RuntimeError(
            f"[elevmap] pattern points {_px.numel()} != sensor rays "
            f"{eh.shape[1]} (G1_PMT_ELEVMAP_SCAN_* mismatch vs sensor?)"
        )
    _hit_z = frame_z.unsqueeze(1) - eh
    _valid = edist >= 0
    _ix = torch.round((_px + _size / 2.0) / _res).long()
    _iy = torch.round((_py + _size / 2.0) / _res).long()
    _inb = (_ix >= 0) & (_ix < _n) & (_iy >= 0) & (_iy < _n)
    _bidx = torch.arange(B, device=device).unsqueeze(1).expand_as(eh)
    _m = _valid & _inb.unsqueeze(0)
    grid[_bidx[_m], _iy.unsqueeze(0).expand_as(eh)[_m], _ix.unsqueeze(0).expand_as(eh)[_m]] = _hit_z[_m]
    st["grid"] = grid
    st["pos"] = frame_pos.detach().clone()
    st["yaw"] = yaw.detach().clone()
    # Sample the policy window from the accumulated grid.
    _sx, _sy, _wres, _ox = _scan_window_spec()
    _wx = torch.arange(
        -_sx / 2.0, _sx / 2.0 + _wres * 0.5, _wres, device=device
    ) + _ox
    _wy = torch.arange(
        -_sy / 2.0, _sy / 2.0 + _wres * 0.5, _wres, device=device
    )
    _mx, _my = torch.meshgrid(_wx, _wy, indexing="xy")
    _oxp = _mx.flatten()
    _oyp = _my.flatten()
    _ix2 = torch.round((_oxp + _size / 2.0) / _res).long().clamp(0, _n - 1)
    _iy2 = torch.round((_oyp + _size / 2.0) / _res).long().clamp(0, _n - 1)
    _flat_idx = (_iy2 * _n + _ix2).unsqueeze(0).expand(B, -1)
    _sampled = grid.reshape(B, -1).gather(1, _flat_idx)
    _inb2 = (
        (_oxp >= -_size / 2.0) & (_oxp <= _size / 2.0)
        & (_oyp >= -_size / 2.0) & (_oyp <= _size / 2.0)
    ).unsqueeze(0)
    _known = (_sampled > _sent / 2.0) & _inb2
    if not st.get("printed_stats", False):
        st["printed_stats"] = True
        print(
            f"[elevmap] grid {_size}m@{_res}m ({_n}x{_n}), window "
            f"{_oxp.numel()} cells, known fraction "
            f"{_known.float().mean().item():.3f} (first call)"
        )
    _rel = (frame_z.unsqueeze(1) - _sampled).clamp(-3.0, 3.0)
    _fill = (frame_z - 30.0).unsqueeze(1).expand_as(_rel)
    _rel = torch.where(_known, _rel, _fill)
    return torch.cat([_rel, _known.to(_rel.dtype)], dim=-1)


# ---------------------------------------------------------------------------
# Observation groups (PMT six-input contract + privileged critic 866)
# ---------------------------------------------------------------------------


def _term(func, params: dict | None = None, history_length: int = 0):
    return ObservationTermCfg(
        func=func, params=params or {}, history_length=history_length
    )


def make_pmt_observations() -> dict:
    # Policy 2060 = cmd580 + sonic580 + ang30 + jp290 + jv290 + act290;
    # per-term history, term-major concat = build_vision_feed part order.
    policy_terms = {
        "command": _term(
            mdp.generated_commands, {"command_name": "motion"}, history_length=10
        ),
        "robot_motion": _term(pmt_sonic_robot_motion, {"command_name": "motion"}),
        "base_ang_vel": _term(mdp.base_ang_vel, history_length=10),
        "joint_pos": _term(mdp.joint_pos_rel, history_length=10),
        "joint_vel": _term(mdp.joint_vel_rel, history_length=10),
        "actions": _term(mdp.last_action, history_length=10),
    }
    # Critic 866 = PMT CriticCfg order (stepping_stone.py): the stock
    # tracking critic (286) + SONIC window (580).
    critic_terms = {
        "command": _term(mdp.generated_commands, {"command_name": "motion"}),
        "robot_motion": _term(pmt_sonic_robot_motion, {"command_name": "motion"}),
        "motion_anchor_pos_b": _term(
            mdp.motion_anchor_pos_b, {"command_name": "motion"}
        ),
        "motion_anchor_ori_b": _term(
            mdp.motion_anchor_ori_b, {"command_name": "motion"}
        ),
        "body_pos": _term(mdp.robot_body_pos_b, {"command_name": "motion"}),
        "body_ori": _term(mdp.robot_body_ori_b, {"command_name": "motion"}),
        "base_lin_vel": _term(mdp.base_lin_vel),
        "base_ang_vel": _term(mdp.base_ang_vel),
        "joint_pos": _term(mdp.joint_pos_rel),
        "joint_vel": _term(mdp.joint_vel_rel),
        "actions": _term(mdp.last_action),
    }
    return {
        "policy": ObservationGroupCfg(
            terms=policy_terms, concatenate_terms=True, enable_corruption=False
        ),
        "proprio": ObservationGroupCfg(
            terms={"proprio": _term(pmt_proprio)},
            concatenate_terms=True,
            enable_corruption=False,
        ),
        # Group-level history -> (B, 10, 93) oldest-first; even if flattened,
        # _get_concat_seq reshapes (B, 930) -> (B, 10, 93) time-major, which
        # is exactly the contract order.
        "proprio_history": ObservationGroupCfg(
            terms={"proprio": _term(pmt_proprio)},
            concatenate_terms=True,
            enable_corruption=False,
            history_length=10,
            flatten_history_dim=False,
        ),
        "command_window": ObservationGroupCfg(
            terms={"command_window": _term(pmt_command_window)},
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "motion_anchor_delta_window": ObservationGroupCfg(
            terms={"motion_anchor_delta_window": _term(pmt_anchor_delta_window)},
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "vision": ObservationGroupCfg(
            terms={
                "vision": _term(
                    pmt_vision_elevmap
                    if os.environ.get("G1_PMT_VISION_SOURCE", "scan") == "elevmap"
                    else pmt_vision
                )
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms, concatenate_terms=True, enable_corruption=False
        ),
    }


# ---------------------------------------------------------------------------
# Scene: terrain-only geom groups + scan sensor + optional generator terrain
# ---------------------------------------------------------------------------


def apply_sim_contact_budget(env_cfg) -> None:
    """Raise the contact-constraint budget (stock tracking njmax=250
    overflows on box-grid terrain — feet on box edges/corners exceed
    ~270 constraints and mujoco_warp drops them, printed as repeated
    'nefc overflow' warnings). G1_PMT_NJMAX overrides (default 1024).
    Guarded: prints a warning instead of crashing if the pinned
    mjlab's env cfg has no sim.njmax field."""
    _njmax = int(os.environ.get("G1_PMT_NJMAX", "1024"))
    _sim = getattr(env_cfg, "sim", None)
    if _sim is not None and hasattr(_sim, "njmax"):
        print(f"[sim] njmax {getattr(_sim, 'njmax')} -> {_njmax}")
        _sim.njmax = _njmax
    else:
        print("[sim] WARNING: env cfg has no sim.njmax field; "
              "contact budget unchanged (watch for nefc overflow)")


def regroup_terrain_geoms(spec) -> None:
    """Put every geom under body 'terrain' (plane or generator) into geom
    group 1; robot geoms keep their groups. The scan sensor includes only
    group 1, which reproduces the adapter's robot=0 / terrain=1 split."""

    def walk(body, under_terrain: bool) -> None:
        under = under_terrain or body.name == "terrain"
        if under:
            for geom in body.geoms:
                geom.group = 1
        for child in body.bodies:
            walk(child, under)

    walk(spec.worldbody, False)


def _scan_window_spec() -> tuple[float, float, float, float]:
    """Policy vision-window geometry (size_x, size_y, res, offset_x).

    Defaults = PMT D4 contract exactly: 1.6x1.0 m @0.1 m, torso-centered
    -> 17x11 = 187 rays -> vision 374. G1_PMT_SCAN_OFFSET_X shifts the
    window forward (contract-safe: same ray count). G1_PMT_SCAN_SIZE_X/Y
    + G1_PMT_SCAN_RES enlarge it (vision dim changes; PMT reshape check
    required). Shared by the scan sensor and the elevmap output window.
    """
    return (
        float(os.environ.get("G1_PMT_SCAN_SIZE_X", "1.6")),
        float(os.environ.get("G1_PMT_SCAN_SIZE_Y", "1.0")),
        float(os.environ.get("G1_PMT_SCAN_RES", "0.1")),
        float(os.environ.get("G1_PMT_SCAN_OFFSET_X", "0.0")),
    )


def make_scan_sensor() -> TerrainHeightSensorCfg:
    _sx, _sy, _res, _ox = _scan_window_spec()
    print(
        f"[scan] size=({_sx},{_sy}) res={_res} offset_x={_ox} "
        "(torso frame, yaw-aligned; offset applied in pmt_vision - "
        "pinned mjlab GridPatternCfg has no offset field)"
    )
    return TerrainHeightSensorCfg(
        name=SCAN_NAME,
        frame=ObjRef(type="body", name="torso_link", entity="robot"),
        pattern=GridPatternCfg(size=(_sx, _sy), resolution=_res),
        ray_alignment="yaw",
        max_distance=30.0,
        exclude_parent_body=True,
        # Terrain-only via regroup_terrain_geoms(): the scene spec_fn moves
        # every geom under body 'terrain' (plane or generator) to group 1 at
        # build time; robot geoms keep 2/3. (1,) therefore selects terrain
        # ONLY. Do NOT "fix" this to (0,): post-regroup group 0 holds a few
        # robot geoms (bare foot capsules), so (0,) drops terrain from the
        # BVH and segfaults mujoco_warp's render context. Verified by
        # vision@t0 diag: (1,)+regroup -> mean~0.8, mask 1 (ground hits).
        include_geom_groups=(1,),
        reduction="none",
    )


def make_elev_scan_sensor() -> TerrainHeightSensorCfg:
    """Wide raycast used ONLY to feed the accumulated elevation map
    (G1_PMT_VISION_SOURCE=elevmap; see pmt_vision_elevmap). Larger and
    coarser than the policy window: the map integrates these hits over
    time in a robot-centric grid, so per-step ray density can be low.
    """
    _size = float(os.environ.get("G1_PMT_ELEVMAP_SCAN_SIZE", "4.0"))
    _res = float(os.environ.get("G1_PMT_ELEVMAP_SCAN_RES", "0.2"))
    print(f"[elevmap] accumulator scan size={_size}m res={_res} (torso yaw frame)")
    return TerrainHeightSensorCfg(
        name=ELEV_SCAN_NAME,
        frame=ObjRef(type="body", name="torso_link", entity="robot"),
        pattern=GridPatternCfg(size=(_size, _size), resolution=_res),
        ray_alignment="yaw",
        max_distance=30.0,
        exclude_parent_body=True,
        include_geom_groups=(1,),
        reduction="none",
    )


def add_elevmap_sensor(env_cfg) -> None:
    """Add the accumulator scan sensor when elevmap vision is selected."""
    if os.environ.get("G1_PMT_VISION_SOURCE", "scan") == "elevmap":
        env_cfg.scene.sensors = tuple(env_cfg.scene.sensors) + (
            make_elev_scan_sensor(),
        )


def make_low_terrain() -> TerrainEntityCfg:
    """Generator terrain: flat + random grid (+ optional high band).

    Defaults reproduce the stock low terrain exactly (16 m patches,
    3x2 grid, flat 50% + grid 50%, heights in [0, G1_PMT_TERRAIN_GRID_MAX]
    with cap default 0.08 m). Env overrides (all optional):
      G1_PMT_TERRAIN_GRID_MIN      main-grid lower height bound (0.0)
      G1_PMT_TERRAIN_FLAT_PROP     flat proportion (0.5)
      G1_PMT_TERRAIN_GRID_PROP     main-grid proportion (0.5)
      G1_PMT_TERRAIN_GRIDHI_PROP   high-band grid proportion (0.0 = off)
      G1_PMT_TERRAIN_GRIDHI_MIN/MAX  high-band height bounds
                                     (defaults: main cap / main cap)
      G1_PMT_TERRAIN_PATCH_SIZE    square patch size in m (16.0)
      G1_PMT_TERRAIN_ROWS/COLS     patch grid (3x2)
      G1_PMT_TERRAIN_SEED          generator seed (unset = fresh random
                                   layout per run; set for paired-policy
                                   evals on an identical layout)
    Proportions are normalized by the generator. Per-patch difficulty
    interpolates each band's bound within its range; cell heights
    sample U[-bound, bound]. Shared by trainer/eval/render — training
    may widen rows/cols/patch-size for layout diversity while eval
    keeps the standard benchmark spec by simply not setting them.
    """
    def _f(name: str, default: float) -> float:
        return float(os.environ.get(name, str(default)))

    _grid_min = _f("G1_PMT_TERRAIN_GRID_MIN", 0.0)
    _grid_max = _f("G1_PMT_TERRAIN_GRID_MAX", 0.08)
    _flat_prop = _f("G1_PMT_TERRAIN_FLAT_PROP", 0.5)
    _grid_prop = _f("G1_PMT_TERRAIN_GRID_PROP", 0.5)
    _hi_prop = _f("G1_PMT_TERRAIN_GRIDHI_PROP", 0.0)
    _hi_min = _f("G1_PMT_TERRAIN_GRIDHI_MIN", _grid_max)
    _hi_max = _f("G1_PMT_TERRAIN_GRIDHI_MAX", _grid_max)
    _patch = _f("G1_PMT_TERRAIN_PATCH_SIZE", 16.0)
    _rows = int(float(os.environ.get("G1_PMT_TERRAIN_ROWS", "3")))
    _cols = int(float(os.environ.get("G1_PMT_TERRAIN_COLS", "2")))
    _seed_raw = os.environ.get("G1_PMT_TERRAIN_SEED", "").strip()
    _seed = int(_seed_raw) if _seed_raw else None
    _subs = {
        "flat": flat(proportion=_flat_prop),
        "grid": box_random_grid(
            proportion=_grid_prop, grid_height_range=(_grid_min, _grid_max)
        ),
    }
    if _hi_prop > 0.0:
        _subs["grid_hi"] = box_random_grid(
            proportion=_hi_prop, grid_height_range=(_hi_min, _hi_max)
        )
    _spec = (
        f"[terrain] patch={_patch}m rows={_rows} cols={_cols} seed={_seed} "
        f"flat={_flat_prop} grid=[{_grid_min},{_grid_max}]x{_grid_prop}"
    )
    if _hi_prop > 0.0:
        _spec += f" grid_hi=[{_hi_min},{_hi_max}]x{_hi_prop}"
    print(_spec)
    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=(_patch, _patch),  # box_random_grid requires square patches
            border_width=2.0,
            num_rows=_rows,
            num_cols=_cols,
            curriculum=False,
            add_lights=True,
            seed=_seed,
            sub_terrains=_subs,
        ),
    )


# ---------------------------------------------------------------------------
# D2 reward + eval-matched sampling (proven; unchanged semantics)
# ---------------------------------------------------------------------------


def motion_joint_position_error_exp(
    env, command_name: str, std: float
) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    error = torch.sum(
        torch.square(command.joint_pos - command.robot_joint_pos), dim=-1
    )
    return torch.exp(-error / std**2)


def motion_global_anchor_lin_vel_error_exp(
    env, command_name: str, std: float
) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    error = torch.sum(
        torch.square(command.anchor_lin_vel_w - command.robot_anchor_lin_vel_w),
        dim=-1,
    )
    return torch.exp(-error / std**2)


def motion_global_anchor_pos_huber(env, command_name: str) -> torch.Tensor:
    # Pseudo-Huber penalty on global anchor POSITION error: gradient
    # stays O(1) at large error (unlike exp kernels, dead beyond ~2 m),
    # so a robot behind the reference path keeps pull to catch up
    # instead of settling into the marching-in-place optimum.
    # Returns a NEGATIVE reward; weight set by caller.
    command = env.command_manager.get_term(command_name)
    error = torch.sum(
        torch.square(command.anchor_pos_w - command.robot_anchor_pos_w),
        dim=-1,
    )
    return -torch.sqrt(1.0 + error)


def motion_global_anchor_ori_huber(env, command_name: str) -> torch.Tensor:
    # Pseudo-Huber penalty on global anchor ORIENTATION error: exp
    # kernels give ~zero gradient as yaw error approaches pi
    # (exp(-pi^2/1.0) ~ 5e-5), so after a missed 180-degree reversal
    # there is no pull to recover heading (ghost_longa: yaw err
    # saturates >1.6 rad, vel-direction cos -> -0.26; tight sigma0.4
    # made it worse, cos -0.01). -sqrt(1+err^2) keeps an O(1) pull
    # at any heading error. Returns a NEGATIVE reward.
    from mjlab.utils.lab_api.math import quat_error_magnitude

    command = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(
        command.anchor_quat_w, command.robot_anchor_quat_w
    )
    return -torch.sqrt(1.0 + error**2)


def motion_global_anchor_ang_vel_error_exp(
    env, command_name: str, std: float
) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    error = torch.sum(
        torch.square(command.anchor_ang_vel_w - command.robot_anchor_ang_vel_w),
        dim=-1,
    )
    return torch.exp(-error / std**2)


# ---------------------------------------------------------------------------
# Runner: warm start on fresh runs (mjlab's stock load handles our saves)
# ---------------------------------------------------------------------------


def _freeze_core_for_graft(runner) -> None:
    """Graft mode (G1_PMT_FREEZE_CORE=1): freeze the trained proprio core
    of a resumed checkpoint; train ONLY the vision/residual/gate params
    (actor) + the whole critic. Used to graft a perceptive residual onto
    a proven flat tracker (e.g. style_s2_i_anchorpos with gate alphas
    pre-set small by graft_gate_alpha.py) instead of training the gated
    architecture from scratch. Trainable tokens overridable via
    G1_PMT_FREEZE_TRAINABLE (comma-separated substrings matched on the
    full parameter name). Every decision is printed at startup - verify
    the vision encoder params landed on the intended side before
    letting the run proceed."""
    tokens = [
        t.strip()
        for t in os.environ.get(
            "G1_PMT_FREEZE_TRAINABLE",
            "residual_policy,intent_modulator,_gate.,critic",
        ).split(",")
        if t.strip()
    ]
    modules: list[tuple[str, object]] = [("actor", runner.alg.get_policy())]
    get_critic = getattr(runner.alg, "get_critic", None)
    if callable(get_critic):
        try:
            critic = get_critic()
        except Exception:
            critic = None
        if critic is not None and critic is not modules[0][1]:
            modules.append(("critic", critic))
    n_train = n_frozen = 0
    trainable_names: list[str] = []
    for prefix, mod in modules:
        for name, p in mod.named_parameters():
            full = f"{prefix}.{name}"
            trainable = prefix == "critic" or any(t in full for t in tokens)
            p.requires_grad_(trainable)
            if trainable:
                n_train += 1
                trainable_names.append(full)
            else:
                n_frozen += 1
    print(
        f"[freeze-core] tokens={tokens} trainable={n_train} "
        f"frozen={n_frozen}; trainable params:"
    )
    for n in trainable_names:
        print(f"[freeze-core]   TRAIN {n}")
    if n_train == 0:
        raise RuntimeError(
            "[freeze-core] zero trainable params - token rule matched "
            "nothing; set G1_PMT_FREEZE_TRAINABLE from the module "
            "parameter names (see introspect_vision_ckpt.py)"
        )
    # map_cnn step scaling (G1_PMT_MAPCNN_STEP_SCALE, default 1.0 = off):
    # shrink the actor heightmap-CNN's per-step displacement WITHOUT
    # touching the proven residual/critic dynamics. Two naive mechanisms
    # fail silently under the pinned rsl_rl 5.5.2 + Adam stack (verified
    # in ppo.py): param-group LR splits are overwritten every minibatch
    # by the adaptive schedule (sets ALL groups to self.learning_rate),
    # and grad scaling is a no-op because Adam normalizes it away.
    # Snapshot -> step -> interpolate is exactly LR scaling under Adam
    # and survives both. Only the CNN (4 tensors) is scaled; the rest of
    # map_transformer stays frozen unless its token is listed.
    _step_scale = float(os.environ.get("G1_PMT_MAPCNN_STEP_SCALE", "1.0"))
    if _step_scale != 1.0:
        _seen: set[int] = set()
        _map_params = []
        for _n, _p in modules[0][1].named_parameters():
            if "map_cnn" in _n and _p.requires_grad and id(_p) not in _seen:
                _seen.add(id(_p))
                _map_params.append(_p)
        if not _map_params:
            raise RuntimeError(
                "[freeze-core] G1_PMT_MAPCNN_STEP_SCALE set but no "
                "trainable actor map_cnn params matched; add 'map_cnn' "
                "to G1_PMT_FREEZE_TRAINABLE"
            )
        _opt = runner.alg.optimizer
        _orig_step = _opt.step

        def _scaled_step(
            *args, _orig=_orig_step, _params=_map_params, _s=_step_scale, **kwargs
        ):
            _saved = [p.data.clone() for p in _params]
            _out = _orig(*args, **kwargs)
            with torch.no_grad():
                for _p, _before in zip(_params, _saved):
                    _p.data.sub_(_before).mul_(_s).add_(_before)
            return _out

        _opt.step = _scaled_step
        print(
            f"[freeze-core] map_cnn step scale={_step_scale} on "
            f"{len(_map_params)} actor params (snapshot->step->"
            "interpolate; Adam-safe LR scaling)"
        )


def _apply_exclude_freeze(runner, tokens: list[str]) -> None:
    """Force-freeze actor/critic params whose full name contains any
    token, independent of G1_PMT_FREEZE_CORE (runs after it; wins on
    overlap). Blind-teacher use (G1_PMT_FREEZE_EXCLUDE=_gate.,map_cnn,
    map_transformer,residual_policy,intent_modulator): gates set to
    alpha=0 by graft_gate_alpha.py would otherwise drift open under
    PPO (d tanh(alpha)/dalpha = 1 at 0, gradient = upstream x branch
    output), silently re-activating the vision pathway. Frozen list
    is printed for startup verification."""
    modules: list[tuple[str, object]] = [("actor", runner.alg.get_policy())]
    get_critic = getattr(runner.alg, "get_critic", None)
    if callable(get_critic):
        try:
            critic = get_critic()
        except Exception:
            critic = None
        if critic is not None and critic is not modules[0][1]:
            modules.append(("critic", critic))
    frozen: list[str] = []
    for prefix, mod in modules:
        for name, p in mod.named_parameters():
            full = f"{prefix}.{name}"
            if any(tok in full for tok in tokens):
                p.requires_grad_(False)
                frozen.append(full)
    print(f"[freeze-exclude] tokens={tokens} frozen={len(frozen)} params:")
    for n in frozen:
        print(f"[freeze-exclude]   FREEZE {n}")
    if not frozen:
        raise RuntimeError(
            "[freeze-exclude] zero params matched tokens="
            f"{tokens}; check module names (introspect_vision_ckpt.py)"
        )


def apply_force_origin(env_raw, device) -> bool:
    """Pin every env origin to G1_PMT_FORCE_ORIGIN (TCRS alignment).

    Writes via BOTH the terrain entity tensor and scene.env_origins
    (on some mjlab versions scene.env_origins is a copy-view and a
    slice write silently no-ops — cf. render center-env), then
    READBACK-verifies and fails loud on mismatch: a misaligned
    terrain-conformal reference must never train/render silently.
    Returns True if applied."""
    _fo = os.environ.get("G1_PMT_FORCE_ORIGIN", "").strip()
    if not _fo:
        return False
    _xyz = [float(v) for v in _fo.split(",")]
    _t = torch.tensor(_xyz, device=device, dtype=torch.float32)
    try:
        env_raw.scene.terrain.env_origins[:] = _t
    except Exception:
        pass
    env_raw.scene.env_origins[:] = _t
    _rb = env_raw.scene.env_origins
    if _rb.numel() and not torch.allclose(
        _rb, _t.view(1, 3).expand_as(_rb), atol=1e-4
    ):
        raise SystemExit(
            f"[force-origin] FAILED: readback {_rb[0].tolist()} != "
            f"{_xyz}; refusing misaligned run"
        )
    print(f"[force-origin] all env origins -> {_xyz} "
          "(TCRS alignment, readback verified)")
    return True


class PmtVisionRunner(MotionTrackingOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", registry_name=None):
        super().__init__(env, train_cfg, log_dir, device, registry_name=registry_name)
        warm = os.environ.get("G1_PMT_WARM_START", "").strip()
        if warm and not train_cfg.get("resume", False):
            warm_start_pmt(self.alg.get_policy(), warm)
        elif warm:
            print("[pmt-warm-start] resume=True - skipping warm start")
        if os.environ.get("G1_PMT_FREEZE_CORE", "").strip() in ("1", "true", "True"):
            _freeze_core_for_graft(self)
        _exclude = os.environ.get("G1_PMT_FREEZE_EXCLUDE", "").strip()
        if _exclude:
            _apply_exclude_freeze(
                self, [t.strip() for t in _exclude.split(",") if t.strip()]
            )
        # TCRS alignment: pin every env origin to one point so a
        # terrain-conformal reference clip (adapted for the layout at
        # absolute coords, recentered at origin) stays aligned with
        # the seeded terrain instead of being shifted per-patch.
        _raw = getattr(self.env, "env", self.env)
        if apply_force_origin(_raw, _raw.device):
            self.env.reset()


def main() -> None:
    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )

    args = tyro.cli(
        TrainConfig,
        args=remaining_args,
        default=TrainConfig.from_task(chosen_task),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )
    del remaining_args

    # 1) PMT observation groups (replaces stock actor/critic groups).
    args.env.observations = make_pmt_observations()

    # 2) Terrain-only geom groups (spec callback) + torso height scan.
    apply_sim_contact_budget(args.env)
    args.env.scene.spec_fn = regroup_terrain_geoms
    args.env.scene.sensors = tuple(args.env.scene.sensors) + (make_scan_sensor(),)
    add_elevmap_sensor(args.env)

    # 3) Terrain: low generator (default) or stock plane.
    if os.environ.get("G1_PMT_VISION_TERRAIN", "1") != "0":
        args.env.scene.terrain = make_low_terrain()
        print("[d4b] terrain: generator (spec in [terrain] line above)")
    else:
        print("[d4b] terrain: plane (G1_PMT_VISION_TERRAIN=0)")

    # 4) D2 joint reward (mjlab ships no joint-angle term).
    #    std 0.5 -> 1.0 (evidence-backed, flat_b block 1): with the fixed
    #    wiring the warm start tracks bodies well (eval body 0.073 ->
    #    body term saturated at ~0.94) while joint err sits at 1.23 ->
    #    kernel exp(-(1.23/0.5)^2) ~ 0.003 = dead, so the D2 rescue path
    #    (body carries joint down to ~0.7 to wake the kernel) is blocked.
    #    std 1.0 puts the kernel value at 1.23 err to ~0.22 (alive) and
    #    stays active down to target. Weight unchanged (w1.5, D2-proven).
    #    G1_PMT_JOINT_STD overrides (scratch needs ~2.0: from-scratch
    #    joint errors sit near 3 rad where std 1.0's kernel is dead).
    # 5) Training-only ee_body_pos curriculum: ankles only. Evidence
    #    (scratch_a, 3000 iters): Mean episode length pinned at exactly
    #    6.00, Mean reward 0.06 - from-scratch arms sag below the
    #    reference wrists, so the 4-body ee termination (ankles + wrists,
    #    0.25 m z) kills every episode at step 5-6 before the policy can
    #    learn arm control (eval ee-diag: ankles never cross, r_wrist
    #    crosses first in 16/16 envs). Ankles never fired; anchor_pos
    #    still kills falls. The GATE eval is NOT patched - it keeps PMT's
    #    full 4-body set, so the policy must still hold its wrists to
    #    pass.
    args.env.terminations["ee_body_pos"].params["body_names"] = (
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    )
    _joint_std = float(os.environ.get("G1_PMT_JOINT_STD", "1.0"))
    _joint_weight = float(os.environ.get("G1_PMT_JOINT_WEIGHT", "1.5"))
    args.env.rewards["motion_joint_pos"] = RewardTermCfg(
        func=motion_joint_position_error_exp,
        weight=_joint_weight,
        params={"command_name": "motion", "std": _joint_std},
    )

    # 4b) Global-anchor (root path) pressure. Stock
    # motion_global_root_pos is w0.5/std0.3: the exp kernel saturates
    # to ~0 once horizontal drift exceeds ~1 m, and the stock
    # anchor_pos termination is z-only (bad_anchor_pos_z_only). Under
    # uniform sampling the policy can therefore learn a surviving
    # gait-in-place (all body-relative rewards are translation-
    # invariant) while anchor error grows to metres (evidence:
    # style_s2_f_uniform train error_anchor_pos 4.46 m, global-root
    # reward 0.044, eval window anchor final 8.09 m). Levers widen /
    # strengthen the anchor kernel and optionally swap anchor_pos to
    # the full-position termination (mdp.bad_anchor_pos) beyond an XY
    # drift threshold. Defaults preserve stock behaviour.
    _g_anchor_std = float(os.environ.get("G1_PMT_GLOBAL_ANCHOR_STD", "0.3"))
    _g_anchor_weight = float(
        os.environ.get("G1_PMT_GLOBAL_ANCHOR_WEIGHT", "0.5")
    )
    args.env.rewards["motion_global_root_pos"].weight = _g_anchor_weight
    args.env.rewards["motion_global_root_pos"].params.setdefault(
        "command_name", "motion"
    )
    args.env.rewards["motion_global_root_pos"].params["std"] = _g_anchor_std
    _anchor_xy_thresh = float(os.environ.get("G1_PMT_ANCHOR_XY_THRESH", "0.0"))
    _bad_anchor_pos = getattr(mdp, "bad_anchor_pos", None)
    if _anchor_xy_thresh > 0.0 and _bad_anchor_pos is not None:
        args.env.terminations["anchor_pos"].func = _bad_anchor_pos
        args.env.terminations["anchor_pos"].params = {
            "command_name": "motion",
            "threshold": _anchor_xy_thresh,
        }
    elif _anchor_xy_thresh > 0.0:
        print("[d4b] WARN mdp.bad_anchor_pos unavailable; keeping z-only anchor_pos")
    print(
        f"[d4b] global_anchor weight={_g_anchor_weight} std={_g_anchor_std} "
        f"anchor_xy_thresh={_anchor_xy_thresh}"
    )
    # Dense root-velocity matching: stock mjlab has no anchor lin-vel
    # reward, and the global-pos exp kernel is dead once drift is
    # large. G1_PMT_ANCHOR_LINVEL_WEIGHT > 0 adds this term (default
    # off / stock behaviour).
    _anchor_linvel_weight = float(
        os.environ.get("G1_PMT_ANCHOR_LINVEL_WEIGHT", "0.0")
    )
    _anchor_linvel_std = float(os.environ.get("G1_PMT_ANCHOR_LINVEL_STD", "1.0"))
    if _anchor_linvel_weight > 0.0:
        args.env.rewards["motion_global_anchor_lin_vel"] = RewardTermCfg(
            func=motion_global_anchor_lin_vel_error_exp,
            weight=_anchor_linvel_weight,
            params={"command_name": "motion", "std": _anchor_linvel_std},
        )
    # Pseudo-Huber global-anchor position penalty (see func docstring).
    # G1_PMT_ANCHOR_POS_HUBER_WEIGHT > 0 adds it (default off).
    _anchor_pos_huber_weight = float(
        os.environ.get("G1_PMT_ANCHOR_POS_HUBER_WEIGHT", "0.0")
    )
    if _anchor_pos_huber_weight > 0.0:
        args.env.rewards["motion_global_anchor_pos_huber"] = RewardTermCfg(
            func=motion_global_anchor_pos_huber,
            weight=_anchor_pos_huber_weight,
            params={"command_name": "motion"},
        )
    print(f"[d4b] anchor_pos_huber weight={_anchor_pos_huber_weight}")
    # Pseudo-Huber global-anchor ORIENTATION penalty (see func).
    # G1_PMT_ANCHOR_ORI_HUBER_WEIGHT > 0 adds it (default off).
    _anchor_ori_huber_weight = float(
        os.environ.get("G1_PMT_ANCHOR_ORI_HUBER_WEIGHT", "0.0")
    )
    if _anchor_ori_huber_weight > 0.0:
        args.env.rewards["motion_global_anchor_ori_huber"] = RewardTermCfg(
            func=motion_global_anchor_ori_huber,
            weight=_anchor_ori_huber_weight,
            params={"command_name": "motion"},
        )
    print(f"[d4b] anchor_ori_huber weight={_anchor_ori_huber_weight}")
    print(
        f"[d4b] anchor_linvel weight={_anchor_linvel_weight} "
        f"std={_anchor_linvel_std}"
    )
    # Orientation pressure (heading drift). Stock
    # motion_global_root_ori is w0.5/std0.4 (saturates when rot err
    # ~0.8 rad); training anchor_rot/ang_vel errors stayed ~0.83/1.89
    # across the uniform line while anchor_pos drift persisted.
    # G1_PMT_GLOBAL_ANCHOR_ORI_WEIGHT/STD override the stock ori term;
    # G1_PMT_ANCHOR_ANGVEL_WEIGHT > 0 adds a dense anchor angular-
    # velocity reward (default off / stock behaviour otherwise).
    _g_anchor_ori_weight = float(
        os.environ.get("G1_PMT_GLOBAL_ANCHOR_ORI_WEIGHT", "0.5")
    )
    _g_anchor_ori_std = float(os.environ.get("G1_PMT_GLOBAL_ANCHOR_ORI_STD", "0.4"))
    args.env.rewards["motion_global_root_ori"].weight = _g_anchor_ori_weight
    args.env.rewards["motion_global_root_ori"].params.setdefault(
        "command_name", "motion"
    )
    args.env.rewards["motion_global_root_ori"].params["std"] = _g_anchor_ori_std
    # Body-term sigmas (literature table: BeyondMimic / SuperMimic use
    # body pos std 0.3, body ori std 0.4). Env-overridable; unset = stock.
    for _term_name, _env_name in (
        ("motion_body_pos", "G1_PMT_BODY_POS_STD"),
        ("motion_body_ori", "G1_PMT_BODY_ORI_STD"),
    ):
        _v = os.environ.get(_env_name, "").strip()
        if _v and _term_name in args.env.rewards:
            args.env.rewards[_term_name].params["std"] = float(_v)
            print(f"[d4b] {_term_name} std={_v}")
    _anchor_angvel_weight = float(
        os.environ.get("G1_PMT_ANCHOR_ANGVEL_WEIGHT", "0.0")
    )
    _anchor_angvel_std = float(os.environ.get("G1_PMT_ANCHOR_ANGVEL_STD", "1.5"))
    if _anchor_angvel_weight > 0.0:
        args.env.rewards["motion_global_anchor_ang_vel"] = RewardTermCfg(
            func=motion_global_anchor_ang_vel_error_exp,
            weight=_anchor_angvel_weight,
            params={"command_name": "motion", "std": _anchor_angvel_std},
        )
    print(
        f"[d4b] global_anchor_ori weight={_g_anchor_ori_weight} "
        f"std={_g_anchor_ori_std} anchor_angvel weight={_anchor_angvel_weight} "
        f"std={_anchor_angvel_std}"
    )

    # 5) Eval-matched sampling (D2-proven).
    # Default "start" replays the first 30 s from frame 0 (matches the
    # 1500-step gate eval). G1_PMT_SAMPLING_MODE=uniform overrides for
    # full-clip generalisation training (random-start episodes across
    # the whole reference; the start-only policy fails translating
    # segments outside the opening window).
    _sampling_mode = os.environ.get("G1_PMT_SAMPLING_MODE", "start")
    args.env.commands["motion"].sampling_mode = _sampling_mode
    args.env.episode_length_s = float(
        os.environ.get("G1_PMT_EPISODE_LENGTH_S", "30.0")
    )
    print(
        f"[d4b] sampling_mode={_sampling_mode} "
        f"episode_length_s={args.env.episode_length_s}"
    )

    # Reset joint perturbation. Stock MotionCommand adds
    # uniform(joint_position_range) (default ±0.52 rad) to EVERY joint
    # at every reset, while eval starts clean on the reference.
    # Random-start training therefore spends much of its capacity
    # recovering from perturbed mid-gait starts (uniform/adaptive
    # plateau ~0.52-0.55 joint across reward levers). Override with
    # G1_PMT_JOINT_RESET_RANGE (default 0.52 = stock).
    _joint_reset_range = float(os.environ.get("G1_PMT_JOINT_RESET_RANGE", "0.52"))
    args.env.commands["motion"].joint_position_range = (
        -_joint_reset_range,
        _joint_reset_range,
    )
    print(f"[d4b] joint_reset_range=±{_joint_reset_range}")

    # 6) obs sets for rsl_rl + PMT model classes (dotted paths resolve via
    #    rsl_rl resolve_callable; __main__'s dir is sys.path[0] so the
    #    sibling module pmt_vision_models is importable).
    args.agent.obs_groups = {
        "actor": (
            "policy",
            "proprio",
            "proprio_history",
            "command_window",
            "motion_anchor_delta_window",
            "vision",
        ),
        "critic": ("critic",),
    }
    args.agent.actor.class_name = "pmt_vision_models:PmtVisionActor"
    args.agent.critic.class_name = "pmt_vision_models:PmtVisionCritic"

    # 7) Runner: warm start hook (fresh runs only).
    train_mod.load_runner_cls = lambda task_id: PmtVisionRunner

    print(
        "[d4b] obs groups: policy 2060 / proprio 93 / proprio_history 10x93 / "
        "command_window 21x38 / delta 21x3 / vision 374 / critic 866; "
        "model = VisionTransformerActorCritic (gates alpha=0, dead heads revived)"
    )
    launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
    main()
