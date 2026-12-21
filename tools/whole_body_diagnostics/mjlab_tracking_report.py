"""D3 measurement report: mjlab tracking metrics vs the command reference.

Extends the ``tools/glim_diagnostics`` / ``evaluate_*`` JSON-line lineage
to whole-body control. Mirrors ``mjlab_eval_local.py``'s environment and
policy construction EXACTLY (play cfg, corruption off, reference read
after ``env.step`` - the PMT eval off-by-one convention) so the reported
numbers stay comparable with the D2 acceptance row, then adds the full
D3 metric families and emits one JSON report with every parameter
stated (engine, asset, clip, control rate, gains, sampling, caveats).

Binding honesty rules (phase plan D3):

- metrics are vs the COMMAND REFERENCE, never vs ground truth;
- every number carries engine / clip / rate / gains / sim-to-sim caveats;
- no comparison to paper numbers (different physics, assets, clips);
- single run - re-measure before reusing.

Run (mjlab venv, from the PMT repo root so task configs resolve):

  WANDB_MODE=offline ~/mjlab-venv/bin/python \\
      ~/AUTONOMOUS-HUMANOID/tools/whole_body_diagnostics/mjlab_tracking_report.py \\
      --ckpt logs/rsl_rl/d2_walk/<run>/model_58989.pt \\
      --motion ~/g1_pmt/walk1_mjlab.npz --steps 1500 --num-envs 16 \\
      --out ~/g1_pmt/d3_walk1_report.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from metrics import (
    contact_timing_stats,
    build_report,
    foot_slide_stats,
    foot_speed_xy,
    heading_error_stats,
    per_env_stats,
    stance_mask,
)


def _mjcf_gains(env) -> dict[str, dict[str, float]]:
    """Per-joint kp/kd from the LIVE compiled model (gainprm/dampingprm).

    The raw g1.xml ships with nu=0 (mjlab attaches actuators while
    building the scene), so read ``env.unwrapped.sim.mj_model`` - the
    compiled template the env actually runs. Errors propagate: the
    report must not be emitted without real gains.
    """
    import mujoco

    m = env.unwrapped.sim.mj_model
    gains: dict[str, dict[str, float]] = {}
    joint_transmission = int(mujoco.mjtTrn.mjTRN_JOINT)
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) != joint_transmission:
            continue
        jid = int(m.actuator_trnid[a, 0])
        if jid <= 0:  # free joint / not joint-driven
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"j{jid}"
        # mjlab's create_position_actuator (BuiltinPositionActuatorCfg):
        # gainprm[0] = stiffness (kp), biasprm[2] = -damping (-kd).
        # MuJoCo has no actuator_dampingprm field at all.
        gains[name] = {
            "kp": float(m.actuator_gainprm[a, 0]),
            "kd": float(-m.actuator_biasprm[a, 2]),
        }
    if not gains:
        raise RuntimeError(
            f"no joint actuators in compiled model (nu={m.nu})"
        )
    return gains


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Tracking-Flat-Unitree-G1")
    ap.add_argument("--ckpt", required=True, help="local rsl_rl model_*.pt")
    ap.add_argument("--motion", required=True, help="mjlab-ORDER npz")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--out", default=None, help="write JSON report here")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    env_cfg = load_env_cfg(args.task, play=True)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.commands["motion"].motion_file = args.motion
    env_cfg.observations["actor"].enable_corruption = False

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
    print(f"[info] loading checkpoint: {args.ckpt}")
    runner.load(args.ckpt, map_location=device)
    policy = runner.get_inference_policy(device=device)

    cmd = env.unwrapped.command_manager.get_term("motion")
    body_names = list(cmd.cfg.body_names)
    feet_idx = [
        body_names.index(n)
        for n in ("left_ankle_roll_link", "right_ankle_roll_link")
        if n in body_names
    ]
    if len(feet_idx) != 2:
        raise RuntimeError(f"feet not found in body_names: {body_names}")

    obs = env.get_observations()
    n_envs = args.num_envs
    n_steps = args.steps

    # Per-step collectors: (T, ...) numpy, reference read AFTER env.step
    # (same off-by-one convention as mjlab_eval_local / PMT eval).
    je = np.zeros((n_steps, n_envs), dtype=np.float64)
    anchor_pos_err = np.zeros((n_steps, n_envs, 3), dtype=np.float64)
    anchor_vel_err = np.zeros((n_steps, n_envs), dtype=np.float64)
    body_shape_err = np.zeros((n_steps, n_envs), dtype=np.float64)
    ref_anchor_quat = np.zeros((n_steps, n_envs, 4), dtype=np.float64)
    rob_anchor_quat = np.zeros((n_steps, n_envs, 4), dtype=np.float64)
    ref_foot_vel = np.zeros((n_steps, n_envs, len(feet_idx), 3), dtype=np.float64)
    rob_foot_vel = np.zeros((n_steps, n_envs, len(feet_idx), 3), dtype=np.float64)

    total_dones = 0
    timeouts = 0
    with torch.no_grad():
        for t in range(n_steps):
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
            total_dones += int(dones.sum())
            tout = extras.get("time_outs")
            if tout is not None:
                timeouts += int(tout.sum())

            je[t] = torch.norm(
                cmd.joint_pos - cmd.robot_joint_pos, dim=-1
            ).cpu().numpy()
            dpos = (cmd.anchor_pos_w - cmd.robot_anchor_pos_w).cpu().numpy()
            anchor_pos_err[t] = dpos
            anchor_vel_err[t] = torch.norm(
                cmd.anchor_lin_vel_w - cmd.robot_anchor_lin_vel_w, dim=-1
            ).cpu().numpy()
            # (N, B, 3) -> per-body L2 (N, B) -> mean over bodies (N,):
            # same scalar as mjlab's error_body_pos / the acceptance mean.
            body_shape_err[t] = torch.norm(
                cmd.body_pos_relative_w - cmd.robot_body_pos_w, dim=-1
            ).mean(dim=-1).cpu().numpy()
            ref_anchor_quat[t] = cmd.anchor_quat_w.cpu().numpy()
            rob_anchor_quat[t] = cmd.robot_anchor_quat_w.cpu().numpy()
            # feet in cfg.body_names order (shared by motion + robot arrays)
            ref_foot_vel[t] = cmd.body_lin_vel_w[:, feet_idx].cpu().numpy()
            rob_foot_vel[t] = cmd.robot_body_lin_vel_w[:, feet_idx].cpu().numpy()

    env.close()

    # ---- metric families -------------------------------------------------
    ref_speed = foot_speed_xy(ref_foot_vel)
    rob_speed = foot_speed_xy(rob_foot_vel)
    ref_stance = stance_mask(ref_speed)
    rob_stance = stance_mask(rob_speed)

    xy = np.linalg.norm(anchor_pos_err[..., :2], axis=-1)
    z = anchor_pos_err[..., 2]

    metrics = {
        "joint_pos_err_rad": per_env_stats(je),
        "anchor_pos_err_m": {
            **per_env_stats(xy),
            "z_mean": float(np.abs(z).mean()),
            "z_max": float(np.abs(z).max()),
        },
        "anchor_heading_err_rad": heading_error_stats(ref_anchor_quat, rob_anchor_quat),
        "anchor_lin_vel_err_mps": per_env_stats(anchor_vel_err),
        "body_shape_err_m": per_env_stats(body_shape_err),
        "foot_slide_mps_during_ref_stance": foot_slide_stats(
            ref_speed, rob_speed, ref_stance
        ),
        "contact_timing": contact_timing_stats(ref_stance, rob_stance),
        "falls": {
            "dones": int(total_dones),
            "timeouts": int(timeouts),
            "terminations": int(total_dones - timeouts),
        },
    }

    import warp  # mjlab dependency

    try:
        from importlib.metadata import version as _pkg_version

        mjlab_ver = _pkg_version("mjlab")
    except Exception:
        mjlab_ver = "unknown"
    device_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    )

    parameters = {
        "engine": (
            f"mjlab {mjlab_ver} (mujoco_warp via warp {warp.__version__}), "
            f"torch {torch.__version__}, device {device_name}"
        ),
        "task": f"{args.task} (play cfg: corruption off, pose_range={{}}, "
        "episode_length 1e9)",
        "checkpoint": str(Path(args.ckpt).resolve()),
        "motion_clip": str(Path(args.motion).resolve()),
        "control_rate_hz": 50,
        "sim_dt_s": 0.005,
        "decimation": 4,
        "num_envs": n_envs,
        "steps": n_steps,
        "duration_s": n_steps * 0.02,
        "sampling": "frame-0 start (time_steps=zeros), no reset within the "
        "rollout, startup DR active (base_com, encoder_bias, foot_friction), "
        "reference read after env.step (PMT eval off-by-one convention)",
        "gains": _mjcf_gains(env),
        "gains_source": "compiled <position> actuators of the live env "
        "model: kp = gainprm[0], kd = -biasprm[2] "
        "(mjlab BuiltinPositionActuatorCfg stiffness/damping)",
        "stance_rule": "kinematic proxy: foot horizontal speed < "
        "0.25 m/s (not contact forces)",
        "caveats": [
            "All metrics are vs the command reference, not ground truth.",
            "Cross-engine sim2sim divergence is documented in "
            "whole-body-control-phase.md section 5; numbers are "
            "engine-stamped and not comparable across engines.",
            "No comparison to paper numbers (different physics, assets, "
            "and clips).",
            "Single run - re-measure before reusing.",
            "Foot contact is a kinematic stance proxy, not measured "
            "contact forces.",
        ],
    }

    report = build_report(parameters, metrics)

    # Human-readable summary + full JSON on stdout.
    jm = metrics["joint_pos_err_rad"]["mean"]
    bm = metrics["body_shape_err_m"]["mean"]
    falls = metrics["falls"]["terminations"]
    verdict = "TRACKS" if (jm < 0.3 and bm < 0.3 and falls == 0) else "DOES NOT TRACK"
    print(f"[report] joint mean={jm:.4f} rad  body mean={bm:.4f} m  "
          f"terminations={falls}  ->  {verdict}")
    print(f"[report] heading mean={metrics['anchor_heading_err_rad']['mean']:.4f} rad  "
          f"slide mean={metrics['foot_slide_mps_during_ref_stance']['mean_mps']:.4f} m/s  "
          f"contact mismatch={metrics['contact_timing']['stance_mismatch_rate']:.4f}  "
          f"lag={metrics['contact_timing']['best_lag_steps']} steps")
    text = json.dumps(report, indent=2, sort_keys=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"[report] written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
