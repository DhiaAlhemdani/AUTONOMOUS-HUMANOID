"""D4b M5 eval for the PMT-vision mjlab checkpoint (pmt_vision_models wrappers).

Same METRIC definitions as ``mjlab_eval_local.py`` (L2 joint/body per env, mean
over envs, averaged over steps, verdict joint < 0.3 rad AND body < 0.3 m) so the
D2 acceptance rows stay comparable, but the env is built with the D4b obs
contract (6 actor groups + torso scan sensor + terrain geom regroup) and the
agent uses the VisionTransformerActorCritic wrappers -- the stock eval tool
cannot drive this model.

Run (mjlab venv; script dir lands on sys.path so the sibling modules import):

  WANDB_MODE=offline ~/mjlab-venv/bin/python \\
      ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/mjlab_eval_vision.py \\
      --ckpt ~/PMT/logs/rsl_rl/d4b_vision/<run>/model_2099.pt \\
      --motion ~/g1_pmt/walk1_mjlab.npz --steps 1500 --num-envs 16

--terrain evaluates on the generator terrain (16x16 m patches, flat 50% +
8 cm box grid 50%) instead of the stock plane. Keep --steps 1500 (30 s at
50 Hz) for comparability with the D2 rows.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Tracking-Flat-Unitree-G1")
    ap.add_argument("--ckpt", required=True, help="local rsl_rl model_*.pt (vision)")
    ap.add_argument(
        "--motion", required=True, help="mjlab-ORDER npz (pmt_npz_to_mjlab output)"
    )
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument(
        "--terrain",
        action="store_true",
        help="generator terrain instead of the stock plane",
    )
    ap.add_argument(
        "--push",
        action="store_true",
        help="re-enable push_robot at TRAINING strength (play mode pops it); "
        "measures balance recovery - dones under a push barrage",
    )
    ap.add_argument(
        "--push-speed",
        type=float,
        default=None,
        help="x/y kick magnitude in m/s (default: training 0.5); requires --push",
    )
    args = ap.parse_args()
    print(f"[eval] motion: {args.motion}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    from mjlab_train_vision import (
        make_low_terrain,
        make_pmt_observations,
        make_scan_sensor,
        regroup_terrain_geoms,
    )

    env_cfg = load_env_cfg(args.task, play=True)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.commands["motion"].motion_file = args.motion

    # D4b obs contract: same patches as mjlab_train_vision.main().
    env_cfg.observations = make_pmt_observations()
    env_cfg.scene.spec_fn = regroup_terrain_geoms
    env_cfg.scene.sensors = tuple(env_cfg.scene.sensors) + (make_scan_sensor(),)
    if args.terrain:
        env_cfg.scene.terrain = make_low_terrain()
        print("[eval] terrain: generator (16x16 patches, flat 50% + grid<=8cm 50%)")
    else:
        print("[eval] terrain: plane")

    if args.push:
        # play cfg pops push_robot; restore the training event verbatim
        # (optionally overriding the x/y kick magnitude).
        base_cfg = load_env_cfg(args.task, play=False)
        env_cfg.events["push_robot"] = base_cfg.events["push_robot"]
        vr = base_cfg.events["push_robot"].params["velocity_range"]
        if args.push_speed is not None:
            vr["x"] = (-args.push_speed, args.push_speed)
            vr["y"] = (-args.push_speed, args.push_speed)
        print(f"[eval] push_robot ON: {vr}")

    # rsl_rl obs sets + PMT model classes (dotted paths resolve via
    # rsl_rl resolve_callable; sys.path[0] = this script's directory).
    agent_cfg.obs_groups = {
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
    agent_cfg.actor.class_name = "pmt_vision_models:PmtVisionActor"
    agent_cfg.critic.class_name = "pmt_vision_models:PmtVisionCritic"

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
    print(f"[info] loading checkpoint: {args.ckpt}")
    runner.load(args.ckpt, map_location=device)
    policy = runner.get_inference_policy(device=device)

    cmd = env.unwrapped.command_manager.get_term("motion")
    obs = env.get_observations()
    _v = obs.get("vision")
    if _v is not None:
        print(
            f"[diag] vision@t0: mean={float(_v.mean()):.3f} "
            f"min={float(_v.min()):.3f} max={float(_v.max()):.3f} "
            f"mask_mean={float(_v[..., 187:].mean()):.3f} "
            f"(hit grid -> mean~+0.7/mask 1; all-miss -> mean~-29/mask 0)"
        )
    try:
        import mujoco
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

        m = get_spec().compile()
        joint_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(1, m.njnt)
        ]
        if len(joint_names) != 29:
            raise ValueError(f"expected 29 joints, got {len(joint_names)}")
    except Exception:
        joint_names = [f"j{i}" for i in range(29)]
    from mjlab.utils.lab_api.math import quat_error_magnitude

    jq_acc = torch.zeros(len(joint_names), dtype=torch.float64)
    ref_j_hist: list[torch.Tensor] = []
    rob_j_hist: list[torch.Tensor] = []

    # Same off-by-one convention as the PMT eval (reference read after step):
    # applied identically to baseline and fine-tune rows, so they compare.
    je: list[float] = []
    ae: list[float] = []
    be: list[float] = []
    are: list[float] = []
    alve: list[float] = []
    aave: list[float] = []
    total_dones = 0
    timeouts = 0
    term_counts: dict[str, int] = {}
    act_absmax = 0.0
    act_absmean = 0.0
    first_death = np.full(args.num_envs, -1, dtype=np.int64)
    # ee_body_pos watches 4 bodies (mjlab body_names order): ankle_roll
    # L/R + wrist_yaw L/R at indices 3, 6, 10, 13 - track who crosses
    # the 0.25 m z threshold first.
    EE_IDX = (3, 6, 10, 13)
    EE_NAMES = ("l_ankle_roll", "r_ankle_roll", "l_wrist_yaw", "r_wrist_yaw")
    ee_first = {n: np.full(args.num_envs, -1, dtype=np.int64) for n in EE_NAMES}
    tm = env.unwrapped.termination_manager
    with torch.no_grad():
        for step_i in range(args.steps):
            actions = policy(obs)
            act_absmax = max(act_absmax, float(actions.abs().max()))
            act_absmean += float(actions.abs().mean())
            obs, _, dones, extras = env.step(actions)
            total_dones += int(dones.sum())
            for name in tm.active_terms:
                term_counts[name] = term_counts.get(name, 0) + int(
                    tm.get_term(name).sum()
                )
            d = dones.detach().cpu().numpy().astype(bool)
            newly = (first_death < 0) & d
            first_death[newly] = step_i
            t = extras.get("time_outs")
            if t is not None:
                timeouts += int(t.sum())
            z_err = (
                cmd.body_pos_relative_w[..., 2] - cmd.robot_body_pos_w[..., 2]
            ).abs()  # (B, 14)
            for name, idx in zip(EE_NAMES, EE_IDX):
                cross = (z_err[:, idx] > 0.25).detach().cpu().numpy()
                newly = (ee_first[name] < 0) & cross
                ee_first[name][newly] = step_i
            je.append(
                torch.norm(cmd.joint_pos - cmd.robot_joint_pos, dim=-1).mean().item()
            )
            ae.append(
                torch.norm(
                    cmd.anchor_pos_w - cmd.robot_anchor_pos_w, dim=-1
                ).mean().item()
            )
            be.append(
                torch.norm(
                    cmd.body_pos_relative_w - cmd.robot_body_pos_w, dim=-1
                ).mean().item()
            )
            are.append(
                quat_error_magnitude(
                    cmd.anchor_quat_w, cmd.robot_anchor_quat_w
                ).mean().item()
            )
            alve.append(
                torch.norm(
                    cmd.anchor_lin_vel_w - cmd.robot_anchor_lin_vel_w, dim=-1
                ).mean().item()
            )
            aave.append(
                torch.norm(
                    cmd.anchor_ang_vel_w - cmd.robot_anchor_ang_vel_w, dim=-1
                ).mean().item()
            )
            jq_acc += (
                cmd.joint_pos - cmd.robot_joint_pos
            ).abs().mean(dim=0).double().cpu()
            ref_j_hist.append(cmd.joint_pos.detach().float().cpu())
            rob_j_hist.append(cmd.robot_joint_pos.detach().float().cpu())

    env.close()

    je_a, ae_a, be_a = np.array(je), np.array(ae), np.array(be)
    are_a, alve_a, aave_a = np.array(are), np.array(alve), np.array(aave)
    print(f"[track] joint_pos err  mean={je_a.mean():.4f} rad  final={je_a[-1]:.4f}")
    print(f"[track] anchor_pos err mean={ae_a.mean():.4f} m   final={ae_a[-1]:.4f}")
    print(f"[track] body_pos  err  mean={be_a.mean():.4f} m   final={be_a[-1]:.4f}")
    print(f"[track] anchor_rot err mean={are_a.mean():.4f} rad  final={are_a[-1]:.4f}")
    print(f"[track] anchor_lin_vel err mean={alve_a.mean():.4f} m/s  final={alve_a[-1]:.4f}")
    print(f"[track] anchor_ang_vel err mean={aave_a.mean():.4f} rad/s  final={aave_a[-1]:.4f}")
    n = len(je_a)
    blocks = 10
    seg = max(1, n // blocks)
    print(f"[seg] joint L2 by {blocks} time blocks (gap diagnosis):")
    for i in range(blocks):
        lo = i * seg
        hi = (i + 1) * seg if i < blocks - 1 else n
        if lo >= n:
            break
        print(f"    steps {lo:4d}-{hi:4d}  {je_a[lo:hi].mean():.4f}")
    jq_mean = jq_acc / max(1, args.steps)
    order = torch.argsort(jq_mean, descending=True)
    print("[joints] worst mean |dq|:")
    for i in order[:8]:
        print(f"    {joint_names[i]:28s} {float(jq_mean[i]):.3f} rad")
    R = torch.stack(ref_j_hist)  # (T, N, 29)
    O = torch.stack(rob_j_hist)
    T = R.shape[0]
    print("[lag] joint L2 vs robot frame offset k (k<0 = robot ahead, k>0 = robot behind):")
    for k in (-3, -2, -1, 0, 1, 2, 3):
        if k >= 0:
            r_s, o_s = R[: T - k], O[k:]
        else:
            r_s, o_s = R[-k:], O[: T + k]
        v = torch.norm(r_s - o_s, dim=-1).mean().item()
        print(f"    k={k:+d}  {v:.4f}")
    print(
        f"[rollout] steps={args.steps} envs={args.num_envs} "
        f"dones={total_dones} timeouts={timeouts} "
        f"terminations={total_dones - timeouts}"
    )
    print(f"[diag] terminations by type: {term_counts}")
    print(
        f"[diag] actions: absmax={act_absmax:.3f} "
        f"mean|a|={act_absmean / max(1, args.steps):.3f}"
    )
    fd = first_death[first_death >= 0]
    if fd.size:
        print(
            f"[diag] first-death step per env: median={int(np.median(fd))} "
            f"min={int(fd.min())} max={int(fd.max())} "
            f"(of {args.steps}; -1 = never died)"
        )
    else:
        print("[diag] no deaths")
    for name in EE_NAMES:
        f = ee_first[name]
        hit = f[f >= 0]
        if hit.size:
            print(
                f"[diag] ee {name:12s} first crossed 0.25m z at step "
                f"median={int(np.median(hit))} ({hit.size}/{args.num_envs} envs)"
            )
        else:
            print(f"[diag] ee {name:12s} never crossed 0.25m z")
    verdict = (
        "TRACKS \u2705" if je_a.mean() < 0.3 and be_a.mean() < 0.3
        else "DOES NOT TRACK \u274c"
    )
    print(f"\nPHASE D4b: {verdict}  (joint {je_a.mean():.3f} rad, body {be_a.mean():.3f} m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
