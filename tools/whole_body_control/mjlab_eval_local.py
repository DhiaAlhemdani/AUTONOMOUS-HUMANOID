"""D2 acceptance eval for a LOCAL mjlab (rsl_rl) checkpoint on a motion file.

Mirrors PMT's ``scripts/mjlab_eval_pmt_ckpt.py`` METRIC definitions exactly --
L2 over joints/bodies per env, mean over envs, averaged over steps, verdict at
joint < 0.3 rad AND body < 0.3 m -- so the M3 baseline row (multimotionv2_flat
x dance, joint 1.025 / body 0.060) and the M4 fine-tune row stay comparable.
Difference from the PMT script: this loads a stock mjlab-native ckpt via
rsl_rl ``runner.load`` (MJCF joint order, no BFS bridge) instead of an
Isaac-Lab-trained PMT ckpt with the policy-boundary permutation.

Run (mjlab venv, from the PMT repo root so task configs resolve):

  WANDB_MODE=offline ~/mjlab-venv/bin/python \\
      ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/mjlab_eval_local.py \\
      --ckpt logs/rsl_rl/d2_dance/<run>/model_1000.pt \\
      --motion ~/g1_pmt/dance_mjlab.npz --steps 1500 --num-envs 16

WANDB_MODE=offline keeps rsl_rl's default wandb logger from prompting a
login during runner construction.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Tracking-Flat-Unitree-G1")
    ap.add_argument("--ckpt", required=True, help="local rsl_rl model_*.pt")
    ap.add_argument(
        "--motion", required=True, help="mjlab-ORDER npz (pmt_npz_to_mjlab output)"
    )
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--num-envs", type=int, default=16)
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
    obs = env.get_observations()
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
    jq_acc = torch.zeros(len(joint_names), dtype=torch.float64)
    ref_j_hist: list[torch.Tensor] = []
    rob_j_hist: list[torch.Tensor] = []

    # Same off-by-one convention as the PMT eval (reference read after step):
    # applied identically to baseline and fine-tune rows, so they compare.
    je: list[float] = []
    ae: list[float] = []
    be: list[float] = []
    total_dones = 0
    timeouts = 0
    with torch.no_grad():
        for _ in range(args.steps):
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
            total_dones += int(dones.sum())
            t = extras.get("time_outs")
            if t is not None:
                timeouts += int(t.sum())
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
            jq_acc += (
                cmd.joint_pos - cmd.robot_joint_pos
            ).abs().mean(dim=0).double().cpu()
            ref_j_hist.append(cmd.joint_pos.detach().float().cpu())
            rob_j_hist.append(cmd.robot_joint_pos.detach().float().cpu())

    env.close()

    je_a, ae_a, be_a = np.array(je), np.array(ae), np.array(be)
    print(f"[track] joint_pos err  mean={je_a.mean():.4f} rad  final={je_a[-1]:.4f}")
    print(f"[track] anchor_pos err mean={ae_a.mean():.4f} m   final={ae_a[-1]:.4f}")
    print(f"[track] body_pos  err  mean={be_a.mean():.4f} m   final={be_a[-1]:.4f}")
    # time-segment profile: locate the mean-vs-final gap (acquisition vs spread)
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
    # phase-lag scan: joint L2 pairing ref[t] with robot[t+k]
    R = torch.stack(ref_j_hist)   # (T, N, 29)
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
    verdict = (
        "TRACKS \u2705" if je_a.mean() < 0.3 and be_a.mean() < 0.3
        else "DOES NOT TRACK \u274c"
    )
    print(f"\nPHASE D: {verdict}  (joint {je_a.mean():.3f} rad, body {be_a.mean():.3f} m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
