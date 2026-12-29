"""Two-sided obs dump: mjlab side (B) for the flat 286-dim PMT policy.

Pairs with `diag_pmt_teacher.py --dump-obs` (g1_sim side A): both print
per-slice `max|obs|` summaries in the same `[o]` format at matching policy
steps, so a pasted pair localises the first slice where the two loops feed
the policy differently. Side A n=1 is the input to the FIRST action (reset
state); side B prints the obs BEFORE each step, so side B index i pairs with
side A n=i+1 (i=0 <-> n=1, i=4 <-> n=5).

Layout (== g1_sim `_FLAT_SLICES`, == mjlab critic terms, BFS joint order):
  command 0:58 (motion jp29+jv29) anchor_pos 58:61 anchor_ori 61:67
  body_pos 67:109 (14 rel anchor) body_ori 109:193 lin 193:196
  ang 196:199 jp 199:228 jv 228:257 act 257:286

Run on the laptop (mjlab venv, GPU):
  source ~/mjlab-venv/bin/activate
  python tools/whole_body_control/dump_mjlab_flat_obs.py \
      --ckpt <flat ckpt .pt> --motion <walk1 out_mjlab.npz> \
      --out /tmp/mjlab_flat_obs.npz

--motion must be the mjlab-ORDER npz (scripts/pmt_npz_to_mjlab.py output).
The ckpt must be the same flat checkpoint pmt_flat_policy.onnx was
exported from (sha e8423eac...).
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

# Same names/ranges as g1_sim.pmt_policy._FLAT_SLICES.
SLICES = {
    "command": slice(0, 58),
    "anchor_pos": slice(58, 61),
    "anchor_ori": slice(61, 67),
    "body_pos": slice(67, 109),
    "body_ori": slice(109, 193),
    "lin": slice(193, 196),
    "ang": slice(196, 199),
    "jp": slice(199, 228),
    "jv": slice(228, 257),
    "act": slice(257, 286),
}
BFS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint", "left_ankle_pitch_joint",
    "right_ankle_pitch_joint", "left_shoulder_roll_joint",
    "right_shoulder_roll_joint", "left_ankle_roll_joint",
    "right_ankle_roll_joint", "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint", "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]
DETAIL = ["left_hip_pitch_joint", "left_knee_joint", "left_shoulder_roll_joint"]


def build_mlp(obs_dim: int, act_dim: int, hidden=(512, 256, 128)):
    import torch.nn as nn

    layers: list[nn.Module] = []
    prev = obs_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ELU()]
        prev = h
    layers += [nn.Linear(prev, act_dim)]
    return nn.Sequential(*layers)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion", required=True, help="mjlab-ORDER npz")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", default="/tmp/mjlab_flat_obs.npz")
    ap.add_argument("--neutral", action="store_true",
                    help="controlled config matching g1_sim: foot friction "
                         "pinned to 0.6, no torso CoM offset, no encoder "
                         "bias, no joint RSI noise (default eval draws "
                         "friction U(0.3,1.2), CoM +/-5cm, joints +/-0.1)")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.observation_manager import ObservationGroupCfg
    from mjlab.tasks.tracking.config.g1.env_cfgs import (
        unitree_g1_flat_tracking_env_cfg,
    )

    cfg = unitree_g1_flat_tracking_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.commands["motion"].motion_file = args.motion
    if args.neutral:
        # Match g1_sim's fixed setup (see module docstring): the default
        # eval config draws foot friction U(0.3,1.2), shifts torso CoM by
        # +/-5 cm, randomises encoder bias +/-0.01 and joint RSI +/-0.1.
        cfg.events["foot_friction"].params["ranges"] = (0.6, 0.6)
        cfg.events.pop("base_com", None)
        cfg.events.pop("encoder_bias", None)
        cfg.commands["motion"].joint_position_range = (0.0, 0.0)
    # Actor sees the PMT 286-dim critic layout, uncorrupted (== eval script).
    cfg.observations["actor"] = ObservationGroupCfg(
        terms=dict(cfg.observations["critic"].terms),
        concatenate_terms=True,
        enable_corruption=False,
    )

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    obs, _ = env.reset()
    obs_dim = obs["actor"].shape[-1]
    assert obs_dim == 286, f"expected 286-dim actor obs, got {obs_dim}"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = ck["model_state_dict"]
    actor = build_mlp(obs_dim, env.action_manager.total_action_dim).to(device)
    with torch.no_grad():
        for i in (0, 2, 4, 6):
            actor[i].weight.copy_(sd[f"actor.{i}.weight"])
            actor[i].bias.copy_(sd[f"actor.{i}.bias"])
        mean = sd["actor_obs_normalizer._mean"].to(device)
        std = sd["actor_obs_normalizer._std"].to(device)
    actor.eval()

    # BFS <-> MJCF bridge (identical to mjlab_eval_pmt_ckpt.py).
    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    m = get_spec().compile()
    mjj = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
           for i in range(1, m.njnt)]
    mjcf_to_bfs = torch.tensor([mjj.index(n) for n in BFS], device=device)
    bfs_to_mjcf = torch.tensor([BFS.index(n) for n in mjj], device=device)
    jsl = [slice(0, 29), slice(29, 58), slice(199, 228),
           slice(228, 257), slice(257, 286)]

    def to_bfs(o: torch.Tensor) -> torch.Tensor:
        o = o.clone()
        for s in jsl:
            o[:, s] = o[:, s][:, mjcf_to_bfs]
        return o

    def policy(o_bfs: torch.Tensor) -> torch.Tensor:
        a_bfs = actor((o_bfs - mean) / (std + 1e-8))
        return a_bfs[:, bfs_to_mjcf]

    robot = env.scene["robot"]
    rows: list[np.ndarray] = []
    print("[o] side=B (mjlab)  obs before each policy step; "
          "index i pairs with side A n=i+1")
    with torch.no_grad():
        for i in range(args.steps):
            o_bfs = to_bfs(obs["actor"])
            row = o_bfs[0].cpu().numpy().astype(np.float32)
            rows.append(row)
            if i in (0, 4):
                cmd = env.command_manager.get_term("motion")
                ft = int(cmd.time_steps[0])
                mjp = cmd.motion.joint_pos[ft].abs().max().item()
                mjv = cmd.motion.joint_vel[ft].abs().max().item()
                print("[o] n=%d time_steps=%d motion_jp=%.4f motion_jv=%.4f "
                      % (i + 1, ft, mjp, mjv) + " ".join(
                          f"{k}={np.abs(row[sl]).max():.4f}"
                          for k, sl in SLICES.items()))
                q_bfs = robot.data.joint_pos[0].cpu().numpy()[
                    mjcf_to_bfs.cpu().numpy()]
                z = float(robot.data.root_link_pos_w[0, 2])
                det = " ".join(
                    f"{n}={q_bfs[BFS.index(n)]:+.3f}" for n in DETAIL)
                jp_row = row[SLICES["jp"]]
                j = int(np.argmax(np.abs(jp_row)))
                print(f"[o]   state z={z:.4f} {det} | jp_argmax "
                      f"{BFS[j]}={jp_row[j]:+.4f}")
            act = policy(o_bfs)
            obs, _rew, _term, _trunc, _extra = env.step(act)
            z = float(robot.data.root_link_pos_w[0, 2])
            if z < 0.30:
                print(f"[o] FELL at step {i + 1} t={(i + 1) * 0.02:.2f}s "
                      f"(z={z:.3f})")
                break
        else:
            print(f"[o] survived {args.steps} steps "
                  f"({args.steps * 0.02:.2f}s), no fall")

    np.savez(args.out, obs=np.stack(rows))
    print(f"[d] dumped {len(rows)} obs rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
