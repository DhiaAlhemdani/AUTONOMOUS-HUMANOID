#!/usr/bin/env python3
"""Export a PMT TransformerActorCritic teacher checkpoint to ONNX (6 inputs).

Target: e.g. ``walkdance_bigmap_teacher.pt`` (reward 86.6, TransformerActorCritic,
task walk_dance_bigmap). The MLP exporter (export_pmt_onnx.py) cannot be used: the
teacher reads a 10-frame history, a 21-frame command window, and runs two
estimator heads, so its state dict and graph differ completely.

Run (laptop, mjlab venv with torch + tensordict + GitPython available; PMT repo
checked out):

    source ~/mjlab-venv/bin/activate
    pip install tensordict GitPython          # once, if missing
    python3 tools/whole_body_control/export_pmt_teacher_onnx.py \\
        --checkpoint ~/PMT/checkpoints/pretrained/walkdance_bigmap_teacher.pt \\
        --out ~/g1_pmt/pmt_teacher.onnx

Prints ``[onnx] export G1_PMT_TEACHER_ONNX_SHA256=<hex>`` for the adapter guard.

Input contract (reverse-engineered from Mondo-Robotics/PMT @ clone of main;
every line cites the source that defines it):

  model cfg        TransformerActorCritic: n_embd=128 n_heads=4 history_len=10
                   cmd_len=21 mlp_ratio=4 actor_hidden=[512,256,128] elu,
                   state_dependent_std=False noise_std_type=scalar,
                   use_vel_estimator=True (256,128)->3,
                   use_anchor_estimator=True (256,128)->3 latent=(h_last,u_t),
                   actor/history/command normalization all True
                   (pmt_tasks/agent_cfgs/transformer.py G1SteppingStonePPORunnerCfg)

  obs_groups       policy=[policy, proprio] policy_history=[proprio_history]
                   command_window=[command_window, motion_anchor_delta_window]
                   critic=[critic] vel_gt anchor_gt
                   anchor_estimator=[anchor_body_pose]
                   (pmt_tasks/agent_cfgs/transformer.py obs_groups)

  input 'policy'                    [1, 3440]
      env group 'policy' = SteppingStoneObservationsCfg.PolicyCfg, every term
      history_length=10 except robot_motion=1 (stepping_stone.py), terms in
      class order, each term flattened time-major (index 0 = OLDEST —
      IsaacLab ObservationTermCfg.history_newest_first=False):
        command            10x58  = 580   mdp.generated_commands = MotionCommand
                                         .command = [joint_pos, joint_vel]
                                         (multi_motion_command.py command property)
        robot_motion        1x580 = 580   sonic_robot_motion ->
                                         get_sonic_robot_window: future frames
                                         t+0,t+5,..,t+45 clamped, [q29,dq29]
                                         each, frame-major (get_motion_window)
        motion_anchor_pos_b 10x3  =  30   clip anchor pos in robot anchor frame
        motion_anchor_ori_b 10x6  =  60   6D
        body_pos           10x42  = 420   14 tracked bodies (TRACKED_BODIES
                                          order = mjlab flat order) rel anchor
        body_ori           10x84  = 840   6D
        base_lin_vel       10x3   =  30   root_lin_vel_b
        base_ang_vel       10x3   =  30   root_ang_vel_b
        joint_pos          10x29  = 290   qpos - default
        joint_vel          10x29  = 290   qvel - 0
        actions            10x29  = 290   last raw action
      Sum = 3440

  input 'proprio'                   [1, 93]
      mdp.proprio (observations.py proprio): [g_proj3, base_ang_vel3,
      joint_pos_rel29, joint_vel_rel29, last_action29], current frame only

  input 'proprio_history'           [1, 10, 93]
      ProprioHistoryCfg: proprio, history_length=10, flatten_history_dim=False
      (stepping_stone.py) — oldest-first

  input 'command_window'            [1, 21, 38]
      MultiMotionCommandV2.get_command_window (multi_motion_command.py:1819):
      frames t-10..t+10 clamped, per frame
      [v_ref_b3, w_ref_b3, g_ref_b3, q_ref29] where v/w/g are the CLIP anchor
      (torso_link) linear/angular velocity and world gravity expressed in the
      CLIP anchor frame of that window frame; q_ref = clip joint_pos

  input 'motion_anchor_delta_window' [1, 21, 3]
      get_motion_anchor_delta_window (:1884): R_anchor(t)^T (p_anchor(t+k) -
      p_anchor(t)), anchor = CLIP anchor at the center frame

  input 'anchor_body_pose'         [1, 126]
      AnchorBodyPoseCfg: body_pos(42) + body_ori(84), current frame

  output 'action'                  [1, 29]

  anchor body = "torso_link" (SteppingStoneCommandsCfg anchor_body); the same
  constant the flat adapter already uses (ANCHOR_BODY).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys


# Obs dims — see module docstring for the source of every number.
POLICY_DIM = 3440
PROPRIO_DIM = 93
HIST_LEN = 10
CMD_LEN = 21
CMD_TOKEN_DIM = 38
DELTA_DIM = 3
ANCHOR_POSE_DIM = 126
CRITIC_DIM = 866
ACT_DIM = 29

INPUT_DIMS = {
    "policy": (1, POLICY_DIM),
    "proprio": (1, PROPRIO_DIM),
    "proprio_history": (1, HIST_LEN, PROPRIO_DIM),
    "command_window": (1, CMD_LEN, CMD_TOKEN_DIM),
    "motion_anchor_delta_window": (1, CMD_LEN, DELTA_DIM),
    "anchor_body_pose": (1, ANCHOR_POSE_DIM),
}

OBS_GROUPS = {
    "policy": ["policy", "proprio"],
    "policy_history": ["proprio_history"],
    "command_window": ["command_window", "motion_anchor_delta_window"],
    "critic": ["critic"],
    "vel_gt": ["vel_gt_xyz"],
    "anchor_gt": ["anchor_gt"],
    "anchor_estimator": ["anchor_body_pose"],
}

# Verified values of G1SteppingStonePPORunnerCfg.policy
# (pmt_tasks/agent_cfgs/transformer.py).
POLICY_CFG = dict(
    actor_obs_normalization=True,
    critic_obs_normalization=True,
    history_obs_normalization=True,
    command_obs_normalization=True,
    actor_hidden_dims=[512, 256, 128],
    critic_hidden_dims=[512, 256, 128],
    activation="elu",
    use_vel_estimator=True,
    vel_estimator_detach=True,
    vel_estimator_hidden_dims=(256, 128),
    vel_estimator_output_dim=3,
    vel_gt_normalization=True,
    use_anchor_estimator=True,
    anchor_estimator_detach=True,
    anchor_estimator_hidden_dims=(256, 128),
    anchor_estimator_output_dim=3,
    anchor_gt_normalization=True,
    anchor_estimator_latent_inputs=("h_last", "u_t"),
    init_noise_std=1.0,
    noise_std_type="scalar",
    state_dependent_std=False,
    log_std_bounds=(-5.0, 2.0),
    min_std=1e-6,
    validate_args=True,
    n_embd=128,
    n_heads=4,
    history_len=HIST_LEN,
    cmd_len=CMD_LEN,
    mlp_ratio=4,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help=".pt (rsl_rl state dict)")
    ap.add_argument("--out", required=True, help="output ONNX path")
    ap.add_argument(
        "--pmt-root",
        default=os.path.expanduser("~/PMT"),
        help="PMT repo checkout (motion_tracking_rl importable from here)",
    )
    ap.add_argument(
        "--skip-parity",
        action="store_true",
        help="skip the torch-vs-onnxruntime random-input parity check",
    )
    args = ap.parse_args()

    if not os.path.isdir(os.path.join(args.pmt_root, "motion_tracking_rl")):
        print(f"error: {args.pmt_root} is not a PMT checkout", file=sys.stderr)
        return 2
    sys.path.insert(0, args.pmt_root)

    import torch
    from tensordict import TensorDict

    from motion_tracking_rl.networks.transformer_actor_critic import (
        TransformerActorCritic,
    )

    class _TeacherExport(torch.nn.Module):
        """Wrap act_inference(obs_dict) as a 6-input module for torch.onnx.export."""

        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        def forward(
            self,
            policy,
            proprio,
            proprio_history,
            command_window,
            motion_anchor_delta_window,
            anchor_body_pose,
        ):
            obs = {
                "policy": policy,
                "proprio": proprio,
                "proprio_history": proprio_history,
                "command_window": command_window,
                "motion_anchor_delta_window": motion_anchor_delta_window,
                "anchor_body_pose": anchor_body_pose,
            }
            return self.policy.act_inference(obs)

    # --- synthetic obs with the exact shapes the model was trained on ------
    obs = TensorDict(
        {
            "policy": torch.zeros(1, POLICY_DIM),
            "proprio": torch.zeros(1, PROPRIO_DIM),
            "proprio_history": torch.zeros(1, HIST_LEN, PROPRIO_DIM),
            "command_window": torch.zeros(1, CMD_LEN, CMD_TOKEN_DIM),
            "motion_anchor_delta_window": torch.zeros(1, CMD_LEN, DELTA_DIM),
            "anchor_body_pose": torch.zeros(1, ANCHOR_POSE_DIM),
            "critic": torch.zeros(1, CRITIC_DIM),
        },
        batch_size=[1],
    )
    policy = TransformerActorCritic(
        obs=obs, obs_groups=OBS_GROUPS, num_actions=ACT_DIM, **POLICY_CFG
    )
    policy.eval()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        sd = ck["model_state_dict"]
    elif isinstance(ck, dict) and "state_dict" in ck:
        sd = ck["state_dict"]
    else:
        sd = ck
    # strict=True is the dimension check: a wrong obs dim anywhere fails here.
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(
            f"error: state_dict mismatch: missing={sorted(missing)[:8]} "
            f"unexpected={sorted(unexpected)[:8]}",
            file=sys.stderr,
        )
        return 1
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"[teacher] loaded {os.path.basename(args.checkpoint)} "
          f"({n_params/1e6:.1f}M params)")

    wrapper = _TeacherExport(policy).eval()
    example = tuple(torch.zeros(*INPUT_DIMS[name]) for name in INPUT_DIMS)

    torch.onnx.export(
        wrapper,
        example,
        args.out,
        input_names=list(INPUT_DIMS),
        output_names=["action"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )

    # --- parity: torch vs onnxruntime on seeded random inputs --------------
    if not args.skip_parity:
        import numpy as np
        import onnxruntime as ort

        rng = np.random.default_rng(0)
        feeds_np = {
            name: (rng.standard_normal(INPUT_DIMS[name]) * 2.0).astype(np.float32)
            for name in INPUT_DIMS
        }
        with torch.no_grad():
            torch_out = wrapper(
                **{k: torch.from_numpy(v) for k, v in feeds_np.items()}
            ).numpy()
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        ort_out = sess.run(
            [o.name for o in sess.get_outputs()], feeds_np
        )[0]
        diff = float(np.max(np.abs(torch_out - ort_out)))
        print(f"[teacher] parity max|torch-ort| = {diff:.3e}")
        if not np.isfinite(ort_out).all() or diff > 1e-4:
            print("error: parity check failed", file=sys.stderr)
            return 1

    digest = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"[onnx] export G1_PMT_TEACHER_ONNX_SHA256={digest}")
    print(f"[teacher] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
