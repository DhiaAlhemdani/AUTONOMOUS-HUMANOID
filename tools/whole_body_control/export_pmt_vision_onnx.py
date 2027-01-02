#!/usr/bin/env python3
"""Export the PMT vision-transformer finetune checkpoint to ONNX (6 inputs).

Target: ``ppoft_vision_bigmap_walkdance.pt`` (VisionTransformerActorCritic,
latent anchor + action residual; fallback ``distill_bigmap_walkdance.pt``
shares the class). Every dim below is pinned by two independent sources:
the checkpoint's own ``policy_metadata``/normalizer shapes (introspection
via introspect_vision_ckpt.py) and PMT main @ fetched source files.

Run (laptop, mjlab venv with torch + tensordict; PMT checkout at ~/PMT):

    source ~/mjlab-venv/bin/activate
    python3 tools/whole_body_control/export_pmt_vision_onnx.py \
        --checkpoint ~/PMT/checkpoints/pretrained/ppoft_vision_bigmap_walkdance.pt \
        --out ~/g1_pmt/pmt_vision.onnx

Prints ``[onnx] export G1_PMT_VISION_ONNX_SHA256=<hex>`` for the adapter guard.

Input contract (sources in brackets):

  policy_metadata.obs_schema.available_obs + introspection:
      actor_obs_normalizer (1, 2153) = policy 2060 + proprio 93
      history_obs_normalizer (1, 93)  per frame of (10, 93)
      command_obs_normalizer (1, 41)  per frame of (21, 41 = 38 + 3)
      map_cnn.net.0.weight (30, 2, 3, 3) -> vision = 2 channels x 17 x 11 = 374
      actor_trunk.0.weight (512, 2287) = 2153 + u_t 128 + v 3 + anchor 3
      residual_policy.0.weight (256, 2217) = policy_obs 2153 + z_vis 64

  input 'policy'                    [1, 2060]
      TransformerDistillSteppingStoneObservationsCfg.PolicyCfg
      (distill_stepping_stone.py, class order = concat order, noise at
      train only - enable_corruption False):
        command            10x58  = 580   mdp.generated_commands (student_motion
                                         = raw trajectory; paired-clip obs)
        robot_motion        1x580 = 580   mdp.sonic_robot_motion future window
        base_ang_vel       10x3   =  30   root_ang_vel_b
        joint_pos          10x29  = 290   qpos - default
        joint_vel          10x29  = 290   qvel - 0
        actions            10x29  = 290   last raw action

  input 'proprio'                   [1, 93]
      mdp.proprio (observations.py): [projected_gravity3, base_ang_vel3,
      joint_pos_rel29, joint_vel_rel29, last_action29], current frame only

  input 'proprio_history'           [1, 10, 93]   oldest-first, no flatten
  input 'command_window'            [1, 21, 38]   [v_ref3, w_ref3, g_ref3, q_ref29]
                                                  frames t-10..t+10 (clamped)
  input 'motion_anchor_delta_window' [1, 21, 3]   R_anchor^T (p(t+k) - p(t))
  input 'vision'                    [1, 374]
      height_scan_for_vision (observations.py): 17x11 relative heights
      (sensor_z - hit_z, clip +-3) + 17x11 validity mask appended
      (append_validity_mask=True); RayCaster GridPatternCfg(resolution 0.1,
      size (1.6, 1.0)) yaw-aligned on torso_link. Corruption disabled at
      eval (VisionCfg.enable_corruption=False) -> no dropout/noise.

  output 'action'                  [1, 29]  residual-gated mean (deterministic)

  Network cfg = RslRlPpoVisionTransformerActorCriticCfg verbatim
  (finetune.py); actor/critic hidden [512, 256, 128] confirmed from the
  ckpt's actor_trunk/critic tensors. strict load: any flag/dim mismatch
  fails the export (missing/unexpected check).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys


# Obs dims — see module docstring for the source of every number.
POLICY_DIM = 2060
PROPRIO_DIM = 93
HIST_LEN = 10
CMD_LEN = 21
CMD_TOKEN_DIM = 38
DELTA_DIM = 3
VISION_RAYS = 187          # 17 x 11
VISION_DIM = 2 * VISION_RAYS  # heights + validity mask = 374
CRITIC_DIM = 866
ACT_DIM = 29

INPUT_DIMS = {
    "policy": (1, POLICY_DIM),
    "proprio": (1, PROPRIO_DIM),
    "proprio_history": (1, HIST_LEN, PROPRIO_DIM),
    "command_window": (1, CMD_LEN, CMD_TOKEN_DIM),
    "motion_anchor_delta_window": (1, CMD_LEN, DELTA_DIM),
    "vision": (1, VISION_DIM),
}

OBS_GROUPS = {
    "policy": ["policy", "proprio"],
    "policy_history": ["proprio_history"],
    "command_window": ["command_window", "motion_anchor_delta_window"],
    "critic": ["critic"],
    "vel_gt": ["vel_gt_xyz"],
    "anchor_gt": ["anchor_gt"],
    "vision": ["vision"],
}

# Verified values of G1SteppingStoneVisionTeacherFinetuneRunnerCfg.policy
# (pmt_tasks/agent_cfgs/finetune.py; actor/critic hidden dims confirmed by
# the ckpt tensors actor_trunk.0 (512, ...) and critic.0 (512, ...)).
POLICY_CFG = dict(
    actor_obs_normalization=True,
    critic_obs_normalization=True,
    history_obs_normalization=True,
    command_obs_normalization=True,
    actor_hidden_dims=[512, 256, 128],
    critic_hidden_dims=[512, 256, 128],
    activation="elu",
    n_embd=128,
    n_heads=4,
    history_len=HIST_LEN,
    cmd_len=CMD_LEN,
    mlp_ratio=4,
    state_dependent_std=False,
    noise_std_type="scalar",
    log_std_bounds=(-5.0, 2.0),
    min_std=1e-6,
    validate_args=True,
    use_vel_estimator=True,
    vel_estimator_detach=False,
    vel_estimator_hidden_dims=(256, 128),
    vel_estimator_output_dim=3,
    vel_gt_normalization=True,
    use_anchor_estimator=True,
    anchor_estimator_detach=True,
    anchor_estimator_hidden_dims=(256, 128),
    anchor_estimator_output_dim=3,
    anchor_gt_normalization=True,
    anchor_estimator_latent_inputs=("h_last", "u_t"),
    use_foot_traj_head=True,
    foot_traj_output_dim=30,
    foot_traj_target_obs_key=None,
    foot_traj_hidden_dims=(256, 128),
    foot_traj_use_vision=True,
    map_height=17,
    map_width=11,
    map_resolution=0.1,
    dim_map_embed=64,
    num_attn_heads=4,
    z_clip=3.0,
    normalize_height=True,
    critic_use_vision=True,
    use_action_residual=True,
    use_identity_gates=True,
    init_noise_std=1.0,
    training_stage="finetune_all",
    base_policy_ckpt=None,
    allow_partial_base_policy_transfer=True,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help=".pt (rsl_rl ckpt)")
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

    from motion_tracking_rl.networks.vision_transformer_actor_critic import (
        VisionTransformerActorCritic,
    )

    class _VisionExport(torch.nn.Module):
        """Wrap infer_student_outputs(obs)['action'] as a 6-input module."""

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
            vision,
        ):
            obs = {
                "policy": policy,
                "proprio": proprio,
                "proprio_history": proprio_history,
                "command_window": command_window,
                "motion_anchor_delta_window": motion_anchor_delta_window,
                "vision": vision,
            }
            return self.policy.infer_student_outputs(obs)["action"]

    # --- synthetic obs with the exact shapes the model was trained on ------
    obs = TensorDict(
        {
            "policy": torch.zeros(1, POLICY_DIM),
            "proprio": torch.zeros(1, PROPRIO_DIM),
            "proprio_history": torch.zeros(1, HIST_LEN, PROPRIO_DIM),
            "command_window": torch.zeros(1, CMD_LEN, CMD_TOKEN_DIM),
            "motion_anchor_delta_window": torch.zeros(1, CMD_LEN, DELTA_DIM),
            "vision": torch.zeros(1, VISION_DIM),
            "critic": torch.zeros(1, CRITIC_DIM),
        },
        batch_size=[1],
    )
    policy = VisionTransformerActorCritic(
        obs=obs, obs_groups=OBS_GROUPS, num_actions=ACT_DIM, **POLICY_CFG
    )
    policy.eval()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        sd = ck["model_state_dict"]
    elif isinstance(ck, dict) and "state_dict" in ck:
        sd = ck["state_dict"]
    elif isinstance(ck, dict) and "actor_state_dict" in ck:
        # rsl_rl mjlab ckpt (our training runs): PmtVisionActor.state_dict
        # delegates to the inner VisionTransformerActorCritic, so keys are
        # already the inner model's (no prefix to strip).
        sd = ck["actor_state_dict"]
    else:
        sd = ck
    # VisionTransformerActorCritic OVERRIDES load_state_dict (returns bool,
    # strips 'student.' prefixes for distill ckpts) - do not unpack keys.
    # strict=True makes the inner nn.Module load raise on any missing or
    # unexpected tensor: that is the flag/dim gate before any file is written.
    try:
        policy.load_state_dict(sd, strict=True)
    except RuntimeError as err:
        print(f"error: state_dict mismatch: {err}", file=sys.stderr)
        return 1
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"[vision] loaded {os.path.basename(args.checkpoint)} "
          f"({n_params/1e6:.1f}M params)")

    wrapper = _VisionExport(policy).eval()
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
        print(f"[vision] parity max|torch-ort| = {diff:.3e}")
        if not np.isfinite(ort_out).all() or diff > 1e-4:
            print("error: parity check failed", file=sys.stderr)
            return 1

    digest = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"[onnx] export G1_PMT_VISION_ONNX_SHA256={digest}")
    print(f"[vision] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
