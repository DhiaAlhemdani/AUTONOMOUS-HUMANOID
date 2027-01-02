#!/usr/bin/env python3
"""Train an mjlab tracking task with an EXTRA joint-position reward term.

mjlab's stock tracking reward has NO joint-angle term (body/root pos, ori and
velocities only). On walk1 that leaves every joint uniformly ~0.15-0.20 rad
off (joint L2 ~0.89) while body tracking is already 0.05 m - and the stock
PMT checkpoint (joint 0.687, trained with joint precision in PMT) actually
OUTSCORES the fine-tuned policy on the acceptance joint metric. This wrapper
is a drop-in replacement for `train` that injects:

    motion_joint_pos: exp(-sum((q - q_ref)^2) / std^2), weight=1.5, std=0.5

(std=0.5 keeps the kernel gradient alive at the current L2 ~0.9 and still
responsive at the 0.3 target; weight 2.0 doubles pressure on the binding
metric while body_pos keeps a 10x margin.) Everything
else - CLI, resume, logging - is mjlab's own code path (launch_training).

Run it exactly like `train`:

    cd ~/PMT && WANDB_MODE=offline ~/mjlab-venv/bin/python \
      ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/mjlab_train_joint.py \
      Mjlab-Tracking-Flat-Unitree-G1 \
      --env.commands.motion.motion-file ~/g1_pmt/walk1_mjlab.npz \
      --env.scene.num-envs 512 --agent.logger tensorboard \
      --agent.resume True --agent.load-run <run> \
      --agent.load-checkpoint model_XXXX.pt \
      --agent.max-iterations 4000 \
      --agent.experiment-name d2_walk --agent.run-name jointrw
"""

from __future__ import annotations

import os
import pathlib
import sys

import torch
import tyro

import mjlab
import mjlab.tasks  # noqa: F401  - populates the task registry
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.registry import list_tasks


def motion_joint_position_error_exp(
    env, command_name: str, std: float
) -> torch.Tensor:
    """Joint-tracking reward: exp(-||q - q_ref||^2 / std^2).

    Mirrors mjlab's motion_* exp-kernel terms (sum of squares over the
    tracked dimension, exp(-error / std^2)).
    """
    command = env.command_manager.get_term(command_name)
    error = torch.sum(
        torch.square(command.joint_pos - command.robot_joint_pos), dim=-1
    )
    return torch.exp(-error / std**2)


_SUPERCIP_OFFSETS: list[int] | None = None


def _supercip_offsets(motion_file) -> list[int] | None:
    """Segment offsets from GETUP_SUPERCIP_OFFSETS or the sidecar file
    `<motion_file>.offsets.txt` written by build_supercip.py."""
    env = os.environ.get("GETUP_SUPERCIP_OFFSETS")
    if env:
        return [int(x) for x in env.split(",") if x.strip()]
    sidecar = pathlib.Path(str(motion_file) + ".offsets.txt")
    if sidecar.exists():
        return [int(x) for x in sidecar.read_text().replace("\n", ",").split(",")
                if x.strip()]
    return None


def _install_supercip_patch(offsets: list[int]) -> None:
    """Random-segment resets for supercip training (build_supercip.py).

    Only _uniform_sampling is overridden (pick a random segment offset
    per reset); all other MotionCommand logic - state write at reset,
    wraparound resample - is inherited. Requires the command cfg
    sampling_mode="uniform". Fails loud on mjlab versions without
    _uniform_sampling rather than silently training wrong.
    """
    global _SUPERCIP_OFFSETS
    _SUPERCIP_OFFSETS = list(offsets)
    offsets_t = torch.tensor(_SUPERCIP_OFFSETS, dtype=torch.long)

    from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

    if not hasattr(MotionCommand, "_uniform_sampling"):
        raise RuntimeError(
            "mjlab MotionCommand has no _uniform_sampling; supercip "
            "patch unsupported on this mjlab version"
        )

    class _SuperClipMotionCommand(MotionCommand):
        def _uniform_sampling(self, env_ids):
            idx = torch.arange(self.num_envs, device=self.device)
            if env_ids is not None:
                idx = idx[env_ids]
            picks = offsets_t.to(self.device)
            sel = picks[torch.randint(len(picks), (len(idx),),
                                       device=self.device)]
            self.time_steps[idx] = sel

    def _build(self, env):
        return _SuperClipMotionCommand(self, env)

    MotionCommandCfg.build = _build
    print(f"[INFO] Supercip patch installed ({len(offsets)} segments).")


def main() -> None:
    # Same two-stage tyro parse as mjlab.scripts.train.main().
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

    # Inject the joint-position tracking reward (not shipped by mjlab).
    # weight 1.5: w=2.0 broke stability (30 dones, anchor 0.61 - joint
    # term outcompeted the 0.5-weight anchor term) though it reached
    # steady-state joint 0.2365; w=1.0 is stable (dones 0, anchor 0.286)
    # but slow (-0.035 mean/6k). 1.5 = 3:1 joint:anchor pressure, between
    # the proven-stable 2:1 and the broken 4:1. Revert to 1.0 if dones > 0.
    # GETUP_JOINT_STD/WEIGHT env overrides (defaults = walking values).
    # Get-up probe1 diagnosis: std=0.5 exp kernel is gradient-dead at
    # get-up joint L2 ~1.3 (reward saturated 0.0068, joints never tracked);
    # std=1.0 keeps gradient alive there while staying responsive at 0.3.
    joint_std = float(os.environ.get("GETUP_JOINT_STD", "0.5"))
    joint_weight = float(os.environ.get("GETUP_JOINT_WEIGHT", "1.5"))
    args.env.rewards["motion_joint_pos"] = RewardTermCfg(
        func=motion_joint_position_error_exp,
        weight=joint_weight,
        params={"command_name": "motion", "std": joint_std},
    )
    print(
        f"[INFO] Injected reward term motion_joint_pos "
        f"(weight={joint_weight}, std={joint_std}) "
        "- mjlab ships no joint-angle term."
    )

    # Train under the eval protocol. Eval envs start at clip frame 0
    # (time_steps=zeros, play mode never resets) and run all 1500 steps;
    # training used adaptive random starts with 10 s (500-step)
    # episodes, so frames 0-150 were only reached by ~1/1500 of resets.
    # [seg] showed joint L2 0.765 in steps 0-150 vs 0.26 elsewhere - that
    # cold-start block alone holds the mean at 0.311 (> 0.3 gate).
    # sampling_mode="start" + episode_length 30 s = every episode is a
    # full-clip replay from the start (init_at_random_ep_len desyncs
    # envs, keeping frame coverage uniform overall).
    # Supercip multi-clip mode (GETUP_SUPERCIP_OFFSETS env or
    # <motion_file>.offsets.txt sidecar): random segment offset per
    # reset via _uniform_sampling patch; episode length should equal
    # the segment length (GETUP_EPISODE_LENGTH_S=seg_frames/50) so
    # episodes never cross a segment boundary. Otherwise single-clip
    # eval-matched start sampling (see comment above).
    episode_length_s = float(os.environ.get("GETUP_EPISODE_LENGTH_S", "30.0"))
    offsets = _supercip_offsets(args.env.commands["motion"].motion_file)
    if offsets:
        _install_supercip_patch(offsets)
        args.env.commands["motion"].sampling_mode = "uniform"
        args.env.episode_length_s = episode_length_s
        print(
            "[INFO] Supercip sampling: uniform->random segment offsets "
            f"({len(offsets)} segments), "
            f"episode_length_s={episode_length_s}."
        )
    else:
        args.env.commands["motion"].sampling_mode = "start"
        args.env.episode_length_s = episode_length_s
        print(
            "[INFO] Eval-matched sampling: motion sampling_mode=start, "
            f"episode_length_s={episode_length_s} (full-clip replays "
            "from frame 0)."
        )

    launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
    main()
