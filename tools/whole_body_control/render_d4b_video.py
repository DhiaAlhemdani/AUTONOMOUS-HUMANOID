"""Render a D4b PMT-vision checkpoint walking the clip to an mp4.

Same env/agent construction as ``mjlab_eval_vision.py`` (D4b obs contract:
6 actor groups + torso scan sensor + terrain geom regroup + PmtVision
wrappers), but steps the policy while collecting offscreen RGB frames
(``render_mode="rgb_array"`` -> ``env.render()``) and streams them to an
mp4 via imageio-ffmpeg (a hard mjlab dependency).

Run (mjlab venv; script dir lands on sys.path so siblings import):

  WANDB_MODE=offline ~/mjlab-venv/bin/python \\
      ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/render_d4b_video.py \\
      --ckpt ~/PMT/logs/rsl_rl/d4b_vision/<run>/model_XXXX.pt \\
      --motion ~/g1_pmt/walk1_mjlab.npz --out ~/g1_pmt/d4b_walk.mp4

--terrain renders on the generator terrain (flat 50% + box grid 50%).
Default 1 env = clean single-robot shot (camera tracks env 0).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Tracking-Flat-Unitree-G1")
    ap.add_argument("--ckpt", required=True, help="local rsl_rl model_*.pt (vision)")
    ap.add_argument("--motion", required=True, help="mjlab-ORDER npz")
    ap.add_argument("--out", default=os.path.expanduser("~/g1_pmt/d4b_walk.mp4"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--stride", type=int, default=2, help="render every N steps (2 = 25 fps)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--distance", type=float, default=5.0)
    ap.add_argument("--azimuth", type=float, default=90.0)
    ap.add_argument("--elevation", type=float, default=-30.0)
    ap.add_argument("--terrain", action="store_true", help="generator terrain")
    ap.add_argument(
        "--static-camera",
        action="store_true",
        help="fixed camera at --lookat instead of tracking the robot "
        "(makes translation and the ghost gap unambiguous)",
    )
    ap.add_argument(
        "--lookat",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 1.0],
        metavar=("X", "Y", "Z"),
        help="static camera lookat point (default 0 0 1)",
    )
    ap.add_argument(
        "--center-env",
        action="store_true",
        help="spawn env0 at the exact terrain-scene center (centroid of "
        "patch centers; requires --terrain); placement verified against "
        "the robot root after reset, fails loud on mismatch",
    )
    ap.add_argument(
        "--no-reset",
        action="store_true",
        help="end the clip at the first termination instead of letting "
        "the wrapper auto-reset (teleport cut in frame)",
    )
    ap.add_argument(
        "--push",
        action="store_true",
        help="re-enable push_robot at TRAINING strength (kicks every 1-3 s); "
        "renders the balance-recovery behaviour",
    )
    ap.add_argument(
        "--push-speed",
        type=float,
        default=None,
        help="x/y kick magnitude in m/s (default: training 0.5); requires --push",
    )
    args = ap.parse_args()
    print(f"[video] motion: {args.motion}")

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

    # D4b obs contract: same patches as mjlab_eval_vision.py.
    env_cfg.observations = make_pmt_observations()
    env_cfg.scene.spec_fn = regroup_terrain_geoms
    env_cfg.scene.sensors = tuple(env_cfg.scene.sensors) + (make_scan_sensor(),)
    if args.terrain:
        env_cfg.scene.terrain = make_low_terrain()
        _grid_max = os.environ.get("G1_PMT_TERRAIN_GRID_MAX", "0.08")
        print(f"[video] terrain: generator (flat 50% + grid<={_grid_max}m 50%)")
    else:
        print("[video] terrain: plane")

    if args.push:
        base_cfg = load_env_cfg(args.task, play=False)
        env_cfg.events["push_robot"] = base_cfg.events["push_robot"]
        vr = base_cfg.events["push_robot"].params["velocity_range"]
        if args.push_speed is not None:
            vr["x"] = (-args.push_speed, args.push_speed)
            vr["y"] = (-args.push_speed, args.push_speed)
        print(f"[video] push_robot ON: {vr}")

    # Offscreen camera.
    env_cfg.viewer.height = args.height
    env_cfg.viewer.width = args.width
    env_cfg.viewer.distance = args.distance
    env_cfg.viewer.azimuth = args.azimuth
    env_cfg.viewer.elevation = args.elevation
    if args.static_camera:
        from mjlab.viewer.viewer_config import ViewerConfig

        env_cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
        env_cfg.viewer.lookat = tuple(args.lookat)
        print(f"[video] static camera at lookat {tuple(args.lookat)}")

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

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
    center_target = None
    if args.center_env:
        if not args.terrain:
            raise SystemExit("--center-env requires --terrain")
        terr = raw_env.scene.terrain
        patch_origins = terr.terrain_origins.reshape(-1, 3)
        centroid = patch_origins.mean(dim=0)
        idx = int(torch.argmin(((patch_origins - centroid) ** 2).sum(dim=1)))
        # Exact scene center in xy (centroid of patch centers); z from the
        # nearest patch (its platform height). The old nearest-patch spawn
        # landed 8 m off-center on this even-column grid (no center patch
        # exists at 3 rows x 2 cols) — owner-spotted in the grafted_a
        # @0.15 clip, 2027-01-01.
        center_target = centroid.clone()
        center_target[2] = patch_origins[idx][2]
        old = raw_env.scene.env_origins[0].clone()
        # Write via the terrain entity tensor (scene.env_origins may be a
        # copy in some mjlab versions, silently no-oping a property write).
        terr.env_origins[0] = center_target
        readback = raw_env.scene.env_origins[0]
        print(
            f"[video] center-env: origin {old.tolist()} -> "
            f"{center_target.tolist()} (scene center xy; nearest patch "
            f"{idx}/{patch_origins.shape[0]} for z; readback "
            f"{readback.tolist()})"
        )
        if not torch.allclose(readback, center_target, atol=1e-4):
            raise SystemExit(
                "[video] center-env FAILED: env_origins write did not stick "
                f"(readback {readback.tolist()} != target "
                f"{center_target.tolist()}); refusing to render a "
                "mis-centered clip"
            )
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    if center_target is not None:
        # Re-reset after the shift (wrapper-init reset timing varies by
        # mjlab version), then verify the ROBOT ITSELF sits at the target:
        # a print of intent is not evidence (cf. grafted_t1 numerics).
        env.reset()
        root_data = raw_env.scene["robot"].data
        root_pos = (
            root_data.root_link_pos_w[0]
            if hasattr(root_data, "root_link_pos_w")
            else root_data.root_link_pose_w[0, :3]
        )
        print(
            f"[video] center-env VERIFIED: robot root at "
            f"{root_pos.tolist()} (target xy {center_target[:2].tolist()})"
        )
        if (root_pos[:2] - center_target[:2]).abs().max().item() > 0.25:
            raise SystemExit(
                "[video] center-env FAILED: robot root is not at scene "
                f"center (root {root_pos.tolist()} vs target "
                f"{center_target.tolist()}); refusing to render"
            )

    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
    print(f"[video] loading checkpoint: {args.ckpt}")
    runner.load(args.ckpt, map_location=device)
    policy = runner.get_inference_policy(device=device)

    fps = max(1, 50 // args.stride)
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    import imageio.v2 as imageio  # imageio-ffmpeg: hard mjlab dependency

    writer = imageio.get_writer(out, fps=fps, macro_block_size=1)
    print(f"[video] rendering {args.steps} steps (every {args.stride}) -> {out} @ {fps} fps")

    obs = env.get_observations()
    n_frames = 0
    with torch.no_grad():
        for step_i in range(args.steps):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if args.no_reset and dones.any().item():
                print(f"[video] terminated at step {step_i + 1}; stopping (no reset)")
                break
            if step_i % args.stride == 0:
                frame = raw_env.render()
                if frame is None:
                    raise RuntimeError("env.render() returned None (render_mode lost?)")
                frame = np.asarray(frame)
                if frame.dtype != np.uint8:
                    frame = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
                writer.append_data(frame)
                n_frames += 1
            if (step_i + 1) % 250 == 0:
                print(f"[video] step {step_i + 1}/{args.steps} ({n_frames} frames)")

    writer.close()
    raw_env.close()
    dur = n_frames / fps
    print(f"[video] DONE: {out}  ({n_frames} frames, {dur:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
