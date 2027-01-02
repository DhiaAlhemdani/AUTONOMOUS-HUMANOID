"""Laptop-side decisive controls (mjlab venv, from ~/PMT):

  parity - build the training env (flat, PMT six-input obs groups),
           reset (frame 0), permute obs MJCF->BFS via the training
           actor's own _permute_obs, and diff slice-by-slice against
           the g1_sim runtime step-0 feed dump (diag --dump-feed0).
           Any slice with max|diff| >> 1e-4 is a feed bug.
  ref    - feedforward reference-tracking rollout in mjlab itself:
           action = (q_ref(t)-default)/G1_ACTION_SCALE each step
           (PD targets == q_ref, no policy). Fall time here vs the
           g1_sim ref-track fall (0.6 s) splits plant vs policy path.
  onnx   - rollout the exported ONNX policy inside this mjlab env
           (MJCF obs permuted to BFS, BFS action permuted back). If it
           walks here but falls in g1_sim, the remaining fault is the
           g1_sim plant/rollout dynamics, not feed or export.

Run (laptop):
  source ~/mjlab-venv/bin/activate
  python3 ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/diag_mjlab_parity.py \
      --mode parity --motion ~/g1_pmt/walk1s2_walkwin_mjlab.npz
  python3 ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/diag_mjlab_parity.py \
      --mode ref --motion ~/g1_pmt/walk1s2_walkwin_mjlab.npz

--motion is the MJCF-order (mjlab) clip npz -- the converter source
that produced walkwin_bfs.npz for g1_sim.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def _neutralize(cfg) -> None:
    """Match the runtime's fixed setup (dump_mjlab_flat_obs pattern)."""
    try:
        cfg.events["foot_friction"].params["ranges"] = (0.6, 0.6)
    except Exception:
        pass
    for ev in ("base_com", "encoder_bias"):
        cfg.events.pop(ev, None)
    mc = cfg.commands["motion"]
    for attr, val in (("joint_position_range", (0.0, 0.0)),
                      ("pose_range", None), ("velocity_range", None),
                      ("joint_velocity_range", (0.0, 0.0))):
        if hasattr(mc, attr):
            try:
                setattr(mc, attr, val if val is not None else
                        {k: (0.0, 0.0) for k in
                         ("x", "y", "z", "roll", "pitch", "yaw")})
            except Exception as e:
                print(f"[parity] WARN could not zero {attr}: {e}")
    if hasattr(mc, "sampling_mode"):
        mc.sampling_mode = "start"
        print("[parity] sampling_mode=start (reset at clip frame 0)")


def _pitch_roll(quat_wxyz):
    # Proper ZYX Euler decomposition (see diag_pmt_spawn._pitch_roll_deg):
    # the previous atan2 forms were not yaw-invariant and printed
    # spurious +/-170 deg "roll" at yawed headings.
    w, x, y, z = [float(v) for v in quat_wxyz]
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - x * z), -1.0, 1.0)))
    roll = np.degrees(np.arctan2(2.0 * (w * x + y * z),
                                 1.0 - 2.0 * (x * x + y * y)))
    return pitch, roll, 1.0 - 2.0 * (x * x + y * y)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["parity", "ref", "onnx"], required=True)
    ap.add_argument("--motion", required=True,
                    help="MJCF-order mjlab clip npz (converter source)")
    ap.add_argument("--runtime-feed", default=os.path.expanduser(
        "~/AUTONOMOUS-HUMANOID/diag_out/runtime_feed0.npz"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--onnx", default=os.path.expanduser("~/g1_pmt/grafted_a.onnx"),
                    help="exported BFS 6-input ONNX (--mode onnx)")
    ap.add_argument("--dump-traj", default=None,
                    help="onnx mode: write per-step trajectory npz to this path")
    args = ap.parse_args()

    tools_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, tools_dir)
    sys.path.insert(0, os.path.expanduser("~/PMT"))

    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.tracking.config.g1.env_cfgs import (
        unitree_g1_flat_tracking_env_cfg,
    )
    from mjlab_train_vision import (apply_sim_contact_budget,
                                    make_pmt_observations, make_scan_sensor,
                                    regroup_terrain_geoms)

    cfg = unitree_g1_flat_tracking_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.commands["motion"].motion_file = os.path.expanduser(args.motion)
    _neutralize(cfg)
    cfg.observations = make_pmt_observations()
    apply_sim_contact_budget(cfg)
    cfg.scene.spec_fn = regroup_terrain_geoms
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (make_scan_sensor(),)

    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    unwrapped = env.unwrapped
    obs = env.reset()[0]
    cmd = unwrapped.command_manager.get_term("motion")
    print(f"[parity] reset time_steps={cmd.time_steps.tolist()} "
          f"obs groups={ {k: tuple(v.shape) for k, v in obs.items()} }",
          flush=True)

    if args.mode == "parity":
        from pmt_vision_models import _permute_obs
        permuted = _permute_obs({k: v for k, v in obs.items()})
        rt = np.load(args.runtime_feed)
        print(f"[parity] runtime feed keys={sorted(rt.files)}")
        slices = {"policy": [("cmd", 0, 580), ("sonic", 580, 1160),
                             ("ang", 1160, 1190), ("jp", 1190, 1480),
                             ("jv", 1480, 1770), ("act", 1770, 2060)]}
        for name in ("policy", "proprio", "proprio_history",
                     "command_window", "motion_anchor_delta_window",
                     "vision"):
            mj = permuted[name].detach().cpu().numpy().astype(np.float64)
            rv = np.asarray(rt[name], dtype=np.float64)
            if mj.shape != rv.shape:
                print(f"[parity] {name}: SHAPE mjlab={mj.shape} runtime={rv.shape}")
                continue
            d = np.abs(mj - rv)
            _am = np.unravel_index(int(np.argmax(d)), d.shape)
            print(f"[parity] {name}: max|diff|={d.max():.3e} "
                  f"mean|diff|={d.mean():.3e} argmax={_am} "
                  f"mjlab={mj[_am]:+.6g} runtime={rv[_am]:+.6g}")
            for sname, lo, hi in slices.get(name, []):
                block = d.reshape(-1)[lo:hi]
                print(f"[parity]   policy.{sname}: max|diff|={block.max():.3e}")
                # cmd/sonic are 10 historical/lookahead rows of 58;
                # per-row maxima expose a one-frame phase shift vs a
                # single bad joint/channel.
                if hi - lo == 580:
                    rows = block.reshape(10, 58).max(axis=1)
                    print("[parity]     rows max|diff|: " +
                          " ".join(f"{v:.2e}" for v in rows))
            if name == "command_window":
                rows = d[0].max(axis=1)
                print("[parity]   command_window rows max|diff|: " +
                      " ".join(f"{v:.2e}" for v in rows))
        return 0

    if args.mode == "onnx":
        import onnxruntime as ort

        from pmt_vision_models import _ACT_IDX, _permute_obs

        sess = ort.InferenceSession(
            os.path.expanduser(args.onnx), providers=["CPUExecutionProvider"]
        )
        feed_keys = (
            "policy",
            "proprio",
            "proprio_history",
            "command_window",
            "motion_anchor_delta_window",
            "vision",
        )
        robot = unwrapped.scene["robot"]
        fall_t = None
        last_action = None
        _traj = {"t": [], "root_pos": [], "root_quat": [], "joint_pos": [],
                 "joint_vel": [], "action": []}
        if args.dump_traj:
            _traj["t"].append(0.0)
            _traj["root_pos"].append(
                robot.data.root_link_pos_w[0].detach().cpu().numpy().copy())
            _traj["root_quat"].append(
                robot.data.root_link_quat_w[0].detach().cpu().numpy().copy())
            _traj["joint_pos"].append(
                robot.data.joint_pos[0].detach().cpu().numpy().copy())  # MJCF
            _traj["joint_vel"].append(
                robot.data.joint_vel[0].detach().cpu().numpy().copy())
        for i in range(args.steps):
            permuted = _permute_obs(obs)
            feed = {
                k: permuted[k].detach().cpu().numpy().astype(np.float32)
                for k in feed_keys
            }
            a_bfs = sess.run(
                [o.name for o in sess.get_outputs()], feed
            )[0].astype(np.float64).reshape(-1)
            if a_bfs.shape != (29,) or not np.isfinite(a_bfs).all():
                raise RuntimeError(f"bad ONNX action at step {i}: {a_bfs}")
            last_action = a_bfs
            a_mj = a_bfs[_ACT_IDX]
            _out = env.step(
                torch.tensor(a_mj, dtype=torch.float32).unsqueeze(0)
            )
            obs = _out[0]
            if len(_out) == 5:      # (obs, rew, terminated, truncated, extras)
                done = _out[2] | _out[3]
            else:                   # (obs, rew, done, extras)
                done = _out[2]
            if args.dump_traj:
                _traj["t"].append((i + 1) * 0.02)
                _traj["root_pos"].append(
                    robot.data.root_link_pos_w[0].detach().cpu().numpy().copy())
                _traj["root_quat"].append(
                    robot.data.root_link_quat_w[0].detach().cpu().numpy().copy())
                _traj["joint_pos"].append(
                    robot.data.joint_pos[0].detach().cpu().numpy().copy())
                _traj["joint_vel"].append(
                    robot.data.joint_vel[0].detach().cpu().numpy().copy())
                _traj["action"].append(a_bfs.copy())
            if i % 5 == 0 or i == args.steps - 1 or bool(done.any()):
                pos = robot.data.root_link_pos_w[0].detach().cpu().numpy()
                quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
                pitch, roll, up_z = _pitch_roll(quat)
                print(f"[onnx] step{i} t={i * 0.02:.2f} "
                      f"clip={int(cmd.time_steps[0].item())} "
                      f"root=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}) "
                      f"pitch={pitch:+.1f} roll={roll:+.1f} up_z={up_z:.2f} "
                      f"act_absmax={np.abs(last_action).max():.2f} "
                      f"act_argmax={int(np.argmax(np.abs(last_action)))} "
                      f"done={bool(done.any())}", flush=True)
                if i == 0:
                    print("[onnx] action0 vec=" +
                          " ".join(f"{v:+.2f}" for v in last_action), flush=True)
                if up_z < 0.6 or pos[2] < 0.35:
                    fall_t = i * 0.02
                    break
            if bool(done.any()):
                print(f"[onnx] env done at step {i} (termination fired)")
                fall_t = i * 0.02
                break
        survived = args.steps * 0.02 if fall_t is None else fall_t
        print(f"[onnx] DIAG_MJLAB_ONNX_DONE fall_t={fall_t} survived_t={survived:.2f}")
        if args.dump_traj and _traj["t"]:
            np.savez(
                os.path.expanduser(args.dump_traj),
                t=np.asarray(_traj["t"]),
                root_pos=np.asarray(_traj["root_pos"]),
                root_quat=np.asarray(_traj["root_quat"]),
                joint_pos=np.asarray(_traj["joint_pos"]),   # MJCF order
                joint_vel=np.asarray(_traj["joint_vel"]),   # MJCF order
                action=np.asarray(_traj["action"]),          # BFS order
                clip_root0=np.asarray(_traj["root_pos"][0]))
            print(f"[onnx] DIAG_TRAJ wrote {args.dump_traj} "
                  f"steps={len(_traj['t'])}", flush=True)
        return 0

    # --- ref mode: feedforward q_ref tracking in mjlab itself ---
    robot = unwrapped.scene["robot"]
    clip = np.load(os.path.expanduser(args.motion))
    jp_clip = np.asarray(clip["joint_pos"], dtype=np.float64)
    default = robot.data.default_joint_pos[0].detach().cpu().numpy().astype(np.float64)
    term = unwrapped.action_manager.get_term("joint_pos")
    scale = None
    for attr in ("_scale", "scale"):
        v = getattr(term, attr, None)
        if isinstance(v, torch.Tensor) and v.numel() == default.shape[0]:
            scale = v.detach().cpu().numpy().astype(np.float64).reshape(-1)
            break
    if scale is None:
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
        names = list(robot.joint_names)
        scale = np.array([G1_ACTION_SCALE[n] for n in names], dtype=np.float64)
        print(f"[ref] scale from G1_ACTION_SCALE by joint_names ({len(names)} names)")
    print(f"[ref] default[:4]={default[:4]} scale[:4]={scale[:4]} "
          f"joint_names[:4]={list(robot.joint_names)[:4]}", flush=True)
    fall_t = None
    for i in range(args.steps):
        t = int(cmd.time_steps[0].item())
        a = (jp_clip[t] - default) / scale
        _out = env.step(torch.tensor(a, dtype=torch.float32).unsqueeze(0))
        obs = _out[0]
        if len(_out) == 5:      # (obs, rew, terminated, truncated, extras)
            done = _out[2] | _out[3]
        else:                   # (obs, rew, done, extras)
            done = _out[2]
        if i % 5 == 0 or i == args.steps - 1 or bool(done.any()):
            pos = robot.data.root_link_pos_w[0].detach().cpu().numpy()
            quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
            pitch, roll, up_z = _pitch_roll(quat)
            print(f"[ref] step{i} t={i * 0.02:.2f} clip={t} "
                  f"root=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}) "
                  f"pitch={pitch:+.1f} roll={roll:+.1f} up_z={up_z:.2f} "
                  f"done={bool(done.any())}", flush=True)
            if up_z < 0.6 or pos[2] < 0.35:
                fall_t = i * 0.02
                break
        if bool(done.any()):
            print(f"[ref] env done at step {i} (termination fired)")
            fall_t = i * 0.02
            break
    print(f"[ref] DIAG_MJLAB_REF_DONE fall_t={fall_t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
