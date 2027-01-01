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
    ap.add_argument(
        "--ghost-dump",
        default="",
        help="write per-step env0 ghost-vs-real CSV to this path "
        "(anchor/foot pos+vel, yaw, stance flags, joint err per step); "
        "also prints a per-touchdown stride table for env0",
    )
    args = ap.parse_args()
    print(f"[eval] motion: {args.motion}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    from mjlab_train_vision import (
        add_elevmap_sensor,
        apply_sim_contact_budget,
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
    apply_sim_contact_budget(env_cfg)
    env_cfg.scene.spec_fn = regroup_terrain_geoms
    env_cfg.scene.sensors = tuple(env_cfg.scene.sensors) + (make_scan_sensor(),)
    add_elevmap_sensor(env_cfg)
    if args.terrain:
        env_cfg.scene.terrain = make_low_terrain()
        print("[eval] terrain: generator (spec in [terrain] line above)")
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
    _force_origin = os.environ.get("G1_PMT_FORCE_ORIGIN", "").strip()
    if _force_origin:
        _xyz = [float(v) for v in _force_origin.split(",")]
        env.scene.env_origins[:] = torch.tensor(
            _xyz, device=device, dtype=torch.float32
        )
        print(f"[eval] force-origin -> {_xyz} (TCRS alignment)")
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
    # [ghost] ghost-vs-real trajectory decomposition (see print block).
    ghost_ref_anchor: list[torch.Tensor] = []
    ghost_rob_anchor: list[torch.Tensor] = []
    ghost_ref_avel: list[torch.Tensor] = []
    ghost_rob_avel: list[torch.Tensor] = []
    ghost_ref_ank: list[torch.Tensor] = []
    ghost_rob_ank: list[torch.Tensor] = []
    ghost_ref_ankv: list[torch.Tensor] = []
    ghost_rob_ankv: list[torch.Tensor] = []
    ghost_dones: list[np.ndarray] = []
    ghost_rows: list[list[float]] = []

    def _yaw(q: torch.Tensor) -> torch.Tensor:
        # wxyz quaternion -> yaw (world z rotation), tensor-safe
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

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
            ghost_ref_anchor.append(cmd.anchor_pos_w[:, :2].detach().float().cpu())
            ghost_rob_anchor.append(
                cmd.robot_anchor_pos_w[:, :2].detach().float().cpu()
            )
            ghost_ref_avel.append(cmd.anchor_lin_vel_w[:, :2].detach().float().cpu())
            ghost_rob_avel.append(
                cmd.robot_anchor_lin_vel_w[:, :2].detach().float().cpu()
            )
            # ankle_roll bodies at tracked-body indices 3 (L) and 6 (R)
            ghost_ref_ank.append(cmd.body_pos_w[:, [3, 6]].detach().float().cpu())
            ghost_rob_ank.append(
                cmd.robot_body_pos_w[:, [3, 6]].detach().float().cpu()
            )
            ghost_ref_ankv.append(cmd.body_lin_vel_w[:, [3, 6]].detach().float().cpu())
            ghost_rob_ankv.append(
                cmd.robot_body_lin_vel_w[:, [3, 6]].detach().float().cpu()
            )
            ghost_dones.append(d.copy())
            if args.ghost_dump:
                _ry_t = _yaw(cmd.anchor_quat_w[0])
                _py_t = _yaw(cmd.robot_anchor_quat_w[0])
                _ye_t = torch.atan2(
                    torch.sin(_py_t - _ry_t), torch.cos(_py_t - _ry_t)
                )
                _rs = torch.linalg.norm(cmd.body_lin_vel_w[0, [3, 6], :2], dim=-1)
                _ps = torch.linalg.norm(
                    cmd.robot_body_lin_vel_w[0, [3, 6], :2], dim=-1
                )
                _rstance = (
                    (_rs < 0.25) & (cmd.body_pos_w[0, [3, 6], 2] < 0.15)
                ).float()
                _pstance = (
                    (_ps < 0.25) & (cmd.robot_body_pos_w[0, [3, 6], 2] < 0.15)
                ).float()
                ghost_rows.append(
                    [
                        float(step_i),
                        step_i * 0.02,
                        *[float(v) for v in cmd.anchor_pos_w[0]],
                        *[float(v) for v in cmd.robot_anchor_pos_w[0]],
                        float(
                            torch.norm(
                                cmd.anchor_pos_w[0] - cmd.robot_anchor_pos_w[0]
                            )
                        ),
                        *[float(v) for v in cmd.anchor_lin_vel_w[0, :2]],
                        *[float(v) for v in cmd.robot_anchor_lin_vel_w[0, :2]],
                        float(_ry_t),
                        float(_py_t),
                        float(_ye_t),
                        *[float(v) for v in cmd.body_pos_w[0, 3]],
                        *[float(v) for v in cmd.robot_body_pos_w[0, 3]],
                        *[float(v) for v in cmd.body_pos_w[0, 6]],
                        *[float(v) for v in cmd.robot_body_pos_w[0, 6]],
                        float(_rs[0]),
                        float(_ps[0]),
                        float(_rs[1]),
                        float(_ps[1]),
                        float(_rstance[0]),
                        float(_pstance[0]),
                        float(_rstance[1]),
                        float(_pstance[1]),
                        float(
                            torch.norm(cmd.joint_pos[0] - cmd.robot_joint_pos[0])
                        ),
                        float(d[0]),
                    ]
                )

    env.close()
    if args.ghost_dump and ghost_rows:
        import csv as _csv

        _hdr = (
            "step,t_s,ref_ax,ref_ay,ref_az,rob_ax,rob_ay,rob_az,anchor_err,"
            "ref_avx,ref_avy,rob_avx,rob_avy,ref_yaw,rob_yaw,yaw_err,"
            "ref_lx,ref_ly,ref_lz,rob_lx,rob_ly,rob_lz,"
            "ref_rx,ref_ry,ref_rz,rob_rx,rob_ry,rob_rz,"
            "ref_lspd,rob_lspd,ref_rspd,rob_rspd,"
            "ref_lstance,rob_lstance,ref_rstance,rob_rstance,"
            "joint_l2_env0,done_env0"
        ).split(",")
        with open(args.ghost_dump, "w", newline="") as _f:
            _w = _csv.writer(_f)
            _w.writerow(_hdr)
            _w.writerows(ghost_rows)
        print(
            f"[ghost] wrote per-step CSV: {args.ghost_dump} "
            f"({len(ghost_rows)} rows, env0)"
        )

    je_a, ae_a, be_a = np.array(je), np.array(ae), np.array(be)
    are_a, alve_a, aave_a = np.array(are), np.array(alve), np.array(aave)
    print(f"[track] joint_pos err  mean={je_a.mean():.4f} rad  final={je_a[-1]:.4f}")
    print(f"[track] anchor_pos err mean={ae_a.mean():.4f} m   final={ae_a[-1]:.4f}")
    print(f"[track] body_pos  err  mean={be_a.mean():.4f} m   final={be_a[-1]:.4f}")
    print(f"[track] anchor_rot err mean={are_a.mean():.4f} rad  final={are_a[-1]:.4f}")
    print(f"[track] anchor_lin_vel err mean={alve_a.mean():.4f} m/s  final={alve_a[-1]:.4f}")
    print(f"[track] anchor_ang_vel err mean={aave_a.mean():.4f} rad/s  final={aave_a[-1]:.4f}")
    # [ghost] ghost-vs-real decomposition: the policy can pose-match
    # (joint/body small) yet not translate. These signals discriminate
    # short stride (placement/stride err), stance slip (foot slides
    # during ref stance), timing (double-support fraction), and
    # heading (velocity-direction agreement) as the cause.
    try:
        RA = torch.stack(ghost_ref_anchor).numpy()  # (T,B,2) anchor xy
        PA = torch.stack(ghost_rob_anchor).numpy()
        RV = torch.stack(ghost_ref_avel).numpy()
        PV = torch.stack(ghost_rob_avel).numpy()
        RK = torch.stack(ghost_ref_ank).numpy()  # (T,B,2feet,3)
        PK = torch.stack(ghost_rob_ank).numpy()
        RKV = torch.stack(ghost_ref_ankv).numpy()
        PKV = torch.stack(ghost_rob_ankv).numpy()
        DN = np.stack(ghost_dones)  # (T,B) bool

        def _path(P):
            dd = np.linalg.norm(np.diff(P, axis=0), axis=-1)
            dd[DN[1:]] = 0.0  # reset jumps are not travel
            return float(dd.sum(axis=0).mean())

        ref_path, rob_path = _path(RA), _path(PA)
        rs = np.linalg.norm(RV, axis=-1)
        ps = np.linalg.norm(PV, axis=-1)
        m = (rs > 0.1) & ~DN
        cosang = np.sum(RV * PV, axis=-1) / np.maximum(rs * ps, 1e-9)
        cos_mean = float(cosang[m].mean()) if m.any() else float("nan")
        spd_ref = float(rs[m].mean()) if m.any() else float("nan")
        spd_rob = float(ps[m].mean()) if m.any() else float("nan")
        r_ank_spd = np.linalg.norm(RKV[..., :2], axis=-1)  # (T,B,2)
        p_ank_spd = np.linalg.norm(PKV[..., :2], axis=-1)
        ref_stance = (r_ank_spd < 0.25) & (RK[..., 2] < 0.15) & ~DN[..., None]
        slip = (
            float(p_ank_spd[ref_stance].mean())
            if ref_stance.any()
            else float("nan")
        )
        onset = np.zeros_like(ref_stance)
        onset[1:] = ref_stance[1:] & ~ref_stance[:-1]
        onset &= ~DN[..., None]
        if onset.any():
            terr = np.linalg.norm(PK[..., :2] - RK[..., :2], axis=-1)[onset]
            touchdown_err = float(np.median(terr))
        else:
            touchdown_err = float("nan")

        def _stride(Kpos):
            vals = []
            for b in range(Kpos.shape[1]):
                for f in range(2):
                    idx = np.where(onset[:, b, f])[0]
                    for i, j in zip(idx[:-1], idx[1:]):
                        if DN[i + 1 : j + 1, b].any():
                            continue
                        vals.append(
                            float(
                                np.linalg.norm(
                                    Kpos[j, b, f, :2] - Kpos[i, b, f, :2]
                                )
                            )
                        )
            return float(np.mean(vals)) if vals else float("nan")

        ref_stride, rob_stride = _stride(RK), _stride(PK)
        rob_stance = (p_ank_spd < 0.25) & (PK[..., 2] < 0.15) & ~DN[..., None]
        ds_ref = float(ref_stance.all(axis=-1).mean())
        ds_rob = float(rob_stance.all(axis=-1).mean())
        print(
            f"[ghost] pathlen ref={ref_path:.2f} m robot={rob_path:.2f} m "
            f"ratio={rob_path / max(ref_path, 1e-9):.3f}"
        )
        print(
            f"[ghost] speed(ref-moving) ref={spd_ref:.3f} robot={spd_rob:.3f} "
            f"m/s  vel-direction cos={cos_mean:.3f}"
        )
        print(
            f"[ghost] stance-slip={slip:.3f} m/s  "
            f"touchdown-err(median)={touchdown_err:.3f} m"
        )
        print(
            f"[ghost] stride ref={ref_stride:.3f} m robot={rob_stride:.3f} m  "
            f"double-support ref={ds_ref:.3f} robot={ds_rob:.3f}"
        )
        if args.ghost_dump:
            print(
                "[ghost-stride] env0 per-touchdown: foot t_s ghost(x,y) "
                "robot(x,y) err gstride rstride slip"
            )
            for f in range(2):
                idx = np.where(onset[:, 0, f])[0]
                prev = None
                for j in idx:
                    k = int(j)
                    while k + 1 < len(ref_stance) and ref_stance[k + 1, 0, f]:
                        k += 1
                    seg = PKV[j : k + 1, 0, f, :2]
                    sl = (
                        float(np.linalg.norm(seg, axis=-1).mean())
                        if len(seg)
                        else float("nan")
                    )
                    gs = (
                        float(
                            np.linalg.norm(RK[j, 0, f, :2] - RK[prev, 0, f, :2])
                        )
                        if prev is not None
                        else float("nan")
                    )
                    rs_ = (
                        float(
                            np.linalg.norm(PK[j, 0, f, :2] - PK[prev, 0, f, :2])
                        )
                        if prev is not None
                        else float("nan")
                    )
                    err = float(
                        np.linalg.norm(PK[j, 0, f, :2] - RK[j, 0, f, :2])
                    )
                    print(
                        f"[ghost-stride] {'L' if f == 0 else 'R'} t={j * 0.02:6.2f} "
                        f"ghost=({RK[j, 0, f, 0]:6.2f},{RK[j, 0, f, 1]:6.2f}) "
                        f"robot=({PK[j, 0, f, 0]:6.2f},{PK[j, 0, f, 1]:6.2f}) "
                        f"err={err:.3f} gstride={gs:.3f} rstride={rs_:.3f} "
                        f"slip={sl:.3f}"
                    )
                    prev = int(j)
    except Exception as e:
        print(f"[ghost] analysis failed: {e!r}")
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
