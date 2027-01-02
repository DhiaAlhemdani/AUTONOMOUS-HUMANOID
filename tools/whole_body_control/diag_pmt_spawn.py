"""Headless PMT spawn/policy diagnostic (runs INSIDE the docker image).

Modes:
  policy - real PmtTrackingPolicy from G1_PMT_POLICY/G1_PMT_CLIP env,
           stepped at the policy rate; logs root trajectory, contacts,
           first-action stats and tracking errors until fall/timeout.
  hold   - no PMT env: passive stand (keyframe ctrl held) plant control
           on the same model/scene (isolates plant vs policy).

Vision source comes from G1_PMT_VISION_SOURCE/G1_PMT_VISION_BLIND env
(run-pmt-diag.sh sets them). Mars from G1_MARS_SCENE (1/0).

Log lines are grep-friendly: DIAG_SPAWN / DIAG_T / DIAG_ACTION0 /
DIAG_FALL / DIAG_DONE.
"""
from __future__ import annotations

import argparse
import os
import sys

import mujoco
import numpy as np


def _pitch_roll_deg(quat_wxyz):
    # Proper ZYX Euler decomposition (yaw-pitch-roll, wxyz quat):
    # pitch = asin(-R31), roll = atan2(R32, R33). The previous
    # atan2(R13, R33) / atan2(R32, R22) forms are not yaw-invariant and
    # produced spurious +/-170 deg "roll" (and false DIAG_FALL) whenever
    # the heading yawed away from world X.
    w, x, y, z = [float(v) for v in quat_wxyz]
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - x * z), -1.0, 1.0)))
    roll = np.degrees(np.arctan2(2.0 * (w * x + y * z),
                                 1.0 - 2.0 * (x * x + y * y)))
    up_z = 1.0 - 2.0 * (x * x + y * y)
    return pitch, roll, up_z


def _foot_clearances(model, data):
    """(bottom_z, terrain_z, clearance) per foot sphere, terrain via
    downward mj_ray with robot geoms masked out (groups temporarily
    reassigned, then restored). Terrain sources that mj_ray can hit:
    flat floor plane / Mars visual mesh (mj_ray cannot hit hfields)."""
    saved = model.geom_group.copy()
    robot_bodies = set()
    for g in range(model.ngeom):
        bn = model.body(model.geom_bodyid[g]).name or ""
        if bn in ("left_ankle_roll_link", "right_ankle_roll_link"):
            robot_bodies.add(bn)
    for g in range(model.ngeom):
        bn = model.body(model.geom_bodyid[g]).name or ""
        model.geom_group[g] = 0 if bn else 1
    mask = np.zeros(6, dtype=np.uint8)
    mask[1] = 1
    gid = np.zeros(1, dtype=np.int32)
    out = []
    for g in range(model.ngeom):
        bn = model.body(model.geom_bodyid[g]).name or ""
        if bn not in robot_bodies:
            continue
        if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_SPHERE):
            continue
        x, y = float(data.geom_xpos[g, 0]), float(data.geom_xpos[g, 1])
        bot = float(data.geom_xpos[g, 2] - model.geom_size[g, 0])
        d = float(mujoco.mj_ray(model, data, np.array([x, y, bot + 3.0]),
                                np.array([0.0, 0.0, -1.0]), mask, 1, -1, gid))
        tz = None if (d < 0 or d > 3.5) else bot + 3.0 - d
        out.append((bn, g, bot, tz, None if tz is None else bot - tz))
    model.geom_group[:] = saved
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["policy", "hold"], default="policy")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--dump-feed0", default=None,
                    help="policy+scan mode: write the exact step-0 vision "
                         "feed (build_vision_feed) to this .npz and exit")
    ap.add_argument("--dump-feed-frame", type=int, default=0,
                    help="clip frame used for reference/window terms in "
                         "--dump-feed0 (mjlab reset parity uses 1)")
    ap.add_argument("--dump-traj", default=None,
                    help="policy mode: write per-policy-step trajectory "
                         "(root qpos, BFS joints, prev action) to this .npz")
    ap.add_argument("--ref-track", action="store_true",
                    help="policy mode: replace ONNX output with exact "
                         "feedforward (q_ref-default)/scale so PD targets "
                         "== q_ref (plant/clip control, no policy feedback)")
    args = ap.parse_args()

    if args.mode == "hold":
        os.environ.pop("G1_PMT_POLICY", None)
        os.environ.pop("G1_PMT_CLIP", None)

    sys.path.insert(0, "/workspace/install/lib/python3.12/site-packages")
    from g1_sim.simulation import G1Simulation

    model_path = os.environ.get(
        "G1_MODEL_PATH", "/opt/humanoid/models/unitree_g1/scene.xml")
    sim = G1Simulation(model_path, with_sensors=True, motion_mode="physics",
                       with_lidar=False, physics_backend="cpu",
                       locomotion=False)
    model, data = sim.model, sim.data
    pol = sim.pmt
    mars = os.environ.get("G1_MARS_SCENE", "1") == "1"
    print(f"DIAG_SPAWN mode={args.mode} mars={mars} timestep={model.opt.timestep} "
          f"integrator={model.opt.integrator} iterations={model.opt.iterations} "
          f"period_steps={getattr(pol, 'period_steps', None)} "
          f"vision_source={getattr(pol, 'vision_source', None)} "
          f"gains_mode={getattr(pol, 'gains_mode', None)} "
          f"root_qpos={np.round(data.qpos[:7], 3).tolist()} "
          f"mars_pad_top={sim._mars_pad_top}", flush=True)
    _coll = [g for g in range(model.ngeom)
             if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
             .endswith("_collision") and int(model.geom_contype[g]) != 0]
    _feet = [g for g in _coll
             if "foot" in (mujoco.mj_id2name(
                 model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
    print(f"DIAG_SPAWN collision_port={os.environ.get('G1_PMT_COLLISION_PORT', '0')} "
          f"active_collision_geoms={len(_coll)} foot_capsules={len(_feet)} "
          f"ngeom={model.ngeom}", flush=True)
    if pol is not None and args.ref_track:
        # Substitute exact feedforward actions: _update_vision applies
        # target = default + scale*a, so a = (q_ref(frame)-default)/scale
        # makes the PD target exactly q_ref(frame). Any fall here is
        # plant/clip/PD, not policy output.
        _real = pol._session
        _pol = pol
        class _RefSession:
            def get_outputs(self):
                return _real.get_outputs()
            def run(self, names, feed):
                out = _real.run(names, feed)
                f = _pol._frame
                a = (np.asarray(_pol.clip["joint_pos"][f], dtype=np.float64)
                     - _pol._default) / _pol._scale
                return [a.astype(np.float32).reshape(1, -1)]
        pol._session = _RefSession()
        print("DIAG_SPAWN ref-track session substitution ACTIVE", flush=True)
    if pol is not None:
        _jp = pol.clip["joint_pos"]
        _legs = [0, 1, 3, 4, 9, 10, 13, 14, 17, 18]
        print("DIAG_SPAWN clip joint_pos ranges (legs): " + " ".join(
            f"j{i}=[{_jp[:, i].min():+.2f},{_jp[:, i].max():+.2f}]" for i in _legs)
            + f" | joint_vel absmax={np.abs(pol.clip['joint_vel']).max():.2f}",
            flush=True)
        print(f"DIAG_SPAWN clip_root0={np.round(pol._clip_root0, 3).tolist()} "
              f"spawn_root={np.round(pol._spawn_root_pos, 3).tolist()} "
              f"yaw_off_deg={np.degrees(pol._root_yaw_off):.1f} "
              f"root_dz={pol._root_dz:+.3f}", flush=True)
        if pol._vision and pol.vision_source in ("scan", "blind"):
            from g1_sim.pmt_policy import vision_scan
            scan = vision_scan(model, data, pol._anchor_id,
                               blind=pol._vision_blind)
            h, m = scan[:187], scan[187:]
            print(f"DIAG_SPAWN scan0 heights[min={h.min():+.2f} mean={h.mean():+.2f} "
                  f"max={h.max():+.2f}] mask_hit_frac={m.mean():.2f}", flush=True)
    for bn, g, bot, tz, clr in _foot_clearances(model, data):
        print(f"DIAG_SPAWN foot {bn}#{g} bottom={bot:+.3f} terrain={tz} "
              f"clearance={clr}", flush=True)

    def log_row(tag):
        q = data.qpos[:7]
        pitch, roll, up_z = _pitch_roll_deg(q[3:7])
        extra = ""
        if pol is not None:
            try:
                te = pol.tracking_errors()
                extra = (f" act_absmax={np.abs(pol._prev_action).max():.2f} "
                         f"trk_joint={te['joint']:.3f} trk_anchor={te['anchor']:.3f}")
            except Exception:
                pass
        print(f"DIAG_T {tag} t={data.time:.2f} root=({q[0]:+.3f},{q[1]:+.3f},{q[2]:+.3f}) "
              f"pitch={pitch:+.1f} roll={roll:+.1f} up_z={up_z:.2f} "
              f"ncon={data.ncon}{extra}", flush=True)
        return pitch, roll, up_z

    if args.dump_feed0:
        # Replicate _update_vision's step-0 feed construction exactly
        # (fresh history -> backfill), dump for mjlab-side parity diff.
        from g1_sim.pmt_policy import (_TeacherHistory, _projected_gravity,
                                       _teacher_windows, build_obs,
                                       build_vision_feed, vision_scan)
        _frame = int(args.dump_feed_frame)
        if not 0 <= _frame < pol.clip["steps"]:
            raise ValueError(f"--dump-feed-frame {_frame} outside clip")
        _rp, _rq = pol._anchored_ref(_frame)
        _flat = build_obs(
            ref_joint_pos=pol.clip["joint_pos"][_frame],
            ref_joint_vel=pol.clip["joint_vel"][_frame],
            ref_anchor_pos=_rp, ref_anchor_quat=_rq,
            prev_action=np.zeros(29), **pol._robot_state())
        _g = _projected_gravity(data.qpos[pol._base_qpos + 3:pol._base_qpos + 7])
        _cmd, _delta, _sonic = _teacher_windows(
            pol.clip, _frame, pol._clip_anchor_i)
        _hist = _TeacherHistory()
        _hist.push({"flat": _flat, "g": _g, "cmd": _cmd, "delta": _delta,
                    "sonic": _sonic})
        _scan = vision_scan(model, data, pol._anchor_id, blind=pol._vision_blind)
        _feed = build_vision_feed(_hist.frames(), _scan)
        np.savez(args.dump_feed0, **_feed)
        print(f"DIAG_FEED0 wrote {args.dump_feed0} frame={_frame} "
              f"keys={sorted(_feed)}", flush=True)
        return 0
    log_row("t0")
    _traj = {"t": [], "root_qpos": [], "joint_pos": [], "joint_vel": [],
             "prev_action": []}
    if args.dump_traj and pol is not None:
        _traj["t"].append(float(data.time))
        _traj["root_qpos"].append(data.qpos[:7].copy())
        _traj["joint_pos"].append(data.qpos[pol._qpos_index].copy())
        _traj["joint_vel"].append(data.qvel[pol._dof_index].copy())
        _traj["prev_action"].append(np.asarray(pol._prev_action).copy())
    fall_t = None
    step_i = 0
    while data.time < args.seconds:
        if args.mode == "policy":
            sim.step(pol.period_steps)          # exactly one policy step
            if step_i == 0:
                a = np.asarray(pol._prev_action, dtype=np.float64)
                print(f"DIAG_ACTION0 absmax={np.abs(a).max():.3f} rms={np.sqrt((a**2).mean()):.3f} "
                      f"argmax_joint={int(np.argmax(np.abs(a)))}", flush=True)
                print("DIAG_ACTION0 vec=" + " ".join(f"{v:+.2f}" for v in a), flush=True)
        else:
            sim.step(25)                         # 25 physics steps, ctrl held
        step_i += 1
        if args.dump_traj and pol is not None:
            _traj["t"].append(float(data.time))
            _traj["root_qpos"].append(data.qpos[:7].copy())
            _traj["joint_pos"].append(data.qpos[pol._qpos_index].copy())
            _traj["joint_vel"].append(data.qvel[pol._dof_index].copy())
            _traj["prev_action"].append(np.asarray(pol._prev_action).copy())
        if step_i % 5 == 0 or args.mode == "hold":
            pitch, roll, up_z = log_row(f"step{step_i}")
            if up_z < 0.6 or data.qpos[2] < 0.35 or abs(pitch) > 50 or abs(roll) > 50:
                fall_t = float(data.time)
                print(f"DIAG_FALL t={fall_t:.2f}", flush=True)
                break
    print(f"DIAG_DONE mode={args.mode} mars={mars} fall_t={fall_t} "
          f"final_t={data.time:.2f} root={np.round(data.qpos[:3], 3).tolist()}",
          flush=True)
    if args.dump_traj and pol is not None and _traj["t"]:
        np.savez(
            args.dump_traj,
            t=np.asarray(_traj["t"]),
            root_qpos=np.asarray(_traj["root_qpos"]),
            joint_pos=np.asarray(_traj["joint_pos"]),
            joint_vel=np.asarray(_traj["joint_vel"]),
            prev_action=np.asarray(_traj["prev_action"]),
            yaw_off=np.asarray(float(pol._root_yaw_off)),
            clip_root0=np.asarray(pol._clip_root0),
            spawn_root=np.asarray(pol._spawn_root_pos),
            root_dz=np.asarray(float(getattr(pol, "_root_dz", 0.0))))
        print(f"DIAG_TRAJ wrote {args.dump_traj} steps={len(_traj['t'])}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
