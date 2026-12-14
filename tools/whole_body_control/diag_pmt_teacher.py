#!/usr/bin/env python3
"""Per-step teacher/flat diagnostics: actions + tracking errors at 50 Hz.

Complements run_pmt_acceptance.py (which samples every 0.5 s) by logging
every policy step: per-group raw action magnitudes (legs/arms/waist) and
per-group joint errors, so an arm-vs-legs divergence shows the step it
starts. Runs headless inside the sim image via the stdin pattern:

    docker --context default exec -i -e G1_PMT_GAINS_MODE=port g1-sim \\
        /glim-gpu-entrypoint.sh python3 - \\
        --onnx /tmp/pmt_teacher.onnx --clip /tmp/walk1_subject1.npz \\
        --seconds 3 --every 5 \\
        < tools/whole_body_control/diag_pmt_teacher.py

Options:
    --hold-frame N   freeze the reference at clip frame N (static-hold
                     probe: if arms blow up on a static reference the
                     contract/obs path is wrong; if calm, the divergence
                     is motion conditioning / distribution).
    --every K        print every K-th policy step (default 5 = 0.1 s).

Exit codes: 0 completed, 3 fell, 2 no data.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--scene", default="/opt/humanoid/models/unitree_g1/scene.xml")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--every", type=int, default=5, help="print stride in policy steps")
    ap.add_argument("--dump-obs", default=None,
                    help="save the per-step flat-286 ONNX input to this .npz "
                         "(plus [o] summary lines at n=1,5 for two-sided "
                         "comparison against dump_mjlab_flat_obs.py)")
    ap.add_argument("--hold-frame", type=int, default=-1,
                    help="freeze the clip at this frame (probe)")
    args = ap.parse_args()

    os.environ["G1_MARS_SCENE"] = "0"
    os.environ["G1_PMT_POLICY"] = args.onnx
    os.environ["G1_PMT_CLIP"] = args.clip

    try:
        from g1_sim.simulation import G1Simulation
        from g1_sim.pmt_policy import (BFS_JOINTS, mat_from_quat,
                                     build_obs, _FLAT_SLICES)
    except ImportError as exc:
        raise SystemExit(f"cannot import g1_sim ({exc}); run inside the sim image")

    sim = G1Simulation(args.scene, motion_mode="physics", locomotion=False)
    if sim.pmt is None:
        raise SystemExit("PMT adapter did not initialise")
    pmt = sim.pmt

    legs_i = [i for i, n in enumerate(BFS_JOINTS)
              if any(k in n for k in ("hip", "knee", "ankle"))]
    arms_i = [i for i, n in enumerate(BFS_JOINTS)
              if n.startswith(("left_shoulder", "right_shoulder",
                               "left_elbow", "right_elbow",
                               "left_wrist", "right_wrist"))]
    waist_i = [i for i, n in enumerate(BFS_JOINTS) if n.startswith("waist")]
    groups = (("legs", legs_i), ("arms", arms_i), ("waist", waist_i))

    base = sim._base_qpos_index
    chunk = max(1, int(round(0.02 / float(sim.model.opt.timestep))))  # 1 policy period

    # Detail joints: robot q / ref q / commanded target each printed step.
    import mujoco as _mj
    detail = []
    for name in ("left_shoulder_roll_joint", "right_shoulder_roll_joint",
                 "left_elbow_joint", "right_elbow_joint",
                 "waist_pitch_joint", "waist_roll_joint",
                 "left_hip_pitch_joint", "left_hip_yaw_joint",
                 "left_knee_joint",
                 "left_ankle_pitch_joint", "right_ankle_pitch_joint"):
        i = BFS_JOINTS.index(name)
        jid = _mj.mj_name2id(sim.model, _mj.mjtObj.mjOBJ_JOINT, name)
        rng = tuple(float(v) for v in sim.model.jnt_range[jid])
        tag = "".join(w[0] for w in name.split("_")[:2]).upper()
        detail.append((tag, i, rng))
        print(f"[d] joint {name}: qpos[{int(pmt._qpos_index[i])}] "
              f"ctrl[{int(pmt._act_index[i])}] limits=[{rng[0]:+.2f},{rng[1]:+.2f}] "
              + (f"map=q_ref+1.0*a" if getattr(pmt, "_teacher", False)
                 else f"scale={pmt._scale[i]:.3f}"))
    # Reference overview: is the CLIP itself violent where we diverge?
    _bpw = np.asarray(pmt.clip["body_pos_w"], dtype=float)
    rz = _bpw[:, 0, 2]
    print(f"[d] clip: steps={int(pmt.clip['steps'])} "
          f"ref_pelvis_z min={rz.min():.3f} (step {int(rz.argmin())}) "
          f"max={rz.max():.3f} (step {int(rz.argmax())})")
    _jp = np.asarray(pmt.clip["joint_pos"], dtype=float)
    for _name in ("waist_pitch_joint", "waist_roll_joint",
                  "left_hip_pitch_joint", "left_knee_joint",
                  "left_ankle_pitch_joint"):
        _i = BFS_JOINTS.index(_name)
        _c = _jp[:, _i]
        print(f"[d] clip {_name}: q_ref min={_c.min():+.2f} "
              f"max={_c.max():+.2f} mean={_c.mean():+.2f}")
    # Clip internal consistency: velocity fields vs numerical derivative of
    # the position fields. Inconsistent fields corrupt both the reset state
    # and the policy's command-history input.
    _fps = float(pmt.clip["fps"])
    _dj = np.diff(_jp, axis=0) * _fps
    _jv = np.asarray(pmt.clip["joint_vel"], dtype=float)
    print(f"[d] clip vel check: joint max|jv-d(jp)dt|="
          f"{np.abs(_jv[1:] - _dj).max():.3f} "
          f"rad/s (jv max {np.abs(_jv).max():.3f})")
    _db = np.diff(_bpw, axis=0) * _fps
    _blv = np.asarray(pmt.clip["body_lin_vel_w"], dtype=float)
    print(f"[d] clip vel check: lin  max|blv-d(bp)dt|="
          f"{np.abs(_blv[1:] - _db).max():.3f} "
          f"m/s (blv max {np.abs(_blv).max():.3f})")
    hold = args.hold_frame
    real_update = pmt.update
    state = {"n": 0, "fell": False}

    def wrapped():
        if hold >= 0:
            pmt._frame = hold % pmt.clip["steps"]
        real_update()
        if hold >= 0:
            pmt._frame = hold % pmt.clip["steps"]
        state["n"] += 1
        n = state["n"]
        err = pmt.tracking_errors()
        ja = np.asarray(err["joint_abs"], dtype=float)
        a = np.asarray(pmt._prev_action, dtype=float)
        z = float(sim.data.qpos[base + 2])
        refz = float(_bpw[pmt._last_frame, 0, 2])
        # Channel monitor: live flat-286 vs the SAME obs built with the
        # robot replaced by the reference itself (perfect tracking).
        # A slice that grows here before q-errors do = bad input channel.
        # Built every step so --dump-obs captures the true ONNX input.
        from g1_sim.pmt_policy import BFS_BODIES
        _pelvis = list(BFS_BODIES).index("pelvis") \
            if "pelvis" in BFS_BODIES else 0
        _clip = pmt.clip
        _f = pmt._last_frame
        robot = pmt._robot_state()
        _cai = pmt._clip_anchor_i
        _R = mat_from_quat(_clip["body_quat_w"][_f, _pelvis])
        _live = build_obs(
            ref_joint_pos=_clip["joint_pos"][_f],
            ref_joint_vel=_clip["joint_vel"][_f],
            ref_anchor_pos=_clip["body_pos_w"][_f, _cai],
            ref_anchor_quat=_clip["body_quat_w"][_f, _cai],
            robot_anchor_pos=robot["robot_anchor_pos"],
            robot_anchor_quat=robot["robot_anchor_quat"],
            robot_body_pos=robot["robot_body_pos"],
            robot_body_quat=robot["robot_body_quat"],
            base_lin_vel_b=robot["base_lin_vel_b"],
            base_ang_vel_b=robot["base_ang_vel_b"],
            robot_joint_pos_rel=robot["robot_joint_pos_rel"],
            robot_joint_vel=robot["robot_joint_vel"],
            prev_action=a,
        )
        _ref = build_obs(
            ref_joint_pos=_clip["joint_pos"][_f],
            ref_joint_vel=_clip["joint_vel"][_f],
            ref_anchor_pos=_clip["body_pos_w"][_f, _cai],
            ref_anchor_quat=_clip["body_quat_w"][_f, _cai],
            robot_anchor_pos=_clip["body_pos_w"][_f, _cai],
            robot_anchor_quat=_clip["body_quat_w"][_f, _cai],
            robot_body_pos=_clip["body_pos_w"][_f, pmt._clip_track_i],
            robot_body_quat=_clip["body_quat_w"][_f, pmt._clip_track_i],
            base_lin_vel_b=_R.T @ _clip["body_lin_vel_w"][_f, _pelvis],
            base_ang_vel_b=_R.T @ _clip["body_ang_vel_w"][_f, _pelvis],
            robot_joint_pos_rel=_clip["joint_pos"][_f] - pmt._default,
            robot_joint_vel=_clip["joint_vel"][_f],
            prev_action=a,
        )
        _d = np.abs(_live - _ref)
        if args.dump_obs is not None:
            state.setdefault("obs", []).append(
                np.asarray(_live, dtype=np.float32))
            state.setdefault("frame", []).append(int(_f))
            if n in (1, 5):
                print("[o] n=%d frame=%d " % (n, _f) + " ".join(
                    f"{_k}={np.abs(_live[_sl]).max():.4f}"
                    for _k, _sl in _FLAT_SLICES.items()))
        if n % args.every and n != 1:
            return
        parts = []
        for gname, idx in groups:
            parts.append(f"{gname}: a_max={np.abs(a[idx]).max():5.2f}"
                         f" e={ja[idx].mean():.3f}")
        top = np.argsort(ja)[::-1][:3]
        top_str = " ".join(f"{BFS_JOINTS[j]}={ja[j]:.2f}" for j in top)
        teacher = getattr(pmt, "_teacher", False)
        at = np.argsort(np.abs(a))[::-1][:3]
        a_str = " ".join(
            f"{BFS_JOINTS[j]}={a[j]:+.2f}"
            for j in at)
        qt = []
        teacher = getattr(pmt, "_teacher", False)
        for tag, i, _rng in detail:
            q = float(sim.data.qpos[int(pmt._qpos_index[i])])
            r = float(pmt.clip["joint_pos"][pmt._last_frame, i])
            if teacher:
                tgt = r + float(a[i])            # residual: q_ref + action
            else:
                tgt = float(pmt._default[i] + pmt._scale[i] * a[i])
            qt.append(f"{tag} {q:+.2f}/{r:+.2f}/{tgt:+.2f}")
        print(f"[d] n={n:4d} t={n * 0.02:5.2f}s z={z:.3f} refz={refz:.3f} "
              f"joint={err['joint']:.3f} anchor={err['anchor']:.3f} "
              f"body={err['body']:.3f} | " + "  ".join(parts)
              + f" | a_top: {a_str}"
              + f" | e_top: {top_str}"
              + " | q/ref/tgt: " + "  ".join(qt))
        print("[d] n=%4d obsdiff: " % n + " ".join(
            f"{_k}={_d[_sl].max():.3f}" for _k, _sl in _FLAT_SLICES.items()))

    pmt.update = wrapped
    mode = f"HOLD frame {hold}" if hold >= 0 else "tracking"
    print(f"[d] mode={mode} onnx_sha={pmt.onnx_sha256[:12]} "
          f"clip={args.clip} seconds={args.seconds}")

    max_steps = int(round(args.seconds / 0.02))
    fell_t = None
    while state["n"] < max_steps and not state["fell"]:
        sim.step(chunk)
        qpos = sim.data.qpos
        z = float(qpos[base + 2])
        tilt = math.acos(max(-1.0, min(1.0,
                          float(mat_from_quat(qpos[base + 3:base + 7])[2, 2]))))
        if z < 0.30 or tilt > math.radians(60.0):
            fell_t = state["n"] * 0.02
            state["fell"] = True

    if args.dump_obs is not None and state.get("obs"):
        np.savez(args.dump_obs, obs=np.stack(state["obs"]),
                 frames=np.asarray(state["frame"], dtype=np.int64))
        print(f"[d] dumped {len(state['obs'])} obs rows -> {args.dump_obs}")

    if fell_t is not None:
        print(f"[d] FELL at t={fell_t:.2f}s")
        return 3
    if state["n"] == 0:
        print("[d] NO DATA (no policy step ran)")
        return 2
    print(f"[d] completed {state['n']} policy steps "
          f"({state['n'] * 0.02:.2f}s), no fall")
    return 0


if __name__ == "__main__":
    sys.exit(main())
