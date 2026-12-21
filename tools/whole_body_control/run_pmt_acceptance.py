#!/usr/bin/env python3
"""D2 acceptance run: PMT (Perceptive BFM) tracks a walk reference in g1_sim.

Runs headless inside the sim image (stdin pattern, like the GLIM
diagnostics). It enables the PMT adapter via G1_PMT_POLICY/G1_PMT_CLIP,
steps the simulation for one full clip pass (or --seconds), samples the
adapter's tracking errors once per simulated second, watches for a fall,
and prints a verdict with the same thresholds PMT's own mjlab eval uses
(joint mean < 0.3 rad AND root-relative body mean < 0.3 m).

Verdicts / exit codes:
    0  TRACKS           no fall, joint < 0.3 rad, body < 0.3 m
    2  DOES NOT TRACK   no fall, but a threshold was missed
    3  FELL             pelvis z < 0.30 m or tilt > 60 deg

Phase doc: docs/whole_body_control/whole-body-control-phase.md (D2).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import numpy as np
import platform
import sys
import time

FALL_Z = 0.30        # m, pelvis height below this = fallen
FALL_TILT = math.radians(60.0)
JOINT_LIMIT = 0.3    # rad, mean L2 over 29 joints (PMT eval threshold)
BODY_LIMIT = 0.3     # m, mean root-relative body error (same)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, help="PMT policy ONNX path")
    ap.add_argument("--clip", required=True, help="motion npz path (50 fps)")
    ap.add_argument("--scene",
                    default="/opt/humanoid/models/unitree_g1/scene.xml",
                    help="MuJoCo scene path inside the container")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="duration; 0 = one full clip pass (default)")
    ap.add_argument("--log", default="", help="optional JSON output path")
    ap.add_argument("--hold-default", action="store_true",
                    help="probe: hold KNEES_BENT targets, bypass the policy")
    ap.add_argument("--hold-stand", action="store_true",
                    help="probe: hold the model's 'stand' keyframe, bypass "
                         "the policy (port-vs-pose discriminator)")
    args = ap.parse_args()
    if args.hold_default and args.hold_stand:
        raise SystemExit("pick at most one of --hold-default / --hold-stand")

    # G1Simulation reads these at construction time.
    os.environ["G1_MARS_SCENE"] = "0"
    os.environ["G1_PMT_POLICY"] = args.onnx
    os.environ["G1_PMT_CLIP"] = args.clip

    try:
        from g1_sim.simulation import G1Simulation
        from g1_sim.pmt_policy import BFS_JOINTS, mat_from_quat
    except ImportError as exc:
        raise SystemExit(
            f"cannot import g1_sim ({exc}); run this inside the sim image "
            "via /glim-gpu-entrypoint.sh"
        )

    sim = G1Simulation(args.scene, motion_mode="physics", locomotion=False)
    if sim.pmt is None:
        raise SystemExit("PMT adapter did not initialise")
    pmt = sim.pmt
    clip = pmt.clip
    fps = clip["fps"]
    duration = args.seconds if args.seconds > 0 else clip["steps"] / fps
    chunk = max(1, int(round(0.05 / float(sim.model.opt.timestep))))  # 50 ms
    base = sim._base_qpos_index  # free-joint qpos offset (not assumed 0)

    if args.hold_default:
        # PD-stability probe: same actuator port, no policy action.
        def _hold():
            frame = pmt._frame
            for i, aid in enumerate(pmt._act_index):
                sim.data.ctrl[int(aid)] = pmt._default[i]
            pmt._last_frame = frame
            pmt._frame = (frame + 1) % pmt.clip["steps"]
        pmt.update = _hold
        print("[pmt] HOLD probe: policy bypassed, holding KNEES_BENT targets")

    if args.hold_stand:
        import mujoco as _mj
        key = _mj.mj_name2id(sim.model, _mj.mjtObj.mjOBJ_KEY, "stand")
        if key < 0:
            raise SystemExit("model has no 'stand' keyframe")
        stand_q = np.array(sim.model.key_qpos[key], dtype=float)

        def _hold_stand():
            frame = pmt._frame
            for i, aid in enumerate(pmt._act_index):
                sim.data.ctrl[int(aid)] = stand_q[int(pmt._qpos_index[i])]
            pmt._last_frame = frame
            pmt._frame = (frame + 1) % pmt.clip["steps"]
        pmt.update = _hold_stand
        print("[pmt] HOLD-STAND probe: policy bypassed, holding the model's "
              "'stand' keyframe")

    import mujoco
    import onnxruntime as ort

    stamp = {
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "onnxruntime": ort.__version__,
        "scene": args.scene,
        "onnx": args.onnx,
        "onnx_sha256": pmt.onnx_sha256,
        "clip": args.clip,
        "clip_frames": int(clip["steps"]),
        "clip_fps": float(fps),
        "physics_timestep_s": float(sim.model.opt.timestep),
        "policy_period_s": pmt.period_steps * float(sim.model.opt.timestep),
        "policy_rate_hz": 1.0 / (pmt.period_steps * float(sim.model.opt.timestep)),
        "duration_s": duration,
        "thresholds": {"joint_rad": JOINT_LIMIT, "body_m": BODY_LIMIT,
                       "fall_z_m": FALL_Z, "fall_tilt_deg": 60.0},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hold_default": bool(args.hold_default),
        "hold_stand": bool(args.hold_stand),
        "stock_gains": os.environ.get("G1_PMT_STOCK_GAINS", "0") == "1",
        "gains_mode": ("stock" if os.environ.get("G1_PMT_STOCK_GAINS", "0") == "1"
                       else os.environ.get("G1_PMT_GAINS_MODE", "port")),
        "policy_kind": (
            "teacher" if getattr(pmt, "_teacher", False)
            else "vision" if getattr(pmt, "_vision", False)
            else "flat"),
    }
    print("[pmt] env stamp:")
    for key, value in stamp.items():
        print(f"[pmt]   {key}: {value}")

    samples = []
    fall_time = None
    t = 0.0
    next_report = 0.0
    try:
        while t < duration - 1e-9:
            sim.step(chunk)
            t += chunk * float(sim.model.opt.timestep)
            qpos = sim.data.qpos
            z = float(qpos[base + 2])
            tilt = math.acos(max(-1.0, min(1.0,
                           float(mat_from_quat(qpos[base + 3:base + 7])[2, 2]))))
            if z < FALL_Z or tilt > FALL_TILT:
                fall_time = t
                break
            if t >= next_report - 1e-9:
                err = pmt.tracking_errors()
                ja = np.asarray(err["joint_abs"], dtype=float)
                top = np.argsort(ja)[::-1][:3]
                top_str = "  ".join(f"{BFS_JOINTS[j]}={ja[j]:.2f}" for j in top)
                samples.append({"t": round(t, 2),
                                "joint": err["joint"],
                                "anchor": err["anchor"],
                                "body": err["body"],
                                "z": z,
                                "joint_abs": [round(float(v), 4) for v in ja]})
                print(f"[pmt] t={t:5.2f}s  joint={err['joint']:.4f} rad  "
                      f"anchor={err['anchor']:.4f} m  body={err['body']:.4f} m"
                      f"  z={z:.3f} m  top: {top_str}")
                next_report += 0.5
    except RuntimeError as exc:
        print(f"[pmt] ABORTED: {exc}")
        stamp["abort"] = str(exc)

    if samples:
        # Where does the joint error live? Arms-dominant => clip style
        # mismatch (dance arms vs walk training); legs-dominant =>
        # control/zero-shot gap.
        jmean = np.array([s["joint_abs"] for s in samples]).mean(axis=0)

        def _mean(names_pred):
            idx = [i for i, n in enumerate(BFS_JOINTS) if names_pred(n)]
            return float(jmean[idx].mean()), len(idx)

        legs = _mean(lambda n: any(k in n for k in ("hip", "knee", "ankle")))
        arms = _mean(lambda n: n.startswith(
            ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist")))
        waist = _mean(lambda n: n.startswith("waist"))
        print(f"[pmt] mean |err| by group: legs={legs[0]:.4f} rad "
              f"({legs[1]} joints)  arms={arms[0]:.4f} rad ({arms[1]})  "
              f"waist={waist[0]:.4f} rad ({waist[1]})")
        worst = np.argsort(jmean)[::-1][:10]
        print("[pmt] worst joints: " + ", ".join(
            f"{BFS_JOINTS[i]}={jmean[i]:.3f}" for i in worst))

    if fall_time is not None:
        verdict = "FELL"
        code = 3
        print(f"\n[pmt] VERDICT: FELL ❌ at t={fall_time:.2f}s "
              f"(z < {FALL_Z} m or tilt > 60 deg)")
    elif not samples:
        verdict = "NO_DATA"
        code = 2
        print("\n[pmt] VERDICT: NO DATA (run too short)")
    else:
        joint_mean = sum(s["joint"] for s in samples) / len(samples)
        body_mean = sum(s["body"] for s in samples) / len(samples)
        anchor_mean = sum(s["anchor"] for s in samples) / len(samples)
        print(f"\n[pmt] means over {len(samples)} samples "
              f"({duration:.1f} s): joint={joint_mean:.4f} rad  "
              f"anchor={anchor_mean:.4f} m  body={body_mean:.4f} m")
        if joint_mean < JOINT_LIMIT and body_mean < BODY_LIMIT:
            verdict = "TRACKS"
            code = 0
            print("[pmt] VERDICT: TRACKS ✅ "
                  f"(joint {joint_mean:.3f} < {JOINT_LIMIT}, "
                  f"body {body_mean:.3f} < {BODY_LIMIT})")
        else:
            verdict = "DOES NOT TRACK"
            code = 2
            print("[pmt] VERDICT: DOES NOT TRACK ❌ "
                  f"(joint {joint_mean:.3f} rad, body {body_mean:.3f} m; "
                  f"need < {JOINT_LIMIT} and < {BODY_LIMIT})")

    stamp["verdict"] = verdict
    stamp["fall_time_s"] = fall_time
    stamp["samples"] = samples
    if args.log:
        with open(args.log, "w") as f:
            json.dump(stamp, f, indent=2)
        print(f"[pmt] log written: {args.log}")
    return code


if __name__ == "__main__":
    sys.exit(main())
