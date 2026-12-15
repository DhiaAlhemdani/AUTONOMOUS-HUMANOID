"""D2 distillation collector: the flat student acts in g1_sim, the teacher labels.

Stores (flat-286 student obs, teacher action re-expressed in the flat action
space) pairs for behaviour cloning / DAgger:

    label = (clip_joint_pos[frame] + teacher_action - _default) / _scale

because the teacher is residual (target = q_ref + a, see
teacher_action_target) while the flat path executes target = _default +
_scale * a. Both PmtTrackingPolicy instances share one model/data and one
clip; the teacher is updated first inside the wrapped student update so it
labels the SAME state and clip frame the student is acting on (frames stay
aligned: both read-then-increment from 0).

Resets: on fall (z < 0.3 or tilt > 60 deg) and every --reset-every policy
steps, teleport both instances to a random clip frame and rebuild the
teacher history ring, so labels always come from the teacher's reliable
near-reference window (~1-2 s of closed-loop drift).

Run inside the g1-sim container (stdin-piped, like diag_pmt_teacher):

  docker exec -i -e G1_PMT_GAINS_MODE=port g1-sim /glim-gpu-entrypoint.sh \
    python3 - --onnx /tmp/pmt_flat_policy.onnx \
    --teacher-onnx /tmp/pmt_teacher.onnx --clip /tmp/walk_dance_opt.npz \
    --out /tmp/student_dataset.npz --seconds 120 --reset-every 100 \
    < tools/whole_body_control/collect_teacher_labels.py

Exit codes: 0 = pairs written, 2 = no data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True,
                    help="flat student ONNX (drives the sim)")
    ap.add_argument("--teacher-onnx", required=True,
                    help="6-input teacher ONNX (labels)")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--scene", default="/opt/humanoid/models/unitree_g1/scene.xml")
    ap.add_argument("--out", default="/tmp/student_dataset.npz")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--reset-every", type=int, default=100,
                    help="policy steps between random-frame teleports")
    ap.add_argument("--every", type=int, default=100,
                    help="print stride in policy steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-pairs", type=int, default=500)
    args = ap.parse_args()

    os.environ["G1_MARS_SCENE"] = "0"
    os.environ["G1_PMT_POLICY"] = args.onnx
    os.environ["G1_PMT_CLIP"] = args.clip

    try:
        import numpy as np
        from g1_sim.simulation import G1Simulation
        from g1_sim.pmt_policy import (ACT_DIM, PmtTrackingPolicy,
                                       _TeacherHistory, build_obs,
                                       mat_from_quat)
    except ImportError as exc:
        raise SystemExit(f"cannot import g1_sim ({exc}); run inside the sim image")

    sim = G1Simulation(args.scene, motion_mode="physics", locomotion=False)
    if sim.pmt is None:
        raise SystemExit("PMT adapter did not initialise")
    pmt = sim.pmt
    teacher = PmtTrackingPolicy(
        sim.model, sim.data, args.clip, args.teacher_onnx,
        expected_sha256=os.environ.get("G1_PMT_TEACHER_ONNX_SHA256") or None)
    if not getattr(teacher, "_teacher", False):
        raise SystemExit("teacher-onnx is not a 6-input teacher model")

    clip = pmt.clip
    chunk = max(1, int(round(0.02 / float(sim.model.opt.timestep))))
    rng = np.random.default_rng(args.seed)
    base = pmt._base_qpos

    def capture() -> np.ndarray:
        """The exact flat-286 input the student's next update will see."""
        frame = pmt._frame
        robot = pmt._robot_state()
        return build_obs(
            ref_joint_pos=clip["joint_pos"][frame],
            ref_joint_vel=clip["joint_vel"][frame],
            ref_anchor_pos=clip["body_pos_w"][frame, pmt._clip_anchor_i],
            ref_anchor_quat=clip["body_quat_w"][frame, pmt._clip_anchor_i],
            prev_action=np.asarray(pmt._prev_action, dtype=float),
            **robot,
        )

    def teleport(frame: int) -> None:
        pmt._frame = frame
        pmt._last_frame = frame
        pmt._prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        pmt._apply_clip_pose(frame)
        teacher._frame = frame
        teacher._last_frame = frame
        teacher._prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        teacher._hist = _TeacherHistory()  # first push backfills the window
        teacher._apply_clip_pose(frame)

    obs_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    frame_rows: list[int] = []
    state = {"n": 0}

    real_update = pmt.update

    def wrapped() -> None:
        # State t: capture the student's input, then let the teacher label
        # the same state/frame (it overwrites ctrl; the student update
        # right after overwrites it back, so physics uses the student).
        obs_t = capture()
        teacher.update()
        f = pmt._frame
        if teacher._last_frame != f:
            raise RuntimeError(
                f"frame desync: student {f} vs teacher {teacher._last_frame}")
        a_t = np.asarray(teacher._prev_action, dtype=float)
        label = (clip["joint_pos"][f] + a_t - pmt._default) / pmt._scale
        real_update()
        obs_rows.append(obs_t.astype(np.float32))
        label_rows.append(label.astype(np.float32))
        frame_rows.append(int(f))
        state["n"] += 1
        n = state["n"]
        if n % args.every == 0:
            z = float(sim.data.qpos[base + 2])
            print(f"[c] n={n:6d} pairs={len(obs_rows):6d} frame={f:5d} "
                  f"z={z:.3f}")

    pmt.update = wrapped
    print(f"[c] collecting: student={os.path.basename(args.onnx)} "
          f"teacher={os.path.basename(args.teacher_onnx)} "
          f"clip={args.clip} reset_every={args.reset_every}")

    max_steps = int(round(args.seconds / 0.02))
    while state["n"] < max_steps:
        sim.step(chunk)
        qpos = sim.data.qpos
        z = float(qpos[base + 2])
        tilt = math.acos(max(-1.0, min(1.0,
                          float(mat_from_quat(qpos[base + 3:base + 7])[2, 2]))))
        fell = z < 0.30 or tilt > math.radians(60.0)
        if fell or state["n"] % args.reset_every == 0:
            rf = int(rng.integers(0, clip["steps"]))
            teleport(rf)
            if fell:
                print(f"[c] fell at n={state['n']} -> reset to frame {rf}")

    if not obs_rows:
        print("[c] NO DATA")
        return 2
    np.savez(
        args.out,
        obs=np.stack(obs_rows),
        label=np.stack(label_rows),
        frame=np.asarray(frame_rows, dtype=np.int32),
        meta=json.dumps({"student_onnx": args.onnx,
                         "teacher_onnx": args.teacher_onnx,
                         "clip": args.clip,
                         "reset_every": args.reset_every,
                         "seed": args.seed}),
    )
    print(f"[c] wrote {len(obs_rows)} pairs -> {args.out}")
    return 0 if len(obs_rows) >= args.min_pairs else 2


if __name__ == "__main__":
    sys.exit(main())
