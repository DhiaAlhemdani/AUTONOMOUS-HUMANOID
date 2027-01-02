#!/usr/bin/env python3
"""FK-verify an mjlab-order motion clip (joint-order sanity gate).

pmt_npz_to_mjlab.py is a pure permutation - it does NOT check at runtime
that the source clip really is in PMT BFS joint/body order (the docstring's
"FK-verified" refers to Phase A development time). If a clip source uses a
different joint order, conversion succeeds silently and training tracks
garbage. This script closes that hole: replay joint_pos (+ root pose) through
MuJoCo FK and compare body positions against the clip's body_pos_w.

    fk_check_clip.py clip_mjlab.npz [--xml g1.xml] [--tol 1e-3]

Defaults to mjlab's Unitree G1 spec (same model the converter uses).
Exit 0 = PASS (max error < tol), 1 = FAIL, 2 = usage/shape error.
If FAIL on a converted clip, also run on the unconverted source: passing
there means the source was already MJCF-order (skip conversion).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def load_model(xml: str | None):
    import mujoco

    if xml:
        return mujoco.MjModel.from_xml_path(xml)
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    return get_spec().compile()


def fk_errors(model, body_pos_w, body_quat_w, joint_pos, max_frames=1000):
    """Per-frame/per-body FK position errors. Returns (errs, body_names).

    Clip columns are assumed in converter order: bodies/joints named by
    MuJoCo id order starting at 1 (world/free-joint excluded), matching
    pmt_npz_to_mjlab.mjlab_orders().
    """
    import mujoco

    nbody = model.nbody
    body_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        for i in range(1, nbody)
    ]
    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(1, model.njnt)
    ]
    if body_pos_w.shape[1] != len(body_names):
        raise ValueError(
            f"clip has {body_pos_w.shape[1]} body columns, model has "
            f"{len(body_names)} named bodies"
        )
    if joint_pos.shape[1] != len(joint_names):
        raise ValueError(
            f"clip has {joint_pos.shape[1]} joint columns, model has "
            f"{len(joint_names)} named joints"
        )

    # Root free joint + its body (pelvis on G1).
    free_joints = [
        i for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
    ]
    if not free_joints:
        raise ValueError("model has no free joint")
    fj = free_joints[0]
    root_qpos = int(model.jnt_qposadr[fj])
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        # body owning the free joint
        pelvis_id = 1
        for bid in range(1, nbody):
            adr = int(model.body_jntadr[bid])
            if adr >= 0 and model.jnt_type[adr] == mujoco.mjtJoint.mjJNT_FREE:
                pelvis_id = bid
                break
    pelvis_col = body_names.index(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, pelvis_id)
    )

    # Clip joint column -> qpos address.
    col_qpos = []
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        col_qpos.append(int(model.jnt_qposadr[jid]))

    T = joint_pos.shape[0]
    stride = max(1, T // max_frames) if max_frames else 1
    frames = range(0, T, stride)
    data = mujoco.MjData(model)
    errs = []
    for f in frames:
        data.qpos[:] = 0.0
        data.qpos[root_qpos:root_qpos + 3] = body_pos_w[f, pelvis_col]
        data.qpos[root_qpos + 3:root_qpos + 7] = body_quat_w[f, pelvis_col]
        for col, addr in enumerate(col_qpos):
            data.qpos[addr] = joint_pos[f, col]
        mujoco.mj_forward(model, data)
        ref = body_pos_w[f]  # (nbodies,) in clip column order
        got = np.array(
            [data.xpos[i + 1] for i in range(len(body_names))]
        )
        errs.append(np.linalg.norm(got - ref, axis=-1))
    return np.asarray(errs), body_names, list(frames)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clip", help="mjlab-order motion .npz")
    ap.add_argument("--xml", default=None,
                    help="model XML (default: mjlab Unitree G1 spec)")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="PASS threshold on max body-pos error, m")
    ap.add_argument("--max-frames", type=int, default=1000,
                    help="FK-check at most this many evenly spaced frames")
    args = ap.parse_args(argv)

    d = np.load(args.clip)
    for k in ("body_pos_w", "body_quat_w", "joint_pos"):
        if k not in d.files:
            print(f"[fk-check] FAIL: clip missing key {k!r}", file=sys.stderr)
            return 2
    model = load_model(args.xml)
    try:
        errs, body_names, frames = fk_errors(
            model, d["body_pos_w"], d["body_quat_w"], d["joint_pos"],
            max_frames=args.max_frames,
        )
    except ValueError as e:
        print(f"[fk-check] FAIL: {e}", file=sys.stderr)
        return 2

    flat = errs.ravel()
    print(f"[fk-check] {args.clip}: frames={len(frames)}/{d['joint_pos'].shape[0]} "
          f"max={flat.max():.6f} m  mean={flat.mean():.6f} m  "
          f"p95={np.percentile(flat, 95):.6f} m")
    worst = np.argsort(flat)[-5:][::-1]
    for w in worst:
        fi, bi = np.unravel_index(w, errs.shape)
        print(f"    worst frame={frames[fi]} body={body_names[bi]} "
              f"err={errs[fi, bi]:.6f} m")
    if flat.max() < args.tol:
        print(f"[fk-check] PASS (max < {args.tol} m): joint/body order consistent")
        return 0
    print(f"[fk-check] FAIL (max >= {args.tol} m): joint/body order mismatch - "
          "do not train on this clip")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
