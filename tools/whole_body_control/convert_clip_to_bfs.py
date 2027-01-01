"""Reorder an mjlab-order motion npz into PMT BFS order for g1_sim.

Our mjlab clips store joint_pos columns in mjlab actuated-joint order
and body_pos_w rows in Menagerie model body order (xpos[1:]). The
g1_sim PMT adapter (src/g1_sim/g1_sim/pmt_policy.py) expects PMT's
BFS_JOINTS / BFS_BODIES orders and only shape-checks its input — feeding
an mjlab-order clip would silently scramble joints/bodies. This
converter permutes by NAME (fail-loud if a BFS name is absent from the
model), preserving all other keys and dtypes.

Run (mjlab venv; model from mjlab asset zoo or --model-xml):
  python convert_clip_to_bfs.py --motion ~/g1_pmt/walk1s2_walkwin_mjlab.npz \
      --out ~/g1_pmt/walkwin_bfs.npz
"""

from __future__ import annotations

import argparse
import os

import numpy as np

# Verbatim copies from src/g1_sim/g1_sim/pmt_policy.py (upstream PMT
# scripts/pmt_npz_to_mjlab.py @1a92390) — keep in sync with that file.
BFS_JOINTS = ('left_hip_pitch_joint',
 'right_hip_pitch_joint',
 'waist_yaw_joint',
 'left_hip_roll_joint',
 'right_hip_roll_joint',
 'waist_roll_joint',
 'left_hip_yaw_joint',
 'right_hip_yaw_joint',
 'waist_pitch_joint',
 'left_knee_joint',
 'right_knee_joint',
 'left_shoulder_pitch_joint',
 'right_shoulder_pitch_joint',
 'left_ankle_pitch_joint',
 'right_ankle_pitch_joint',
 'left_shoulder_roll_joint',
 'right_shoulder_roll_joint',
 'left_ankle_roll_joint',
 'right_ankle_roll_joint',
 'left_shoulder_yaw_joint',
 'right_shoulder_yaw_joint',
 'left_elbow_joint',
 'right_elbow_joint',
 'left_wrist_roll_joint',
 'right_wrist_roll_joint',
 'left_wrist_pitch_joint',
 'right_wrist_pitch_joint',
 'left_wrist_yaw_joint',
 'right_wrist_yaw_joint')
BFS_BODIES = ('pelvis',
 'left_hip_pitch_link',
 'right_hip_pitch_link',
 'waist_yaw_link',
 'left_hip_roll_link',
 'right_hip_roll_link',
 'waist_roll_link',
 'left_hip_yaw_link',
 'right_hip_yaw_link',
 'torso_link',
 'left_knee_link',
 'right_knee_link',
 'left_shoulder_pitch_link',
 'right_shoulder_pitch_link',
 'left_ankle_pitch_link',
 'right_ankle_pitch_link',
 'left_shoulder_roll_link',
 'right_shoulder_roll_link',
 'left_ankle_roll_link',
 'right_ankle_roll_link',
 'left_shoulder_yaw_link',
 'right_shoulder_yaw_link',
 'left_elbow_link',
 'right_elbow_link',
 'left_wrist_roll_link',
 'right_wrist_roll_link',
 'left_wrist_pitch_link',
 'right_wrist_pitch_link',
 'left_wrist_yaw_link',
 'right_wrist_yaw_link')


def reorder_clip(clip, joint_names_src, body_names_src):
    """Permute joint columns / body rows from source order to BFS order."""
    def _perm(src, dst, what):
        missing = [n for n in dst if n not in src]
        extra = [n for n in src if n not in dst]
        if missing or extra:
            raise RuntimeError(
                f"{what} name mismatch: missing={missing} extra={extra}"
            )
        return [src.index(n) for n in dst]

    jperm = np.array(_perm(joint_names_src, BFS_JOINTS, "joint"), dtype=int)
    bperm = np.array(_perm(body_names_src, BFS_BODIES, "body"), dtype=int)
    out = dict(clip)
    for k in ("joint_pos", "joint_vel"):
        arr = np.asarray(clip[k])
        if arr.ndim != 2 or arr.shape[1] != len(jperm):
            raise RuntimeError(f"{k}: expected (T,{len(jperm)}), got {arr.shape}")
        out[k] = arr[:, jperm]
    for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        if k not in clip:
            continue
        arr = np.asarray(clip[k])
        if arr.ndim != 3 or arr.shape[1] != len(bperm):
            raise RuntimeError(f"{k}: expected (T,{len(bperm)},3/4), got {arr.shape}")
        out[k] = arr[:, bperm, :]
    return out


def _model_name_orders(mujoco, model):
    joint_names = []
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        joint_names.append(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        )
    body_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        for i in range(1, model.nbody)
    ]
    return joint_names, body_names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--motion", required=True, help="mjlab-order npz")
    ap.add_argument("--out", required=True, help="BFS-order npz")
    ap.add_argument("--model-xml", default=None,
                    help="Menagerie g1.xml (default: mjlab asset-zoo spec)")
    args = ap.parse_args()

    import mujoco

    if args.model_xml:
        model = mujoco.MjModel.from_xml_path(os.path.expanduser(args.model_xml))
    else:
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

        model = get_spec().compile()
    joint_names, body_names = _model_name_orders(mujoco, model)
    print(
        f"[bfs] model joints={len(joint_names)} bodies={len(body_names)} "
        f"(first joint {joint_names[0]}, first body {body_names[0]})"
    )
    clip = dict(np.load(os.path.expanduser(args.motion)))
    out = reorder_clip(clip, joint_names, body_names)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **out)
    print(
        f"[bfs] wrote {args.out}: joint_pos {out['joint_pos'].shape}, "
        f"body_pos_w {out['body_pos_w'].shape} (BFS order)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
