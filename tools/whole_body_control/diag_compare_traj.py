"""Compare g1_sim vs mjlab ONNX rollout trajectories (laptop, mjlab venv).

Inputs are the dumps from:
  * g1_sim diag:  --dump-traj  -> diag_out/g1_traj.npz
    (root_qpos wxyz, BFS joint_pos/vel, prev_action BFS, spawn meta)
  * mjlab parity: --mode onnx --dump-traj -> diag_out/mjlab_traj.npz
    (root_pos/quat, MJCF joint_pos/vel, BFS action, clip_root0)

Both are indexed by completed policy steps (index 0 = reset state).
mjlab root positions are mapped into the g1_sim anchored frame with
Rz(yaw_off) @ (p - clip_root0) + spawn_root (xy; z compared relative to
each trace's start). Joint slices are permuted MJCF->BFS with the
training wrapper's own _OBS_IDX. Prints per-10-step root error and
joint RMS/max divergence so the first divergence point localizes the
remaining plant mismatch.

Run (laptop):
    source ~/mjlab-venv/bin/activate
    python3 ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/diag_compare_traj.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--g1", default=os.path.expanduser(
        "~/AUTONOMOUS-HUMANOID/diag_out/g1_traj.npz"))
    ap.add_argument("--mjlab", default=os.path.expanduser(
        "~/AUTONOMOUS-HUMANOID/diag_out/mjlab_traj.npz"))
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.expanduser("~/PMT"))
    from pmt_vision_models import _BFS_JOINTS, _OBS_IDX

    g = np.load(os.path.expanduser(args.g1))
    m = np.load(os.path.expanduser(args.mjlab))
    print(f"[cmp] g1 steps={len(g['t'])} mjlab steps={len(m['t'])}")
    yaw = float(g["yaw_off"])
    spawn = np.asarray(g["spawn_root"], dtype=np.float64)
    clip0 = np.asarray(m["clip_root0"], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)

    rp_g = np.asarray(g["root_qpos"], dtype=np.float64)[:, :3]

    def anchored(p):
        # (N,3) clip-world -> g1 anchored world (xy rotated about spawn,
        # z relative to each trace's own start via g1's initial root z)
        d = p - clip0
        out = np.empty_like(d)
        out[:, 0] = c * d[:, 0] - s * d[:, 1] + spawn[0]
        out[:, 1] = s * d[:, 0] + c * d[:, 1] + spawn[1]
        out[:, 2] = d[:, 2] + rp_g[0, 2]
        return out

    rp_m = anchored(np.asarray(m["root_pos"], dtype=np.float64))
    q_g = np.asarray(g["joint_pos"], dtype=np.float64)          # BFS
    q_m = np.asarray(m["joint_pos"], dtype=np.float64)[:, _OBS_IDX]  # -> BFS
    qv_g = np.asarray(g["joint_vel"], dtype=np.float64)
    qv_m = np.asarray(m["joint_vel"], dtype=np.float64)[:, _OBS_IDX]
    n = min(len(rp_g), len(rp_m))
    print("[cmp] step t | root_g1 xy | root_mj xy | xy_err z_err | "
          "joint_rms joint_max | jv_rms")
    idxs = list(range(0, min(n, 12))) + list(range(20, n, 10))
    for i in idxs:
        rp_err = rp_g[i] - rp_m[i]
        dq = q_g[i] - q_m[i]
        dqv = qv_g[i] - qv_m[i]
        print(f"{i:5d} {i * 0.02:5.2f} | ({rp_g[i,0]:+.3f},{rp_g[i,1]:+.3f}) "
              f"({rp_m[i,0]:+.3f},{rp_m[i,1]:+.3f}) | "
              f"{np.hypot(rp_err[0], rp_err[1]):.3f} {rp_err[2]:+.3f} | "
              f"{np.sqrt(np.mean(dq**2)):.3f} {np.abs(dq).max():.3f} "
              f"({ _BFS_JOINTS[int(np.argmax(np.abs(dq)))]}) | "
              f"{np.sqrt(np.mean(dqv**2)):.3f}")
    # Action comparison on shared steps: g1 prev_action[i] (i>=1) is the
    # action that produced state i; mjlab action[i-1] likewise.
    if "prev_action" in g.files and "action" in m.files and n > 2:
        ag = np.asarray(g["prev_action"], dtype=np.float64)[1:n]
        am = np.asarray(m["action"], dtype=np.float64)[:n - 1]
        k = min(len(ag), len(am))
        da = ag[:k] - am[:k]
        print(f"[cmp] action(shared {k} steps): rms="
              f"{np.sqrt(np.mean(da**2)):.3f} max={np.abs(da).max():.3f} "
              f"first10_rms={np.sqrt(np.mean(da[:10]**2)):.3f} "
              f"last10_rms={np.sqrt(np.mean(da[-10:]**2)):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
