"""Time-rescale a mjlab-order motion npz (change walking pace).

Plays the same motion faster/slower: frame i of the output samples the
input at original frame u = i * factor (linear interp for positions and
joint angles, sign-fixed nlerp for quaternions). Velocities are scaled
by `factor` (same path, compressed time -> v' = c * v). fps unchanged.

  factor > 1 = faster clip (e.g. 2.4: mean 0.50 -> ~1.2 m/s, normal
  human pace for walk1), factor < 1 = slower.

Run (laptop; numpy only):

  ~/mjlab-venv/bin/python ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/
      rescale_mjlab_clip.py --in ~/g1_pmt/walk1_mjlab.npz \\
      --factor 2.4 --out ~/g1_pmt/walk1_1p2ms_mjlab.npz

Prints original/new mean horizontal speed for verification. Note: the
entire speed distribution scales (walk1 p95 1.28 m/s * 2.4 = ~3.1 m/s
burst segments = run-like) - if the policy fails on those, use a
smaller factor (1.6-1.8) as a gentler step.
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="mjlab-order npz")
    ap.add_argument("--factor", type=float, required=True, help=">1 faster, <1 slower")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    c = args.factor
    if c <= 0:
        raise SystemExit("--factor must be > 0")

    d = np.load(args.inp)
    fps = float(d["fps"][0])
    T = d["joint_pos"].shape[0]
    T2 = int(np.floor((T - 1) / c)) + 1

    u = np.arange(T2) * c                 # original-frame coordinate
    u0 = np.clip(np.floor(u).astype(np.int64), 0, T - 1)
    u1 = np.clip(u0 + 1, 0, T - 1)
    w = (u - u0).astype(np.float32)

    def lerp(key: str, scale: float = 1.0) -> np.ndarray:
        a = d[key]
        # broadcast weight over trailing dims
        shape = (-1,) + (1,) * (a.ndim - 1)
        out = (1.0 - w.reshape(shape)) * a[u0] + w.reshape(shape) * a[u1]
        return (out * scale).astype(np.float32)

    # per-frame sign-fixed nlerp over the batch
    q0, q1 = d["body_quat_w"][u0], d["body_quat_w"][u1]
    flip = (np.sum(q0 * q1, axis=-1, keepdims=True) < 0.0).astype(np.float32)
    q1s = q1 * (1.0 - 2.0 * flip)
    q = (1.0 - w[:, None, None]) * q0 + w[:, None, None] * q1s
    quat = (q / np.linalg.norm(q, axis=-1, keepdims=True)).astype(np.float32)

    out = {
        "fps": np.asarray([fps], dtype=np.float32),
        "joint_pos": lerp("joint_pos"),
        "joint_vel": lerp("joint_vel", scale=c),
        "body_pos_w": lerp("body_pos_w"),
        "body_quat_w": quat,
        "body_lin_vel_w": lerp("body_lin_vel_w", scale=c),
        "body_ang_vel_w": lerp("body_ang_vel_w", scale=c),
    }

    def mean_speed(dd) -> float:
        v = dd["body_lin_vel_w"][:, 0, :2]
        return float(np.linalg.norm(v, axis=1).mean())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **out)
    print(f"frames {T} -> {T2} @ {fps:g} Hz = {T2 / fps:.1f} s (factor {c})")
    print(f"mean horizontal speed: {mean_speed(d):.3f} -> {mean_speed(out):.3f} m/s")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
