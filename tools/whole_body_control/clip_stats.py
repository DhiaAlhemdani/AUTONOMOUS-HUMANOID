"""Qualify mjlab/Unitree-order motion npz clips: pace + arm swing.

For each input npz prints:
  - duration, mean/median/p95 horizontal root speed (pace)
  - net displacement + path length (straight vs wandering)
  - shoulder-pitch peak-to-peak per arm (arm-swing amplitude)
  - L/R shoulder-pitch correlation (natural walking swings the arms
    in ANTIphase -> ~-1; stiff/absent swing -> ~0)

Joint indices assume Unitree G1 official order == menagerie/mjlab MJCF
order (LL6 RL6 waist3 LA7 RA7): left shoulder_pitch = 15, right = 22.
Override with --shoulder-idx L,R for other orders.

Run (laptop, numpy only):

  ~/mjlab-venv/bin/python ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/
      clip_stats.py ~/g1_pmt/*.npz ~/g1_pmt/qingxin_bfm/**/*.npz
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np


def stats(path: str, sh_l: int, sh_r: int) -> str:
    d = np.load(path)
    fps = float(d["fps"][0])
    T = d["joint_pos"].shape[0]
    root = d["body_pos_w"][:, 0, :]
    v = d["body_lin_vel_w"][:, 0, :2]
    sp = np.linalg.norm(v, axis=1)
    net = np.linalg.norm(root[-1, :2] - root[0, :2])
    path_len = float(np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1).sum())

    jp = d["joint_pos"]
    sl = jp[:, sh_l] - jp[:, sh_l].mean()
    sr = jp[:, sh_r] - jp[:, sh_r].mean()
    p2p_l = float(jp[:, sh_l].max() - jp[:, sh_l].min())
    p2p_r = float(jp[:, sh_r].max() - jp[:, sh_r].min())
    if sl.std() > 1e-6 and sr.std() > 1e-6:
        corr = float(np.corrcoef(sl, sr)[0, 1])
    else:
        corr = float("nan")

    pelvis_z = root[:, 2]
    name = os.path.basename(path)
    return (
        f"{name:44s} {T / fps:6.1f}s  speed mean {sp.mean():.2f} "
        f"med {np.median(sp):.2f} p95 {np.percentile(sp, 95):.2f}  "
        f"net {net:5.1f}m path {path_len:6.1f}m  "
        f"shld p2p L {p2p_l:.2f} R {p2p_r:.2f} rad  "
        f"L/R corr {corr:+.2f}  "
        f"pz [{pelvis_z.min():.2f},{pelvis_z.max():.2f}]"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="npz files or glob patterns")
    ap.add_argument("--shoulder-idx", default="15,22", help="left,right joint indices")
    args = ap.parse_args()
    sh_l, sh_r = (int(x) for x in args.shoulder_idx.split(","))

    files: list[str] = []
    for p in args.paths:
        expanded = os.path.expanduser(p)
        matched = glob.glob(expanded, recursive=True)
        files.extend(matched if matched else [expanded])

    print(f"{'clip':44s} {'dur':>6s}  pace (m/s)                 "
          f"path                 arm swing                 misc")
    rc = 0
    for f in sorted(set(files)):
        try:
            print(stats(f, sh_l, sh_r))
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"{os.path.basename(f):44s} ERROR {e}")
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
