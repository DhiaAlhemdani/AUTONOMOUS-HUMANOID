#!/usr/bin/env python3
"""Dump the normalization constants embedded in a PMT teacher ONNX.

The TransformerActorCritic bakes EmpiricalNormalization running mean/var into
the graph (as initializers or Constant nodes). Their values reveal the exact
scale each input group had during training -- compare against the natural
units our adapter feeds (g ~ -1, joint angles ~ rad, velocities ~ m/s).

Usage (in-container; pip installs onnx if missing):
  docker exec g1-sim /glim-gpu-entrypoint.sh python3 /dev/stdin \
    --onnx /tmp/pmt_teacher.onnx < tools/whole_body_control/dump_onnx_constants.py
"""
from __future__ import annotations

import argparse

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--clip", default=None,
                    help="motion npz: compare its joint means against the "
                         "training normalizer's q_ref stats (order/scale check)")
    args = ap.parse_args()

    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        import subprocess
        import sys
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q",
             "--break-system-packages", "onnx"])
        import onnx
        from onnx import numpy_helper

    m = onnx.load(args.onnx)
    print(f"[dump] initializers={len(m.graph.initializer)} "
          f"nodes={len(m.graph.node)}")
    shown = 0
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        name = init.name.lower()
        interesting = (
            (arr.ndim <= 1 and arr.size <= 4096)
            or any(k in name for k in ("mean", "var", "norm", "std", "inv"))
            or arr.shape in ((1, 93), (1, 41), (1, 38), (1, 3533), (93,),
                             (41,), (38,), (3533,))
        )
        if interesting:
            head = np.round(arr.astype(np.float64).ravel()[:12], 4)
            print(f"[dump] INIT   {init.name} shape={arr.shape} head={head}")
            shown += 1
    for node in m.graph.node:
        if node.op_type != "Constant":
            continue
        for at in node.attribute:
            if at.type != onnx.AttributeProto.TENSOR:
                continue
            arr = numpy_helper.to_array(at.t)
            name = (node.name or "").lower()
            if (arr.size in (3, 38, 41, 58, 93, 3533)
                    or any(k in name for k in ("mean", "var", "norm"))):
                head = np.round(arr.astype(np.float64).ravel()[:12], 4)
                print(f"[dump] CONST  {node.name or '<anon>'} "
                      f"shape={arr.shape} head={head}")
                shown += 1
    if shown == 0:
        print("[dump] NOTHING FOUND -- normalization may be absent from graph")

    if args.clip:
        # training q_ref stats live in command_obs_normalizer._mean/_std,
        # dims 9..37 of the 41-vector [v3 w3 g3 q29].
        cmean = cstd = None
        for init in m.graph.initializer:
            arr = numpy_helper.to_array(init)
            if init.name.endswith("command_obs_normalizer._mean"):
                cmean = arr.reshape(-1)[9:38]
            if arr.shape == (1, 41) and not init.name.endswith("_mean"):
                cstd = arr.reshape(-1)[9:38]  # divisor = std
        if cmean is None or cstd is None:
            print("[cmp] command normalizer stats not found")
            return 1
        data = np.load(args.clip)
        jp = np.asarray(data["joint_pos"], dtype=np.float64)
        mclip, sclip = jp.mean(0), jp.std(0)
        print(f"[cmp] {'j':>3} {'clip_mean':>10} {'train_mean':>10} "
              f"{'d_mean':>8} {'clip_std':>9} {'train_std':>10}  flag")
        bad = 0
        for i in range(min(29, len(mclip))):
            dm = mclip[i] - cmean[i]
            flag = ""
            if abs(dm) > 0.30:
                flag = "<-- MISMATCH"
                bad += 1
            print(f"[cmp] {i:2d} {mclip[i]:+10.3f} {cmean[i]:+10.3f} "
                  f"{dm:+8.3f} {sclip[i]:9.3f} {cstd[i]:10.3f}  {flag}")
        print(f"[cmp] {bad} joints with |d_mean| > 0.30 "
              f"({'ORDER/ZERO MISMATCH' if bad else 'clip matches training'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
