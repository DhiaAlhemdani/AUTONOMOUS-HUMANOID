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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
