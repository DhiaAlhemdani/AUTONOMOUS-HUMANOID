#!/usr/bin/env python3
"""Introspect a PMT vision checkpoint BEFORE writing its ONNX export.

Prints the checkpoint's exact tensor inventory so the export contract is
derived from the file itself, not from config-file archaeology: top-level
keys, every state-dict entry (name + shape), the per-group normalizer
stats (mean shape = that group's input dim), and any embedded cfg.

Run (laptop, any env with torch - mjlab venv works):

    ~/mjlab-venv/bin/python tools/whole_body_control/introspect_vision_ckpt.py \
        --ckpt ~/PMT/checkpoints/pretrained/ppoft_vision_bigmap_walkdance.pt

Paste the output: it pins the actor input groups/dims for the 7-term
(height_scan) export + row-by-row parity probe.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max-entries", type=int, default=400)
    args = ap.parse_args()

    path = Path(args.ckpt)
    print(f"[introspect] loading {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    print(f"[introspect] top-level type: {type(obj).__name__}")

    if isinstance(obj, dict):
        print(f"[introspect] top-level keys: {sorted(obj.keys())}")

    # rsl_rl checkpoints: {"model_state_dict": {...}, "optimizer_state_dict",
    # "iter", "infos"} - walk common shapes.
    state = None
    for key in ("model_state_dict", "state_dict", "model", "actor_critic"):
        if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
            state = obj[key]
            print(f"[introspect] state dict under '{key}' "
                  f"({len(state)} tensors)")
            break
    if state is None and isinstance(obj, dict):
        # Maybe the ckpt IS a raw state dict.
        tensor_items = {
            k: v for k, v in obj.items() if torch.is_tensor(v)
        }
        if tensor_items:
            state = tensor_items
            print(f"[introspect] treating top-level as raw state dict "
                  f"({len(state)} tensors)")

    if state is None:
        print("[introspect] no tensor state found - dump truncated:")
        print(repr(obj)[:2000])
        return 2

    # Group normalizer stats: name patterns rsl_rl / PMT use.
    norm_hits = [
        (k, tuple(v.shape))
        for k, v in state.items()
        if any(s in k.lower() for s in
               ("normalizer", "obs_normal", "running_mean", "running_var",
                "ema_mean", "input_normalizer"))
    ]
    print("[introspect] normalizer-like entries (shape = input dim):")
    for k, shape in norm_hits:
        print(f"    {k:70s} {shape}")

    # First linear layers per module hint at input dims.
    first_linear = [
        (k, tuple(v.shape)) for k, v in state.items()
        if k.endswith("weight") and v.ndim == 2 and v.shape[1] < 6000
        and ("mlp.0" in k or "linear1" in k or k.endswith("0.weight")
             or "in_proj" in k or "input" in k)
    ]
    print("[introspect] candidate input-layer weights (out, in):")
    for k, shape in first_linear[:20]:
        print(f"    {k:70s} {shape}")

    print(f"[introspect] full tensor inventory ({len(state)} entries, "
          f"cap {args.max_entries}):")
    for i, (k, v) in enumerate(state.items()):
        if i >= args.max_entries:
            print(f"    ... {len(state) - args.max_entries} more")
            break
        print(f"    {k:70s} {tuple(v.shape)}")

    # Non-tensor metadata (iter, cfg fragments).
    for k, v in obj.items() if isinstance(obj, dict) else []:
        if not torch.is_tensor(v) and k not in (
            "model_state_dict", "state_dict", "model", "actor_critic",
            "optimizer_state_dict",
        ):
            text = repr(v)
            print(f"[introspect] meta {k}: {text[:500]}")

    print("[introspect] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
