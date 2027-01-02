"""Graft prep: pre-set gate alphas in a trained checkpoint.

The proven flat trackers (style_s2_* line) were trained with stock
GatedResidual gates at alpha~0 (deadlock): the residual/vision branches
stayed at random init and contributed tanh(alpha) ~ 0 to the action.
To graft a perceptive residual onto such a checkpoint we set every
gate alpha to a SMALL nonzero value (default 0.1 raw, tanh ~ 0.0997)
so the branches receive gradient, then train with the core frozen
(G1_PMT_FREEZE_CORE=1 in mjlab_train_vision.py) on terrain. This is
deliberately NOT the failed m_alpha05 recipe (alpha 0.5 forced,
core also training at full LR): small alpha + frozen core means the
starting policy is the proven core plus ~10% of a random residual.

Usage (on the training laptop):
  python graft_gate_alpha.py --ckpt <model_*.pt> --alpha 0.1 \
      --out-dir ~/PMT/logs/rsl_rl/d4b_vision/grafted_a
The output keeps the input basename (iteration index preserved for
rsl_rl cumulative resume bookkeeping). The full checkpoint object
(optimizer etc.) is saved back unchanged apart from the alpha tensors.
"""

from __future__ import annotations

import argparse
import os

import torch


def _set_alphas(obj, alpha: float, found: list[str]) -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if (
                isinstance(key, str)
                and key.endswith(".alpha")
                and "gate" in key
                and isinstance(val, torch.Tensor)
            ):
                val.detach().fill_(alpha)
                found.append(key)
            else:
                _set_alphas(val, alpha, found)
    elif isinstance(obj, (list, tuple)):
        for val in obj:
            _set_alphas(val, alpha, found)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="trained model_*.pt to graft")
    ap.add_argument("--alpha", type=float, default=0.1, help="raw gate alpha to set (tanh applied by model)")
    ap.add_argument("--out-dir", required=True, help="run dir to write the hacked checkpoint into")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    found: list[str] = []
    _set_alphas(ck, args.alpha, found)
    if not found:
        raise SystemExit(
            "no gate alpha tensors found (keys ending '.alpha' with 'gate' "
            "in the name); inspect the checkpoint with "
            "introspect_vision_ckpt.py and adjust the matcher"
        )
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, os.path.basename(args.ckpt))
    torch.save(ck, out)
    print(f"[graft] set {len(found)} gate alpha(s) to {args.alpha} (raw):")
    for k in found:
        print(f"  {k}")
    print(f"[graft] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
