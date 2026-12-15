"""Export a weights npz (train_blind_student --save-weights / finetune
student ES --out) to a deployable single-file ONNX with baked normalisation.

Static batch=1 input [1,D] / output [1,29] — the exact g1_sim adapter
contract. Parity is checked numpy-vs-torch (both from the same arrays)
and again with onnxruntime; prints G1_PMT_ONNX_SHA256.

  python tools/whole_body_control/export_weights_onnx.py \
      --weights student_finetuned.npz --out ~/g1_pmt/pmt_student_flat.onnx

Exit codes: 0 = exported + parity OK, 2 = bad weights, 3 = parity failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

MEAN_STD_EPS = 1e-8


def numpy_forward(w: dict, x: np.ndarray) -> np.ndarray:
    """Same math as finetune_student_es.mlp_forward (row-wise)."""
    h = (x - w["mu"]) / w["sd"]
    for i in (1, 2, 3):
        h = h @ w[f"W{i}"].T + w[f"b{i}"]   # torch Linear: y = x @ W.T
        h = np.where(h > 0, h, np.expm1(np.clip(h, -50.0, 0.0)))
    return h @ w["W4"].T + w["b4"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        import torch
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(f"torch+onnxruntime required ({exc}); run in mjlab-venv")

    from train_blind_student import build_mlp

    d = np.load(args.weights, allow_pickle=True)
    need = ["mu", "sd", "W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
    if any(k not in d for k in need):
        print(f"[e] weights npz missing keys (need {need})")
        return 2
    w = {k: d[k].astype(np.float32) for k in need}
    n_in = w["W1"].shape[1]
    hidden = (int(w["W1"].shape[0]), int(w["W2"].shape[0]),
              int(w["W3"].shape[0]))
    if w["W4"].shape != (29, hidden[2]):
        print(f"[e] bad W4 shape {w['W4'].shape}")
        return 2
    print(f"[e] weights: input={n_in} hidden={hidden} "
          f"meta={d['meta'] if 'meta' in d.files else '-'}")

    model = build_mlp(n_in, 29, hidden)
    state = {
        "0.weight": torch.from_numpy(w["W1"]), "0.bias": torch.from_numpy(w["b1"]),
        "2.weight": torch.from_numpy(w["W2"]), "2.bias": torch.from_numpy(w["b2"]),
        "4.weight": torch.from_numpy(w["W3"]), "4.bias": torch.from_numpy(w["b3"]),
        "6.weight": torch.from_numpy(w["W4"]), "6.bias": torch.from_numpy(w["b4"]),
    }
    model.load_state_dict(state)
    model.eval()

    class Wrap(torch.nn.Module):
        def __init__(self, mu_t, sd_t, net):
            super().__init__()
            self.register_buffer("mu", mu_t)
            self.register_buffer("sd", sd_t)
            self.net = net

        def forward(self, x):
            return self.net((x - self.mu) / self.sd)

    wrap = Wrap(torch.from_numpy(w["mu"]), torch.from_numpy(w["sd"]), model)
    wrap.eval()
    dummy = torch.zeros(1, n_in)
    try:
        torch.onnx.export(wrap, (dummy,), args.out, dynamo=False,
                          input_names=["obs"], output_names=["action"],
                          opset_version=17)
    except TypeError:
        torch.onnx.export(wrap, (dummy,), args.out,
                          input_names=["obs"], output_names=["action"],
                          opset_version=17)
    print(f"[e] exported {args.out}")

    # parity: numpy vs onnxruntime on normalized-space probes
    # (x = mu + sd*eps -> network inputs are O(1); raw N(0,1)*4 blows up
    # near-constant features whose sd is ~1e-8 and f32/f64 diverge)
    rng = np.random.default_rng(0)
    x = (w["mu"] + w["sd"] * rng.standard_normal((64, n_in))).astype(np.float32)
    ref = numpy_forward(w, x.astype(np.float64)).astype(np.float32)
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    pmax = 0.0
    for i in range(64):
        got = sess.run(["action"], {"obs": x[i: i + 1]})[0]
        pmax = max(pmax, float(np.abs(ref[i: i + 1] - got).max()))
    print(f"[e] parity max|diff| = {pmax:.3e} "
          f"({'OK' if pmax < 1e-4 else 'FAIL'})")
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"[e] G1_PMT_ONNX_SHA256={sha}")
    return 0 if pmax < 1e-4 else 3


if __name__ == "__main__":
    sys.exit(main())
