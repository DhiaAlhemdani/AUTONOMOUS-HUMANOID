#!/usr/bin/env python3
"""Export a PMT (Perceptive BFM) mjlab checkpoint to ONNX for g1_sim D2.

Run this on the LAPTOP inside the mjlab venv (it needs torch from the mjlab
environment), NOT inside the sim image:

    . ~/mjlab-venv/bin/activate        # whatever venv runs mjlab 1.6.1
    python3 -m pip install onnx onnxruntime   # once
    python3 tools/whole_body_control/export_pmt_onnx.py \
        --checkpoint checkpoints/multimotionv2_flat.pt \
        --out g1_flat_policy.onnx

What it does (mirrors scripts/mjlab_eval_pmt_ckpt.py from
github.com/Mondo-Robotics/PMT @1a92390 so the graph is bit-for-bit the eval
policy):
  1. rebuilds the eval MLP: Linear(286,512)-ELU-Linear(512,256)-ELU-
     Linear(256,128)-ELU-Linear(128,29)  (rsl-rl stores weights at Sequential
     indices 0,2,4,6; ELU at 1,3,5,7 has no parameters),
  2. loads `actor.{0,2,4,6}.{weight,bias}` and the built-in empirical
     normalizer buffers `actor_obs_normalizer._mean` / `._std`,
  3. bakes normalization into the graph:  action = actor((obs-mean)/(std+1e-8)),
     so g1_sim feeds a raw 286-dim observation,
  4. exports ONNX (input `obs` [1,286], output `action` [1,29], opset 17),
  5. prints the SHA256 of the .onnx (paste it into G1_PMT_ONNX_SHA256),
  6. runs an ONNXRuntime parity check against torch on random in-distribution
     observations (asserts max abs diff < 1e-4).

Observation layout is the mjlab CRITIC layout = the PMT training layout, with
all joint/body slices in BFS order (see pmt_policy.py for the slice table).

g1_sim phase doc: docs/whole_body_control/whole-body-control-phase.md (D2).
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 286
ACT_DIM = 29
HIDDEN = (512, 256, 128)
MEAN_STD_EPS = 1e-8  # PMT eval uses std + 1e-8


def build_actor(obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM,
                hidden: tuple[int, ...] = HIDDEN) -> nn.Sequential:
    """Same architecture as PMT scripts/mjlab_eval_pmt_ckpt.py::build_mlp."""
    layers: list[nn.Module] = []
    prev = obs_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ELU()]
        prev = h
    layers.append(nn.Linear(prev, act_dim))
    return nn.Sequential(*layers)


class ExportWrapper(nn.Module):
    """Obs normalizer + actor as one graph: obs[1,286] -> action[1,29]."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor,
                 actor: nn.Sequential) -> None:
        super().__init__()
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", std)
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor((obs - self.obs_mean) / (self.obs_std + MEAN_STD_EPS))


def load_wrapper(checkpoint: str) -> ExportWrapper:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # PMT checkpoints are wrapped exactly as scripts/mjlab_eval_pmt_ckpt.py
    # unwraps them: sd = ck["model_state_dict"].
    if isinstance(ck, dict) and "model_state_dict" in ck:
        sd = ck["model_state_dict"]
    else:
        sd = ck
    if not isinstance(sd, dict) or "actor.0.weight" not in sd:
        raise SystemExit(
            f"{checkpoint}: not a PMT ActorCritic state_dict "
            "(missing 'actor.0.weight' and 'model_state_dict')"
        )

    actor = build_actor()
    expected = {
        "actor.0.weight": (HIDDEN[0], OBS_DIM),
        "actor.0.bias": (HIDDEN[0],),
        "actor.2.weight": (HIDDEN[1], HIDDEN[0]),
        "actor.2.bias": (HIDDEN[1],),
        "actor.4.weight": (HIDDEN[2], HIDDEN[1]),
        "actor.4.bias": (HIDDEN[2],),
        "actor.6.weight": (ACT_DIM, HIDDEN[2]),
        "actor.6.bias": (ACT_DIM,),
    }
    for key, shape in expected.items():
        if key not in sd:
            raise SystemExit(f"{checkpoint}: missing '{key}'")
        if tuple(sd[key].shape) != shape:
            raise SystemExit(
                f"{checkpoint}: '{key}' has shape {tuple(sd[key].shape)}, "
                f"expected {shape}"
            )
    with torch.no_grad():
        for i in (0, 2, 4, 6):
            actor[i].weight.copy_(sd[f"actor.{i}.weight"])
            actor[i].bias.copy_(sd[f"actor.{i}.bias"])
    actor.eval()

    mean = sd.get("actor_obs_normalizer._mean")
    std = sd.get("actor_obs_normalizer._std")
    if mean is None or std is None:
        raise SystemExit(
            f"{checkpoint}: missing normalizer buffers "
            "'actor_obs_normalizer._mean'/'._std'"
        )
    mean = mean.detach().float().reshape(OBS_DIM)
    std = std.detach().float().reshape(OBS_DIM)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise SystemExit(f"{checkpoint}: non-finite normalizer buffers")
    # The eval script divides by std + 1e-8 and runs fine even where a dim
    # has zero empirical variance; keep that convention (bit-for-bit eval
    # parity) instead of failing here.
    bad = int((std <= 0).sum())
    if bad:
        idx = torch.nonzero(std <= 0).flatten()[:8].tolist()
        print(f"[model] note: {bad} obs dims have std <= 0 (first indices "
              f"{idx}); graph divides by std+1e-8 exactly like "
              "mjlab_eval_pmt_ckpt.py")

    return ExportWrapper(mean, std, actor)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parity_check(wrapper: ExportWrapper, onnx_path: str,
                 samples: int = 64) -> float:
    """Max abs diff between torch and ONNXRuntime on random obs near data."""
    import onnxruntime as ort

    mean = wrapper.obs_mean.detach().numpy()
    std = wrapper.obs_std.detach().numpy()
    x = mean + std * np.random.default_rng(0).standard_normal(
        (samples, OBS_DIM)
    ).astype(np.float32)

    with torch.no_grad():
        ref = wrapper(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    # The graph keeps a static batch of 1 — the adapter's [1,286]
    # contract — so feed the parity samples one at a time.
    out = np.concatenate(
        [sess.run(["action"], {"obs": x[i:i + 1]})[0]
         for i in range(samples)],
        axis=0,
    )
    diff = float(np.max(np.abs(ref - out)))
    print(f"[parity] torch vs onnxruntime max|diff| = {diff:.3e} "
          f"over {samples} samples")
    if not np.isfinite(ref).all() or not np.isfinite(out).all():
        raise SystemExit("[parity] non-finite outputs")
    if diff >= 1e-4:
        raise SystemExit(f"[parity] FAILED: max|diff| {diff:.3e} >= 1e-4")
    return diff


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True,
                    help="PMT .pt (e.g. checkpoints/multimotionv2_flat.pt)")
    ap.add_argument("--out", required=True, help="output .onnx path")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    wrapper = load_wrapper(args.checkpoint)
    print(f"[model] loaded {args.checkpoint}: "
          f"obs {OBS_DIM} -> {HIDDEN} -> {ACT_DIM}, normalizer baked in")

    dummy = torch.zeros(1, OBS_DIM)
    torch.onnx.export(
        wrapper,
        (dummy,),
        args.out,
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamo=False,
    )
    digest = sha256_of(args.out)
    print(f"[onnx] wrote {args.out}")
    print(f"[onnx] sha256 = {digest}")
    print(f"[onnx] export G1_PMT_ONNX_SHA256={digest}")

    if not args.skip_parity:
        parity_check(wrapper, args.out)
        print("[parity] OK (< 1e-4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
