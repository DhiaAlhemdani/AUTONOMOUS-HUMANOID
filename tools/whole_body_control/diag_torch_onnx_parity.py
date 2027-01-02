"""Direct torch-vs-ONNX parity on the dumped runtime feed (laptop).

Run (mjlab venv, PMT checkout at ~/PMT):

    source ~/mjlab-venv/bin/activate
    python3 ~/AUTONOMOUS-HUMANOID/tools/whole_body_control/diag_torch_onnx_parity.py \
        --checkpoint ~/PMT/logs/rsl_rl/d4b_vision/grafted_a/model_42984.pt \
        --onnx ~/g1_pmt/grafted_a.onnx

The feed default is the frame-1 dump written by
``docker/run-pmt-diag.sh --dump-feed0 --dump-feed-frame 1``. The torch
reference is built exactly like export_pmt_vision_onnx.py (same
POLICY_CFG / OBS_GROUPS / state-dict unwrapping) and called through
``infer_student_outputs(obs)["action"]`` on the six feed tensors.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys

import numpy as np


FEED_KEYS = (
    "policy",
    "proprio",
    "proprio_history",
    "command_window",
    "motion_anchor_delta_window",
    "vision",
)


def _resolve_checkpoint(path: str) -> str:
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        preferred = os.path.join(path, "model_42984.pt")
        if os.path.isfile(preferred):
            return preferred
        candidates = []
        for name in os.listdir(path):
            m = re.fullmatch(r"model_(\d+)\.pt", name)
            if m:
                candidates.append((int(m.group(1)), os.path.join(path, name)))
        if not candidates:
            raise FileNotFoundError(f"no model_*.pt checkpoint in {path}")
        return max(candidates)[1]
    if not os.path.isfile(path):
        # Fallback: search the d4b_vision log tree by basename (run dirs
        # nest checkpoints as <run>/<timestamp>/model_*.pt).
        import glob

        base = os.path.basename(path)
        hits = sorted(glob.glob(
            os.path.expanduser("~/PMT/logs/rsl_rl/d4b_vision/**/" + base),
            recursive=True))
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise FileNotFoundError(
                f"checkpoint {path} not found; basename matches multiple "
                f"files:\n" + "\n".join(hits))
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _state_dict_from_checkpoint(ck):
    if isinstance(ck, dict) and "model_state_dict" in ck:
        return ck["model_state_dict"]
    if isinstance(ck, dict) and "state_dict" in ck:
        return ck["state_dict"]
    if isinstance(ck, dict) and "actor_state_dict" in ck:
        return ck["actor_state_dict"]
    return ck


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        default="~/PMT/logs/rsl_rl/d4b_vision/grafted_a/model_42984.pt",
        help="checkpoint file, or grafted_a dir (model_42984 preferred)",
    )
    ap.add_argument("--onnx", default="~/g1_pmt/grafted_a.onnx")
    ap.add_argument(
        "--feed",
        default=os.path.expanduser(
            "~/AUTONOMOUS-HUMANOID/diag_out/runtime_feed0.npz"
        ),
        help="runtime feed dump (use the --dump-feed-frame 1 dump)",
    )
    ap.add_argument("--pmt-root", default=os.path.expanduser("~/PMT"))
    args = ap.parse_args()

    checkpoint = _resolve_checkpoint(args.checkpoint)
    onnx_path = os.path.expanduser(args.onnx)
    feed_path = os.path.expanduser(args.feed)
    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"ONNX not found: {onnx_path}")
    if not os.path.isfile(feed_path):
        raise FileNotFoundError(f"runtime feed not found: {feed_path}")
    if not os.path.isdir(os.path.join(args.pmt_root, "motion_tracking_rl")):
        raise FileNotFoundError(f"{args.pmt_root} is not a PMT checkout")

    sys.path.insert(0, args.pmt_root)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    import torch
    from tensordict import TensorDict

    from export_pmt_vision_onnx import INPUT_DIMS, OBS_GROUPS, POLICY_CFG
    from motion_tracking_rl.networks.vision_transformer_actor_critic import (
        VisionTransformerActorCritic,
    )

    raw = np.load(feed_path)
    missing = [k for k in FEED_KEYS if k not in raw.files]
    if missing:
        raise ValueError(f"runtime feed missing keys: {missing}")
    feed = {}
    for name in FEED_KEYS:
        arr = np.asarray(raw[name], dtype=np.float32)
        expected = INPUT_DIMS[name]
        if arr.shape != expected:
            raise ValueError(f"{name}: feed shape {arr.shape} != {expected}")
        feed[name] = np.ascontiguousarray(arr)

    obs = TensorDict(
        {
            **{k: torch.zeros(*INPUT_DIMS[k]) for k in INPUT_DIMS},
            "critic": torch.zeros(1, 866),
        },
        batch_size=[1],
    )
    policy = VisionTransformerActorCritic(
        obs=obs, obs_groups=OBS_GROUPS, num_actions=29, **POLICY_CFG
    )
    policy.eval()

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy.load_state_dict(_state_dict_from_checkpoint(ck), strict=True)

    torch_obs = {k: torch.from_numpy(v) for k, v in feed.items()}
    with torch.no_grad():
        torch_out = policy.infer_student_outputs(torch_obs)["action"]
        torch_out = torch_out.detach().cpu().numpy().astype(np.float64).reshape(-1)

    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(
        [o.name for o in sess.get_outputs()], feed
    )[0].astype(np.float64).reshape(-1)
    if onnx_out.shape != torch_out.shape or torch_out.shape != (29,):
        raise ValueError(
            f"output shapes torch={torch_out.shape} onnx={onnx_out.shape}"
        )

    diff = np.abs(torch_out - onnx_out)
    j = int(np.argmax(diff))
    print(f"[torch-onnx] checkpoint={checkpoint}")
    print(f"[torch-onnx] checkpoint_sha256={_sha256(checkpoint)}")
    print(f"[torch-onnx] onnx={onnx_path} sha256={_sha256(onnx_path)}")
    print(f"[torch-onnx] feed={feed_path}")
    print(
        f"[torch-onnx] max|diff|={diff.max():.3e} mean|diff|={diff.mean():.3e} "
        f"rms={np.sqrt(np.mean(diff**2)):.3e} argmax_joint={j} "
        f"torch={torch_out[j]:+.6f} onnx={onnx_out[j]:+.6f}"
    )
    print("[torch-onnx] torch vec=" + " ".join(f"{v:+.3f}" for v in torch_out))
    print("[torch-onnx] onnx  vec=" + " ".join(f"{v:+.3f}" for v in onnx_out))
    print("[torch-onnx] diff  vec=" + " ".join(f"{v:+.3f}" for v in (onnx_out - torch_out)))
    if diff.max() <= 1e-4:
        print("[torch-onnx] VERDICT export parity exact on runtime feed")
    elif diff.max() > 1e-2:
        print("[torch-onnx] VERDICT export/checkpoint mismatch on runtime feed")
    else:
        print("[torch-onnx] VERDICT small but non-negligible export diff")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
