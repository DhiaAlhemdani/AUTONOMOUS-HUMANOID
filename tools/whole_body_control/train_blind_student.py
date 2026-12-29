"""Train the D2 blind student (flat-286 MLP) from collected teacher labels.

Reads the npz from collect_teacher_labels.py (obs [N,286], label [N,29]),
trains an MLP (flat-family 512/256/128 ELU by default) with input
normalisation baked into the exported graph — the deployed contract is raw
286-dim obs in, action out (same as pmt_flat_policy.onnx), so g1_sim needs
no adapter changes.

  label = (q_ref + a_teacher - default) / scale   (flat action space)

Run on the laptop (mjlab-venv has torch + onnxruntime):

  source ~/mjlab-venv/bin/activate
  python tools/whole_body_control/train_blind_student.py \
      --data /tmp/student_dataset.npz \
      --out ~/g1_pmt/pmt_student_flat.onnx \
      --epochs 300 --batch 256

Exit codes: 0 = exported + parity OK, 2 = no data, 3 = parity failed.
Paste the printed SHA into G1_PMT_ONNX_SHA256 for acceptance runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "g1_sim"))
from g1_sim.pmt_policy import ACT_DIM as P_ACT_DIM, ANCHOR_BODY, BFS_BODIES  # noqa: E402

MEAN_STD_EPS = 1e-8


def build_mlp(obs_dim: int, act_dim: int, hidden):
    import torch.nn as nn

    layers = []
    prev = obs_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ELU()]
        prev = h
    layers += [nn.Linear(prev, act_dim)]
    return nn.Sequential(*layers)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", default="512,256,128")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--label-clip", type=float, default=12.0,
                    help="clamp/drop bound in flat action units; the dance "
                         "pose term alone reaches ~5.5 (knee ref=+2.23), "
                         "so 8 cut legitimate deep-pose rows")
    ap.add_argument("--hist", type=int, default=1,
                    help="stack K obs frames per sample (D2 student: 10); "
                         "requires the npz 'frame' array to find reset "
                         "segment boundaries")
    ap.add_argument("--drop-sat", action="store_true",
                    help="DROP rows whose label saturates the +/-clip bound "
                         "instead of clamping them (near-fall teacher "
                         "actions are noise for BC)")
    ap.add_argument("--future", type=int, default=0,
                    help="append F future reference frames "
                         "(joint_pos + anchor pos per frame) to each "
                         "sample -- closes the teacher lookahead gap")
    ap.add_argument("--clip", default=None,
                    help="motion npz the data was collected on "
                         "(required with --future)")
    ap.add_argument("--save-weights", default=None,
                    help="also dump the trained weights as a plain npz "
                         "(mu/sd/W1..b4) for finetune_student_es.py")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"torch required ({exc}); run in mjlab-venv")

    d = np.load(args.data, allow_pickle=True)
    if "obs" not in d or "label" not in d:
        print("[t] npz missing obs/label")
        return 2
    obs = d["obs"].astype(np.float32)
    label = d["label"].astype(np.float32)
    n = len(obs)
    if n < 100:
        print(f"[t] only {n} pairs, need >= 100")
        return 2

    # --- history stacking (D2 student, K>1) -------------------------------
    # Segments = contiguous runs of frame+1 (resets jump the frame). Within
    # a segment, stack the last K obs frames oldest-first; before a segment
    # has K frames, repeat its first frame — the adapter's ring does the
    # same after a reset (stack_obs_history).
    if args.hist > 1:
        if "frame" not in d:
            print("[t] --hist > 1 needs the npz 'frame' array")
            return 2
        fr = d["frame"]
        k = args.hist
        seg_start = np.zeros(n, dtype=np.int64)
        bounds = 0
        for i in range(1, n):
            if fr[i] != fr[i - 1] + 1:
                seg_start[i] = i
                bounds += 1
            else:
                seg_start[i] = seg_start[i - 1]
        dim = obs.shape[1]
        stacked = np.zeros((n, dim * k), dtype=np.float32)
        for i in range(n):
            lo = max(seg_start[i], i - k + 1)
            window = obs[lo: i + 1]              # oldest..newest, <= k
            pad = np.repeat(obs[seg_start[i]: seg_start[i] + 1],
                            k - len(window), axis=0)
            stacked[i] = np.concatenate([pad, window], axis=0).reshape(-1)
        print(f"[t] hist stack K={k}: reset_boundaries={bounds} "
              f"input dim {obs.shape[1]} -> {stacked.shape[1]}")
        obs = stacked

    fut = None
    if args.future:
        if not args.clip:
            print("[t] --future needs --clip")
            return 2
        if "frame" not in d:
            print("[t] --future needs the npz 'frame' array")
            return 2
        c = np.load(args.clip)
        jp_c = np.asarray(c["joint_pos"], dtype=np.float32)
        bp_c = np.asarray(c["body_pos_w"], dtype=np.float32)
        if jp_c.ndim != 2 or jp_c.shape[1] != P_ACT_DIM or \
                bp_c.shape[:2] != (jp_c.shape[0], len(BFS_BODIES)):
            print(f"[t] bad clip shapes: {jp_c.shape} {bp_c.shape}")
            return 2
        ai = BFS_BODIES.index(ANCHOR_BODY)
        T_clip = jp_c.shape[0]
        fr_f = np.asarray(d["frame"])
        fdim = args.future * (P_ACT_DIM + 3)
        fut = np.zeros((n, fdim), dtype=np.float32)
        for i in range(n):
            f0 = int(fr_f[i])
            for j in range(1, args.future + 1):
                idx = (f0 + j) % T_clip
                s = (j - 1) * (P_ACT_DIM + 3)
                fut[i, s:s + P_ACT_DIM] = jp_c[idx]
                fut[i, s + P_ACT_DIM:s + P_ACT_DIM + 3] = bp_c[idx, ai]
        print(f"[t] future ref: F={args.future} -> {fdim} dims "
              f"(clip T={T_clip}, anchor={ANCHOR_BODY})")
    parts = [obs] if fut is None else [obs, fut]

    print(f"[t] raw max|label|={float(np.abs(label).max()):.2f} "
          f"mean={float(np.abs(label).mean()):.3f} (pre-clip)")
    # Row-wise: a sample is saturated if ANY joint sits at the bound.
    row_sat = (np.abs(label) >= args.label_clip - 1e-6).any(axis=1)
    n_sat = int(row_sat.sum())
    print(f"[t] label saturation at +/-%.1f: %d/%d rows (%.1f%%)"
          % (args.label_clip, n_sat, n, 100.0 * n_sat / n))
    if args.drop_sat and n_sat:
        # AFTER stacking (windows stay contiguous): saturated labels are
        # near-fall teacher actions — noise for BC, drop instead of clamp.
        parts = [p[~row_sat] for p in parts]
        label = label[~row_sat]
        n = len(label)
        print(f"[t] dropped {n_sat} saturated rows -> {n} pairs")
        if n < 100:
            print("[t] too few rows after --drop-sat")
            return 2
    label = np.clip(label, -args.label_clip, args.label_clip)
    obs = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    print(f"[t] data: {n} pairs  obs={obs.shape} label={label.shape} "
          f"max|label|={np.abs(label).max():.3f} "
          f"mean|label|={np.abs(label).mean():.3f}")

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n)
    n_val = max(1, int(n * args.val_frac))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    # Normalisation from the TRAIN split, baked into the ONNX graph.
    mu = obs[tr_idx].mean(axis=0)
    sd = obs[tr_idx].std(axis=0) + MEAN_STD_EPS

    hidden = tuple(int(x) for x in args.hidden.split(",") if x)
    model = build_mlp(obs.shape[1], label.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=max(5, args.patience // 3))
    loss_fn = torch.nn.MSELoss()

    x_tr = torch.from_numpy((obs[tr_idx] - mu) / sd)
    y_tr = torch.from_numpy(label[tr_idx])
    x_va = torch.from_numpy((obs[val_idx] - mu) / sd)
    y_va = torch.from_numpy(label[val_idx])

    best_val = float("inf")
    best_state = None
    bad = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(x_tr))
        tot = 0.0
        for s in range(0, len(x_tr), args.batch):
            b = order[s: s + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[b]), y_tr[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(x_va), y_va))
        sched.step(val)
        if val < best_val - 1e-7:
            best_val = val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"[t] epoch {epoch:4d}  train={tot / len(x_tr):.5f} "
                  f"val={val:.5f}  best={best_val:.5f}  "
                  f"lr={opt.param_groups[0]['lr']:.1e}")
        if bad >= args.patience:
            print(f"[t] early stop at epoch {epoch} (best val {best_val:.5f})")
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    if args.save_weights:
        # Plain-array dump consumed by finetune_student_es.py (numpy
        # forward in the container) and export_weights_onnx.py.
        np.savez(
            args.save_weights,
            mu=mu.astype(np.float32), sd=sd.astype(np.float32),
            W1=best_state["0.weight"].numpy(), b1=best_state["0.bias"].numpy(),
            W2=best_state["2.weight"].numpy(), b2=best_state["2.bias"].numpy(),
            W3=best_state["4.weight"].numpy(), b3=best_state["4.bias"].numpy(),
            W4=best_state["6.weight"].numpy(), b4=best_state["6.bias"].numpy(),
            meta=json.dumps({"source": args.data, "n": n,
                             "hidden": list(hidden), "val_mse": best_val}))
        print(f"[t] saved weights -> {args.save_weights}")

    # --- export with baked normalisation (raw obs -> action) --------------
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(f"onnxruntime required for parity ({exc})")

    class Wrap(torch.nn.Module):
        def __init__(self, mu_t, sd_t, net):
            super().__init__()
            self.register_buffer("mu", mu_t)
            self.register_buffer("sd", sd_t)
            self.net = net

        def forward(self, x):
            return self.net((x - self.mu) / self.sd)

    wrap = Wrap(torch.from_numpy(mu), torch.from_numpy(sd), model)
    wrap.eval()
    dummy = torch.from_numpy(obs[:1])
    # Static batch=1, no dynamic_axes: the g1_sim adapter validates
    # input [1,286] / output [1,29] exactly, and we never batch.
    export_kw = dict(input_names=["obs"], output_names=["action"],
                     opset_version=17)
    try:
        # legacy exporter -> single-file onnx (dynamo exporter may split
        # weights into an external .onnx.data sidecar)
        torch.onnx.export(wrap, (dummy,), args.out, dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(wrap, (dummy,), args.out, **export_kw)
    print(f"[t] exported {args.out}")

    # --- parity (static batch=1 model -> compare row by row) ---------------
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    pmax = 0.0
    with torch.no_grad():
        for i in range(64):
            row = obs[i: i + 1].astype(np.float32)
            ref = wrap(torch.from_numpy(row)).numpy()
            got = sess.run(["action"], {"obs": row})[0]
            pmax = max(pmax, float(np.abs(ref - got).max()))
    print(f"[t] parity max|diff| = {pmax:.3e} "
          f"({'OK' if pmax < 1e-4 else 'FAIL'})")

    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"[t] G1_PMT_ONNX_SHA256={sha}")
    print(f"[t] val_mse={best_val:.5f}  hidden={hidden}  n={n}")
    meta = json.dumps({"data": args.data, "n": n, "hidden": list(hidden),
                       "val_mse": best_val})
    print(f"[t] meta={meta}")
    if pmax >= 1e-4:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
