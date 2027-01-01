"""Watch an mjlab training run: render each new checkpoint as it appears.

Polls a run directory for model_*.pt, and whenever a newer checkpoint
(iteration) shows up, renders a short centered clip of it via
render_d4b_video.py into --out-dir. This is the training-progress
visual during long PPO blocks (live numbers stay in TensorBoard):
open the folder / a file watcher to see gait evolution block by block.

GPU safety: by DEFAULT the render subprocess runs CPU-only
(CUDA_VISIBLE_DEVICES="") so it cannot OOM or starve the training
process on the laptop GPU; pass --gpu-render to share the GPU instead
(short clips, small frames — still risky on a 6 GB card mid-training).

Examples:
  # terrain training progress, every 5 min, CPU render:
  python3 watch_training_render.py \
      --run-glob "~/PMT/logs/rsl_rl/d4b_vision/*grafted_x1*" \
      --motion ~/g1_pmt/walk1s2_walkwin_mjlab.npz --terrain
  # pass training terrain-spec env through with --set-env:
  ... --set-env G1_PMT_TERRAIN_GRID_MAX=0.22 --set-env G1_PMT_TERRAIN_SEED=20270101
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import time


def _latest_checkpoint(run_glob: str):
    dirs = [d for d in glob.glob(os.path.expanduser(run_glob)) if os.path.isdir(d)]
    if not dirs:
        return None
    run_dir = max(dirs, key=lambda d: os.path.getmtime(d))
    best = None
    for path in glob.glob(os.path.join(run_dir, "model_*.pt")):
        m = re.search(r"model_(\d+)\.pt$", path)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), path)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-glob", required=True,
                    help="glob for the training run dir (newest match wins)")
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out-dir", default=os.path.expanduser("~/g1_pmt/watch"))
    ap.add_argument("--interval-s", type=float, default=300.0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--terrain", action="store_true",
                    help="render on generator terrain (centered, no-reset)")
    ap.add_argument("--gpu-render", action="store_true",
                    help="share the training GPU (default: CPU-only render)")
    ap.add_argument("--set-env", action="append", default=[],
                    metavar="KEY=VAL", help="extra env for the render subprocess")
    ap.add_argument("--once", action="store_true",
                    help="render the latest checkpoint once and exit")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    renderer = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "render_d4b_video.py")
    rendered: set[int] = set()
    while True:
        latest = _latest_checkpoint(args.run_glob)
        if latest is None:
            print("[watch] no run dir / checkpoints yet", flush=True)
        else:
            it, ckpt = latest
            if it not in rendered:
                out = os.path.join(args.out_dir, f"render_{it}.mp4")
                cmd = [
                    sys.executable, renderer,
                    "--ckpt", ckpt, "--motion", os.path.expanduser(args.motion),
                    "--out", out, "--steps", str(args.steps),
                    "--width", str(args.width), "--height", str(args.height),
                ]
                if args.terrain:
                    cmd += ["--terrain", "--center-env", "--no-reset"]
                env = dict(os.environ)
                if not args.gpu_render:
                    env["CUDA_VISIBLE_DEVICES"] = ""
                for kv in args.set_env:
                    k, _, v = kv.partition("=")
                    env[k] = v
                print(f"[watch] rendering iter {it}: {ckpt} -> {out}", flush=True)
                rc = subprocess.run(cmd, env=env).returncode
                print(f"[watch] iter {it} render rc={rc} -> {out}", flush=True)
                rendered.add(it)
                if args.once:
                    return 0
            else:
                print(f"[watch] latest iter {it} already rendered", flush=True)
        if args.once:
            return 0
        time.sleep(args.interval_s)


if __name__ == "__main__":
    raise SystemExit(main())
