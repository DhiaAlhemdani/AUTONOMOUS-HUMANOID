#!/usr/bin/env python3
"""Build a padded multi-clip 'supercip' .npz for mjlab tracking training.

mjlab's MotionCommand loads ONE motion file and indexes it by a single
global time_steps counter. Multi-class training (Stage-1 get-up teacher:
supine/prone/side/sit-kneel) therefore uses a supercip: curated clips
converted to mjlab order, each padded (last frame held) to a common
segment length, concatenated. mjlab_train_joint.py detects the sidecar
offsets file (<out>.offsets.txt) and patches _uniform_sampling to pick a
random segment offset per reset, so every episode is a full rise from a
random clip's frame 0. Set GETUP_EPISODE_LENGTH_S = seg_frames/fps so
episodes time out at the segment boundary and never cross into the next
segment's frames.

    build_supercip.py --out supercip.npz --seg-frames 400 clip1.npz clip2.npz ...
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ARRAY_KEYS = (
    "joint_pos", "joint_vel",
    "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w",
)


def build_supercip(clip_paths, seg_frames: int, out_path: str) -> list[int]:
    """Concatenate clips padded to seg_frames. Returns segment offsets."""
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in ARRAY_KEYS}
    offsets: list[int] = []
    fps = None
    ref_shapes = None
    for path in clip_paths:
        d = np.load(path)
        missing = [k for k in (*ARRAY_KEYS, "fps") if k not in d.files]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        this_fps = float(np.asarray(d["fps"]).ravel()[0])
        if fps is None:
            fps = this_fps
        elif this_fps != fps:
            raise ValueError(f"{path}: fps {this_fps} != {fps}")
        arrays = {k: np.asarray(d[k]) for k in ARRAY_KEYS}
        T = arrays["joint_pos"].shape[0]
        if T > seg_frames:
            raise ValueError(
                f"{path}: {T} frames > seg_frames {seg_frames} "
                "(raise --seg-frames or drop the clip)"
            )
        shapes = {k: v.shape[1:] for k, v in arrays.items()}
        if ref_shapes is None:
            ref_shapes = shapes
        elif shapes != ref_shapes:
            raise ValueError(f"{path}: shape mismatch {shapes} vs {ref_shapes}")
        offsets.append(seg_frames * len(chunks["joint_pos"]))
        pad = seg_frames - T
        for k, a in arrays.items():
            if pad:
                a = np.pad(a, [(0, pad)] + [(0, 0)] * (a.ndim - 1), mode="edge")
            chunks[k].append(a)
    out = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
    out["fps"] = np.array([fps], dtype=np.float32)
    np.savez(out_path, **out)
    offsets_path = pathlib.Path(str(out_path) + ".offsets.txt")
    offsets_path.write_text(",".join(str(o) for o in offsets))
    return offsets


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clips", nargs="+", help="mjlab-order clip .npz files")
    ap.add_argument("--out", required=True, help="output supercip .npz path")
    ap.add_argument("--seg-frames", type=int, required=True,
                    help="common padded segment length in frames "
                         "(>= longest clip)")
    args = ap.parse_args(argv)
    try:
        offsets = build_supercip(args.clips, args.seg_frames, args.out)
    except (ValueError, KeyError) as e:
        print(f"[supercip] FAIL: {e}", file=sys.stderr)
        return 1
    print(f"[supercip] {len(offsets)} clips -> {args.out} "
          f"({args.seg_frames * len(offsets)} frames, seg={args.seg_frames})")
    print(f"[supercip] offsets: {offsets}")
    print(f"[supercip] train with GETUP_EPISODE_LENGTH_S="
          f"{args.seg_frames / 50.0:.2f} (seg_frames/50fps; sidecar "
          f"{args.out}.offsets.txt written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
