"""Scan motion clips for floor->stand (get-up) segments and extract them.

Motivation: train a SEPARATE get-up policy (Stage-1 teacher + Stage-2 RL,
same pipeline as the walking clips) on floor->stand segments cut from the
PMT/TCRS mocap dataset -- the same dataset walkwin_bfs.npz was picked from.
The public repo subset is one walk+dance performance x99 placement variants;
whether it contains floor work is exactly what this scanner answers on the
full local dataset. 
Clip schema (PMT MOTION_DATA_FORMAT.md): float32 keys fps(1,), joint_pos
(T,29), joint_vel, body_pos_w (T,30,3), body_quat_w (T,30,4) wxyz,
body_lin_vel_w, body_ang_vel_w. Pelvis = body index 0 (BFS order).

Detection (pelvis height z + pelvis up axis from body_quat_w):
  * down-run:  z < z_low sustained >= min_low_dur
  * stand-run: z > z_stand and up_z > 0.85 sustained >= min_stand_dur
  * up-segment: a down-run followed within max_dur by a stand-run
    (down-run -> stand-run transition = get-up candidate)
  * down-segment: stand-run -> down-run (fall-down reference; reported)

Prefer RAW (flat) clips for detection: terrain-optimized clips ride the
big_map mesh, so absolute pelvis z is terrain-offset. The scanner warns
when a clip's median pelvis z is far from flat-standing height.

Extraction recenters the segment like our other clips: pelvis xy at the
first extracted frame -> origin, yaw-normalized so the pelvis faces +x.
Joint arrays are unchanged (root rigid transform); velocities are rotated
consistently. Only the 7 core keys are written.

Usage (laptop, numpy only, dataset root = wherever the clips live):
  python scan_getup_segments.py scan <clip-or-dir> [<clip-or-dir> ...]
  python scan_getup_segments.py auto <clip-or-dir>... --out DIR [--max-per-clip 1]
  python scan_getup_segments.py extract CLIP --t0 SEC --t1 SEC --out OUT.npz
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys

import numpy as np

CORE_KEYS = ("fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
             "body_lin_vel_w", "body_ang_vel_w")
PELVIS = 0  # BFS body order


def load_clip(path: str) -> dict:
    d = np.load(path)
    return {k: d[k] for k in CORE_KEYS if k in d}


def pelvis_up_ant(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """q: (...,4) wxyz -> (up_z, ant_z) per frame (R[2,2], R[2,0])."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return 1.0 - 2.0 * (x * x + y * y), 2.0 * (x * z - w * y)


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """[start, end) runs of True with length >= min_len."""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    out = []
    for a, b in zip(idx[0::2], idx[1::2]):
        if b - a >= min_len:
            out.append((int(a), int(b)))
    return out


def classify_down(quat_row: np.ndarray) -> str:
    up_z, ant_z = pelvis_up_ant(np.asarray(quat_row, dtype=float).reshape(1, 4))
    up_z, ant_z = float(up_z[0]), float(ant_z[0])
    if up_z < -0.3:
        return "supine" if ant_z > 0.3 else "prone"
    if abs(up_z) < 0.45:
        return "prone" if ant_z < -0.3 else ("supine" if ant_z > 0.3 else "side")
    return "sit/kneel" if up_z > 0.3 else "inverted"


def find_segments(data: dict, z_low: float = 0.35, z_stand: float = 0.65,
                  min_low_dur: float = 0.4, min_stand_dur: float = 0.8,
                  max_dur: float = 14.0, tail_dur: float = 1.0,
                  pad_dur: float = 0.25) -> list[dict]:
    """Detect floor->stand ('up') and stand->floor ('down') segments."""
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    z = np.asarray(data["body_pos_w"], dtype=float)[:, PELVIS, 2]
    up_z, _ant_z = pelvis_up_ant(np.asarray(data["body_quat_w"], dtype=float)[:, PELVIS, :])
    T = len(z)
    down_runs = _runs(z < z_low, max(1, int(round(min_low_dur * fps))))
    stand_runs = _runs((z > z_stand) & (up_z > 0.85),
                       max(1, int(round(min_stand_dur * fps))))
    max_frames = int(round(max_dur * fps))
    tail = int(round(tail_dur * fps))
    pad = int(round(pad_dur * fps))
    segs: list[dict] = []
    for a, b in down_runs:
        for s, e in stand_runs:
            if a < s <= b + max_frames and s >= a:
                i0 = max(0, a - pad)
                i1 = min(T, s + tail)
                segs.append(dict(kind="up", i0=i0, i1=i1, down_start=a,
                                 stand_start=s,
                                 down_class=classify_down(data["body_quat_w"][(a + b) // 2, PELVIS, :]),
                                 z_min=float(z[a:b].min())))
                break
    for s, e in stand_runs:
        for a, b in down_runs:
            if s < a <= e + max_frames:
                segs.append(dict(kind="down", i0=max(0, s - pad),
                                 i1=min(T, b + tail), down_start=a, stand_start=s,
                                 down_class=classify_down(data["body_quat_w"][(a + b) // 2, PELVIS, :]),
                                 z_min=float(z[a:b].min())))
                break
    segs.sort(key=lambda d: d["i0"])
    return segs


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion multiply (wxyz), broadcastable leading dims."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def extract_segment(data: dict, i0: int, i1: int) -> dict:
    """Slice [i0, i1), recenter pelvis xy to origin + yaw-normalize to +x."""
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    out = {}
    for k in CORE_KEYS:
        if k == "fps":
            out[k] = np.asarray(data[k], dtype=np.float32).reshape(1)
        else:
            out[k] = np.asarray(data[k][i0:i1], dtype=np.float32).copy()
    pos = out["body_pos_w"].astype(np.float64)
    quat = out["body_quat_w"].astype(np.float64)
    # yaw of pelvis forward axis at frame 0
    q0 = quat[0, PELVIS]
    w, x, y, z = q0
    fwd = np.array([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)])
    yaw0 = math.atan2(float(fwd[1]), float(fwd[0]))
    cy, sy = math.cos(-yaw0), math.sin(-yaw0)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    origin = pos[0, PELVIS].copy()
    pos[:, :, 0] -= origin[0]
    pos[:, :, 1] -= origin[1]
    pos = pos @ Rz.T
    q_yaw = np.array([math.cos(-yaw0 / 2.0), 0.0, 0.0, math.sin(-yaw0 / 2.0)])
    quat = _qmul(np.broadcast_to(q_yaw, quat.shape[:-1] + (4,)), quat)
    quat /= np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-12)
    out["body_pos_w"] = pos.astype(np.float32)
    out["body_quat_w"] = quat.astype(np.float32)
    for k in ("body_lin_vel_w", "body_ang_vel_w"):
        out[k] = (np.asarray(out[k], dtype=np.float64) @ Rz.T).astype(np.float32)
    return out


def expand_paths(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.npz"), recursive=True))
        else:
            out += sorted(glob.glob(p, recursive=True)) or [p]
    return out


def scan_file(path: str, **kw) -> dict:
    data = load_clip(path)
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    z = np.asarray(data["body_pos_w"], dtype=float)[:, PELVIS, 2]
    segs = find_segments(data, **kw)
    return dict(path=path, fps=fps, T=len(z), dur=len(z) / fps,
                z_min=float(z.min()), z_max=float(z.max()),
                z_median=float(np.median(z)), segments=segs)


def fmt_report(rep: dict) -> str:
    warn = ""
    if abs(rep["z_median"] - 0.79) > 0.25:
        warn = "  [WARN median pelvis z far from flat-standing 0.79 -> terrain clip? heights are terrain-offset]"
    lines = [f"{rep['path']}\n  T={rep['T']} fps={rep['fps']:.0f} dur={rep['dur']:.1f}s "
             f"pelvis z min/med/max = {rep['z_min']:.2f}/{rep['z_median']:.2f}/{rep['z_max']:.2f}{warn}"]
    ups = [s for s in rep["segments"] if s["kind"] == "up"]
    downs = [s for s in rep["segments"] if s["kind"] == "down"]
    lines.append(f"  get-up candidates: {len(ups)}   fall-down segments: {len(downs)}")
    for s in rep["segments"]:
        lines.append(f"    [{s['kind']}] {s['i0']/rep['fps']:.2f}s..{s['i1']/rep['fps']:.2f}s "
                     f"({(s['i1']-s['i0'])/rep['fps']:.1f}s) down-class={s['down_class']} "
                     f"z_min={s['z_min']:.2f}")
    return "\n".join(lines)


def class_slug(label: str) -> str:
    """Filesystem-safe down-class label (sit/kneel -> sit-kneel)."""
    return label.replace('/', '-')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scan", "auto"):
        sp = sub.add_parser(name)
        sp.add_argument("paths", nargs="+")
        sp.add_argument("--z-low", type=float, default=0.35)
        sp.add_argument("--z-stand", type=float, default=0.65)
        if name == "auto":
            sp.add_argument("--out", required=True)
            sp.add_argument("--max-per-clip", type=int, default=1)
            sp.add_argument("--kinds", default="up", choices=("up", "down", "both"))
    sp = sub.add_parser("extract")
    sp.add_argument("clip")
    sp.add_argument("--t0", type=float, required=True)
    sp.add_argument("--t1", type=float, required=True)
    sp.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "extract":
        data = load_clip(args.clip)
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        i0, i1 = int(round(args.t0 * fps)), int(round(args.t1 * fps))
        out = extract_segment(data, i0, i1)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez(args.out, **out)
        print(f"wrote {args.out}: frames {i0}..{i1} ({(i1-i0)/fps:.2f}s @ {fps:.0f}fps)")
        return 0

    kw = dict(z_low=args.z_low, z_stand=args.z_stand)
    reps = []
    for p in expand_paths(args.paths):
        try:
            reps.append(scan_file(p, **kw))
        except Exception as e:  # keep scanning the rest of the dataset
            print(f"[skip] {p}: {type(e).__name__}: {e}", file=sys.stderr)
    for rep in reps:
        print(fmt_report(rep))
    n_up = sum(1 for r in reps for s in r["segments"] if s["kind"] == "up")
    print(f"\nTOTAL: {len(reps)} clips scanned, {n_up} get-up candidates")

    if args.cmd == "auto":
        os.makedirs(args.out, exist_ok=True)
        kinds = ("up", "down") if args.kinds == "both" else (args.kinds,)
        n_written = 0
        for rep in reps:
            data = None
            taken = 0
            for s in rep["segments"]:
                if s["kind"] not in kinds or taken >= args.max_per_clip:
                    continue
                if data is None:
                    data = load_clip(rep["path"])
                try:
                    out = extract_segment(data, s["i0"], s["i1"])
                    stem = os.path.splitext(os.path.basename(rep["path"]))[0]
                    name = (f"{stem}__{s['kind']}_{s['i0']/rep['fps']:.1f}-"
                            f"{s['i1']/rep['fps']:.1f}s_{class_slug(s['down_class'])}.npz")
                    np.savez(os.path.join(args.out, name), **out)
                except Exception as e:  # keep extracting the rest of the pool
                    print(f"[skip] {rep['path']} segment {s['i0']}..{s['i1']}: "
                          f"{type(e).__name__}: {e}", file=sys.stderr)
                    continue
                print(f"  wrote {name}")
                taken += 1
                n_written += 1
        print(f"extracted {n_written} clips -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
