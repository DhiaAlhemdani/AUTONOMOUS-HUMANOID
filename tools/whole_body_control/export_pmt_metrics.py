#!/usr/bin/env python3
"""Export five PMT motion metrics from one TensorBoard run, without training.

Run in mjlab-venv. Use --list to see runs, --run gated_scratch_c to select
the most recently written matching run, or --root /path/to/a/run.
For future runs pass --agent.logger tensorboard to mjlab_train_vision.py.
"""
import argparse
import csv
import math
from datetime import datetime, timezone
from pathlib import Path

METRICS = ("error_anchor_pos", "sampling_entropy", "error_body_ang_vel",
           "error_joint_vel", "error_anchor_ang_vel")


def read_events(files):
    try:
        from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
        from tensorboard.util.tensor_util import make_ndarray
    except ImportError as exc:
        raise SystemExit(f"{exc}. Activate mjlab-venv and install tensorboard.") from exc

    rows, tags, seen = {}, {}, set()
    for path in sorted(files):
        for event in LegacyEventFileLoader(str(path)).Load():
            for value in event.summary.value:
                tag = value.tag
                seen.add(tag)
                key = tag.rsplit("/", 1)[-1]
                if key not in METRICS:
                    continue
                if value.HasField("simple_value"):
                    number = value.simple_value
                elif value.HasField("tensor"):
                    arr = make_ndarray(value.tensor)
                    if arr.size != 1 or arr.dtype.kind not in "fiu":
                        continue
                    number = float(arr.item())
                else:
                    continue
                if tags.setdefault(key, tag) != tag:
                    raise SystemExit(f"Ambiguous metric {key}: {tags[key]} and {tag}")
                row = rows.setdefault(event.step, {})
                # Resumed runs may write a step twice. Prefer the newer value.
                if key not in row or event.wall_time >= row[key][0]:
                    row[key] = (event.wall_time, number)
    if not rows:
        raise SystemExit("No matching motion metrics. Available tags: " +
                         ", ".join(sorted(seen)[:100]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "PMT/logs/rsl_rl/d4b_vision")
    parser.add_argument("--run", default="", help="Substring of the run directory name")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--last", type=int, default=1000, help="Logged steps, 0 for all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.last < 0:
        parser.error("--last must be nonnegative")
    root = args.root.expanduser()
    runs = {}
    for path in root.rglob("events.out.tfevents.*"):
        if path.is_file() and args.run in path.parent.name:
            runs.setdefault(path.parent, []).append(path)
    if not runs:
        parser.error(f"No TensorBoard files under {root} matching {args.run!r}. "
                     "Try --root ~/PMT/logs/rsl_rl --list. For future training "
                     "use --agent.logger tensorboard.")
    ordered = sorted(runs, key=lambda d: max(p.stat().st_mtime_ns for p in runs[d]),
                     reverse=True)
    if args.list:
        for run in ordered:
            print(run)
        return
    run = ordered[0]
    print("Selected run:", run)
    rows = read_events(runs[run])
    steps = sorted(rows)[-args.last:]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.output or Path(f"pmt_metrics_{stamp}.csv")
    try:
        with out.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run", "step", *METRICS])
            for step in steps:
                row = rows[step]
                writer.writerow([run.name, step, *(
                    row[k][1] if k in row else "" for k in METRICS)])
    except OSError as exc:
        parser.error(str(exc))
    print(f"{len(steps)} logged steps ({steps[0]} to {steps[-1]}) saved to {out.resolve()}")
    for key in METRICS:
        values = [rows[s][key][1] for s in steps if key in rows[s]]
        print(f"{key}: {len(values)} samples, {len(steps)-len(values)} missing, "
              f"{sum(not math.isfinite(v) for v in values)} nonfinite")


if __name__ == "__main__":
    main()
