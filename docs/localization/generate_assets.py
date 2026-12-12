#!/usr/bin/env python3
"""Regenerate the localization-phase figures used by docs/localization/localization-phase.md.

Provenance of each figure (also stated in the doc's captions):

* recorded numbers - results committed to this repository:
    - fusion coverage / ICP tolerances: tests/test_mapping_integration.py,
      src/g1_sim/g1_sim/fusion_recording.py (validate_coverage)
    - RTF band: docs/mars-g1-glim-current-image.md
    - submap keyframes / motion probe: localization/GLIM.md
    - anchor invariant: tests/test_gt_display_anchor.py
* schematic - illustrative animation only, NOT captured footage.

Run from the repository root:
    python3 docs/localization/generate_assets.py
Requires: matplotlib, pillow, numpy.
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent / "resources"
BLUE, ORANGE, GREEN, RED, GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f"
DARK = "#222222"


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=11, fontweight="bold", color=DARK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def fusion_coverage():
    """12 s tethered capture: stream spans vs validate_coverage rules."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.2), height_ratios=[2, 1.1],
                                   gridspec_kw={"hspace": 0.55})
    duration = 12.0
    streams = [
        # label, first, last, count, start_limit, tail_limit, color
        ("tf    100 Hz", 0.00, 12.00, 1200, 0.010, 0.050, BLUE),
        ("imu   100 Hz", 0.00, 12.00, 1200, 0.010, 0.050, GREEN),
        ("icp    10 Hz", 0.30, 11.90, 119, 1.000, 1.000, ORANGE),
        ("truth 100 Hz", 0.00, 12.00, 1200, 0.010, 0.050, RED),
    ]
    for i, (label, first, last, count, start_lim, tail_lim, color) in enumerate(streams):
        y = len(streams) - 1 - i
        ax1.barh(y, last - first, left=first, height=0.5, color=color, alpha=0.85)
        ax1.text(first + 0.05, y + 0.42, f"{count} samples", fontsize=7.5, color=DARK)
        # forbidden zones (rules)
        ax1.add_patch(plt.Rectangle((0, y - 0.25), start_lim, 0.5, color=RED, alpha=0.18))
        ax1.add_patch(plt.Rectangle((duration - tail_lim, y - 0.25), tail_lim, 0.5,
                                    color=RED, alpha=0.18))
    ax1.set_yticks(range(len(streams)))
    ax1.set_yticklabels([s[0] for s in reversed(streams)], fontsize=8.5, family="monospace")
    ax1.set_xlim(-0.3, duration + 0.3)
    ax1.set_ylim(-0.6, len(streams) - 0.2)
    ax1.set_xlabel("simulation time (s)", fontsize=9)
    ax1.set_title("Tethered fusion capture, 12 s window: observed spans vs coverage rules",
                  fontsize=11, fontweight="bold")
    ax1.grid(alpha=0.25, linewidth=0.6)
    ax1.text(0.15, -0.45, "red = forbidden start zone", fontsize=7, color=RED)
    ax1.text(duration - 1.5, -0.45, "red = forbidden tail zone", fontsize=7, color=RED)

    gaps = [("tf", 0.020, 0.030), ("imu", 0.020, 0.030),
            ("icp", 0.400, 1.000), ("truth", 0.020, 0.030)]
    x = np.arange(len(gaps))
    ax2.bar(x - 0.18, [g[1] for g in gaps], 0.36, label="observed max gap",
            color=[BLUE, GREEN, ORANGE, RED], alpha=0.85)
    ax2.bar(x + 0.18, [g[2] for g in gaps], 0.36, label="rule limit", color=GRAY, alpha=0.45)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in gaps], fontsize=8.5, family="monospace")
    _style(ax2, "Maximum inter-sample gap (log scale)", ylabel="seconds")
    ax2.legend(fontsize=7.5, loc="lower right", framealpha=0.9)
    ax2.annotate("CI: one 20 ms drop\n(1199/1200) still passes",
                 xy=(0.0, 0.02), xytext=(1.35, 0.012), fontsize=7, color=DARK,
                 arrowprops=dict(arrowstyle="->", lw=0.7, color=GRAY))
    fig.savefig(OUT / "fusion-coverage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def icp_tolerances():
    """The three ICP coverage rules: 1 s limits set from observed warmup."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    rules = ["first sample\narrives by", "max stamp gap\nbetween samples", "tail slack\n(end - last)"]
    observed = [0.3, 0.4, 0.1]
    limits = [1.0, 1.0, 1.0]
    x = np.arange(len(rules))
    ax.bar(x - 0.18, limits, 0.36, label="rule limit (1.0 s)", color=GRAY, alpha=0.5)
    ax.bar(x + 0.18, observed, 0.36, label="observed (4 CI runs + laptop)",
           color=ORANGE, alpha=0.9)
    for i, v in enumerate(observed):
        ax.text(i + 0.18, v + 0.03, f"{v:.1f} s", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rules, fontsize=8.5)
    ax.set_ylim(0, 1.25)
    _style(ax, "ICP coverage rules: 1 s tolerances vs observed pipeline warmup",
           ylabel="seconds")
    ax.legend(fontsize=8, loc="upper left")
    ax.text(0.02, -0.28,
            "Non-ICP streams keep strict rules: start <= 10 ms, gap <= 30 ms, tail <= 50 ms.\n"
            "ICP runs through rtabmap: warmup delays the first sample (~0.3 s) and leaves\n"
            "~0.4 s stamp gaps; all three ICP rules were widened to 1 s (2.5-3x observed).",
            transform=ax.transAxes, fontsize=7.5, color=DARK, va="top")
    fig.savefig(OUT / "icp-tolerances.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def rtf_band():
    """Real-time factor bands recorded in docs/mars-g1-glim-current-image.md."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    bands = [
        ("Full stack, CPU physics + GPU GLIM\n(the recorded working configuration)",
         0.65, 0.12, BLUE),
        ("Earlier state-sync runs (different conditions)",
         0.83, 0.02, GRAY),
    ]
    for i, (label, start, width, color) in enumerate(bands):
        y = 1 - i
        ax.barh(y, width, left=start, height=0.45, color=color, alpha=0.85)
        ax.text(start + width + 0.015, y, f"{start:.2f}\u2013{start + width:.2f}",
                va="center", fontsize=9, fontweight="bold")
        ax.text(0.01, y + 0.34, label, fontsize=8, va="bottom")
    ax.axvline(1.0, color=RED, linestyle="--", linewidth=1)
    ax.text(1.0, 1.75, "1.00 = real-time", color=RED, fontsize=8, ha="right")
    ax.set_xlim(0, 1.12)
    ax.set_ylim(-0.6, 1.9)
    ax.set_yticks([])
    _style(ax, "Recorded real-time factor (simulated s / wall s)", xlabel="RTF")
    fig.savefig(OUT / "rtf-band.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def submap_keyframes():
    """GLIM.md finding: 917 input frames -> 1 keyframe under the old profile."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"wspace": 0.35})
    ax1.bar(["input frames\n(marginalized)", "keyframes\nformed"], [917, 1],
            color=[BLUE, RED], alpha=0.85)
    ax1.set_yscale("log")
    for i, v in enumerate([917, 1]):
        ax1.text(i, v * 1.15, str(v), ha="center", fontsize=10, fontweight="bold")
    _style(ax1, "Old GPU profile on RTX 2060", ylabel="count (log)")
    ax1.annotate("no submap ever formed\n(needed 15 keyframes)",
                 xy=(1, 1), xytext=(0.35, 40), fontsize=8, color=RED,
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=RED))
    ax2.bar(["old threshold", "new threshold"], [15, 3], color=[GRAY, GREEN], alpha=0.85)
    for i, v in enumerate([15, 3]):
        ax2.text(i, v + 0.4, str(v), ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 18)
    _style(ax2, "Keyframes per submap", ylabel="keyframes")
    ax2.text(0.5, -0.32, "new profile also adds 0.15 m / 0.25 rad gates\n"
             "and >500 points after the first keyframe",
             transform=ax2.transAxes, ha="center", fontsize=7.5)
    fig.savefig(OUT / "submap-keyframes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def motion_probe():
    """GLIM.md motion probe: commanded speed vs distance actually covered."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cmds = ["0.25 m/s command", "0.40 m/s command"]
    dist = [0.52, 3.80]
    x = np.arange(2)
    ax.bar(x, dist, 0.5, color=[ORANGE, BLUE], alpha=0.85)
    for i, v in enumerate(dist):
        ax.text(i, v + 0.08, f"{v:.2f} m", ha="center", fontsize=10, fontweight="bold")
        if v >= 1.0:
            ax.text(i, v / 2, f"avg {v / 20:.3f} m/s\nover 20 sim s", ha="center",
                    fontsize=8, color="white", fontweight="bold")
        else:
            ax.text(i, v + 0.35, f"avg {v / 20:.3f} m/s over 20 sim s", ha="center",
                    fontsize=7.5, color=DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(cmds, fontsize=9)
    ax.set_ylim(0, 4.5)
    _style(ax, "ROS-free motion probe: distance covered in 20 simulated seconds",
           ylabel="metres")
    ax.text(0.0, -0.30, "Why a 15-keyframe submap could never trigger: too little "
            "displacement per keyframe window.", transform=ax.transAxes, fontsize=7.5)
    fig.savefig(OUT / "motion-probe.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def anchor_invariant():
    """F o spawn == map->odom, drawn with the test's exact sample values."""
    yaw_map = math.degrees(2 * math.atan2(0.4358898943540673, 0.9))   # 51.685 deg
    yaw_f = yaw_map - 90.0                                            # -38.315 deg
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 8.0)
    ax.set_ylim(-4.5, 3.5)

    def frame(x, y, yaw_deg, color, label, lw=2.2, ls="-", origin_label=None):
        r = math.radians(yaw_deg)
        ax.annotate("", xy=(x + 1.6 * math.cos(r), y + 1.6 * math.sin(r)),
                    xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls))
        ax.annotate("", xy=(x - 1.1 * math.sin(r), y + 1.1 * math.cos(r)),
                    xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw * 0.7,
                                    linestyle=ls, alpha=0.7))
        ax.plot(x, y, "o", color=color, ms=5)
        ax.text(x + 0.25, y + 0.3, label, fontsize=8.5, color=color, fontweight="bold")
        if origin_label:
            ax.text(x - 0.1, y - 0.55, origin_label, fontsize=7.5, color=color)

    # odom anchor at identity
    ax.annotate("", xy=(1.4, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.6))
    ax.annotate("", xy=(0, 1.0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.1, alpha=0.7))
    ax.text(-0.3, -1.7, "odom (GLIM anchor,\nidentity at start)", fontsize=8, color=DARK)

    frame(0, 0, 90, GREEN, "spawn = first GT pose\n(yaw 90\u00b0, z 0.62 m)")
    # F drawn at an intermediate position for readability (true F starts at spawn).
    frame(2.3, -0.9, yaw_f, ORANGE, "F = map\u2192odom \u2218 spawn\u207b\u00b9\n(yaw \u221238.3\u00b0)",
          ls="--")
    frame(5, -2, yaw_map, BLUE, f"F \u2218 spawn  ==  map\u2192odom\n(yaw {yaw_map:.1f}\u00b0, (5, \u22122, 0.1))")

    ax.plot([0, 5], [0, -2], ":", color=GRAY, lw=1)
    ax.text(3.4, -1.85, "compose", fontsize=8, color=GRAY, rotation=-21)
    ax.text(-1.3, 3.0,
            "test test_spawn_anchor_lands_robot_on_odom_anchor\n"
            "exact to 1e-9 with the sample pose above",
            fontsize=8, color=DARK,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f4f4f4", ec=GRAY, lw=0.6))
    _style(ax, "Spawn-anchor invariant: the GT relay lands the robot on GLIM's map")
    ax.set_xlabel("x (m), top-down")
    ax.set_ylabel("y (m)")
    fig.savefig(OUT / "anchor-invariant.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_gif(frames, path, duration_ms=60):
    # One shared palette for every frame: per-frame adaptive palettes make
    # colours flicker as the image content moves.
    base = frames[len(frames) // 2].convert("P", palette=Image.ADAPTIVE, colors=128)
    quantized = [f.quantize(palette=base) for f in frames]
    quantized[0].save(path, save_all=True, append_images=quantized[1:],
                      duration=duration_ms, loop=0, optimize=True)


def _frame_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def map_sync_gif():
    """Schematic: markers riding the estimate (5 Hz, stale) vs the GT anchor."""
    t = np.linspace(0, 1, 60)

    def path(u):
        return 6.0 * u, 1.6 * np.sin(2.2 * np.pi * u)

    frames = []
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    for k in range(60):
        u = t[k]
        for ax, (title, stale) in zip(
            axes,
            [("before: markers ride the estimate\n(5 Hz snapshots, up to 200 ms stale)", True),
             ("after: gt_display_anchor\n(100 Hz, glued to MuJoCo)", False)],
        ):
            ax.clear()
            xs, ys = path(np.linspace(0, max(u, 1e-3), 200))
            ax.plot(xs, ys, color=GRAY, lw=1, alpha=0.5)
            u_draw = (math.floor(u * 5) / 5.0) if stale else u   # 5 Hz step vs smooth
            u_draw = max(u_draw - (0.06 if stale else 0.0), 0)   # staleness lag
            x, y = path(u_draw)
            ax.plot(x, y, "o", color=RED if stale else GREEN, ms=9, zorder=5)
            # articulated hint: heading tick
            x2, y2 = path(min(u_draw + 0.01, 1.0))
            ax.annotate("", xy=(x2, y2), xytext=(x, y),
                        arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.4))
            ax.set_xlim(-0.4, 6.4)
            ax.set_ylim(-2.4, 2.4)
            ax.set_aspect("equal")
            _style(ax, title)
            ax.set_xlabel("x (m)")
        axes[0].set_ylabel("y (m)")
        fig.suptitle("Schematic \u2014 display pipeline timing, not captured footage",
                     fontsize=9, color=GRAY, y=1.02)
        fig.tight_layout()
        frames.append(_frame_png(fig))
    plt.close(fig)
    _save_gif(frames, OUT / "map-sync.gif", duration_ms=70)


def map_growth_gif():
    """Schematic: per-frame scans appear instantly, the throttled map catches up."""
    rng = np.random.default_rng(7)
    terrain = rng.uniform([-1, -3], [11, 3], size=(420, 2))
    frames = []
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    for k in range(60):
        u = k / 59.0
        robot_x = 10.5 * u
        ax.clear()
        # permanent map layer: revealed at 10 s throttle ticks (3 flashes in the clip)
        revealed = terrain[terrain[:, 0] <= robot_x]
        if u > 0.05:
            ax.scatter(revealed[:, 0], revealed[:, 1], s=6, c=ORANGE, alpha=0.9,
                       label="/glim_ros/map (throttled 10 s)")
        # per-frame aligned scans with decay: points near the robot, fading
        for age in range(4):
            u_scan = u - age * 0.045
            if u_scan < 0:
                continue
            sx = 10.5 * u_scan
            band = terrain[np.abs(terrain[:, 0] - sx) < 0.45]
            ax.scatter(band[:, 0] + rng.normal(0, 0.05, len(band)),
                       band[:, 1] + rng.normal(0, 0.05, len(band)),
                       s=7, c=BLUE, alpha=0.55 * (1 - age / 4.5),
                       label="/glim_ros/aligned_points (instant, 30 s decay)"
                       if age == 0 else None)
        ax.plot([robot_x], [0], "s", color=GREEN, ms=10, zorder=6, label="robot (G1)")
        ax.set_xlim(-0.5, 11.5)
        ax.set_ylim(-3.4, 3.4)
        _style(ax, "Schematic \u2014 map growth in step with motion (not captured footage)")
        ax.set_xlabel("x (m), top-down")
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
        fig.tight_layout()
        frames.append(_frame_png(fig))
    plt.close(fig)
    _save_gif(frames, OUT / "map-growth.gif", duration_ms=70)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fusion_coverage()
    icp_tolerances()
    rtf_band()
    submap_keyframes()
    motion_probe()
    anchor_invariant()
    map_sync_gif()
    map_growth_gif()
    for p in sorted(OUT.iterdir()):
        if p.suffix in (".png", ".gif"):
            print(f"{p.name}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
