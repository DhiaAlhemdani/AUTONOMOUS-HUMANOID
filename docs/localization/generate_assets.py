#!/usr/bin/env python3
"""SUPERSEDED — the figures in resources/ are now checked-in artwork.

The nine images were replaced by supplied versions (same data, same
provenance); this script is retained only as the record of how the
earlier renders were produced. Running it would overwrite the artwork,
so main() refuses unless --force is passed.

Run from the repository root:
    python3 docs/localization/generate_assets.py --force
Requires: matplotlib, pillow, numpy.
"""
from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch
from PIL import Image

OUT = Path(__file__).resolve().parent / "resources"

# ---------------------------------------------------------------- design system
PRIMARY = "#2563EB"   # main data
ACCENT = "#F59E0B"    # highlight / secondary data
SUCCESS = "#10B981"   # positive / "after"
DANGER = "#EF4444"    # limits / "before" / forbidden
SLATE = "#0F172A"     # headings
TEXT = "#334155"      # body
MUTED = "#64748B"     # captions, notes
GRID = "#E2E8F0"      # gridlines, edges
TRACK = "#EEF2F7"     # background tracks
ZONE = "#FEF2F2"      # forbidden-zone fill

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": SLATE,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.9,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

STROKE = [pe.withStroke(linewidth=2.6, foreground="white")]


def _frame(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)


def _title(ax, title, subtitle=None):
    # Uniform 22 pt title offset on every figure so side-by-side panel
    # titles land on the same baseline whether or not a subtitle exists.
    ax.set_title(title, loc="left", pad=22)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 7), textcoords="offset points", fontsize=8.5,
                    color=MUTED, ha="left", va="bottom")


def _source(ax, text):
    # Anchored to the axes' left edge so the note lines up with the title
    # above instead of drifting to a different figure margin.
    ax.annotate(text, xy=(0, 0), xycoords="axes fraction",
                xytext=(0, -34), textcoords="offset points",
                fontsize=7.5, color=MUTED, ha="left", va="top")


def _chip(ax, x, y, text, color=SLATE, ha="left"):
    ax.text(x, y, text, fontsize=8, fontweight="bold", color=color, va="center",
            ha=ha, path_effects=STROKE)


def _save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------- figures
def fusion_coverage():
    """12 s tethered capture: stream spans vs validate_coverage rules."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 6.2),
                                   height_ratios=[2, 1.15],
                                   gridspec_kw={"hspace": 0.62})
    duration = 12.0
    streams = [
        ("tf", 100, 0.00, 12.00, 1200, 0.010, 0.050, PRIMARY),
        ("imu", 100, 0.00, 12.00, 1200, 0.010, 0.050, SUCCESS),
        ("icp", 10, 0.30, 11.90, 119, 1.000, 1.000, ACCENT),
        ("truth", 100, 0.00, 12.00, 1200, 0.010, 0.050, DANGER),
    ]
    ax1.add_patch(FancyBboxPatch((0, -0.5), duration, 4.0,
                                 boxstyle="round,pad=0.02,rounding_size=0.15",
                                 fc="#FBFCFE", ec=GRID, lw=0.8, zorder=0))
    for i, (name, hz, first, last, count, start_lim, tail_lim, color) in enumerate(streams):
        y = len(streams) - 1 - i
        ax1.add_patch(plt.Rectangle((0, y - 0.24), start_lim, 0.48,
                                    fc=ZONE, ec="none", zorder=1))
        ax1.add_patch(plt.Rectangle((duration - tail_lim, y - 0.24), tail_lim, 0.48,
                                    fc=ZONE, ec="none", zorder=1))
        ax1.barh(y, last - first, left=first, height=0.40, color=color,
                 zorder=3, alpha=0.95)
        _chip(ax1, last - 0.15, y, f"{count} samples", ha="right")
        ax1.text(-0.25, y, f"{name} · {hz} Hz", fontsize=9, fontweight="bold",
                 color=SLATE, ha="right", va="center")
    ax1.set_xlim(-1.6, duration + 0.3)
    ax1.set_ylim(-0.6, len(streams) - 0.35)
    ax1.set_yticks([])
    ax1.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax1.set_xlabel("simulation time (s)", fontsize=8.5, color=MUTED)
    _title(ax1, "Tethered fusion capture — observed spans vs coverage rules",
           "12 s window · red zones are forbidden start/tail zones")
    _frame(ax1)
    ax1.text(0.12, -0.42, "forbidden start zone", fontsize=7,
             color=DANGER, ha="left")
    ax1.text(duration - 0.12, -0.42, "forbidden tail zone", fontsize=7,
             color=DANGER, ha="right")

    gaps = [("tf", 0.020, 0.030, PRIMARY), ("imu", 0.020, 0.030, SUCCESS),
            ("icp", 0.400, 1.000, ACCENT), ("truth", 0.020, 0.030, DANGER)]
    import numpy as np
    x = np.arange(len(gaps))
    ax2.bar(x, [g[2] for g in gaps], 0.62, color=TRACK, zorder=2,
            label="rule limit")
    ax2.bar(x, [g[1] for g in gaps], 0.34, color=[g[3] for g in gaps],
            zorder=3, label="observed max gap")
    for i, g in enumerate(gaps):
        ax2.text(i, g[1] * 1.12, f"{g[1]*1000:.0f} ms", ha="center",
                 fontsize=8, fontweight="bold", color=SLATE, zorder=4)
    ax2.set_yscale("log")
    ax2.set_ylim(0.008, 3.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in gaps], fontweight="bold", color=SLATE)
    ax2.set_ylabel("seconds", fontsize=8.5, color=MUTED)
    _title(ax2, "Maximum inter-sample gap", "log scale · track = rule limit")
    _frame(ax2)
    ax2.legend(loc="upper left", ncol=2)
    ax2.annotate("CI: one 20 ms drop (1199/1200) still passes",
                 xy=(0.0, 0.021), xytext=(1.85, 1.5), fontsize=7.5,
                 color=MUTED, va="bottom",
                 arrowprops=dict(arrowstyle="-", lw=0.8, color=MUTED))
    _source(ax2, "Source: recorded laptop capture · tests/test_mapping_integration.py "
                 "· fusion_recording.validate_coverage")
    _save(fig, "fusion-coverage.png")


def icp_tolerances():
    """The three ICP coverage rules as a bullet chart: track = limit."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    rules = ["first sample arrives by", "max stamp gap", "tail slack (end − last)"]
    observed = [0.3, 0.4, 0.1]
    x = np.arange(len(rules))
    ax.bar(x, 1.0, 0.66, color=TRACK, zorder=2)
    ax.bar(x, observed, 0.36, color=[PRIMARY, ACCENT, SUCCESS], zorder=3)
    for i, v in enumerate(observed):
        ax.text(i, v + 0.045, f"{v:.1f} s", ha="center", fontsize=10,
                fontweight="bold", color=SLATE, zorder=4)
        ax.text(i, 0.94, "limit 1.0 s", ha="center", fontsize=7.5,
                color=MUTED, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(rules, fontsize=9, color=SLATE)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("seconds", fontsize=8.5, color=MUTED)
    _title(ax, "ICP coverage rules vs observed pipeline warmup",
           "all three rules widened to 1 s (2.5–3× observed) · non-ICP streams keep 10/30/50 ms")
    _frame(ax)
    _source(ax, "Source: four CI runs (2026-12-11) + laptop · "
                 "fusion_recording.validate_coverage")
    _save(fig, "icp-tolerances.png")


def rtf_band():
    """Real-time factor bands recorded in docs/mars-g1-glim-current-image.md."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    bands = [
        ("Full stack — CPU physics + GPU GLIM\n(the recorded working configuration)",
         0.65, 0.12, PRIMARY, "0.65 – 0.77"),
        ("Earlier state-sync runs (different conditions)",
         0.83, 0.02, MUTED, "0.83 – 0.85"),
    ]
    for i, (label, start, width, color, val) in enumerate(bands):
        y = 1 - i
        ax.barh(y, 1.0, left=0, height=0.44, color=TRACK, zorder=1)
        ax.barh(y, width, left=start, height=0.44, color=color, zorder=2)
        ax.text(start + width + 0.02, y, val, va="center", fontsize=9.5,
                fontweight="bold", color=SLATE, zorder=3, path_effects=STROKE)
        ax.text(0.012, y + 0.33, label, fontsize=8.5, va="bottom", color=TEXT)
    ax.axvline(1.0, color=DANGER, ls="--", lw=1.1, zorder=4)
    ax.text(0.995, 1.72, "1.00 = real-time", color=DANGER, fontsize=8,
            ha="right", fontweight="bold")
    ax.set_xlim(0, 1.14)
    ax.set_ylim(-0.55, 1.95)
    ax.set_yticks([])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("real-time factor (simulated s / wall s)", fontsize=8.5, color=MUTED)
    _title(ax, "Recorded real-time factor")
    _frame(ax)
    ax.grid(axis="y", visible=False)
    _source(ax, "Source: docs/mars-g1-glim-current-image.md · observations, "
                 "not a controlled benchmark")
    _save(fig, "rtf-band.png")


def submap_keyframes():
    """GLIM.md finding: 917 input frames -> 1 keyframe under the old profile."""
    import numpy as np
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.7),
                                   gridspec_kw={"wspace": 0.30})
    ax1.bar([0, 1], [917, 1], 0.55, color=[TRACK, TRACK], zorder=2)
    ax1.bar([0], [917], 0.34, color=PRIMARY, zorder=3)
    ax1.bar([1], [1], 0.34, color=DANGER, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(0.7, 3000)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["input frames\n(marginalized)", "keyframes\nformed"],
                        color=SLATE, fontsize=8.5)
    ax1.text(0, 917 * 1.25, "917", ha="center", fontsize=11,
             fontweight="bold", color=SLATE)
    ax1.text(1, 1.35, "1", ha="center", fontsize=11, fontweight="bold", color=DANGER)
    ax1.annotate("no submap ever formed\n(needed 15 keyframes)",
                 xy=(1, 1.05), xytext=(0.32, 60), fontsize=8, color=DANGER,
                 arrowprops=dict(arrowstyle="-|>", lw=0.9, color=DANGER,
                                 shrinkA=2, shrinkB=4))
    ax1.set_ylabel("count (log)", fontsize=8.5, color=MUTED)
    _title(ax1, "Old GPU profile on RTX 2060")
    _frame(ax1)

    ax2.bar([0, 1], [15, 3], 0.55, color=TRACK, zorder=2)
    ax2.bar([0], [15], 0.34, color=MUTED, zorder=3)
    ax2.bar([1], [3], 0.34, color=SUCCESS, zorder=3)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["old threshold", "new threshold"], color=SLATE, fontsize=8.5)
    ax2.set_ylim(0, 18.5)
    ax2.text(0, 15.5, "15", ha="center", fontsize=11, fontweight="bold", color=SLATE)
    ax2.text(1, 3.5, "3", ha="center", fontsize=11, fontweight="bold", color=SLATE)
    _title(ax2, "Keyframes required per submap",
           "new profile adds 0.15 m / 0.25 rad gates + >500 points")
    _frame(ax2)
    _source(ax1, "Source: localization/GLIM.md · RTX 2060 GPU run")
    _save(fig, "submap-keyframes.png")


def motion_probe():
    """GLIM.md motion probe: commanded speed vs distance actually covered."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    cmds = ["0.25 m/s command", "0.40 m/s command"]
    dist = [0.52, 3.80]
    x = np.arange(2)
    ax.bar(x, dist, 0.5, color=[ACCENT, PRIMARY], zorder=3)
    for i, v in enumerate(dist):
        ax.text(i, v + 0.09, f"{v:.2f} m", ha="center", fontsize=11,
                fontweight="bold", color=SLATE)
        if v >= 1.0:
            ax.text(i, v / 2, f"avg {v / 20:.3f} m/s\nover 20 sim s", ha="center",
                    fontsize=8.5, color="white", fontweight="bold", zorder=4)
        else:
            ax.text(i, v + 0.42, f"avg {v / 20:.3f} m/s over 20 sim s", ha="center",
                    fontsize=8, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels(cmds, fontsize=9.5, color=SLATE, fontweight="bold")
    ax.set_ylim(0, 4.6)
    ax.set_ylabel("metres", fontsize=8.5, color=MUTED)
    _title(ax, "Distance covered in 20 simulated seconds",
           "why a 15-keyframe submap could never trigger: too little displacement")
    _frame(ax)
    _source(ax, "Source: localization/GLIM.md · ROS-free motion probe, pinned model")
    _save(fig, "motion-probe.png")


def anchor_invariant():
    """F o spawn == map->odom, drawn with the test's exact sample values."""
    yaw_map = math.degrees(2 * math.atan2(0.4358898943540673, 0.9))   # 51.685 deg
    yaw_f = yaw_map - 90.0                                            # -38.315 deg
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.set_aspect("equal")
    ax.set_xlim(-1.8, 8.4)
    ax.set_ylim(-4.6, 3.8)
    ax.set_facecolor("#FCFDFE")

    def frame(x, y, yaw_deg, color, label, ls="-", lw=2.0, label_xy=None):
        r = math.radians(yaw_deg)
        ax.annotate("", xy=(x + 1.6 * math.cos(r), y + 1.6 * math.sin(r)),
                    xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                    linestyle=ls, mutation_scale=14))
        ax.annotate("", xy=(x - 1.05 * math.sin(r), y + 1.05 * math.cos(r)),
                    xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw * 0.65,
                                    linestyle=ls, alpha=0.75, mutation_scale=11))
        ax.plot(x, y, "o", color=color, ms=5.5, zorder=5,
                markeredgecolor="white", markeredgewidth=1.2)
        lx, ly = label_xy if label_xy else (x + 0.28, y + 0.34)
        ax.text(lx, ly, label, fontsize=8.5, color=color, fontweight="bold",
                path_effects=STROKE, zorder=6)

    # odom anchor
    ax.annotate("", xy=(1.45, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.5,
                                mutation_scale=13))
    ax.annotate("", xy=(0, 1.0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0,
                                alpha=0.7, mutation_scale=10))
    ax.text(-0.1, -1.15, "odom (GLIM anchor,\nidentity at start)", fontsize=8,
            color=SLATE, path_effects=STROKE)

    frame(0, 0, 90, SUCCESS, "spawn = first GT pose\n(yaw 90°, z 0.62 m)",
          label_xy=(0.3, 0.5))
    frame(2.3, -0.9, yaw_f, ACCENT, "F = map→odom ∘ spawn⁻¹\n(yaw −38.3°)",
          ls="--", label_xy=(2.5, -0.55))
    frame(5, -2, yaw_map, PRIMARY,
          f"F ∘ spawn  ==  map→odom\n(yaw {yaw_map:.1f}°, (5, −2, 0.1))",
          label_xy=(5.3, -1.75))

    ax.plot([0, 5], [0, -2], ":", color=MUTED, lw=1.1, zorder=1)
    ax.text(3.35, -1.9, "compose", fontsize=8, color=MUTED, rotation=-21,
            path_effects=STROKE)
    ax.text(-1.7, 3.35,
            "contract test: test_spawn_anchor_lands_robot_on_odom_anchor\n"
            "exact to 1e-9 with the sample pose shown",
            fontsize=8.5, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID, lw=0.9))
    _title(ax, "Spawn-anchor invariant — the GT relay lands the robot on GLIM's map")
    ax.set_xlabel("x (m), top-down", fontsize=8.5, color=MUTED)
    ax.set_ylabel("y (m)", fontsize=8.5, color=MUTED)
    _frame(ax)
    _source(ax, "Source: tests/test_gt_display_anchor.py")
    _save(fig, "anchor-invariant.png")


# ----------------------------------------------------------------------- gifs
def _save_gif(frames, path, duration_ms=60):
    # One shared palette for every frame: per-frame adaptive palettes make
    # colours flicker as the image content moves.
    base = frames[len(frames) // 2].convert("P", palette=Image.ADAPTIVE, colors=128)
    quantized = [f.quantize(palette=base) for f in frames]
    quantized[0].save(path, save_all=True, append_images=quantized[1:],
                      duration=duration_ms, loop=0, optimize=True)


def _frame_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def map_sync_gif():
    """Schematic: markers riding the estimate (5 Hz, stale) vs the GT anchor."""
    import numpy as np
    t = np.linspace(0, 1, 60)

    def path(u):
        return 6.0 * u, 1.6 * np.sin(2.2 * np.pi * u)

    frames = []
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), sharey=True)
    for k in range(60):
        u = t[k]
        for ax, (title, stale) in zip(
            axes,
            [("before — markers ride the estimate\n(5 Hz snapshots, up to 200 ms stale)",
              True),
             ("after — gt_display_anchor\n(100 Hz, glued to MuJoCo)", False)],
        ):
            ax.clear()
            xs, ys = path(np.linspace(0, max(u, 1e-3), 200))
            ax.plot(xs, ys, color=GRID, lw=1.4, zorder=1)
            u_draw = (math.floor(u * 5) / 5.0) if stale else u   # 5 Hz step vs smooth
            u_draw = max(u_draw - (0.06 if stale else 0.0), 0)   # staleness lag
            x, y = path(u_draw)
            ax.plot(x, y, "o", color=DANGER if stale else SUCCESS, ms=10,
                    zorder=5, markeredgecolor="white", markeredgewidth=1.4)
            x2, y2 = path(min(u_draw + 0.01, 1.0))
            ax.annotate("", xy=(x2, y2), xytext=(x, y),
                        arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.4,
                                        mutation_scale=12))
            ax.set_xlim(-0.4, 6.4)
            ax.set_ylim(-2.4, 2.4)
            ax.set_aspect("equal")
            _title(ax, title)
            _frame(ax)
            ax.set_xlabel("x (m)", fontsize=8, color=MUTED)
        axes[0].set_ylabel("y (m)", fontsize=8, color=MUTED)
        _source(axes[0], "Schematic — display pipeline timing, not captured footage")
        fig.tight_layout()
        frames.append(_frame_png(fig))
    plt.close(fig)
    _save_gif(frames, OUT / "map-sync.gif", duration_ms=70)


def map_growth_gif():
    """Schematic: per-frame scans appear instantly, the throttled map catches up."""
    import numpy as np
    rng = np.random.default_rng(7)
    terrain = rng.uniform([-1, -3], [11, 3], size=(420, 2))
    frames = []
    fig, ax = plt.subplots(figsize=(7.8, 3.5))
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([], [], marker="o", ls="", color=ACCENT, ms=6,
               label="/glim_ros/map (throttled 10 s)"),
        Line2D([], [], marker="o", ls="", color=PRIMARY, ms=6, alpha=0.55,
               label="/glim_ros/aligned_points (instant, 30 s decay)"),
        Line2D([], [], marker="s", ls="", color=SUCCESS, ms=8,
               label="robot (G1)"),
    ]
    for k in range(60):
        u = k / 59.0
        robot_x = 10.5 * u
        ax.clear()
        revealed = terrain[terrain[:, 0] <= robot_x]
        if u > 0.05:
            ax.scatter(revealed[:, 0], revealed[:, 1], s=7, c=ACCENT, alpha=0.95,
                       zorder=3)
        for age in range(4):
            u_scan = u - age * 0.045
            if u_scan < 0:
                continue
            sx = 10.5 * u_scan
            band = terrain[np.abs(terrain[:, 0] - sx) < 0.45]
            ax.scatter(band[:, 0] + rng.normal(0, 0.05, len(band)),
                       band[:, 1] + rng.normal(0, 0.05, len(band)),
                       s=8, c=PRIMARY, alpha=0.55 * (1 - age / 4.5), zorder=4)
        ax.plot([robot_x], [0], "s", color=SUCCESS, ms=11, zorder=6,
                markeredgecolor="white", markeredgewidth=1.3)
        ax.set_xlim(-0.5, 11.5)
        ax.set_ylim(-3.4, 3.4)
        _title(ax, "Map growth in step with motion",
               "schematic — generated illustration, not captured footage")
        _frame(ax)
        ax.set_xlabel("x (m), top-down", fontsize=8, color=MUTED)
        ax.legend(handles=legend_handles, fontsize=8, loc="upper right",
                  framealpha=0.92)
        fig.tight_layout()
        frames.append(_frame_png(fig))
    plt.close(fig)
    _save_gif(frames, OUT / "map-growth.gif", duration_ms=70)


def main():
    outputs = ["anchor-invariant.png", "fusion-coverage.png",
               "icp-tolerances.png", "motion-probe.png", "rtf-band.png",
               "submap-keyframes.png", "map-growth.gif", "map-sync.gif"]
    existing = [n for n in outputs if (OUT / n).exists()]
    if existing and "--force" not in sys.argv:
        print("Refusing to overwrite the checked-in figures in "
              f"{OUT} ({len(existing)} files).")
        print("They are supplied artwork; pass --force to regenerate anyway.")
        return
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
        if p.suffix in (".png", ".gif") and p.name[0].isdigit() is False:
            print(f"{p.name}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
