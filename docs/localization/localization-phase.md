# The Localization Phase

**A documentary record of Layer 0 — the map & localization backbone**

> *How a Mars-walking G1 learned where it is: GLIM full-SLAM, a zero-latency
> ground-truth display, and the validation harness that keeps both honest.*

![Showcase](resources/01_simulation_showcase.png)

**Figure 1 — Showcase.** *Left:* MuJoCo terrain view, G1 under the Holosoma
FastSAC policy. *Right:* RViz with the live GLIM point cloud. Recorded
simulation footage from a laptop run — simulation-only demonstration.

---

**Status: closed.** Merged as
[PR #4](https://github.com/DhiaAlhemdani/AUTONOMOUS-HUMANOID/pull/4) on
2026-12-11 and accepted by the project owner (*"fabulous work — I think
that's it for the localization phase"*). This document is the record: how
the phase is built, what it achieved, and what the measurements actually
say.

> **Scope.** Simulation only — Mars scene, G1 humanoid, Holosoma policy.
> Ground truth is *diagnostic only*: never published into, never consumed
> by SLAM. Nothing here claims absolute map accuracy, loop-closure quality,
> or hardware readiness.

---

## Chapter 1 — The Stage

The project's [roadmap](../roadmap.md) puts a classical SLAM backbone at
Layer 0: *non-negotiable, everything else reads the map.* The selected
candidate was **GLIM** — an open-source 3D range-inertial SLAM system with
LiDAR–IMU odometry, submapping, and global optimization — over the parked
RTAB-Map experiment (see [localization/README.md](../../localization/README.md)).

Three problems defined the phase:

1. **The RViz robot trailed reality.** Robot markers rode GLIM's *estimated*
   chain and were snapshotted at 5 Hz — up to **200 ms stale** — so the
   displayed figure visibly lagged the MuJoCo viewer.
2. **The robot didn't sit on its own map.** Ground truth's origin is the
   MuJoCo ground; odom starts at identity. Without a relay, the robot sank
   through or hovered above the terrain GLIM had built.
3. **Map growth was invisible between publishes.** GLIM's map topic is
   hard-throttled to one publish per 10 s — new terrain appeared only in
   bursts, disconnected from the robot's motion.

![Locomotion and mapping](resources/04_locomotion_and_mapping.gif)

**Figure 2 — The system in motion.** Recorded simulation footage, 2×
playback: MuJoCo terrain view alongside the live RViz point cloud.

---

## Chapter 2 — Architecture & Stack

Everything in this phase runs out of one image, `autonomous-humanoid:glim-gpu`,
built by a single `docker buildx` pass. The core technologies, exactly as
pinned and verified in this phase:

| Layer | Technology | Version / pin | Role here |
|---|---|---|---|
| Physics & scene | MuJoCo | 3.3.7 | Mars terrain + G1 articulation, every tick |
| Robot model | Unitree G1 (Menagerie) | `79a68d43` · 29 DOF | the model the sim and RViz both load |
| Middleware | ROS 2 Jazzy | `ros:jazzy-ros-base` | topics, TF, launch; RViz2 at 60 Hz |
| SLAM engine | GLIM + glim_ros | v1.2.0 `241484f0` / `dc567a1` + map-snapshot patch | GPU feature SLAM, pose graph, the map server |
| Pose graph | GTSAM | 4.3a0 `3ad4b4c3` (`/opt/glim-deps`) | factor-graph backend GLIM links against |
| CUDA kernels | gtsam_points | v1.2.0 `00f9fca5` (arch 75) | GPU registration / ICP kernels |
| Compute stack | CUDA | 12.6.3 | runtime on the RTX 2060 (arch 75) |
| Policy | Holosoma FastSAC | pinned model | locomotion that drives the G1 |
| Diagnostics | RTAB-Map | ICP-diagnostics source only | full-SLAM experiment parked — not in the chain |
| Recording | SQLite (`fusion_recording`) | tethered captures | the source of every recorded number in Chapter 5 |
| Tooling | Python 3.12 · ament_python | `PYTHONPATH=src/g1_sim` | sim glue, launch, tests; CI is the environment authority |

![Architecture](resources/architecture.svg)

**Figure 3 — Data flow.** Sensors feed GLIM; GLIM owns the TF chain; the
display-only bridge joins ground truth to that chain for RViz. The red path
is the phase's cardinal rule: **truth never feeds SLAM.**

### The display pipeline

The new node `g1_sim.gt_display_anchor` never touches estimation. It does
two things, at the simulator's **100 Hz tick**:

1. republishes GLIM's `map → odom` as `map → ground_truth_world`, anchored
   through the **first** ground-truth pose (the spawn); and
2. recomposes `/g1/visual_markers` (articulation relative to the estimated
   tracking frame) with `/g1/ground_truth/tracking_pose` into
   `/g1/visual_markers_gt`, framed and stamped in `ground_truth_world`.

![Spawn-anchor invariant](resources/anchor-invariant.png)

**Figure 4 — The spawn-anchor invariant**, drawn with the exact sample pose
from the contract test *(recorded numbers)*. With `F = map→odom ∘ spawn⁻¹`:

```
F ∘ spawn == map→odom          (exact to 1e-9)
```

At t = 0 the truth equals the spawn, so the robot lands exactly on the odom
anchor the terrain was built with — no jump, no sink. Sample pose used by
the test: `spawn = (0, 0, 0.62) yaw 90°`, `map→odom = (5, −2, 0.1)
yaw 51.685°`.

The companion fix was one line of cadence: the simulator now snapshots
articulation **every tick** instead of every 20th, eliminating the 200 ms
stale swing feet.

![Display latency](resources/map-sync.gif)

**Figure 5 — Display latency, schematic.** *Generated illustration of the
behaviour, not captured footage:* markers riding the estimate (5 Hz,
stale) vs the anchored relay (100 Hz, glued to MuJoCo).

### Components

| Component | Role |
| --- | --- |
| `docker/Dockerfile.glim`, `docker/Dockerfile.glim-gpu` (superseded by `docker/Dockerfile.runtime`, same pins) | Pinned builds: GTSAM `3ad4b4c3`, gtsam_points `00f9fca5`, GLIM `241484f0`, glim_ros `dc567a1`, CUDA 12.6.3, arch 75 |
| `docker/patches/glim_ros2-map-snapshot.patch` | Map publication captures submap frames + poses from the same callback |
| `src/g1_sim/g1_sim/gt_display_anchor.py` | Display-only GT relay, 100 Hz |
| `src/g1_sim/g1_sim/node.py` | Per-tick articulation snapshots |
| `src/g1_sim/launch/glim_slam.launch.py` | Starts the bridge with sim time; wires sensors → GLIM |
| `src/g1_sim/rviz/glim_slam.rviz` | GT marker topic, aligned-points decay, 60 Hz frame rate |
| `src/g1_sim/g1_sim/fusion_recording.py`, `record_fusion.py` | SQLite event container (tf·imu·icp·truth) + coverage rules |
| `src/g1_sim/g1_sim/icp_diagnostics.py` | Bounded ICP-loss observations (never an odometry input) |
| `tools/glim_diagnostics/compare_poses.py` | Passive estimate-vs-truth comparator, 20 ms matching |
| `tests/test_gt_display_anchor.py` | Pose composition, spawn invariant, wiring pins — 12 tests |
| `tests/test_mapping_integration.py` | Tethered fusion pipeline contract, runs in CI's container |

---

## Chapter 3 — The Map Comes Alive

![Mapping progression](resources/03_mapping_progression.png)

**Figure 6 — Point-cloud mapping progression** *(recorded footage; source
timestamps 00:45 → 01:46 → 02:25)*. Early scan rings expand into a
full terrain map while the MuJoCo insets show the corresponding robot
positions. As the source states: recorded views at three timestamps —
**no inferred accuracy or performance metrics.**

Three rates had to cooperate to make this visible in real time:

| Rate | Value | Carries |
| --- | --- | --- |
| LiDAR scans | 10 Hz | instantaneous geometry |
| `/glim_ros/map` publish | 1 per 10 s | the permanent map |
| RViz `/glim_ros/aligned_points` decay | 30 s | the "live" layer |

The per-frame aligned points make new terrain appear the instant the lidar
sees it; the throttled map fades in underneath. The RViz frame rate was
raised 20 → 60 Hz so neither layer stutters.

![Point-cloud mapping](resources/05_point_cloud_mapping.gif)

**Figure 7 — 3D point-cloud mapping in RViz**, recorded simulation footage
at 2× playback: concentric scan rings accumulating into the global cloud.

![Map growth schematic](resources/map-growth.gif)

**Figure 8 — Map growth, schematic.** *Generated illustration, not
footage:* per-frame scans (instant, decaying) vs the throttled permanent
map layer, as the robot traverses.

---

## Chapter 4 — Proof

### Test & CI evidence

- `tests/test_gt_display_anchor.py` — 12 tests: pose composition, the
  `invert_gt` roundtrip, the spawn-anchor invariant, and wiring pins
  (bridge started with sim time; RViz reads `visual_markers_gt`, never the
  raw marker topic; aligned-points decay 30; per-tick snapshots; launcher
  mounts). All green.
- The tethered fusion pipeline test passes in CI's container on every PR;
  the suite stood at **320 tests green** at phase close (local runs show
  only image-path/ROS environment errors, which CI resolves).
- PR #4's CI: run `48851880411` — **SUCCESS, 6 m 24 s**, after the ICP
  tolerance fix (`0c1e5f2`).

### The tethered capture

![Fusion coverage](resources/fusion-coverage.png)

**Figure 9 — 12 s tethered capture vs coverage rules** *(recorded numbers).*

| Stream | Rate | Samples | Rule (start / tail / gap) |
| --- | --- | --- | --- |
| `tf` | 100 Hz | **1200** | ≤ 10 ms / ≤ 50 ms / ≤ 30 ms |
| `imu` | 100 Hz | **1200** | ≤ 10 ms / ≤ 50 ms / ≤ 30 ms |
| `icp` | ~10 Hz | **119** | ≤ 1 s / ≤ 1 s / ≤ 1 s |
| `truth` | 100 Hz | **1200** | ≤ 10 ms / ≤ 50 ms / ≤ 30 ms |

Total: **3719 events**, passing all three test bounds
(imu > 850 · icp > 85 · events > 2600 — scaled from the 27 s baseline
2000/200/6000). Counts are simulation-stamped, so laptop and CI observe
*identical* numbers. The same run verified: every stream present, estimator
subscriptions ≥ 2 on all fusion topics, truth displacement > 0.1 m, startup
`ready` with no missing links, gate forwarding ≥ 1 s behind the first
stamp, and correct frame pairs end-to-end.

### The ICP tolerances

![ICP tolerances](resources/icp-tolerances.png)

**Figure 10 — ICP rules vs observed warmup** *(recorded numbers).*

ICP flows through rtabmap on the shared runner: warmup delays the first
sample to **~0.3 s** and leaves **~0.4 s** stamp gaps (observed across
four CI runs, 2026-12-11), last sample at **11.9 s** of the 12 s window.
All three ICP rules were therefore set to **1 s** (2.5–3× observed) while
truth/IMU stay strict — a real failure still trips (death before 1 s, after
end−1 s, or any stall over 1 s). CI's one-off 20 ms drop (1199/1200) is
why the 100 Hz streams allow 3× nominal gap tolerance.

---

## Chapter 5 — Numbers & Findings

![Real-time factor](resources/rtf-band.png)

**Figure 11 — Recorded real-time factor** *(recorded numbers, from
[the Mars image record](../mars-g1-glim-current-image.md)).*
Full-stack runs (CPU physics, GPU GLIM, RViz, 20 FPS viewer cap) held
**RTF 0.65–0.77**; earlier state-sync runs reached 0.83–0.85 under
different conditions. Observations, not a controlled benchmark.

![Submap keyframes](resources/submap-keyframes.png)

**Figure 12 — Why no submap ever formed** *(recorded numbers).* On the
RTX 2060 run, **917** marginalized input frames yielded **1** keyframe
against a **15**-keyframe requirement. The GPU profile now uses a
**3-keyframe** submap with 0.15 m / 0.25 rad displacement gates and
> 500 points after the first keyframe — an experimental, scene-specific
setting, not an accuracy claim.

![Motion probe](resources/motion-probe.png)

**Figure 13 — The motion probe explains it** *(recorded numbers).* A
0.25 m/s command moved the robot only **0.52 m** in 20 simulated seconds
(0.4 m/s → **3.80 m**): far too little displacement per keyframe window
to ever reach 15 keyframes.

### The correction that was withdrawn

A low-pass odometry-drift correction was implemented and **reverted**
(`c9974ca`): it traded truth fidelity for map "glue" and regressed
perceived vertical drift in RViz. Display-side drift elimination is a hard
trade; the durable fix belongs to GLIM odometry quality work, not the
display layer. **Do not re-ship it without a validated run.**

---

## Chapter 6 — Reproduce

```sh
git pull
./docker/run-glim-mars.sh            # defaults to autonomous-humanoid:glim-gpu

# contract tests on the host (the full tethered pipeline runs in CI's container):
PYTHONPATH=src/g1_sim python3 -m unittest tests.test_gt_display_anchor -v
PYTHONPATH=src/g1_sim python3 -m unittest tests.test_fusion_recording -v

# regenerate every generated figure in resources/:
python3 docs/localization/generate_assets.py    # needs matplotlib, pillow, numpy
```

Live diagnostics against a running `g1-sim` container (passive, no motion
commands) are documented in [localization/GLIM.md](../../localization/GLIM.md)
— pose capture with `--samples-jsonl`, scan statistics, telemetry trials.

---

## Epilogue — Limitations

- No absolute map-accuracy, trajectory-error, or loop-closure numbers are
  claimed: the pose diagnostic measures *capture-relative* drift with an
  independent first-pose alignment, not historic map geometry.
- Figures 5 and 8 are **schematics** generated from the documented
  behaviour; Figures 1, 2, 6 and 7 are **recorded footage** from laptop
  runs; the remaining figures plot **recorded numbers** committed to this
  repository.
- GPU submap profile and all timings are scene- and host-specific
  (RTX 2060, shared CI runners). Re-measure before reusing the numbers.
- The controller's command timeout is not a hardware safety feature.
  Simulation only — not for real hardware or safety decisions.

---

## Credits

**Timeline**

| Date (UTC) | Event |
| --- | --- |
| 2026-12-09 | PR #1 — G1 simulation, GPU locomotion and sensor-driven SLAM baseline |
| 2026-12-10 | PR #2 — reproducibility toolkit; PR #3 — CI test fixes |
| 2026-12-11 | PR #4 — zero-latency RViz robot + synchronous map generation; ICP tolerance fix `0c1e5f2`; low-pass drift correction landed then withdrawn (`c9974ca`) |
| 2026-12-11 | CI run `48851880411` SUCCESS (6 m 24 s) → **PR #4 merged `dc64917`; phase accepted** |
| later | Track 3 wheel closure (PR #5) and the single-image runtime (PRs #6–#8) replaced the chain build; the localization components above are unchanged |

**Deep reference:** [localization/GLIM.md](../../localization/GLIM.md) —
the full GLIM integration manual (diagnostics, benchmarks, failure
playbooks). **Asset provenance:** generated figures come from
`docs/localization/generate_assets.py`; footage plates were captured from
recorded simulation runs.
