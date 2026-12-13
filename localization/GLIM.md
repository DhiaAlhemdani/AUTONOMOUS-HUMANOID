# GLIM full SLAM integration (experimental)

[GLIM](https://github.com/koide3/glim) is an independent open-source 3D
range-inertial SLAM system with LiDAR–IMU odometry, submapping, and global
optimization with inter-submap registration. It is not RTAB-Map. Its
[paper](https://arxiv.org/html/2407.10344v1) reports public-dataset results;
those results **do not validate this simulator**, its sparse dual-origin cloud,
or this CPU configuration. Simulation only; do not use for hardware.

The optional image `docker/Dockerfile.glim` builds upstream GTSAM 4.3a0
(`3ad4b4c3cb28394c9597f48fa02dad361c8450e3`, including unstable),
gtsam_points v1.2.0 (`00f9fca52b8a24abce3d7ce04f290f135a7615e6`),
GLIM v1.2.0 (`241484f0cbc7886649d4c2566c5518f7e6fcd8d9`), and its ROS 2
wrapper v1.2.0 (`dc567a1d17c69a6deb8e2f275d0d5c90af6990b0`). The overlay
is configured to build CPU GLIM, submapping, global mapping and the ROS TF/map
extension.
The build copies its GTSAM and gtsam_points into `/opt/glim-deps` and pins
CMake and GLIM's runtime loader to that prefix: ROS Jazzy may also provide an
incompatible `libgtsam.so.4`. Other simulator nodes keep their ROS library path.
Source licenses are retained in the image; GLIM is MIT licensed
([license](GLIM_LICENSE.txt)). The normal simulation image and parked Layer 0
experiments remain available unchanged.

## Build and run

GLIM SLAM and MuJoCo physics have **independent** backend selections:
`--glim-backend gpu` requests CUDA GLIM; `--gpu` requests Warp GPU physics.
`--gpu` alone does not turn on GPU GLIM. The default GLIM backend remains CPU.
`--cpu --glim-backend gpu` also works: it passes a GPU through to GLIM while
running physics on the CPU. No GPU-to-CPU SLAM fallback is performed.
The optional `--cuda-graph` flag enables graph replay for **Warp physics only**;
it requires `--gpu`, is experimental with GLIM, and does not change the SLAM
backend or fix an empty map. Failed capture does not silently fall back.

GLIM launches log `G1_PERFORMANCE` about every 10 wall seconds: the real-time
factor is simulated seconds per wall second, and stage times are wall time per
simulator tick. `physics_and_policy` includes GPU stepping, synchronization,
host mirror and policy; `lidar_raycast` uses the CPU mirror. The summaries do
not attribute work in other processes (GLIM, RViz or GPU contention) directly.
The existing `--physics-profile` option now also reaches the GLIM simulator and
adds nested CUDA and wall timing; this instrumentation adds overhead, so do not
compare its real-time factor directly with an unprofiled run. The GLIM launch
also accepts `viewer_max_fps` (0 means uncapped) and `performance_logging` for
direct ROS launch. For the viewer wrapper, `--viewer-max-fps 20` caps MuJoCo
viewer synchronization to at most 20 per wall second; `--viewer-max-fps 0` is
uncapped (the default). This changes visual refresh, not the physics timestep,
controller or sensor publication cadence; it does not cap RViz. A lower cap
can make the viewer less smooth and may or may not improve throughput. Compare
steady-state performance and walking with the same graph, sensors, viewer and
GLIM settings. GLIM workload can change as the map grows. Logging changes no
physics or SLAM configuration. Any speedup must be verified on the target host.

The optional `docker/Dockerfile.glim-gpu` builds pinned CUDA-enabled
`gtsam_points`, GLIM, and its ROS wrapper on top of the CPU overlay. It applies
`docker/patches/glim_ros2-map-snapshot.patch` to the pinned ROS wrapper: map
publication captures submap frames and poses from the same callback, including
updates that do not add a submap. The pinned upstream callback instead appends
one frame per update and can index beyond its pose vector after such an update.
A local ROS-free C++ harness reproduces the original out-of-bounds access and
checks the patched callback with repeated updates, subscriber changes and
throttling. **This patch has not been built or run on the target GPU/ROS stack.**
It changes only the GPU overlay on a future rebuild, not an existing image or
the CPU overlay; it is not evidence of a fix for map drift, the reported crash,
or dense global optimization. The GPU build currently requires the CPU GLIM
base image, so rebuilding when that image is absent can consume substantial
additional disk space. Preserve existing images and maps.

CUDA Toolkit 12.6.3 comes from NVIDIA's development image. The default CUDA
architecture is **75**, for the previously tested RTX 2060; other GPUs may need
`--build-arg GLIM_CUDA_ARCHITECTURES=86` (or their own compute capability).
CMake generates native code and PTX for the selected architecture; compilation
can take considerable time and disk space. The host needs a compatible NVIDIA
driver and NVIDIA Container Toolkit. The tag used for the CUDA image is not
pinned by digest. Simulation only; do not use for hardware.

From the repository directory on a Docker host with X11 access. The viewer
uses the same `default` Docker context as the builds, even if your active
context points to Docker Desktop:

```bash
docker --context default build --network=host -t autonomous-humanoid:sim .
docker --context default build --network=host -f docker/Dockerfile.glim -t autonomous-humanoid:glim .
docker --context default build --network=host -f docker/Dockerfile.glim-gpu -t autonomous-humanoid:glim-gpu .
DOCKER_CONTEXT=default docker/run-viewer.sh --gpu --glim-slam --glim-backend gpu --slam-directory /data/glim-gpu-$(date +%Y%m%d-%H%M%S) --map-viewer --control-panel
# Optional GPU SLAM live smoke test with CPU simulator physics (after the viewer exits):
docker --context default run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e G1_TEST_GLIM=1 -e G1_TEST_GLIM_BACKEND=gpu autonomous-humanoid:glim-gpu python3 -m unittest discover -s /workspace/tests -p test_glim_integration.py -v
```

`docker/build-glim-stack.sh` runs the three builds above in order and writes a
provenance manifest (git commit, image IDs); `docker/run-viewer.sh --image TAG`
runs any local image tag — for example a preserved variant — without
re-tagging `glim-gpu`. See `docs/reproducible-image.md` for backup and
image-delta procedures that never delete images or maps.

Before reserving the run directory, GPU mode requires the upstream GPU
odometry module and executes a small CUDA kernel; it fails rather than silently
using CPU GLIM. Look for `G1_GLIM_CUDA_PROBE ... kernel=ok` and upstream's
`load libodometry_estimation_gpu.so` in the logs. The probe demonstrates CUDA
availability, not accuracy or successful mapping. Allow several seconds of
simulation time for IMU initialization before commanding motion. Use Ctrl+C and
allow GLIM time to flush its results. The intended output is `dump/` in the new
directory within the persistent `g1-rtabmap` Docker volume. A target-host
headless test saved a dump after an orderly shutdown, but that test used a
temporary directory which was deleted afterward. The interactive viewer and
its persistent volume have not yet been separately verified; check the output
directory and shutdown logs before relying on saved output. The RViz reference
grid is **not a measured occupancy map**; the global point cloud may appear
only after submaps are produced. The controller's command timeout is not a
hardware safety feature. Do not run another SLAM/TF authority in the same ROS
domain.

### Interactive-run failure diagnostics

One target-host GPU interactive run stopped because the locomotion policy
returned an invalid action. The original message did not distinguish output
shape, non-finite values or excessive magnitude, so the cause is unknown. GLIM
reported saving afterward, but the persistent files have not been independently
checked. The control panel also reported an invalid ROS context during shutdown;
RViz later exited with a segmentation fault. Neither has been established as
the cause of the simulator failure.

The locomotion guard still stops on invalid output and now reports the action
shape, non-finite count and finite peak, plus simulation time, command,
base height, projected gravity and observation/velocity peaks. It also rejects
non-finite observations before inference. Panel starting settings are now
0.4 m/s and 0.2 rad/s; this is conservative, **not a proven fix**. The panel
avoids a stop publish if ROS is already shut down, and handles that shutdown
race. Five 60-second CPU-only motion probes did not reproduce the failure;
they do not test GPU physics or all control sequences. These changes have not
been tested on the target GPU. RViz remains separately uninvestigated.

For an already-built CPU GLIM base image, the following updates only the GPU
image's simulator modules, without requiring a base image rebuild. Cached CUDA
build layers should be reusable if their inputs and base image are unchanged:

```sh
docker --context default build --network=host -f docker/Dockerfile.glim-gpu -t autonomous-humanoid:glim-gpu .
```

Start a **new** output directory when retrying. Preserve the full simulator
traceback and commands used if it fails. To inspect the previous run's files
read-only without overwriting the volume:

```sh
docker --context default run --rm -v g1-rtabmap:/data:ro autonomous-humanoid:glim-gpu \
  find /data/glim-gpu-20261205-232819/dump -maxdepth 3 -type f -print
```

File presence alone does not verify that the map is accurate or reloadable.

## Data and validation

The actual upstream `glim_rosnode` receives raw `/g1/imu` and a bridged
`/g1/glim/points` cloud. The bridge validates the existing simultaneous scans
in `g1_tracking_link` and adds an explicit zero time to every point, preserving
the header stamp. It drops empty scans because upstream v1.2.0's time keeper
accesses the first and last point. GLIM is configured for global-shutter scans,
relative seconds, and no invented deskew timing. RGB-D is disabled. The launch
checks the pinned model's IMU extrinsic against the profile and creates a new
output directory only. GLIM publishes `map -> odom -> g1_tracking_link`;
the simulator supplies tracking-to-sensor TF and does not publish ground-truth
world TF. Do not run KISS or RTAB-Map concurrently.

**Status:** a target-host GPU test loaded CUDA odometry, formed a submap and
received a 4,114-point `/glim_ros/map`. After fixing the test's shutdown
signal handling, the test completed successfully and verified a graph and
submap dump in a temporary directory. The dump was removed with the test's
temporary directory. This workspace has no Docker, ROS, CUDA toolkit or NVIDIA
GPU; the GPU path cannot be run here. The test does not validate map geometry,
trajectory accuracy, loop closure, reloading the dump or interactive-volume
persistence.

Previously, pinned GTSAM, gtsam_points and GLIM CPU core were built natively in
this workspace. A native smoke test loaded all three CPU modules and
preprocessed one recorded simulator scan (2,119 input and output points, all
relative times zero). This does not run SLAM or validate accuracy. The CPU image
build, ROS wrapper and live test have not been executed here because Docker
and ROS are unavailable. The linkage guard was tested natively with a competing
same-SONAME library; the bridge and launch contract have ROS-free tests. The
opt-in integration test checks delivery,
nonempty odometry/map, TF, and shutdown dump, but does not establish trajectory
or loop-closure accuracy. The profile, CPU performance, interactive-volume
persistence, map geometry and behavior during tracking loss must be checked on
the target host; simulator truth must be used only for separate evaluation.

## Diagnosing duplicated geometry

A nonempty map is not necessarily correct. A target-host interactive screenshot
showed apparent duplicated geometry, but the screenshot does not identify its
cause. GLIM's RViz extension constructs the displayed global cloud by
transforming and concatenating submaps. Duplication could arise before or
during that operation; the GPU profile's short submaps and drift are possible
contributors, not established causes. Do not tune them based on a screenshot.

While an interactive `g1-sim` container is **already running**, compare GLIM's
local odometry and global pose to simulated IMU ground truth in a second host
terminal. From an up-to-date checkout (no image rebuild needed):

```sh
docker --context default exec -i g1-sim /glim-gpu-entrypoint.sh python3 - --seconds 90 \
  < tools/glim_diagnostics/compare_poses.py
```

The script only subscribes; it does not command motion or publish ground truth
to SLAM. It matches timestamps within 20 ms, checks the expected frame names,
and independently aligns each estimate's first matched IMU pose to truth to
remove unknown world-frame gauge. It reports sample counts, simulated duration,
truth displacement, timestamp mismatch, and translation/rotation error. When
safe, include a short stationary interval and a short, slow movement; do not
rely on this diagnostic for collision avoidance. Duration is wall-clock, not
simulation time. Paste the complete JSON, including counts and mismatch fields.

If local odometry already diverges, that points investigation toward the input
and odometry stages; if local odometry stays close while the current global
pose diverges, inspect global corrections and submaps. These are diagnostic
hints, not proofs. The first-pose alignment can itself introduce error, and the
live comparison samples only the interval after attaching. It does not measure
the existing map's historic geometry or directly quantify duplicated surfaces.
GLIM's `/glim_ros/odom` and `/glim_ros/pose` are IMU poses in odom and map
respectively; comparing either to the torso without the extrinsic would be
wrong. The live script cannot run locally without the target ROS environment.

### Timestamped route capture

`--samples-jsonl` streams matched observations and summaries as JSON Lines to
stdout. Each `sample` includes the estimate and truth header timestamps in
integer nanoseconds, signed timestamp difference, both raw IMU poses, the
first-pose-aligned estimate, signed translation residual in the truth frame,
and error magnitudes. Local and global streams are independently aligned.
`start`, `ready`, `checkpoint`, and `final` records include the capture schema,
match and loss counts, and termination status. An unclean process termination
may leave an incomplete last line and no final record. The ready message on
stderr means both streams matched at least once; it is not a safety check.
The diagnostic observes no map topic unless explicitly requested with
`--telemetry --subscribe-map`; it never drives the robot or publishes truth.

Use a **fresh run** and start the capture while the robot is still, before any
motion. Header timestamps can then be compared with saved submap frame stamps
from the same run, accounting for lag and any unmatched samples. The previous
run's truth is not recoverable from this capture. Choose a safe, repeatable
route and include a stationary interval before moving. Stop driving if the
robot is unstable or near obstacles. Capture duration is wall-clock (maximum
600 s), so at low real-time factors it covers fewer simulation seconds. A
capture may not cover a long route; check matched duration and losses. Start a
new file per run; don't overwrite earlier results:

```sh
OUT=$(mktemp "$HOME/g1-route-XXXXXX.txt")
echo "Capturing to $OUT; wait for READY before driving."
docker --context default exec -i g1-sim /glim-gpu-entrypoint.sh python3 - \
  --seconds 600 --samples-jsonl < tools/glim_diagnostics/compare_poses.py > "$OUT"
echo "Capture file: $OUT"
```

Wait for the capture to end before shutting down GLIM and recording the dump
path. `Ctrl+C` in the capture terminal may terminate `docker exec` before the
container process can emit a final summary; checkpoints and flushed samples
can still be useful. This comparison provides capture-relative trajectory
errors, not absolute map accuracy or raw scan replay, and independent first
alignments are not a direct map-to-odom transform. The pose sample mode has been
used in a target GPU/ROS run; the scan mode below has not yet been validated there.

### Timestamped input scan counts

Add `--scan-stats` to the pose capture to collect a `scan` JSONL record for
each observed `/g1/glim/points` message, with its simulation header timestamp,
observer wall-clock callback time, frame, input point count, finite XYZ count,
and range classifications. The same file includes time-matched pose samples;
compare timestamps, not wall duration, when examining their relationship.
Wait for **both** `READY` and `SCAN READY` on stderr before starting motion.
The scan subscriber is passive, does not subscribe to the global map, and uses
best-effort sensor QoS. It can drop messages; the observer receiving a cloud does
not prove GLIM received it. The adapter skips empty source clouds entirely, so
this topic alone cannot count those. Callback processing and JSONL output add
CPU and I/O overhead and may affect performance. The wall timestamp is the
observer's callback time, **not** GLIM's processing time; don't assume an exact
match to a warning in the log. Check final counters and gaps between header
stamps, and preserve launch logs for warnings.

At startup, the diagnostic snapshots the specified image config file, including
its SHA-256 and parameters. The default is
`/workspace/install/share/g1_sim/glim_gpu_config/config_preprocess.json`, the
GPU launch profile in this repository. For another profile use `--scan-config`
with its file path. Verify that it is actually the path used by the running
GLIM node and has not changed since launch: a file snapshot cannot inspect the
node's already-loaded configuration. Unsupported or unavailable configuration
is recorded as such, and stage predictions are left null.

Under the pinned `gtsam_points` implementation, random-grid sampling clones
the input when its configured sampling rate is at least 0.99. Only for that
branch does the diagnostic report **predicted**, not directly measured,
downsampled and distance-filtered counts, assuming the same config and input
reached GLIM. The filtered prediction applies the pinned strict near/far range
and finite-XYZ checks; GLIM may skip a cloud before preprocessing. For other
sampling branches these predictions remain null; the counts in the JSONL are
not GLIM callback measurements. The default 10,000-point target passes through
inputs of at most 10,101 points; the current two-LiDAR model casts at most
5,760 rays per combined scan. Verify the running config and actual counts
rather than assuming this applies to a different image or sensor model. Later
cropbox and outlier filters are outside this prediction.

Start a fresh run, with the robot stationary, then in another host terminal:

```sh
OUT=$(mktemp "$HOME/g1-scan-route-XXXXXX.txt")
echo "Capturing to $OUT; wait for READY and SCAN READY before driving."
docker --context default exec -i g1-sim /glim-gpu-entrypoint.sh python3 - \\
  --seconds 600 --samples-jsonl --scan-stats \\
  < tools/glim_diagnostics/compare_poses.py > "$OUT"
echo "Capture file: $OUT"
```

Duration is wall-clock, at most 600 seconds; choose a safe route, stop if
unstable or near obstacles, and don't assume that a prior route is reproducible.
A short stationary interval first is useful. After capture, stop the launch
cleanly and retain the output file and shutdown logs. This mode requires NumPy
in the running container and does not require an image rebuild because the
script is streamed from the host checkout.

## Optional feature-rich fixture experiment

This is an **experimental simulation-only scene**, not a GLIM fix or a map
accuracy claim. The normal scene is unchanged unless `feature_rich_fixture` is
true. The opt-in fixture adds six asymmetric, static, **collidable**, LiDAR-
visible boxes, with faces normal to the Y direction. Their positions and sizes
are defined in `g1_sim/scene.py`. They are deliberately outside the previously
captured route, but the checks below do **not** prove collision clearance for a
walking robot or a different route. Watch the MuJoCo view; use a slow safe
route, keep clear of every obstacle, and stop if the robot is unstable.

A frozen-stand-posture raycast probe used the prior run's 15 sampled IMU truth
poses from 25–39 simulation seconds, with the pinned Menagerie model. The
experimental obstacles accounted for 284–656 first-return rays per sampled
combined scan. The median planarity-weighted Y-normal fraction increased from
approximately 0.00035 to 0.0795; the minimum sampled IMU-point XY distance to a
fixture AABB was 1.57 m (1.54 m over the capture's 873 truth samples). **These
are not body clearance, dynamic walking, actual GLIM correspondence, trajectory
accuracy, or safety measurements.** The probe holds joints at the stand
keyframe and reconstructs the pelvis from the captured IMU pose, so it cannot
replicate the original articulated gait. Truth is used only for this offline
geometry check, never supplied to SLAM.

To reproduce with MuJoCo, NumPy, and SciPy installed, a checkout of the pinned
Menagerie model and the prior pose JSONL on the machine running Python:

```bash
PYTHONPATH=src/g1_sim python3 tools/glim_diagnostics/fixture_probe.py \\
  --model /path/to/unitree_g1/scene.xml --route /path/to/pose-samples.jsonl \\
  --start 25 --end 39 --interval 1 > fixture-probe.jsonl
```

The probe reports first returns, estimated local-normal statistics, and the
distance from the sampled IMU point to each fixture's XY footprint. The local
normal proxy uses 20 nearest neighbors within 0.5 m; it is not GLIM's Hessian
or a guaranteed observability measure. Different trajectories or time ranges
need their own probe; raw scans and full joint states were not recorded.

### GPU image and controlled comparison

The small overlay uses the **existing** `autonomous-humanoid:glim-gpu` as its
base and refreshes only simulator Python modules and the GLIM launch file.
It does not rebuild CUDA or GLIM and does not change or delete the base tag.
It also does **not** retrofit the map-publisher fix into an older base image.
Build it on the Docker host from this checkout (requires enough free space for
the added image layer):

```bash
docker --context default build -f docker/Dockerfile.glim-fixture \\
  -t autonomous-humanoid:glim-fixture .
```

Use **the same overlay image** and otherwise identical settings for both
trials: `--glim-fixture-image` selects the overlay with the original geometry;
`--glim-feature-fixture` selects that same overlay and adds the boxes. Both
require `--glim-slam --glim-backend gpu`. For example, start one trial at a
time, with a fresh `--slam-directory`:

```bash
# Baseline: overlay image, original scene.
DOCKER_CONTEXT=default docker/run-viewer.sh --gpu --glim-slam --glim-backend gpu \\
  --glim-fixture-image --slam-directory /data/glim-fixture-base-$(date +%Y%m%d-%H%M%S) \\
  --map-viewer --control-panel

# Separate trial: same image and settings, feature-rich scene.
DOCKER_CONTEXT=default docker/run-viewer.sh --gpu --glim-slam --glim-backend gpu \\
  --glim-feature-fixture --slam-directory /data/glim-fixture-rich-$(date +%Y%m%d-%H%M%S) \\
  --map-viewer --control-panel
```

Check `G1_FEATURE_FIXTURE enabled=false` or `enabled=true` in the simulator
log and inspect the scene before moving. For each trial, capture timestamped
local/global pose errors and scan counts using the command above with
`--samples-jsonl --scan-stats`, wait for both readiness messages, and save the
output and shutdown log. Compare local translation RMSE, maximum and final
errors, matched time/path coverage, timestamp loss, and ghosting. A manually
repeated route is **not identical**: changes in motion, viewpoints and CPU/GPU
load can explain differences. A controlled same-trajectory experiment would
need a separately recorded full simulator state or a suitable replay harness.
The overlay and fixture have not yet been tested on the target GPU/ROS runtime.

## Static-route benchmark: estimation vs map publication

This is a **target-host experiment**, not a test that has already passed.
It uses the passive diagnostic above plus optional telemetry; no commands or
truth are sent to SLAM. The upstream [GLIM paper](https://arxiv.org/html/2407.10344v1)
describes its fixed-lag estimator, multiresolution registration and submap
optimization. [rosbag2](https://github.com/ros2/rosbag2#simulation-time)
documents simulated-time recording. This experiment does not assume that
paper results apply to our simulation.

**Setup:** update the host checkout; no image rebuild is needed because the
script is streamed into the already-running container. Use a fresh, unique
`--slam-directory` under `/data` each run and preserve previous maps. Launch
with `--glim-slam --glim-backend gpu`; Warp physics `--gpu` and GPU GLIM are
separate choices. Check for `G1_GLIM_BACKEND requested=gpu` and the successful
CUDA preflight in the launch output. Keep `--glim-debug` off for performance
measurements. The simulator window and control panel may remain enabled for
all trials. Do not launch RViz for the first two trials (omit `--map-viewer`),
and ensure no other client subscribes to `/glim_ros/map` in trial A.

**Trial A — no global map subscriber:** after the nodes have started, run in
another host terminal from the repository root:

```sh
docker --context default exec -i g1-sim /glim-gpu-entrypoint.sh python3 - \
  --seconds 90 --telemetry < tools/glim_diagnostics/compare_poses.py | tee /tmp/g1-glim-A.txt
```

Use a short stationary interval, followed by a slow, safe path in the static
scene. The tool does not move the robot or enforce collision avoidance. Stop
or abort if it becomes unstable. It writes a JSON checkpoint every 15 wall
seconds and a final JSON; checkpoints can survive a later crash in the host
file. The tool itself subscribes to LiDAR and IMU as well as poses and clock,
so it has some observation cost even in trial A. The map-subscriber count is
the ROS graph's current discovery view; allow discovery time and confirm it is
zero. Other clients or a transient discovery result invalidate this trial.

**Trial B — map publication without RViz:** restart the entire stack with a
new run directory, the same hardware, graphics and backend options. Again omit
`--map-viewer` and repeat as closely as practical:

```sh
docker --context default exec -i g1-sim /glim-gpu-entrypoint.sh python3 - \
  --seconds 90 --telemetry --subscribe-map < tools/glim_diagnostics/compare_poses.py | tee /tmp/g1-glim-B.txt
```

The diagnostic is now itself a reliable, transient-local depth-one subscriber
of the complete map; this **deliberately changes GLIM's workload**. A count of
one means only this observer is discovered; if it is higher, find the extra
subscribers. GLIM's map publish is driven by updates and throttled, so no
message during a short trial is **not** proof that no map exists. Point counts
and serialized payload bytes measure output size, not spatial accuracy, unique
voxels or backend memory. This trial includes Python/DDS receipt cost as well
as map construction/publication; it cannot isolate those costs individually.

For a rendering comparison, a third fresh run with `--map-viewer` can display
the map while the diagnostic uses `--telemetry` **without** `--subscribe-map`.
This additionally changes RViz and robot-visual workload, so compare it only
as an end-to-end visualization trial, not as an isolated SLAM measurement.
GLIM's RViz launch explicitly uses software rendering. Manual paths are not
identical; repeat runs and compare trajectory and simulated duration before
attributing any difference to subscription or rendering.

For each trial, record host resource snapshots in another terminal during the
capture (the exact GPU is not attributed to a process by the aggregate query):

```sh
for i in 1 2 3 4 5 6; do
  date -u '+%Y-%m-%dT%H:%M:%SZ'
  docker --context default stats --no-stream g1-sim
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv
  sleep 15
done | tee /tmp/g1-glim-resources.txt
```

Use a different resources filename for each run. Docker stats is container-wide
CPU and memory, and GPU utilization/memory are device-wide: neither separates
GLIM from Warp, graphics or other processes. A crash may prevent later samples;
preserve the output and launch log. The fixed `/tmp` names above overwrite if
reused, so copy them elsewhere before rerunning. For finer attribution, a
process-level profiler is a separate follow-up.

Interpret the telemetry cautiously:

* Local and global pose errors are independently aligned at their first matched
  IMU pose; they report drift during capture, not full-history optimized map
  accuracy. Look at matched counts, duration, timestamp difference and movement.
* Real-time factor is the simulated-clock span divided by wall time between the
  first and last received clock messages. ROS receive rates are observer rates,
  not proof that GLIM processed every input. Non-increasing stamps, lost samples
  and low rates need investigation. The IMU acceleration is only the first
  finite sample; it is meaningful for gravity checking only if stationary.
* Per-point times are sampled from at most 32 points of one scan, not validated
  across all points or frames. Our bridge intentionally reports zero for an
  instantaneous scan. Do not invent time offsets.
* Live telemetry does **not** measure wall-plane separation, surface thickness
  or historical loop-closure accuracy; point counts alone cannot establish it.

### Offline surface profile

The runtime image builds GLIM without its
[offline viewer](https://koide3.github.io/glim/quickstart.html)
(`-DBUILD_WITH_VIEWER=OFF`), so a saved dump can only be reopened by upstream
tooling. To obtain a host-checkable point cloud, capture the live
`/glim_ros/map` topic with `tools/glim_diagnostics/map_snapshot.py` while the
stack is running — exact commands in the map-accuracy section below. For a
simple quantitative check, use `tools/glim_diagnostics/plane_profile.py` on
the **host** with that snapshot. Choose a
small region in the exported **map coordinate frame** that contains one
approximately axis-aligned, flat, static wall and no corners, furniture or
other surfaces. Then histogram the coordinate approximately normal to the
wall. This example's bounds are illustrative only; measure your own region:

```sh
python3 tools/glim_diagnostics/plane_profile.py /path/to/exported-map.ply \\
  --axis x --bounds 1.0 2.0 -0.5 0.5 0.5 1.5 --bin-size 0.02
```

The output reports the total and ROI point counts and counts in nonempty bins.
Multiple separated bands can indicate ghosting, but can also be real surfaces,
a sloped wall, noisy points, or a poor ROI. A broad single band can hide small
misalignment. Repeat with several bin widths and visually inspect the selected
area; this is **not** a calibrated truth-plane distance, independent trajectory
accuracy or automated duplicate detector. Map coordinates have an arbitrary
gauge and may differ across runs. The script streams scalar-vertex ASCII or
binary little/big-endian PLY and rejects unsupported list-valued vertex fields;
it does not modify the input.

For repeatable input, record a separate run's raw topics to a **new persistent
path** with enough disk space, e.g. inside the running container:

```sh
docker --context default exec -it g1-sim /glim-gpu-entrypoint.sh \
  ros2 bag record --use-sim-time -o /data/glim-benchmark-bag-NEW \
  /clock /g1/glim/points /g1/imu /g1/ground_truth/imu_pose /tf /tf_static
```

Replace the example path with a fresh one, stop the recorder cleanly with
Ctrl+C, and inspect it with `ros2 bag info`. Recording has CPU and disk cost,
can drop messages, and must not be combined with the resource-isolation runs.
For replay, use a **separate isolated ROS graph** with no simulator or other
clock/TF publishers; feed GLIM only its LiDAR/IMU input, and use truth solely
for evaluation. The upstream `glim_rosbag` supports throttled offline playback;
that is useful for accuracy comparisons but is **not** a real-time performance
measurement. Replay wiring, dump evaluation and surface-separation metrics are
not yet implemented or validated for this benchmark.

### Map accuracy against the shipped terrain mesh

`tools/glim_diagnostics/map_accuracy.py` is an **offline, absolute geometry**
check: the perpendicular point-to-triangle distance from every exported map
point to the true terrain surface. This complements the live pose diagnostic,
which reports only capture-relative drift. The reference is the very asset the
simulator loads — `models/mars/mars_terrain.obj.gz` (~1M triangles; the script
reads it gzipped, pure standard library).

**Gauge — required, state it with every number.** The cloud lives in GLIM's map
frame, the mesh in the simulator world, so an explicit gauge is mandatory. Use
the **spawn pose** — the first ground-truth pose, when map and odom still
coincide:

* the phase run: translation `0 0 0.62` with yaw 90°, passed as
  `--T-cloud-mesh-quat 0 0 0.62 0 0 0.7071067811865476 0.7071067811865476`
  (translation xyz, then quaternion xyzw — the `tf2_echo` order);
* any other start: take the first `/g1/ground_truth/tracking_pose` and pass its
  values the same way.

Do **not** use a mid-run `map -> ground_truth_world` relay value as the gauge:
the display relay recomputes from the current `map -> odom` and changes as GLIM
corrects — the spawn pose is the fixed, independent anchor. A row-major matrix
works too (`--T-cloud-mesh "r00 r01 r02 tx r10 ... tz 0 0 0 1"`, or
`--T-mesh-cloud` for the opposite direction; rigid transforms are inverted
internally).

Capture the map while the run is still up — `/glim_ros/map` is
transient-local and throttled to one publish per 10 s, so a late subscriber
still receives the latest full map. In a second terminal, from the repo root:

```sh
docker cp tools/glim_diagnostics/map_snapshot.py g1-sim:/tmp/
docker exec g1-sim /glim-gpu-entrypoint.sh python3 /tmp/map_snapshot.py \
  --output /data/map-snapshot.ply --window 15
docker cp g1-sim:/data/map-snapshot.ply ./map-snapshot.ply
```

Then on the host (plain `.xyz` text also works as `--points`):

```sh
python3 tools/glim_diagnostics/map_accuracy.py \
  --points ./map-snapshot.ply \
  --mesh models/mars/mars_terrain.obj.gz \
  --T-cloud-mesh-quat 0 0 0.62 0 0 0.7071067811865476 0.7071067811865476 \
  --bins 5 10 20 40 --max-distance 10
```

The JSON report gives matched/unmatched counts, overall mean/RMSE/median/P95/max
and the same statistics per horizontal-radius bin around `--origin` (default
`0 0`), together with every input that defines the number: gauge matrix,
`--bounds` ROI (mesh frame, applied after the gauge), bin edges and the
`--max-distance` cutoff. Points with no triangle within the cutoff are counted
as unmatched and **excluded** — floating ghost points land there instead of
silently inflating the error. `--sample N` evaluates every Nth point on large
maps. The shipped mesh indexes and measures in seconds (about 5 s for 1M
triangles in pure Python).

What this measures: **map geometry accuracy only** — not trajectory error and
not loop-closure accuracy. The mesh is the asset shipped in this repository,
not a surveyed ground truth, and the tool is only as absolute as the gauge you
pass: a wrong transform shows up as large distances everywhere, so sanity-check
a known-flat region first (the offline surface profile above). Report gauge,
ROI, cutoff and bin edges alongside any number.

#### First recorded measurement (2026-12-12)

End-to-end on the laptop with `./docker/run-glim-mars.sh` (`:glim-gpu` image),
map captured from `/glim_ros/map` (`frame_id: map`, 15 s window, 4,058 finite
points, 0 non-finite) and measured with the spawn gauge above:

| scope | n | median | RMSE | P95 | max |
|---|---|---|---|---|---|
| overall | 4,058 | 0.443 m | 0.665 m | 1.388 m | 2.884 m |
| r < 5 m from origin | 3,053 | 0.389 m | 0.499 m | 0.974 m | 1.343 m |
| r 5–10 m | 998 | 0.692 m | 1.012 m | 1.908 m | 2.882 m |
| r 10–20 m | 7 | 0.420 m | 1.192 m | 2.884 m | 2.884 m |

Read it under the caveats above:

* **0 unmatched** at the 10 m cutoff — no ghost points; the whole map lies
  within 10 m of the surface.
* Error **grows with distance from the start** (median 0.39 → 0.69 m): the
  expected accumulating-drift shape, and evidence the gauge sign and direction
  are right — a wrong gauge would show metres everywhere, including near the
  origin.
* The ~0.4 m floor even near the start is *not* pure map error: the gauge is
  the **torso** spawn while GLIM's streams describe the **IMU** (the
  `compare_poses.py` frame note), so a constant mount-offset component is
  included. Split gauge offset from map noise with the flat-wall
  `plane_profile.py` cross-check above: a sharp wall band together with these
  numbers ⇒ offset-dominated; a broad band ⇒ map-noise-dominated.
* One run, one snapshot, n = 7 in the outer bin; the mesh is the shipped
  asset, not surveyed truth; the map topic publishes a downsampled view (same
  magnitude as the previously recorded 4,114-point publish, above). Map
  geometry only — trajectory and loop-closure error remain unmeasured.

### Trajectory error (ATE and RPE)

`tools/glim_diagnostics/compare_poses.py --ate --rpe` measures how far GLIM's
estimated poses drift from simulated IMU truth — the second measurement
deliverable (map geometry above; loop closure pending). Two complementary
numbers, reported together but never merged:

* **ATE (`ate` block)** — absolute trajectory error after **one first-pose
  gauge**: each estimate stream (`odom`, `global`) is aligned once, at its
  first time-matched pose, and that transform is held constant for the whole
  run. Translation RMSE/median/P95/max plus orientation error via quaternion
  dot, per stream. The gauge is stated inside the output — "absolute" only
  means anything together with it.
* **RPE (`rpe` block)** — gauge-free relative pose error on the **global
  stream only** (`/glim_ros/pose`, the full-history optimized trajectory):
  pairs *(i, j)* are the first indices crossing 1 m, 10 m or 1 s measured
  along the truth path; each pair compares relative motions
  (`T_i⁻¹ ∘ T_j`), so any constant frame transform cancels. Reported as raw
  metres/degrees plus `% of distance` and `deg per metre` (pairs travelling
  under 5 cm are excluded from the normalised forms only, with the count
  stated). RPE is **unaligned, beside the aligned ATE** — that pairing is the
  point: ATE shows where the trajectory sits, RPE shows how it deforms.

Run it inside the running container (second host terminal, repository root):

```sh
docker --context default exec -i g1-sim /glim-gpu-entrypoint.sh python3 - \
  --seconds 90 --ate --rpe < tools/glim_diagnostics/compare_poses.py
```

The tool only subscribes (a passive observer — simulated truth never feeds
SLAM), matches timestamps within 20 ms, checks the expected frame names, and
is bounded in wall-clock time. State the gauge with every ATE number and the
delta plus normalisation with every RPE number; these are observer-side
timestamps from a single run, scene- and host-specific — re-measure before
reusing. The full first-pose diagnostic (without these flags) is documented
under the live pose comparison earlier in this file.

#### First recorded measurement (2026-12-12)

End-to-end on the laptop (`:glim-gpu`, `--seconds 90 --ate --rpe`): 557
time-matched poses over 55.6 s of simulation and 15.4 m of travel (8 of 565
unmatched; every frame counter 0; maximum stamp difference 1 µs — both
streams share the simulator clock):

| metric | median | RMSE | P95 | max |
|---|---|---|---|---|
| ATE translation, global (m) | 0.011 | 0.033 | 0.069 | 0.105 |
| ATE translation, odom (m) | 0.010 | 0.034 | 0.081 | 0.112 |
| ATE rotation, global (deg) | 0.116 | 0.254 | 0.521 | 0.798 |
| RPE 1 m translation (m / % of distance) | 0.015 / 1.42 | 0.020 / 1.95 | 0.041 / 3.93 | 0.069 / 6.77 |
| RPE 10 m translation (m / % of distance) | 0.041 / 0.404 | 0.057 / 0.570 | 0.107 / 1.064 | 0.157 / 1.566 |
| RPE 1 m rotation (deg / deg per m) | 0.318 / 0.297 | 0.334 / 0.317 | 0.506 / 0.484 | 0.831 / 0.786 |
| RPE 10 m rotation (deg / deg per m) | 0.361 / 0.0359 | 0.395 / 0.0393 | 0.645 / 0.0642 | 0.913 / 0.0906 |

Reading it:

* **ATE is anchored at the first matched pose** — early poses are near zero
  by construction and error grows along the run (`last` ≈ `max`: 10.5 cm at
  the end of the global stream). Quote the gauge with the number.
* **Normalised RPE falls as the baseline grows** (1.42 %/m at 1 m →
  0.40 %/m at 10 m; 0.30 deg/m → 0.036 deg/m): short-range errors are
  correlated — bounded, locally-smooth drift rather than an uncorrelated
  walk. This, not a raw ATE-vs-RPE comparison, is the health invariant.
* The 1 s delta's normalised tails (up to 79 %) come from slow pairs — only
  293 of 547 clear the 5 cm floor; medians and the raw metre/degree stats
  are the readouts there.
* Global optimization improves the tail over raw odom (P95 6.9 vs 8.1 cm);
  the streams stay close over this short, low-drift run.
* **Cross-deliverable consistency:** trajectory RMSE is 3.3 cm while the map
  median distance to the surface is 0.44 m — an order of magnitude apart,
  measured under *different gauges* (first IMU pose vs torso spawn). That is
  the shape a dominant, roughly-constant **gauge offset** on the map number
  would take, not 44 cm of SLAM drift; the flat-wall `plane_profile.py`
  cross-check is what would confirm it. Single run either way.

### Loop-closure error

`compare_poses.py --loop` adds the third measurement deliverable: what happens
to the optimized trajectory when the robot **returns to a previously visited
place**. Three metrics, all from the same passive capture:

* **Closure residuals** (`revisits`) — revisit pairs are detected on the
  **truth side** (return within 0.5 m after ≥ 5 m of travel, starts spaced
  1 m of arc; detection is evaluation-only — truth never feeds SLAM). For
  each pair the residual is the relative-motion error over the loop
  `(T_truth_rel)⁻¹ ∘ (T_est_rel)` — for an exact return this *is*
  `T_est_end ∘ T_est_start⁻¹` against identity, in metres and degrees.
* **Correction epochs** (`corrections`) — moments where the estimate
  discontinuously re-optimizes, from two merged sources: the
  **truth-referenced residual** on matched steps (truth is smooth, so a
  residual past 0.05 m / 3° is a correction landing in the stream), and a
  **truth-free jump detector over the full estimate stream** — including
  samples after truth stops — where each step is judged against the median
  pace of its neighbouring steps (±5), so walking speed, sharp turns and
  dropped messages never read as jumps; only motion *beyond* that
  expectation crossing the same 0.05 m / 3° floors counts. Events within
  0.3 s merge into one epoch (truth residual preferred). Every event lists
  its source, jump size and time.
* **Before/after segments** (`segments`) — ATE (same single first-pose gauge)
  and 1 m RPE split at the first correction (or first revisit end; the basis
  is stated), showing what the closure actually bought.

**Protocol:** within the capture window, drive a deliberate loop — out at
least 5 m and back to the same spot (out-and-back or figure-eight) at the
usual ~0.40 m/s, then keep driving a little past the return so the closure
has room to land. One command measures all three deliverables of this file's
measurement roadmap:

```sh
# while the run is up: snapshot the map first (map-accuracy section), then:
docker --context default exec -i g1-sim /glim-gpu-entrypoint.sh python3 - \
  --seconds 120 --ate --rpe --loop < tools/glim_diagnostics/compare_poses.py \
  | tee ~/g1-loop.txt
```

Report the revisit parameters (radius, minimum loop, spacing) with every
residual, the jump floors and pace window with every correction count, and
the split basis with every before/after pair. Single run, observer-side timestamps,
scene- and host-specific — re-measure before reusing.

#### First recorded measurement (2026-12-12)

Deliberate out-and-back on the laptop (`:glim-gpu`,
`--seconds 120 --ate --rpe --loop`), capture truncated by shutdown order at
~76 s of wall time (7,643 truth messages; 602 estimates of which 496 matched
over 49.5 s and 106 arrived after truth stopped; all frame counters 0;
8.3 m maximum displacement):

| closure | loop length | revisit gap | residual (m) | residual (deg) |
|---|---|---|---|---|
| start → end of capture | 22.63 m | 0.499 m | 0.028 | 0.283 |
| index 82 → 369 | 18.24 m | 0.449 m | 0.092 | 0.689 |
| index 97 → 354 | 16.02 m | 0.477 m | 0.147 | 0.606 |
| index 112 → 346 | 14.60 m | 0.484 m | 0.138 | 0.665 |

Residual statistics over the four closures: translation median 0.115 m,
RMSE 0.112 m, max 0.147 m; rotation median 0.636°, RMSE 0.584°, max 0.689°.
Reading it:

* **No correction epoch was observable**: zero steps crossed the 0.05 m /
  3° thresholds (measured with the original matched-pair residual detector;
  it has since been hardened to also scan the full estimate stream with
  pace-normalised floors — see the corrections bullet above — so a re-run
  may reveal epochs this capture could not see), so the before/after split
  fell back to
  `first_revisit_end` — which lands on the capture's final pose and leaves
  the *after* segment with one sample. The ATE/RPE before-vs-after
  comparison is therefore **not informative in this run**; it needs a
  capture where GLIM visibly re-optimizes after an early return.
* The revisits themselves are **approximate**: every gap sits just under the
  0.5 m detection radius (0.45–0.50 m), and truth-side detection plus the
  stated residual definition keep that imperfection inside the measurement
  rather than hiding it. n = 4, one run.
* Same capture, trajectory context: ATE global RMSE 0.098 m vs odom
  0.039 m — the optimized stream is *worse* than raw odometry in this run
  (the opposite of the first run's tail improvement), an open question with
  a single sample; RPE medians 1.9 cm at 1 m and 13.2 cm at 10 m.

## Diagnosing an empty global map

The raw live cloud and `/glim_ros/aligned_points` are not the global map. The
latter demonstrates that GLIM emitted an odometry frame, but does not prove
map construction or accuracy. The pinned upstream submapper receives only
marginalized odometry frames (the GPU profile has a five-second smoothing lag).
The earlier GPU profile required overlap below 0.6 and 15 keyframes. On the
RTX 2060 run, 917 submap input frames yielded only one keyframe, so no submap
was created. The GPU profile now uses a smaller **three-keyframe** submap with
estimated displacement thresholds of 0.15 m or 0.25 rad; after the first
keyframe, a frame must also contain **more than 500** points. This is an
experimental scene-specific setting: it can produce many small submaps, costs
more global optimization, and may react to odometry drift. It is not validated
for accuracy. The CPU GLIM profile retains the original 15-keyframe overlap
strategy. The upstream RViz extension publishes `/glim_ros/map` on a global
submap update if a subscriber exists and its 10-second throttle permits it; it
is not a periodic timer. A green RViz status with zero points is not evidence
of a map. A stationary robot still may not produce a completed submap.

A ROS-free CPU diagnostic using the pinned Menagerie model found that a 0.25
m/s forward command moved the robot only 0.52 m in 20 simulated seconds; a
0.4 m/s command reached 3.80 m. An approximate occupied-voxel overlap probe
using simulator truth saw respectively one and two accepted overlap keyframes,
not enough for the original 15-frame submap. The diagnostic is not GLIM and
cannot predict the GPU result or establish SLAM quality; ground truth was used
only for offline analysis, never as a SLAM input. Reproduce with the pinned
model and the repository Python dependencies:

```bash
PYTHONPATH=src/g1_sim python3 tools/glim_diagnostics/motion_probe.py /path/to/unitree_g1/scene.xml
```

For a reproducible headless check, the existing live integration test can run
both Warp physics and GPU GLIM, subscribe to each stage and command forward motion at 0.4 m/s. It also
measures simulated ground-truth and GLIM odometry displacement separately for
diagnostics; no truth is supplied to SLAM. This is a **test**, not proof of trajectory or loop-closure accuracy;
it may fail or collide with scenery. It waits up to 300 wall-clock seconds for
an actual non-empty global map and prints the stage summary. It then sends one
SIGINT to noninteractive ROS launch (which forwards it to the nodes), prints
shutdown diagnostics, and requires a serialized graph and first submap. No
interactive viewer is needed. After rebuilding the GPU overlay to pick up this
launch and test update, run:

```bash
docker --context default run --rm --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e G1_TEST_GLIM=1 -e G1_TEST_GLIM_BACKEND=gpu \
  -e G1_TEST_GLIM_PHYSICS=warp_cuda -e G1_TEST_GLIM_CUDA_GRAPH=true \
  -e G1_TEST_GLIM_DEBUG=true autonomous-humanoid:glim-gpu \
  python3 -m unittest discover -s /workspace/tests -p test_glim_integration.py -v
```

`G1_TEST_GLIM_DEBUG=true` enables upstream GLIM's **very verbose trace logging**,
including a non-rotating `/tmp/glim_log.log`. It affects performance and disk
usage; use only in short disposable diagnostic containers. The summary counts
preprocessing, submap input, keyframe and global insertion log events. It is
based on pinned upstream log strings, and an incomplete log cannot prove an
absent stage; submap creation can also be forced during shutdown. A publication
attempt is not proof that RViz received nonempty map data. The live test's
separate map subscription checks the latter.

For a short interactive capture, add `--glim-debug` to the viewer command,
then **while the container is running**, summarize its logs from another
terminal:

```bash
docker --context default logs g1-sim 2>&1 | python3 tools/glim_diagnostics/summarize.py
```

Stop the diagnostic viewer promptly with Ctrl+C to limit trace logs. The
summary reports only what was present in that capture. Do not rely on changing
`debug` with `ros2 param set` during a run: upstream reads it on startup.

## IMU-to-motion consistency probe (simulation only)

For a specific test of the Warp host-mirror hypothesis, use the passive
`tools/glim_diagnostics/imu_motion_check.py` in the existing running container.
No image rebuild is needed. It subscribes only to `/g1/imu` and
`/g1/ground_truth/imu_pose`. Ground truth is **only** read for this diagnostic;
it is not published or fed to GLIM. This is a separate observer and adds some
CPU and ROS overhead. It checks accelerometer consistency, not gyro or GLIM
registration, and is not a test of map accuracy.

For each contiguous 1-s simulation-time window with exact timestamp-matched
pairs, the probe compares the change in average IMU-site truth velocity from
pose differences over the first and last approximately 0.2 s, with the
weighted integral of the published IMU specific force. It uses truth
orientation only within the diagnostic to rotate specific force to world and
assumes world gravity `[0, 0, -9.81] m/s²`; `--gravity` can change its
magnitude if the scene actually uses another value. See [ROS REP 145](https://www.ros.org/reps/rep-0145.html)
for specific-force convention. The integral's boundary weights correspond to
the velocity averaging intervals. Each complete window is printed and flushed
immediately; the final JSON summarizes the RMS and five largest window
residuals, exact-pair counts, frame errors, dropped pairs, gap resets and
approximate truth displacement/path. Path length sums sample-to-sample
movement and can include jitter; segments across large gaps are excluded and
counted. Partial windows are not analyzed. Timestamp gaps >30 ms reset a partial
window; smaller gaps can still reduce fidelity. Unmatched pending pairs are
counted when the bounded buffer overflows. Exact ROS timestamps do **not**
prove the underlying sensor calculations are physically synchronized. A residual can come from
sampling, numerical integration, finite-difference smoothing, time alignment,
incorrect gravity/orientation assumptions, or genuine sensor/motion mismatch.
There is no calibrated pass/fail threshold and no inference about cause.

Compare a fresh CPU-physics run and a fresh Warp-physics run using the same
GPU GLIM image, similar start/scene, commanded speed and safe path; the robot
motion and the two solvers are not identical, so repeat and avoid causal
claims from one run. Keep RViz and map subscribers off in both. Use distinct
output and log names. Start each run with the commands in **Build and run**,
but omit `--map-viewer`, select `--glim-backend gpu` for both and change only
`--cpu` versus `--gpu` for physics. Allow GLIM to flush on shutdown and use a
fresh `--slam-directory` each time. During each run, after startup, from the
host checkout execute (change the log name for the Warp run):

```sh
docker --context default exec -i g1-sim /glim-gpu-entrypoint.sh python3 - \
  --seconds 120 < tools/glim_diagnostics/imu_motion_check.py 2>&1 | tee ~/g1-imu-cpu-$(date +%Y%m%d-%H%M%S).txt
```

Include stationary, slow straight walking, and stationary intervals. The probe
does not command motion; stop if the simulator becomes unstable. Compare
individual moving and stationary windows, matched sample counts, accepted
window counts, gap counts, path/coverage and logged conditions—not just RMS,
which depends on the proportion of stationary time. For fair comparisons, also
capture the existing pose diagnostic and simulator performance separately, and
check that their instrumentation and routes are comparable. The probe has
ROS-free mathematical, mocked wiring and native MuJoCo free-body tests, but has
not been run on the target ROS/GPU host.
