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

The optional `docker/Dockerfile.glim-gpu` builds pinned CUDA-enabled
`gtsam_points`, GLIM, and its ROS wrapper on top of the CPU overlay. CUDA
Toolkit 12.6.3 comes from NVIDIA's development image. The default CUDA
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
docker --context default exec -i g1-sim /humanoid-entrypoint.sh python3 - --seconds 90 \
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
