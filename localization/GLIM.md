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
allow GLIM time to flush its results. Outputs are saved to `dump/` in the new
directory within the persistent `g1-rtabmap` Docker volume. The RViz reference
grid is **not a measured occupancy map**; the global point cloud may appear
only after submaps are produced. The controller's command timeout is not a
hardware safety feature. Do not run another SLAM/TF authority in the same ROS
domain.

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

**Status:** the new GPU image, CUDA build, kernel probe, ROS wrapper and live
GPU SLAM have **not** been built or run here: this workspace has no Docker,
ROS, CUDA toolkit or NVIDIA GPU. Only configuration and selection logic have
been checked for the GPU path.

Previously, pinned GTSAM, gtsam_points and GLIM CPU core were built natively in
this workspace. A native smoke test loaded all three CPU modules and
preprocessed one recorded simulator scan (2,119 input and output points, all
relative times zero). This does not run SLAM or validate accuracy. The CPU image
build, ROS wrapper and live test have not been executed here because Docker
and ROS are unavailable. The linkage guard was tested natively with a competing
same-SONAME library; the bridge and launch contract have ROS-free tests. The
opt-in integration test checks delivery,
nonempty odometry/map, TF, and shutdown dump, but does not establish trajectory
or loop-closure accuracy. The profile, CPU performance, shutdown persistence,
map geometry and behavior during tracking loss must be checked on the target
host; simulator truth must be used only for separate evaluation.
