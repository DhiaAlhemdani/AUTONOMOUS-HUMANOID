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
wrapper v1.2.0 (`dc567a1d17c69a6deb8e2f275d0d5c90af6990b0`). CPU-only
GLIM, local submapping, global mapping and the ROS TF/map extension are built.
The build copies its GTSAM and gtsam_points into `/opt/glim-deps` and pins
CMake and GLIM's runtime loader to that prefix: ROS Jazzy may also provide an
incompatible `libgtsam.so.4`. Other simulator nodes keep their ROS library path.
Source licenses are retained in the image; GLIM is MIT licensed
([license](GLIM_LICENSE.txt)). The normal simulation image and parked Layer 0
experiments remain available unchanged.

## Build and run

The following commands are for a Docker host with ROS GUI/X11 access. The build
can take considerable time and disk space. `GLIM_BUILD_JOBS` defaults to one to
limit memory use. The GLIM image is separate from the ordinary simulation
image; rebuild both after changing simulator code. The CPU option below applies
to simulator physics as well as the GLIM CPU stack. Use a new run directory for
every run. Do not run another SLAM/TF authority in the same ROS domain.

```bash
docker --context default build --network=host -t autonomous-humanoid:sim .
docker --context default build --network=host -f docker/Dockerfile.glim -t autonomous-humanoid:glim .
docker/run-viewer.sh --cpu --glim-slam --slam-directory /data/glim-$(date +%Y%m%d-%H%M%S) --map-viewer --control-panel
# In a second terminal while the viewer is running, use this only if not using the control panel:
# docker exec -it g1-sim /glim-entrypoint.sh ros2 topic pub -r 5 /g1/cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.25}}'
# Optional live smoke test, in the built GLIM image (can take several minutes):
docker run --rm -e G1_TEST_GLIM=1 autonomous-humanoid:glim python3 -m unittest discover -s /workspace/tests -p test_glim_integration.py -v
```

Allow several seconds of simulation time for IMU initialization before commanding
motion. Use Ctrl+C and allow GLIM time to flush its results. Outputs are saved to
`dump/` within the new directory in the persistent `g1-rtabmap` Docker volume.
The occupancy-like reference grid in RViz is **not a measured occupancy map**;
the GLIM global point cloud may appear only after submaps are produced. The
control panel or continuous `/g1/cmd_vel` stream moves the simulated robot;
the controller's command timeout is not a hardware safety feature.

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

**Status:** pinned GTSAM, gtsam_points and GLIM core were built natively in
this workspace. A native smoke test loaded all three CPU modules and
preprocessed one recorded simulator scan (2,119 input and output points, all
relative times zero). This does not run SLAM or validate accuracy. The image
build, ROS wrapper and live test have not been executed here because Docker
and ROS are unavailable. The linkage guard was tested natively with a competing
same-SONAME library; the bridge and launch contract have ROS-free tests. The
opt-in integration test checks delivery,
nonempty odometry/map, TF, and shutdown dump, but does not establish trajectory
or loop-closure accuracy. The profile, CPU performance, shutdown persistence,
map geometry and behavior during tracking loss must be checked on the target
host; simulator truth must be used only for separate evaluation.
