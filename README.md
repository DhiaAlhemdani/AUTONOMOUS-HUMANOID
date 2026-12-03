# Autonomous Humanoid

A **simulation-only** humanoid project based on the [roadmap](docs/roadmap.md).
The first milestone runs the 29-actuator Unitree G1 model in MuJoCo,
publishes joint states and simulation time to ROS 2 Jazzy, and accepts joint
position targets. An optional mapping mode adds simulated IMU and RGB-D topics
and a starter RTAB-Map node. The model comes from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1),
pinned in the Dockerfile; its BSD-3-Clause license is included with the model
inside the image at `/opt/humanoid/models/unitree_g1/LICENSE`.

**Not a robot controller:** there is no balance controller, walking policy,
safety supervisor, Isaac Lab training, or hardware interface yet. The mapping
mode below is an experimental simulation pipeline, not validated autonomous
localization. The G1
may fall even from its supplied standing pose. Position targets are basic MuJoCo
actuator setpoints—not safe commands for a physical robot.

## Run the G1 simulation

On Ubuntu with Docker and the Compose plugin installed, from this repository:

```sh
docker compose build
docker compose run --rm --name g1-sim humanoid ros2 run g1_sim g1_sim
```

This runs headless on the CPU and requires neither NVIDIA Container Toolkit nor
Isaac Sim. Keep the terminal open. In a **second terminal**, enter the same
container (important: separate containers do not necessarily discover each other):

```sh
docker exec -it g1-sim /humanoid-entrypoint.sh bash
```

Inside that shell, inspect simulated joint states and time:

```sh
ros2 topic echo /joint_states --once
ros2 topic echo /clock --once
```

Send a single simulated position target, in radians:

```sh
ros2 topic pub --once /g1_sim/joint_position_commands sensor_msgs/msg/JointState \
  '{name: [left_elbow_joint], position: [0.8]}'
```

Targets are held until changed. Messages may contain a subset of joint names;
`name` and `position` must have the same nonzero length. Unknown or duplicate
names, non-finite values, and values outside model control ranges are rejected
as a whole. This validation is **not** a safety system. Stop the simulation with
Ctrl+C in the first terminal. The node advances five MuJoCo steps per timer tick,
publishes simulation-time stamps and `/clock`, but is not guaranteed to run in
real time. Consumers may enable `use_sim_time`; the simulator itself must use
wall time to avoid waiting for its own clock. Run only one `/clock` publisher per
ROS domain. This basic mode does not start the simulated sensors.


## View the simulation (Ubuntu desktop)

The viewer is optional. It displays the **same simulation** that publishes the
ROS topics, not a separate replay. Stop any existing `g1-sim` container first.
Rebuild the image after updating this repository; if Docker's build DNS cannot
resolve GitHub but the host can, use the host-network build workaround:

```sh
docker build --network=host -t autonomous-humanoid:local .
```

From a terminal in your logged-in Ubuntu desktop session, run:

```sh
./docker/run-viewer.sh
```

This needs a local X11 or XWayland display (`DISPLAY`, `/tmp/.X11-unix`) and
`xauth` installed on the host (`sudo apt install xauth` if missing). The script
copies the active X11 authorization cookie to a temporary file and passes it and
the display socket to the container; it doesn't use `xhost` or modify desktop
access permissions. **X11 access is powerful**: only run trusted container
images with this script, because an authorized client can interact with your
desktop. This does not support a pure Wayland session without XWayland or a
remote display. Software rendering is selected, so no NVIDIA Container Toolkit
is needed; rendering may be slow.

The G1 opens in MuJoCo's window. As above, open a second terminal and use
`docker exec -it g1-sim /humanoid-entrypoint.sh bash` to inspect topics or send
joint commands. Closing the window leaves the simulation running headless;
stop it with Ctrl+C in the first terminal. To run without a viewer, continue to
use the Compose command in the preceding section.


## RGB-D, IMU and initial mapping

The default mapping mode enables a torso-mounted simulated camera and IMU,
three simple landmarks, and RTAB-Map. **By default it uses perfect MuJoCo
ground-truth poses as odometry**, not visual odometry, sensor fusion, or a
learned policy. The optional RGB-D visual-odometry sweep is described below.
IMU orientation is marked unavailable; gyro and acceleration are published, but
the RTAB-Map configuration does not fuse the IMU. With no locomotion controller,
the stationary robot sees only a limited part of the environment. This is a
wiring milestone, not a complete SLAM benchmark or navigation stack.

Stop any previous `g1-sim` container, then rebuild after pulling the latest code.
For the Ubuntu Docker Engine setup described above:

```sh
docker --context default build --network=host -t autonomous-humanoid:local .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --mapping
```

The last command starts both the MuJoCo viewer and RTAB-Map. As before, a second
terminal can access the **same container**:

```sh
docker --context default exec -it g1-sim /humanoid-entrypoint.sh bash
ros2 topic echo /g1/imu --once
ros2 topic echo /g1/camera/camera_info --once
ros2 topic hz /g1/camera/rgb/image_raw
```

Stop `ros2 topic hz` with Ctrl+C. RTAB-Map publishes status on `/rtabmap/info`
and the occupancy grid on `/rtabmap/map` when available. Camera RGB (`rgb8`),
registered depth (`32FC1`, metres), and camera info share a timestamp and the
`camera_optical_frame` frame. Image size is 320×240; camera rendering is scheduled
every ten physics timer ticks (nominally 10 Hz), and IMU/TF every tick. Actual
rates may be lower with software rendering. The ground-truth TF tree is
`odom → base_link`, `odom → imu_link`, and `odom → camera_optical_frame`; RTAB-Map
may publish `map → odom`. The ground-truth sensor frames reflect torso movement.

The viewer script stores the database in Docker volume `g1-rtabmap`, mounted at
`/data`; it persists after the container stops. Stop mapping with Ctrl+C, allowing
RTAB-Map to close its database. In normal mapping mode, existing data is reused on
the next run. Closing just the viewer window leaves the simulation running headlessly.

For a headless alternative (same named volume):

```sh
docker --context default run --rm -it --name g1-map -v g1-rtabmap:/data \
  autonomous-humanoid:local ros2 launch g1_sim mapping.launch.py
```

Don't run both examples simultaneously in the same ROS domain: they publish the
same topics and clock. To inspect the headless container, replace `g1-sim` with
`g1-map` in the `docker exec` command above.


### Scripted mapping sweep (not walking)

This optional test sweeps the G1's **base pose kinematically** 1.2 metres forward
over 20 simulated seconds, then holds the final pose. Joints are frozen; physics,
foot contact, balance and locomotion are **not simulated** in this mode. Joint
commands are rejected and the IMU topic is disabled because the scripted pose does
not produce physically meaningful inertial measurements. RTAB-Map still uses
perfect simulation ground-truth poses—not visual odometry or sensor fusion.

Stop the previous container, then run:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --mapping-sweep
```

Each sweep defaults to a **new** uniquely named `/data/rtabmap_sweep_*.db` in
the persistent `g1-rtabmap` Docker volume. The normal `rtabmap.db` is not deleted
or reused. The selected database path appears in the launch output. Let the sweep
run until the log says it is complete. Twenty seconds is simulation time; on
software rendering this may take longer in wall-clock time.

In a second terminal, inspect the ground-truth X position and the map graph IDs:

```sh
docker --context default exec g1-sim /humanoid-entrypoint.sh \
  ros2 topic echo /g1/ground_truth/base_pose --field pose.position.x --once

docker --context default exec g1-sim /humanoid-entrypoint.sh \
  ros2 topic echo /rtabmap/mapGraph --field poses_id --qos-durability transient_local --once
```

The position should progress from approximately 0 to 1.2 m. A graph with multiple
pose IDs indicates RTAB-Map added nodes; if it remains at one, inspect the launch
logs rather than assuming mapping worked. To run headlessly, use the `g1-map`
command above with `motion_mode:=kinematic_sweep` appended. You can override
`database_path` explicitly, but doing so can reuse or modify the chosen database.

### View the sweep map in RViz

After updating the checkout, rebuild the image (the viewer needs the RViz package).
With Docker context `default`, use the same host-network workaround if necessary:

```sh
docker --context default build --network=host -t autonomous-humanoid:local .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --mapping-sweep --map-viewer
```

This opens both MuJoCo and RViz in the same container. In RViz the fixed frame is
`map`; use the **Occupancy Grid**, **Assembled Map Cloud**, and **G1 Visual
Model** checkboxes to show layers separately or together. The G1 display uses
the actual MuJoCo visual meshes and poses as markers; it is not a URDF or a
robot-state-publisher model. Its link poses are simulation ground truth in
`odom`, rendered in `map` through RTAB-Map's TF. Orbit and zoom with the mouse.
The 2D
occupancy grid is a top-down projection; the point cloud shows the 3D occupancy
points (sweep mode requests `Grid/3D=true`). Watch for wall shape, duplicated or
smeared surfaces and missing regions as the sweep moves. A nonempty graph or map
is not itself proof of accurate mapping. Software rendering of two windows and
map assembly may slow the simulation; allow time for data to appear.

If MuJoCo exits with an X11 `MIT-SHM` / `X_ShmPutImage` error, you can try
sharing the host IPC namespace for this one container:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --mapping-sweep --map-viewer --host-ipc
```

`--host-ipc` is an **opt-in troubleshooting workaround**, not the default. It
reduces isolation by exposing host IPC resources to the container; use it only
with a trusted image and stop the container when finished. It may not resolve
every X11 rendering failure. No image rebuild is needed to use this script flag.

The displays subscribe to `/rtabmap/map` and `/rtabmap/cloud_map` with reliable,
transient-local QoS. Map generation is subscriber-driven: if a display is empty,
ensure it is enabled, wait for frames, check its RViz status and the mapper logs.
A missing `map` frame while RTAB-Map starts is normal; persistent errors are not.
RViz closing does not stop the mapping process; stop the launch with Ctrl+C.
The normal mapping mode also supports `--mapping --map-viewer`, but it does not
force 3D grid generation. This starts a **new** live run, not a replay of your
previous sweep database; the earlier database remains in the persistent volume.

For direct ROS launches, `map_viewer:=true` enables RViz independently of the
MuJoCo `viewer` argument. It also enables visual markers by default; set
`robot_visuals:=false` to disable them or `robot_visuals:=true` to publish them
without RViz. The marker mesh file URLs point to the installed Menagerie assets
inside the container; a remote RViz would need the same paths and files. Both
windows require a graphical display. All of this still uses ground-truth
odometry, not VIO, walking, balance, or a trained policy.

### Experimental RGB-D visual odometry sweep

This separate mode estimates motion from RGB and depth using RTAB-Map's
`rgbd_odometry`; it does **not** fuse the IMU and is not VIO. Ground truth is
published solely for comparison: it is not supplied as odometry, a TF guess,
or a correction to the visual estimator or mapper. The mapper synchronizes the
estimated odometry topic with RGB-D frames. The sensor-to-base transforms are
computed from MuJoCo's simulated robot kinematics. The estimated `odom` frame is
not the ground-truth world frame.

To improve feature availability, this mode applies deterministic brightness
patches to the same wall and boxes; the textures preserve their red, blue and
gray color families, but are patterned rather than solid. Their geometry is
unchanged. The previous experimental version used multicolored textures, so VO
results across the two versions are not directly comparable. After a five
simulated-second stationary warmup, the usual 20 simulated-second, 1.2 m
nonphysical sweep runs and then holds. As before, there is no walking, physics,
IMU output or balance in the sweep. Software rendering and visual odometry can
run slower than real time, and tracking may fail despite the textures.

Stop the old container, rebuild after pulling, and start the VO sweep:

```sh
docker --context default build --network=host -t autonomous-humanoid:local .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --mapping-sweep --map-viewer --visual-odometry --host-ipc
```

`--host-ipc` remains an opt-in workaround that reduces container isolation;
omit it if not needed. Each VO sweep gets a new `/data/rtabmap_vo_sweep_*.db`
in the existing Docker volume, without overwriting earlier maps. The G1 marker
model follows the latest available **estimated** base pose in this mode; its
articulated shape is still taken from simulated ground-truth joint kinematics.
RViz uses the latest available transform rather than the marker's simulation
stamp to tolerate VO processing latency. The display may therefore lag and show
a stale pose when tracking is lost: consult the VO report, not the model alone.
VO starts at its own arbitrary origin (typically the initial base pose), so the
occupancy grid's zero-height plane need not coincide with the simulated floor and
can obscure part of the model. Toggle **Occupancy Grid** off to inspect the robot.
If it is still absent, check the **G1 Visual Model** status in RViz for TF or mesh
errors and confirm visual odometry is tracking.
Direct launch uses `motion_mode:=kinematic_sweep odometry_source:=visual`;
visual odometry is currently restricted to the sweep.

To use the original **solid colors** instead, add `--plain-scene` to the VO
viewer command (or use `vo_textures:=false` with a direct launch). This removes
feature textures and may cause visual tracking to fail or drift. It does not
change the earlier ground-truth-odometry modes.

A comparison node starts with the sweep and keeps a bounded history. Wait for the
sweep completion message and allow processing to catch up. While the container
is still running, inspect its latest report in another terminal:

```sh
docker --context default exec g1-sim /humanoid-entrypoint.sh \
  ros2 topic echo /g1/visual_odom_comparison --qos-durability transient_local --full-length --once
```

The report pairs VO messages with camera-sample ground truth at **identical
simulation timestamps**, anchors each trajectory to its first matched pose,
and reports matched-sample count, start/end timestamps, matched ground-truth
and VO displacements, translation error (latest, RMSE, maximum), and latest
rotation error. `lost_frames`, invalid messages, evicted unmatched samples,
last VO status/time, and the last matched timestamp expose gaps and failures.
An empty `metrics` value or very small matched ground-truth displacement does
not establish tracking; the node may have missed startup or tracking may have
been lost. A report ending before the robot finished doesn't cover the entire
sweep. Errors cover matched samples only and can exclude lost intervals; do not
interpret a low RMSE alone as success. The report is live and resets when the
container stops; it is not saved in the map database. For detailed diagnostics,
inspect launch logs for odometry lost or synchronization warnings.

`g1_evaluate_map` below is **ground-truth-odom only** and deliberately refuses
this VO mode because VO `odom` is not the MuJoCo world frame. This avoids a
misleading scene-distance comparison without a valid world-frame alignment.

### Compare the live map with the known scene

While the same sweep container is **still running**, wait for the completion
message and for the RViz map and graph to settle. In a second terminal run:

```sh
docker --context default exec g1-sim /humanoid-entrypoint.sh \
  ros2 run g1_sim g1_evaluate_map
```

In ground-truth-odometry mode only, this subscribes to the live
`/rtabmap/cloud_map` (it does not read a saved DB),
transforms it to the MuJoCo `odom` frame using the **latest** map-to-odom TF,
and compares each finite point to the nearest surface of the known floor, two
boxes, or wall. It reports median and 90th-percentile distances, the fraction
within 0.10 m, and nearest-surface assignment counts. It also divides the wall's
front face into 0.10 m cells and counts cells with a point within 0.10 m of the
face. Cloud and TF timestamps are printed: because the latest TF may not be from
the cloud's exact timestamp, use these numbers only after the map has settled.
The tool waits up to 45 wall-clock seconds for a nonempty cloud and TF; adjust
with `--timeout 90` if needed.

These are **descriptive checks**, not pass/fail scores. The wall cell denominator
includes occluded and out-of-view areas, and the closest-surface test can give
credit to points near the wrong surface (including the infinite floor). Voxel
size, segmentation, image coverage, and the chosen 0.10 m threshold affect the
results. This assumes the unmodified mapping scene and perfect ground-truth
odometry; it does not measure VIO, general SLAM accuracy, or full completeness.
The report uses the current live map, so rerun it after changes to see a new
snapshot. Press Ctrl+C in the original terminal to stop after inspection.

To run all simulation and ROS integration tests inside the image:

```sh
docker --context default run --rm -e G1_TEST_RENDER=1 -e G1_TEST_MAPPING=1 \
  autonomous-humanoid:local python3 -m unittest discover -s /workspace/tests -v
```

The upstream ROS entrypoint behavior is preserved by `/humanoid-entrypoint.sh`,
which sources ROS and the built workspace. You can start a shell with
`docker compose run --rm humanoid`. There is no privileged mode, device access,
host networking, or GPU access by default.


## Troubleshooting interrupted package downloads

If your network drops large downloads during `docker build`, you can prefetch the
pinned x86-64 / Python 3.12 ONNX Runtime and MuJoCo wheels on the host:

```sh
python3 scripts/fetch_wheels.py
# Or fetch just one: python3 scripts/fetch_wheels.py onnxruntime
docker --context default build --network=host -t autonomous-humanoid:local .
```

The helper retries interrupted downloads using HTTP Range requests when supported,
resumes from `.part` files, and moves a wheel into place only after its byte count
and SHA-256 match `wheelhouse/SHA256SUMS`. Rerun it to resume if attempts run out.
The Docker build checks the hashes again before using the local wheels. Unknown
wheels are not used. Wheels and partial files are ignored by Git and should not be
committed. A bad existing wheel or a hash mismatch stops the build/download; inspect
and remove the indicated file before retrying. Never bypass integrity checks.

This is **not an offline build**: Docker still needs network access for the base
image, apt packages, other Python dependencies, and the pinned G1 model. Servers
that do not support Range requests will restart a download rather than resume it.
If downloads keep failing, check your network connection or proxy configuration.

## GitHub Actions and GHCR

[The workflow](.github/workflows/docker.yml) builds and tests the image on pull
requests to `main`. Pushes to `main`, version tags such as `v1.0.0`, and manual
runs also publish to `ghcr.io/dhiaalhemdani/autonomous-humanoid`, using
`GITHUB_TOKEN` with `packages: write`. Main gets `main`, `latest`, and SHA tags;
version tags get semantic-version and SHA tags. Manual runs publish branch and
SHA tags (and `latest` on the default branch). A release version may also receive
`latest`. Publishing requires Actions package-write permission and, for an
existing package, repository access. Manage visibility in GitHub package settings.

After a successful publish:

```sh
docker pull ghcr.io/dhiaalhemdani/autonomous-humanoid:latest
docker run --rm -it ghcr.io/dhiaalhemdani/autonomous-humanoid:latest
```

Private packages require GHCR authentication. CI builds for x86-64; Isaac Lab,
Newton, GPU access, and any policy-transfer validation remain separate future work.
