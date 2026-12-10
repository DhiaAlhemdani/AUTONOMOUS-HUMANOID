# Autonomous Humanoid

A **simulation-only** humanoid project based on the [roadmap](docs/roadmap.md).
The first milestone runs the 29-actuator Unitree G1 model in MuJoCo,
publishes joint states and simulation time to ROS 2 Jazzy, and accepts joint
position targets. An optional mapping mode adds simulated IMU and RGB-D topics
and a starter RTAB-Map node. An opt-in dual 3D LiDAR mode adds simulated
first-return scans. The model comes from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1),
pinned in the Dockerfile; its BSD-3-Clause license is included with the model
inside the image at `/opt/humanoid/models/unitree_g1/LICENSE`.

**Simulation only:** an experimental opt-in walking policy is available, but
there is no validated balance/safety controller, autonomous navigation,
Isaac Lab training pipeline, or hardware interface. The mapping
modes below are experimental simulation pipelines, not validated autonomous
localization. The G1
may fall even from its supplied standing pose. Position targets are basic MuJoCo
actuator setpoints—not safe commands for a physical robot.

## Project areas and parked Layer 0

The repository now has five areas: [localization](localization/),
[navigation](navigation/), [motion generation](motion_generation/),
[whole-body control](whole_body_control/), and
[security supervisor](security_supervisor/). The latter four are placeholders,
not implemented safety or autonomy capabilities. Our earlier Layer 0 work is
parked, not removed. A distinct full-SLAM candidate, GLIM, is documented in
[localization/GLIM.md](localization/GLIM.md). Its upstream system has published
benchmark results. An optional Docker overlay and simulator launch are integrated,
but the complete image and simulator adapter have not been validated here.

## Run the G1 simulation

On Ubuntu with Docker and the Compose plugin installed, build the unified
simulation image as described in the GPU section, then run from this repository:

```sh
docker compose run --rm --name g1-sim humanoid ros2 run g1_sim g1_sim
```

This runs headless with CUDA physics and requires NVIDIA Container Toolkit. The
GPU service does not silently fall back to CPU. For an explicit CPU-only run,
use `docker compose run --rm --name g1-sim humanoid-cpu ros2 run g1_sim g1_sim`
using the same `autonomous-humanoid:sim` image. Keep the terminal open. In a **second
terminal**, enter the same container (important: separate containers do not necessarily discover each other):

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
Rebuild the simulation image after updating the repository,
using the commands in the GPU section below.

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
remote display. The default requests GPU physics and hardware rendering (the
actual renderer depends on your graphics setup). Use `./docker/run-viewer.sh --cpu`
for CPU physics and software rendering without NVIDIA Container Toolkit.

The G1 opens in MuJoCo's window. As above, open a second terminal and use
`docker exec -it g1-sim /humanoid-entrypoint.sh bash` to inspect topics or send
joint commands. Closing the window leaves the simulation running headless;
stop it with Ctrl+C in the first terminal. To run without a viewer, continue to
use the Compose command in the preceding section.


## Experimental NVIDIA GPU physics

The default viewer and Compose simulation use CUDA to step the original G1
model with MuJoCo Warp. A short smoke test and viewer run succeeded on an RTX
2060; this remains experimental and is not a validation of long trajectories or
locomotion. The same image supports explicit CPU runs.
It uses the GPU for physics integration; it copies state back to a CPU MuJoCo
mirror for kinematics, sensor reconstruction, LiDAR raycasts and the existing
viewer. CPU `mj_forward` recomputes sensor quantities, so this is not an
all-GPU pipeline or a validated GPU IMU. Rendering requests hardware OpenGL
by default, but the actual renderer depends on host graphics setup; CUDA
physics does not prove GPU rendering. Performance may be slower than CPU for a
single robot due to kernel launches and readbacks. The first run compiles CUDA
kernels and may take minutes. The GPU commands keep compiled kernels in the
`g1-warp-cache` Docker volume, separate from maps. One controlled GPU walking
trial passed, but long-run stability, contact equivalence, and real-time use
remain unvalidated.

Prerequisites are an NVIDIA driver, a CUDA-capable GPU and NVIDIA Container
Toolkit configured for Docker `--gpus`. The toolkit/runtime must actually pass
through the GPU; a listed runtime alone doesn't prove it works. Build the
single CPU/GPU image:

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
```

If large downloads are interrupted during the image build, prefetch the pinned
Python 3.12/x86-64 GPU wheels on the host, then rerun the build:

```sh
python3 scripts/fetch_wheels.py gpu
docker --context default build --network=host -t autonomous-humanoid:sim .
```

If the helper exhausts its retries, run it again: it resumes `.part` files and
reuses complete wheels. It checks byte counts and SHA-256 before promoting a
wheel; the image build checks the SHA-256 again. A mismatch stops the process;
never disable integrity checks. Downloaded wheels in `gpu-wheelhouse/` are
ignored by Git and are not added as image layers. This does not make the whole build
necessarily offline: the ROS base image and other dependencies are separate.

The image sets `G1_PHYSICS_BACKEND=warp_cuda`, the default for the ROS
node and mapping launch. CPU Compose and viewer runs explicitly set `cpu`;
direct `docker run` users can pass `-e G1_PHYSICS_BACKEND=cpu`. Explicit ROS
parameter/launch arguments also select `cpu`; the Python `G1Simulation` API
retains its CPU default.
`docker/run-viewer.sh` defaults to GPU, accepts `--gpu` explicitly, and uses
`--cpu` for CPU-only or unsupported fixture modes. There is no automatic CPU
fallback if CUDA is unavailable.

After confirming the new image works, you may remove the old CPU-only tag with
`docker image rm autonomous-humanoid:local` if it is no longer used. This does
not remove map or Warp-cache volumes.

The unified image installs pinned MuJoCo MJX 3.3.7 and Warp 1.9.1. MJX's
bundled MuJoCo Warp uses CUDA for physics; CPU JAX is installed as a package
import dependency, not as the physics device. The GPU backend refuses to fall
back to CPU when CUDA is unavailable. Run this headless smoke test first:

```sh
docker --context default run --rm --gpus all -v g1-warp-cache:/var/cache/g1-warp \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e G1_TEST_GPU=1 \
  autonomous-humanoid:sim python3 -m unittest discover -s /workspace/tests -p test_warp_physics.py -v
```

The test checks a CUDA device, G1 stepping and a joint command; a passing result
is not proof of walking stability or long-term physical equivalence. It prints
`GPU PHYSICS VERIFIED DEVICE: cuda:0` and the GPU name. If it fails or runs out
of GPU memory, retain the output; do not assume it used the GPU. Once it passes,
try the viewer:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh
```

Look for `GPU_PHYSICS backend=warp_cuda device=cuda:0` in its output. You can
also inspect `nvidia-smi` on the host. The default viewer does not enable the
experimental walking policy, and the robot may fall. The GPU mode currently supports untethered `physics`
only: the separate scripted tethered SLAM, fusion ablations and kinematic sweep
stay on the CPU and require `--cpu`. Experimental walking SLAM uses GPU physics
as described below. `--mapping` with GPU is a sensor-scene option with
**ground-truth odometry**, not the validated sensor-driven SLAM fixture. Don't
compare its performance or map quality to the earlier tethered tests without
separate validation. The CPU mirror and GPU state use different numeric
precision; results need not be bitwise identical. Joint position targets are sent
to the GPU, but viewer-applied perturbation forces and edits to the CPU mirror
are not synchronized back to it. Collision/constraint capacity
checks stop the run if a fixed buffer fills, but are not a safety guarantee.


## Experimental untethered locomotion (simulation only)

The optional `--locomotion` mode runs Unitree RL Lab's pretrained 29-DoF
velocity policy at 50 Hz. Physics runs on CUDA by default; ONNX inference and
the MuJoCo state mirror run on the CPU. The policy receives simulated pelvis
orientation, angular velocity and joint state directly from MuJoCo; these are
**ground-truth simulator state**, not a validated onboard state estimator. The
controller changes the model's initial joint pose and PD gains to match the
policy's published deployment contract. The original Menagerie model and Warp
backend still differ from the training environment. Source, pinned revision,
policy hash, deployment contract and Apache-2.0 license are included alongside
the policy in `src/g1_sim/g1_sim/assets/unitree_velocity_v0/`.

A short GPU trial and interactive run completed standing, forward walking, a
moving turn and stopping; long runs, contact fidelity and velocity tracking have
**not** been validated. No hardware
interface or safety supervisor is provided. The policy is flat-ground only;
falls and drift are possible, especially on obstacles or after disturbances.
Do not use this code on a real robot.

After pulling the current code, **rebuild the image** using the build
command above (the policy is included). Run this headless
GPU evaluation before trying interactive commands:

```sh
docker --context default run --rm --gpus all \
  -v g1-warp-cache:/var/cache/g1-warp -v g1-rtabmap:/data \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility autonomous-humanoid:sim \
  python3 /workspace/scripts/evaluate_locomotion.py --output /data/locomotion-gpu-01.json
```

The script prints a JSON report, refuses to overwrite an existing output file,
and exits nonzero on a failed threshold or error. It uses simulation ground truth
**only to evaluate** standing, forward travel, a moving turn and stopping over
18 simulated seconds. Checks include height/uprightness, forward distance, yaw
change, last-second standing/stopping path length, and stopped yaw drift. A passing report is a
single nominal trial, not evidence of robustness. The turn command includes
forward velocity because the policy's in-place turn response was weak in the CPU
reference. Simulation can run slower than wall time; the first run may compile
additional kernels.

Once that test passes, start the interactive viewer:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --locomotion
```

The policy begins with zero velocity requested. From a **second terminal**, send
a continuous body-frame command (m/s, m/s, rad/s):

```sh
docker --context default exec -it g1-sim /humanoid-entrypoint.sh bash
ros2 topic pub -r 5 /g1/cmd_vel geometry_msgs/msg/Twist \
  '{linear: {x: 0.4, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}'
```

Use Ctrl+C to stop publishing; after one wall-clock second without a valid message
the controller requests zero velocity (not an emergency stop). For a moving
left turn, publish `linear.x: 0.3` with `angular.z: 0.2` instead. The simulation
accepts x in [-0.5, 1.0], y in [-0.3, 0.3] and yaw in [-1.0, 1.0] in this simulation.
Yaw beyond the published policy range [-0.2, 0.2] rad/s is an explicit, unvalidated
simulation override and can cause falls or mapping failure. Out-of-range,
non-finite or non-planar commands are rejected. Joint-position commands are
rejected while this policy controls the joints. There is no real-time scheduling
guarantee, collision avoidance, fall recovery or safety system.

The standalone mode does not start mapping. An experimental walking SLAM mode
is described below; autonomous waypoints are not implemented. The scripted
tethered SLAM/fusion and sweep modes remain separate CPU-only fixtures and
require `--cpu`.

### Simulation control panel

An optional desktop panel publishes `/g1/cmd_vel` for the experimental
locomotion controller. Rebuild the image as above after updating the checkout.
For standalone walking, run:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --locomotion --control-panel
```

Or add `--control-panel` to a `--walking-slam` run (and use a **new** map
folder):

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --walking-slam \
  --slam-directory /data/walking-slam-02 --map-viewer --control-panel
```

Hold a direction button with the mouse to move; release it, move the pointer
out of the button, or focus another window to request zero velocity. Left/right
are **forward-moving** turns, not in-place rotation. Speed and yaw sliders set
bounded requested velocities; the panel defaults to **0.4 m/s forward** and
**0.2 rad/s yaw**, and caps reverse at 0.5 m/s. The slider still permits up to
1.0 rad/s; anything above 0.2 rad/s exceeds the policy's published range and
is unvalidated. Higher-speed requests, especially during turns, are also
unvalidated and may cause falls or SLAM loss; even the defaults do not guarantee
stability or actual speed. The panel also
shows SLAM status when available. Status counts and subscriber detection do
not confirm controller health, map quality, or localization accuracy.

The panel only sends commands while a button is held; STOP and closing it send a
zero command. If its stream is interrupted the simulator's default one-second
watchdog requests zero. **This is not an emergency stop or safety controller.**
It cannot override another `/g1/cmd_vel` publisher, and a delayed or lost stop
may allow motion until the watchdog acts. Stop other velocity publishers before
using the panel and keep watching the simulator. Closing the panel does not
stop the simulation. This workflow requires a local X11/XWayland display; GPU
physics remains the default, and `--cpu` is available explicitly.

Direct ROS launch users can pass `control_panel:=true` to
`walking_slam.launch.py`, or use `locomotion_panel.launch.py` for standalone
locomotion. The panel can also be started separately inside an already running,
rebuilt GUI container with `docker --context default exec -it g1-sim
/humanoid-entrypoint.sh ros2 run g1_sim g1_control_panel`.

### Experimental GPU walking with sensor-driven mapping

`--walking-slam` combines the velocity policy with untethered CUDA physics,
dual 3D LiDAR, ICP odometry and RTAB-Map. The default RTAB-Map ICP backend also
uses RGB-D; KISS mode disables RGB-D as described below. It creates a
fresh map; localization, IMU-fused walking odometry and SLAM accuracy evaluation
are **not** enabled in this first integration. The IMU is published but not
fused in this ICP mode. With the default RTAB-Map ICP backend, ICP gets RGB-D
geometry and LiDAR hits; RTAB-Map gets RGB-D and a merged scan. Neither backend
is fed a ground-truth world pose. The simulated
sensor-to-torso transforms do use exact simulator kinematics, and the policy
itself uses privileged simulator state. This is not an entirely sensor-only
robot stack or a validated real-world system.

After pulling, rebuild the image with the build command above, then start
with a **new** `/data` directory (existing directories are never overwritten):

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --walking-slam \
  --slam-directory /data/walking-slam-01 --map-viewer
```

#### Experimental KISS-ICP odometry

`--kiss-icp` selects the pinned MIT-licensed KISS-ICP ROS 2 front end instead
of RTAB-Map's ICP odometry; it is still an ICP method, not LiDAR–IMU fusion.
Only KISS publishes `odom → g1_tracking_link`; RTAB-Map remains the graph
mapper and publishes `map → odom`. KISS sees only the simulated dual-LiDAR
hits transformed into the torso tracking frame using simulator kinematics. In
KISS walking mode, **RGB-D rendering, image/camera-info publishers and camera TF
are disabled by default**. RTAB-Map uses scan-only callbacks on that same
tracking-frame LiDAR topic and odometry TF; it does not subscribe to RGB-D.
LiDAR still runs at the same nominal 10 Hz simulation cadence. No ground-truth
world pose is fed to either estimator. Scans are instantaneous, have XYZ fields
only, and deskew is disabled; simulated scan timing is not fabricated. Removing
RGB-D does not change KISS's original LiDAR-only input or establish that its
previous odometry drift is fixed; scan-only mapping is not yet validated.
For a future direct ROS launch comparison, `rgbd:=true` restores the previous
RGB-D path. The default `rgbd:=auto` keeps RGB-D enabled for non-KISS modes.

The uninstrumented KISS package built on ROS Jazzy in one user trial, but its
odometry diverged. The registration-instrumented build has not yet been
validated end to end.
Rebuild before testing, save both logs in the workspace, and use a new map
folder. From the repository root in a bash shell:

```bash
set -o pipefail
stamp=$(date +%Y%m%d-%H%M%S)
docker --context default build --network=host -t autonomous-humanoid:sim . 2>&1 | tee "kiss-build-$stamp.log"
# Run this only if the build succeeded. Stop with Ctrl+C after the trial.
DOCKER_CONTEXT=default ./docker/run-viewer.sh --walking-slam \
  --slam-directory "/data/kiss-$stamp" --map-viewer --control-panel \
  --kiss-icp --cuda-graph --icp-evaluate --kiss-registration-diagnostics \
  2>&1 | tee "kiss-walking-$stamp.log"
```

Check the build result before running. In a shell that does not stop on error,
run the two commands separately. Evaluation uses ground truth only for an
independent aligned trajectory report, never for SLAM. `icp_loss_transitions`
and `icp_info_lost_updates` are `null` for KISS because the wrapper does not
provide RTAB-Map's loss signal. Fresh output or a visible robot **does not prove
tracking or accuracy**; stop moving if odometry goes stale or appears wrong.
The subscriber-only monitor logs `G1_KISS_DIAGNOSTICS` with bounded scan,
odometry-increment and per-LiDAR coverage histories. The optional truth evaluator
reports the first aligned error above 0.5 m or 10 degrees; correlate timestamps
in the diagnostic log, not callback order. `--kiss-registration-diagnostics`
adds a local diagnostic-only patch to the pinned KISS source and emits one
`G1_KISS_REGISTRATION` JSON record per processed scan, keyed by exact
`stamp_sec` and `stamp_nanosec`. It reports the input and voxelized source point
counts, current correspondence distance, first and last **pre-update** ICP
correspondence counts, unweighted point-to-point RMSE, update norm, iteration
count, convergence flag, and diagonal-normalized weighted Hessian extremal
eigenvalues. `null` means unavailable, including bootstrap or degenerate cases.
These values describe the registered local map, not truth or map accuracy; the
Hessian spectrum depends on coordinates and is not a tracking-confidence score.
The patch does not gate registration, change the motion guess, reset odometry,
or publish TF; added computations and logging may affect timing. A converged
ICP can still be wrong. A sparse cloud, odometry timestamp gap or a large pose increment latches
`G1_KISS_DIAGNOSTIC_EVENT` and a panel warning to stop moving. These are heuristic
checks: they can false-alarm or miss slow drift. They do not stop the robot,
suppress TF, reset odometry, or prove tracking; restart in a new map directory
for a new trial. Do not reset odometry while mapping. Direct ROS launch uses
`odometry_backend:=kiss` and optionally `kiss_registration_diagnostics:=true`;
the legacy ICP smoothing and LiDAR-only comparison
flags are incompatible with this mode. With `--kiss-icp`, evaluation remains
opt-in. FAST-LIO2 is **not implemented**: it needs an explicit instantaneous
scan path and verified LiDAR–IMU timing/extrinsics, plus a compatible ROS 2
build; its upstream license is GPL-2.0.

#### Record and compare identical scans offline

`--kiss-record-scans` opts into a separate subscriber that stores the actual
KISS input topic `/g1/fusion/lidar_geometry` (the dual-LiDAR cloud in
`g1_tracking_link`, **not** `/g1/lidar/combined`, which is in `base_link`) and
independent evaluation truth in `kiss-scans.sqlite` inside the fresh SLAM run
directory. Only the packed XYZ bytes and exact timestamps are used for replay;
the recorder validates the fixed frame and layout. A clean shutdown writes
counts, SHA-256 hashes and timestamp-gap statistics. The recorder uses bounded
queues and streaming SQLite writes, stops the run on an error, and caps the
recording at 10 minutes of simulation time or 2 GiB of scan bytes. Abruptly
killed, malformed or incomplete files are rejected. Recording is opt-in and
may affect timing; a DDS subscriber can miss samples, especially during startup
or overload. The saved stream is not guaranteed to be identical to what the
live KISS subscriber received. Gaps are reported, but cannot prove whether DDS
lost samples. Check `G1_KISS_RECORDING_CLOSED` and live registration stamps.

After a fresh trial and orderly Ctrl+C shutdown, run the offline comparison
with the same Docker image, using the same `stamp` as the trial above:

```bash
# Add --kiss-record-scans to the walking command above; use a new run directory.
# Then, with the viewer stopped:
docker --context default run --rm -v g1-rtabmap:/data autonomous-humanoid:sim \
  ros2 run g1_sim g1_replay_kiss "/data/kiss-$stamp/kiss-scans.sqlite" \
  --output "/data/kiss-$stamp/replay" 2>&1 | tee "kiss-replay-$stamp.log"
# Copy the complete report out of the Docker volume for inspection/sharing:
docker --context default run --rm -v g1-rtabmap:/data autonomous-humanoid:sim \
  cat "/data/kiss-$stamp/replay/report.json" > "kiss-replay-$stamp.json"
```

The replay reports its current configuration and progress every 100 scans; it
can take several minutes. The replay is a standalone C++ KISS pipeline, not a ROS node; it never reads
truth, publishes TF, or feeds the live mapper. It verifies recording hashes,
processes every recorded scan sequentially in each independent configuration,
and checks exact output timestamp/count equality. It compares the live-default
0.10 m voxel / 2.0 m initial threshold to 0.05 and 0.20 m voxel sizes and a
1.0 m initial threshold, with all other KISS parameters held fixed. Replay uses
one thread for consistency, whereas live KISS defaults to its normal thread
count, so the baseline is not a bit-for-bit live reproduction. Truth is loaded
only by the separate Python evaluator, which first-pose-aligns trajectories and
interpolates without extrapolation. Report sample coverage and gap statistics
must be checked before interpreting results. Each run writes CSV poses and a
report to a **new** output directory; a failed run may leave partial files, so
choose another output directory when retrying. No configuration is guaranteed to
fix drift. ROS/GPU operation of this recording workflow remains unvalidated.

One reported CUDA walking-SLAM run produced ICP and RTAB-Map graph messages,
but mapping accuracy and robustness while walking remain unvalidated. RViz uses
Mesa software rendering by default in this mode, without changing CUDA physics
or the simulator renderer. Direct ROS launch users can select hardware RViz by
setting `rviz_software:=false` if their graphics setup supports it. Startup may
compile additional Warp kernels and run much slower than real time; GPU memory
or EGL may also be limiting. `--host-ipc` is an optional X11 workaround that
reduces container isolation. Watch the viewer and the `G1_SLAM_STATUS`
logs; wait until info/graph samples arrive before commanding motion. Nonzero
counts or an RViz map show data flow, **not** SLAM accuracy or loop closure.

Walking SLAM caps MuJoCo viewer refreshes at 30 per wall-clock second rather
than syncing on every physics tick. This affects the window refresh only: the
physics timestep, policy cadence, and RGB-D/LiDAR publication schedule are
unchanged. Direct ROS launch users can set `viewer_max_fps:=0.0` for uncapped
refresh. Warp capacity counters are combined into one device read after each
step; the simulation still stops before the next step if a limit is reached.

An **experimental, opt-in** CUDA graph mode captures one Warp physics step and
replays it to reduce Python/kernel launch overhead. Controls are still uploaded
at the same cadence, the CPU mirror and sensors remain unchanged, and the
capacity check is still read synchronously after **every** physics step. The
normal GPU path remains the default; no silent CPU or non-graph fallback occurs
if capture fails. This mode has not yet been validated or benchmarked on the
RTX 2060. Before using it for walking SLAM, rebuild the image and run the GPU
smoke tests above (which include graph-vs-normal short-step comparison), then
run the same locomotion evaluation with `--cuda-graph` and a new output path.
For an A/B measurement, use a fresh SLAM directory and pass `--cuda-graph` to
`docker/run-viewer.sh`; compare steady-state `G1_PERFORMANCE` reports with the
same viewer, sensor and walking settings. ROS launch users can instead set
`cuda_graph:=true`. If capture or validation fails, omit the option; report the
error rather than assuming equivalence. Neither passing a short test nor a faster
rate establishes long-run stability or SLAM accuracy.

The simulator logs `G1_PERFORMANCE` approximately every 10 wall seconds. Its
`real_time_factor` compares simulated seconds to wall seconds (1.0 is real
time). `stage_ms_per_tick` reports average cost per simulation tick for physics
and policy, sensor samples, RGB-D, LiDAR, viewer sync, marker and ROS publication
work; infrequent operations are averaged over all ticks. It does not measure
CPU/GPU utilization or the separate ICP, RTAB-Map, and RViz processes. Allow the
first GPU kernel compilation to finish before comparing later reports. This is
instrumentation, not a guarantee that the system will run in real time or that
mapping accuracy will improve. Direct launch users can disable the reports with
`performance_logging:=false`.

To diagnose the `physics_and_policy` bucket on CUDA, use the optional
`--physics-profile` flag with the same walking-SLAM settings and a **new** run
directory. Direct ROS users can pass `physics_profiling:=true`; this also enables
performance reports. For example:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --walking-slam \
  --slam-directory /data/walking-slam-profile-01 --map-viewer --control-panel --physics-profile
```

After warm-up, `G1_PERFORMANCE` includes `physics_profile`:

- `wall_ms_per_tick` breaks down policy updates, control upload submission,
  physics dispatch calls, capacity checks and their waits, state downloads and
  validation, CPU `mj_forward`, and CUDA event bookkeeping. Values are averages
  over **all** ticks; `counts` gives the number of calls in the window.
  `configuration` reports graph replay, conditional solver mode and iteration
  limits; those limits are not the actual number of solver iterations.
- `cuda_step_stream_ms_per_tick` sums CUDA event intervals spanning each physics
  step, averaged per tick. It is an **elapsed stream interval**, not active
  kernel time or utilization: it can include idle gaps waiting for Python to
  submit work, GPU scheduling contention, or internal waits. It overlaps the
  wall buckets and must **not** be added to them or subtracted to infer idle time.
  CUDA event resolution and profiling overhead limit fine-grained interpretation.
- `physics_dispatch` can itself block, and `capacity_check_and_wait` includes
  waiting for earlier GPU work; neither isolates just launch or check overhead.
  Upload timing measures submission, not necessarily completed transfer.
  In the pinned Warp implementation, when conditional solver mode is enabled
  but the physics step is not graph-captured, `capture_while` uses a host-side
  condition read and stream synchronization inside the dispatch call. This is a
  possible source of waits, not proof of the measured bottleneck.

Profiling inserts events and timing calls on every step, so compare its real-time
factor against a run **without** profiling to assess measurement overhead. It
uses the existing per-step synchronous capacity read before querying events,
without an additional device synchronization. Capacity failures still stop before
the next step. For active kernel time or GPU utilization, use an external GPU
profiler; these intervals alone cannot establish those quantities. GPU profiling
and event timing have not been validated in environments without a CUDA device.

### ICP tracking and the disappearing robot

The walking RViz robot depends on the ICP `odom → g1_tracking_link` estimate.
When ICP loses tracking it may stop publishing that TF; RViz then hides the
robot rather than inventing its map pose. `/g1/slam/status` and the control
panel report ICP tracking loss and stale/missing ICP status. These are
observations, not confidence or accuracy guarantees. Stop commanding motion
if ICP is lost. A tracking-resumed warning does not establish pose continuity
or map accuracy, particularly if the robot moved while odometry was lost.
Walking mapping publishes null odometry on loss; it does not automatically
reset or inject simulator truth into SLAM. The mapper uses TF, not that null
odometry topic, so the null message does not itself repair tracking, force a
new submap, or guarantee safe map continuity.

When ICP first reports loss (and at each later transition back to loss), the
monitor logs one `G1_ICP_LOSS_DIAGNOSTIC` JSON line containing the last eight
ICP information samples, the failed sample, and the latest observed geometry
cloud and odometry TF metadata. This is observation only: the cloud and TF are
received asynchronously and may not correspond to the failed registration.
`received_wall_s` values use the monitor's monotonic clock, not simulation time;
cloud point slots include invalid points. The additional best-effort cloud
subscription has some overhead and may affect timing. RTAB-Map's own preceding
warnings are needed for a rejection reason; the JSON does not provide one.
Those warnings can be buffered and appear later in the console; compare their
timestamps. Save the full console output from startup and stop motion as soon as loss is
reported. Do not assume the snapshot identifies a cause by itself.

For a **diagnostic comparison only**, walking SLAM accepts `--icp-smooth-guess`.
It sets RTAB-Map `Odom/GuessSmoothingDelay` to 0.5 s (default 0.0), averaging
recent estimated velocities for the ICP motion guess. In one normal run,
RTAB-Map rejected the first and final losses because ICP correction exceeded
its 0.2 m limit; after the final loss the extrapolated guess kept growing.
Smoothing may reduce noisy predictions but could lag real turns or make
registration worse, and does not bound extrapolation after loss. It does not
change ICP acceptance limits, relocalize, or guarantee continuity. Compare
fresh runs using the same motion and retain logs; an apparently stable mesh is
not proof of accurate odometry or a safe map. Direct walking launch users can
set `icp_guess_smoothing:=0.5`; the default remains `0.0`.

In one 120-second evaluation with smoothing enabled, the first-pose-aligned
ICP trajectory had 1.86 m translation RMSE and 15.97 degrees rotation RMSE
(1,154 matched samples); tracking later remained lost for the rest of that run. This is one
trajectory, not a controlled comparison, but it demonstrates smoothing is not
a validated fix. RViz remaining visible does not imply an accurate map.

For an **evaluation-only** comparison, add `--icp-evaluate` to walking SLAM.
A separate, opt-in process subscribes to simulator torso truth, ICP odometry,
and ICP status and logs `G1_WALKING_ICP_EVALUATION` every 20 simulation
seconds and at completion (120 simulation seconds by default, 600 s wall timeout).
Truth is never fed into SLAM or published as TF. Each trajectory is aligned at
its first matching sample; the summary shows translation/rotation error, rejected
samples, tracking gaps and observed losses. It cannot establish map or loop
closure accuracy, and a single run does not establish robustness. Stop motion
on tracking loss; if interrupted, the final report is partial. The extra
subscriptions and analysis can affect timing. Direct walking launch users can
set `icp_evaluate:=true`.

`--icp-lidar-comparison` additionally runs a separate LiDAR-only ICP estimator
on `/g1/lidar/combined`; it automatically enables the evaluator. This control
publishes no TF and cannot feed the primary odometry or mapper. The report's
`common_time_geometry_comparison` uses only valid odometry samples at exactly
matching sensor timestamps, independently aligned to truth at their same first
matched pose. It does not interpolate through lost odometry. The extra ICP
process increases CPU load and can change timing; a single run cannot prove a
sensor is defective. The normal sensor-driven mapping pipeline is unchanged.
For direct launch, set both `icp_evaluate:=true` and `icp_lidar_comparison:=true`.

The former `--icp-no-motion-guess` comparison is disabled: with RTAB-Map
0.23.14, ICP registered initially but then repeatedly failed with a null guess.
A null guess is not an identity (zero-motion) guess. Use the default motion
prediction; it can itself grow unreasonably after tracking loss, so this is
not a fix for loss or a guarantee of recovery. Why these large corrections arise remains under investigation. For a fresh test, use a new SLAM directory;
do not continue mapping while tracking is lost.

The walking-SLAM RViz configuration displays the G1 meshes in
`g1_tracking_link`, positioned using the latest estimated SLAM/ICP TF. Mesh
articulation is exact simulator kinematics; the latest TF and joint samples may
not be time-aligned, so the display is not an accuracy measurement. A
visualization-only grid is published on `/g1/visualization/occupancy_grid` by
copying `/rtabmap/map` and shifting its height by -0.834 m, the nominal starting
torso height above the flat simulated floor. This assumes the map origin is at
the initial torso pose; it is **not** a measured ground plane and may drift or
be wrong after graph optimization. The original `/rtabmap/map` and its cells are
unchanged. Do not use the shifted copy for navigation. Direct launch users can
adjust the display-only offset with `visual_floor_z:=...`.

In a second terminal, use the same `/g1/cmd_vel` commands described above. Start
with short, slow forward movements and stop publishing to request zero velocity.
Watch the simulated robot: the scene contains collidable boxes and a wall, and
there is no obstacle avoidance, safety stop or fall recovery. Do not assume
wall-clock seconds correspond to simulated seconds. Ctrl+C in the first
terminal stops the launch; wait for a clean exit so RTAB-Map can close
`/data/walking-slam-01/map.db`. Preserve the run directory and logs for
inspection; no automatic localization or waypoint navigation is performed.

The combined scan has multiple origins but no per-ray origins, so ray tracing
is disabled. The resulting occupancy map is not a validated free-space map and
must not be used as a navigation safety guarantee.


## RGB-D, IMU and initial mapping

The optional mapping mode enables a torso-mounted simulated camera and IMU,
three simple landmarks, and RTAB-Map. **It uses perfect MuJoCo ground-truth
poses as odometry**, not visual odometry, sensor fusion, or a learned policy.
IMU orientation is marked unavailable; gyro and acceleration are published, but
the RTAB-Map configuration does not fuse the IMU. With no locomotion controller enabled in mapping mode,
the stationary robot sees only a limited part of the environment. This is a
wiring milestone, not a complete SLAM benchmark or navigation stack.

Stop any previous `g1-sim` container, then rebuild after pulling the latest code.
For the Ubuntu Docker Engine setup described above:

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping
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
docker --context default run --rm -it --name g1-map -e G1_PHYSICS_BACKEND=cpu -v g1-rtabmap:/data \
  autonomous-humanoid:sim ros2 launch g1_sim mapping.launch.py
```

Don't run both examples simultaneously in the same ROS domain: they publish the
same topics and clock. To inspect the headless container, replace `g1-sim` with
`g1-map` in the `docker exec` command above.


### Experimental sensor-driven graph SLAM and saved-map localization

This separate experiment uses synchronized RGB-D and two simulated 3D LiDARs,
geometry-only ICP odometry by default, and RTAB-Map graph optimization with
visual loop candidates and ICP registration. `map → odom` is published by
RTAB-Map and `odom → g1_tracking_link` by ICP; MuJoCo ground truth is published
for inspection only and is **not** fed to odometry or the mapper. Existing
truth-based RViz robot markers are disabled in this SLAM wrapper. `fused`
selects the experimental IMU EKF instead (the EKF becomes the sole odometry TF
publisher). This is loose fusion, not RGB-feature VO, tightly coupled VIO/LIO,
or a validated real-robot system.

The physical fixture externally moves the tethered robot along a small loop,
starting after 5 simulated seconds and returning around 45 simulated seconds;
it is **not autonomous walking**. An artificial high-contrast wall pattern is
added in both modes to help visual matching. Sim time can run substantially
slower than wall time. Loop detection, graph quality and relocalization are not
guaranteed, and this new path has not yet been validated end to end in ROS.
Combined multi-origin LiDAR clouds have no per-ray origins, so ray clearing is
disabled; this does not produce a validated free-space/navigation map.

Rebuild the current checkout, then start a fresh mapping run (choose a new name
each time; the parent `/data` already exists):

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --slam --slam-directory /data/slam-map-01 --map-viewer --host-ipc
```

`--host-ipc` is optional and reduces container isolation. The database is
`/data/slam-map-01/map.db` in the persistent `g1-rtabmap` volume. Existing run
directories are rejected rather than overwritten. In a second terminal:

```sh
docker --context default exec -it g1-sim /humanoid-entrypoint.sh bash
ros2 topic echo /g1/slam/status --once --qos-durability transient_local
ros2 topic echo /clock --once
```

Repeat the status command as the run progresses, including after the fixture
returns. `graph_nodes` and `graph_loop_links_by_type` describe the latest graph;
`info_samples_with_global_loop_id` and `info_samples_with_proximity_id` count
messages with RTAB-Map reported IDs, while `unique_*_id_pairs` count distinct
positive ID pairs. These are indicators, **not** independent proof of a correct
loop closure. TF `*_ever_seen` fields are historical, not liveness guarantees;
check the wall ages and ROS logs. If nodes or events remain zero, retain the
logs rather than assuming success. Stop mapping with Ctrl+C and allow the
process to exit normally before using the database (do not use a live map as a
source). Run the same scene for localization, with a different new directory:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --slam --slam-directory /data/slam-loc-01 \
  --localize-map /data/slam-map-01/map.db --map-viewer --host-ipc
```

The closed source database is checked and copied with SQLite backup into the
new run directory; RTAB-Map opens the **copy** in localization mode and can
write to it, leaving the source alone. The source must be a valid, nonempty
RTAB-Map DB. `localization_event_ever_reported` only means an info message
reported a loop/proximity ID during this run; it is not evidence of present or
accurate localization. Stop gracefully again. For headless use:

```sh
docker --context default run --rm -it --name g1-sim -e G1_PHYSICS_BACKEND=cpu -v g1-rtabmap:/data \
  autonomous-humanoid:sim ros2 launch g1_sim slam.launch.py run_directory:=/data/slam-map-02
# Once stopped, a new run can use mode:=localization source_map:=/data/slam-map-02/map.db
```

Choose different directories for every attempt, including failed attempts. For
the optional ROS/EGL smoke test in the rebuilt image, run
`docker --context default run --rm -e G1_PHYSICS_BACKEND=cpu -e G1_TEST_SLAM=1 autonomous-humanoid:sim python3 -m unittest discover -s /workspace/tests -p test_slam_integration.py -v`.
It checks graph/TF and source-map preservation, not closure or localization
accuracy.


### Experimental absolute localization evaluation

To measure localization rather than only count matches, make a **new mapping
run** with evaluation enabled. The existing `/data/slam-map-01/map.db` cannot be
used for this measurement: no independent map-to-world calibration was recorded
when that map was built. Existing maps remain untouched.

The evaluator listens to simulator truth and RTAB-Map's map-frame tracking pose;
it never publishes either into SLAM. During mapping it records one synchronized
truth/estimate pair before the fixture moves. After the mapping process has
stopped, a separate command binds that calibration to the closed database's
SHA-256. Localization compares map-frame poses transformed using **that mapping
calibration**, with no alignment fitted to localization truth. This preserves
initial offset error instead of hiding it. The metric assumes the saved map frame
has stayed fixed since calibration; a changed map referential, early mapping
error, or map deformation can bias it. One anchor is not survey-grade ground
truth. RTAB-Map may publish poses before a match; event IDs and pose covariance
are not proof of localization accuracy or continuing confidence.

1. Rebuild and start a new mapping run (use a fresh directory on every attempt):

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --slam \
  --slam-directory /data/slam-eval-map-01 --slam-evaluate --map-viewer --host-ipc
```

Look for `SLAM calibration draft saved` in the launch output. Let the fixture
complete its loop at roughly 45 **simulated** seconds. The status monitor's
`last_info_stamp_s` provides an indication of simulated time. Ctrl+C and wait
for RTAB-Map to finish saving and exit normally. If no calibration draft was
saved before motion, this map cannot be used for this evaluation; use another
new mapping directory and inspect logs. Don't seal a running map.

2. After stopping mapping, bind the draft to the closed source map:

```sh
docker --context default run --rm -v g1-rtabmap:/data autonomous-humanoid:sim \
  ros2 run g1_sim g1_seal_slam_calibration /data/slam-eval-map-01/calibration-draft.json
```

This creates `calibration.json` exclusively next to the source database. It
does not modify the database. Subsequent evaluated localization checks its hash
and refuses a missing, unsealed, or changed source; never seal a live map or
change the map afterward.

3. Start localization with a new run directory and the offset start:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --slam \
  --slam-directory /data/slam-eval-loc-01 --localize-map /data/slam-eval-map-01/map.db \
  --slam-start offset --slam-evaluate --map-viewer --host-ipc
```

The fixture and robot begin 0.35 m forward and 0.25 m to the side (about
0.43 m away) with unchanged orientation, then execute the same externally driven
loop relative to that start. This is one controlled offset in an unchanged scene,
not a kidnapped-robot or general relocalization benchmark. At 50 simulated
seconds the evaluator writes `/data/slam-eval-loc-01/localization-evaluation.json`
and logs `SLAM evaluation saved`. It can take many wall-clock minutes; timeout is
1200 wall seconds. Stop the run gracefully after the report is saved.

4. Read the report after stopping:

```sh
docker --context default run --rm -v g1-rtabmap:/data autonomous-humanoid:sim \
  cat /data/slam-eval-loc-01/localization-evaluation.json
```

`all_map_pose_errors` covers every matched pose, even before a reported match;
`event_timestamp_errors` covers poses sharing an Info timestamp with a positive
loop/proximity ID; `post_first_event_errors` includes subsequent outputs and
is **not** a continuing-localization guarantee. `valid_for_analysis` only checks
completion, coverage, gaps, frames and run configuration, not accuracy or success. Null event
metrics mean no corresponding paired event, not zero error. Check sample counts,
coverage, reported event timestamps, dropped/unmatched samples and logs before
interpreting any RMSE. A partial run writes an incomplete report when possible;
it is not silently treated as a valid full experiment.

The optional end-to-end smoke test is:

```sh
docker --context default run --rm -e G1_PHYSICS_BACKEND=cpu -e G1_TEST_SLAM_EVAL=1 autonomous-humanoid:sim \
  python3 -m unittest discover -s /workspace/tests -p test_slam_integration.py -v
```

This test and the live evaluator need ROS/EGL and are not validated in the
development sandbox. Use only one simulator per ROS domain.


### Scripted mapping sweep (not walking)

This optional test sweeps the G1's **base pose kinematically** 1.2 metres forward
over 20 simulated seconds, then holds the final pose. Joints are frozen; physics,
foot contact, balance and locomotion are **not simulated** in this mode. Joint
commands are rejected and the IMU topic is disabled because the scripted pose does
not produce physically meaningful inertial measurements. RTAB-Map still uses
perfect simulation ground-truth poses—not visual odometry or sensor fusion.

Stop the previous container, then run:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping-sweep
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
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping-sweep --map-viewer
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
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping-sweep --map-viewer --host-ipc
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

### Simulated multi-LiDAR mapping

Rebuild after pulling the changes and stop any previous `g1-sim` container:

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping-sweep --map-viewer --multi-lidar --host-ipc
```

Omit `--host-ipc` if your desktop works without it; sharing IPC reduces container
isolation. In RViz enable **Current Multi-LiDAR Scan** to see the live yellow
combined scan. **Assembled Map Cloud** is RTAB-Map's accumulated map, not a
raw scan. The sweep is scripted and uses the simulator's perfect pose as
odometry. This is LiDAR sensing and mapping, **not LiDAR odometry, IMU fusion,
validated loop closure, or a completed SLAM front-end**. Existing RGB-D is still
used. Each LiDAR-enabled launch defaults to a fresh `/data/rtabmap_lidar_*.db`
in the persistent volume; prior databases are not deleted. An explicit
`database_path` overrides that protection and may modify the chosen DB.

The illustrative simulated mounts are on either side of the torso; they do not
represent actual G1 hardware. Each scan is instantaneous, with 180 azimuth
samples over 360°, 16 vertical channels over −30° to +30°, and a 0.1–10 m
range. They use MuJoCo geometry and ideal first returns, without noise,
reflectivity, divergence, or rolling-scan motion distortion. Robot meshes can
block rays; self-hits are omitted rather than reported as obstacles. Neither
sensor sees through a box: regions hidden from both remain **unknown**, not
invented. More coverage from two sensors is not a guarantee of full visibility.

The two `sensor_msgs/PointCloud2` topics `/g1/lidar/left/points` and
`/g1/lidar/right/points` use their own `g1_lidar_left_link` and
`g1_lidar_right_link` frames; `/g1/lidar/combined` contains their hits in
`base_link`. When RGB-D is enabled, scans and RGB-D are sampled at the same
simulation time (nominally 10 Hz, potentially slower in wall time), and
RTAB-Map subscribes to both with exact timestamp synchronization. KISS walking
mode instead disables RGB-D and maps `/g1/fusion/lidar_geometry` in
`g1_tracking_link`. RGB-D mapping uses `Grid/Sensor=2` (scan and depth);
scan-only KISS uses `Grid/Sensor=0` and creates scan-derived local grids.
It is configured with `Grid/3D=true` and `Grid/RayTracing=false`: a merged cloud
has no per-point sensor origin, so ray-clearing from the base would be invalid.
Ground segmentation and occupancy filtering still apply; do not treat the map as
validated free space or a navigation-ready representation.

The coverage diagnostic uses **ground-truth scene geometry** and the actual
LiDAR hit IDs, not a SLAM estimate. It counts 0.10 m cells on the front face of
the known wall, per sensor and their union, for the latest scan and cumulatively
since startup. Cells are counted only when an actual first return hits that face;
the 1,200-cell denominator includes occluded, unsampled and out-of-range cells.
A cell without a hit is unobserved, not necessarily an obstacle or free space.
Inspect it in a second terminal while the container is running:

```sh
docker --context default exec g1-sim /humanoid-entrypoint.sh \
  ros2 topic echo /g1/lidar/wall_coverage --qos-durability transient_local --once

docker --context default exec g1-sim /humanoid-entrypoint.sh \
  ros2 topic hz /g1/lidar/combined
```

The latter runs until Ctrl+C. For headless operation use the headless mapping
command above with `motion_mode:=kinematic_sweep multi_lidar:=true` appended.
These diagnostics measure sensor coverage independently of map quality. Future
work must implement and evaluate LiDAR-based pose estimation, IMU fusion and
loop closures without ground-truth odometry; the existing map comparison uses
ground truth and is not that validation.

### Experimental IMU + RGB-D depth + multi-LiDAR fusion

This opt-in test combines **geometry**, not RGB feature-based visual odometry:
registered depth is projected into a point cloud, merged with first-return hits
from both LiDARs at the same timestamp, and registered by RTAB-Map ICP. A
Madgwick filter estimates IMU tilt from gyro and acceleration (no magnetometer);
`robot_localization`'s EKF combines that IMU orientation, angular velocity and
gravity-compensated acceleration with the ICP pose. RGB images continue to feed
RTAB-Map for mapping/loop candidates but are not used by this odometry estimator.
This is **loose fusion**, not a tightly coupled LiDAR–visual–inertial SLAM system.

Stop the previous container, update the checkout and rebuild (new ROS packages
are required), then run:

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping --map-viewer --sensor-fusion --host-ipc
```

Omit `--host-ipc` if it isn't needed. The flag automatically enables both
LiDARs and **tethered_test**: an external moving MuJoCo fixture supports and
moves the pelvis up to 0.6 m after a 5 s settling period, over 20 simulated
seconds. The body and joints are dynamically simulated and the IMU comes from
MuJoCo's physical sensor, but this fixture is **not walking, balance, or a
locomotion controller**. Contact and fixture compliance can make actual motion
differ from its target. With software rendering, simulation seconds can take
longer in real time. The old kinematic sweep has no valid IMU and is rejected
for fusion. A direct launch can instead use `motion_mode:=physics`, but the
unsupported G1 can fall. Direct launches must explicitly set both
`multi_lidar:=true sensor_fusion:=true`.

Inspect the live pipeline in a second terminal:

```sh
docker --context default exec -it g1-sim /humanoid-entrypoint.sh bash
ros2 topic hz /g1/fusion/imu
# Ctrl+C, then:
ros2 topic hz /g1/fusion/geometry
# Ctrl+C, then:
ros2 topic hz /g1/fusion/icp_odom
# Ctrl+C, then:
ros2 topic echo /g1/fusion/odometry --once
```

`/g1/fusion/geometry` is the depth-plus-two-LiDAR cloud in `g1_tracking_link`;
`/g1/fusion/icp_odom` is the geometric estimate before IMU fusion, and
`/g1/fusion/odometry` is the EKF output. The EKF alone publishes
`odom → g1_tracking_link`; the mapper uses this TF, not simulator world pose.
The tracking frame is on the torso, where the IMU and sensors are mounted;
`g1_tracking_link → base_link` and sensor extrinsics come from simulated joint
kinematics. Ground-truth poses remain separately available at
`/g1/ground_truth/tracking_pose` and `/g1/ground_truth/base_pose` in
`ground_truth_world` for later evaluation; they are **not** estimator inputs.
The existing `g1_evaluate_map` requires ground-truth odom and refuses this mode.
Fusion runs get a fresh `/data/rtabmap_fusion_*.db` by default, preserving older
databases; an explicit database path can reuse or modify data.

**Limitations:** this is an unvalidated prototype, not an accuracy or loop-closure
result. The camera depth may include robot surfaces; the LiDAR filters self-hits.
Ideal sensor data has assumed, not measured, covariances; the EKF does not model
IMU bias or all correlations, and no magnetometer observes absolute yaw. The
IMU's nonzero mounting offset and rapidly changing body dynamics can introduce
lever-arm errors; the filter's tilt estimate can be wrong during acceleration.
ICP may drift or lose tracking in sparse, repetitive, occluded or fast-motion
scenes. The EKF can keep publishing inertial predictions when ICP stops, and
tracking resumption can be discontinuous: **a live EKF topic alone does not prove
fusion is healthy**. Check ICP rate and logs as well. Neither LiDAR nor depth
sees through opaque objects, and merged-cloud ray clearing remains disabled.
Do not use this pipeline for navigation or claim full SLAM until time-aligned
ground-truth comparisons, sensor ablations, tracking-loss handling and loop
closure are tested.

### Compare fusion against simulation ground truth

For a complete movement recording, start a **new** fusion run with the recorder
started alongside the simulator (the earlier run may already be stationary).
After updating the checkout, rebuild the image and run:

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping --map-viewer --sensor-fusion --evaluate-fusion --host-ipc
```

After 27 simulation seconds, the `g1_fusion_evaluation` process prints a JSON
report in the launch terminal. This may take several minutes of wall time; it
stops recording after 240 wall-clock seconds and reports partial results if
possible. The simulation continues running after the report. To retrieve its
lines from a second terminal without truncation:

```sh
docker --context default logs g1-sim 2>&1 | grep 'g1_fusion_evaluation'
```

The report compares `/g1/fusion/odometry` and `/g1/fusion/icp_odom` separately
with `/g1/ground_truth/tracking_pose`. It interpolates ground-truth position and
orientation to each estimate timestamp (no extrapolation, maximum 0.05 s truth
bracket). Each estimate is aligned to ground truth using **only its first
matched pose**, because their coordinate origins differ; no later trajectory
fitting is performed. Rotation error is the 3D orientation angle. Translation
error includes median, RMSE, p90, maximum and final error in metres. The moving
subset uses truth speed of at least 0.01 m/s between consecutive matched poses,
excluding intervals longer than 0.5 s. It is a simple motion indicator, not a
walking classifier. Look at start/end stamps, displacement, unmatched samples,
matched truth path length, and leading/trailing and internal gaps: a late start,
very small displacement or large gaps can make an apparently good error misleading. ICP and EKF may have
different timestamps and first poses, so their aggregate scores are not a
controlled ablation comparison. GT is used only by this diagnostic, never as an
estimator input. Reported covariance is not proof of calibrated uncertainty.

Alternatively, in a running fusion container use
`ros2 run g1_sim g1_evaluate_fusion --duration 27 --timeout 240`. Starting late
may record only the stationary end of the test. `--max-truth-gap` adjusts the
maximum interpolation bracket; nonpositive or nonfinite options are rejected.
The report's `complete_duration` is false on timeout, and the evaluator exits
with failure if it could not complete or cannot match either estimate. It does
not verify sensor contribution, loop closure, or complete SLAM; those require
separate controlled tests.

### Same-run sensor and IMU ablation

This optional diagnostic runs independent control estimators **alongside** the
normal fusion pipeline, using the same simulated motion and sensor frames. Stop
the previous container, update and rebuild, then run:

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping --sensor-fusion --evaluate-fusion --fusion-ablation --host-ipc
```

`--map-viewer` is optional; leaving it off reduces load. The MuJoCo viewer still
opens. These extra estimators increase CPU use; 27 simulated seconds may take
several minutes. The evaluation has a 600-second wall-clock timeout. It prints a
JSON report tagged `g1_fusion_evaluation`; retrieve all of it with:

```sh
docker --context default logs g1-sim 2>&1 | grep 'g1_fusion_evaluation'
```

The **geometry** comparison uses three independent ICP odometries: the normal
combined depth + both LiDAR cloud (`icp`), `depth_only`, and `lidar_only` (both
LiDARs). The latter two receive exactly their respective points from the same
sensor snapshots and use the same ICP settings; each has its own registration
history. RGB imagery remains enabled for the mapper and is not part of any of
these odometries. `depth_only` can include robot self-points; LiDAR self-hits are
excluded. This is a comparison of the current geometry pipelines, not an
ablation of each LiDAR separately.

The **IMU** comparison holds the normal combined-cloud ICP input constant:
`fused` is the normal EKF, `no_imu` is a separate EKF with no IMU input, and
`no_imu_attitude` omits IMU orientation as an EKF state measurement but retains
gyro and acceleration. The latter still uses the filtered IMU orientation to
remove gravity from acceleration: it is **not** a gyro-only test. Raw `icp` is
also shown for context. Only the normal EKF publishes the odometry TF and feeds
mapping; none of the controls feeds the normal estimator or mapper.

Within each group, `common_time_ablation` uses the same ICP timestamp grid for
all group members. Other estimates are interpolated only across intervals up to
0.3 s, without extrapolation. Each trajectory is independently aligned at the
same first common ground-truth pose; this removes initial coordinate offsets and
means the initial relative error is zero by construction. Check the number of
excluded reference samples and gaps—lost or delayed controls can make a group
fail or bias the remaining sample set. `ablation_individual` provides each
control's own coverage; a live EKF can continue predicting while ICP is lost.

The report also splits orientation error into signed roll, pitch and yaw
components, computed from `truth rotation⁻¹ × aligned estimate rotation` using a
ZYX decomposition. They are diagnostic local-axis components, not independent
absolute compass errors. For the scripted fixture, phase summaries cover
0–5 s settling, 5–25 s commanded motion, and 25 s onward. These labels refer to
absolute simulation time; they do not prove the robot is stationary or moving.
They help locate initialization transients but cannot by themselves identify a
cause. If a control is missing, the evaluator reports an error rather than
silently treating it as zero. A successful single idealized run is not proof of
accuracy under noise, diverse motion or full SLAM.

### Seeded IMU noise, varied fixture motion, and initialization

Run the same ablation twice with the **same varied fixture trajectory**, changing
only the IMU noise profile. Rebuild after updating; stop any previous container.
First run the clean-IMU control:

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping --sensor-fusion --evaluate-fusion --fusion-ablation --varied-motion --host-ipc
```

Wait until `g1_fusion_evaluation` finishes its report. **Before stopping the
container**, save it from a second terminal:

```sh
docker --context default logs g1-sim 2>&1 | grep 'g1_fusion_evaluation' > fusion-varied-clean.txt
```

Stop the first run with Ctrl+C. Then run the same trajectory with additive noise:

```sh
DOCKER_CONTEXT=default ./docker/run-viewer.sh --cpu --mapping --sensor-fusion --evaluate-fusion --fusion-ablation --varied-motion --imu-noise --imu-seed 17 --host-ipc
```

Wait for its report and save it **before** stopping the container:

```sh
docker --context default logs g1-sim 2>&1 | grep 'g1_fusion_evaluation' > fusion-varied-noisy-seed17.txt
```

Both start from a fresh simulated state; each chooses a new RTAB-Map database.
The optional `--host-ipc` reduces isolation and can be omitted if unnecessary.
The viewer and extra estimators can be slow; each report records 27 simulated
seconds with a 600-second wall-clock timeout. Noisy profiles and varied fixture
motion require the opt-in fusion ablation. The same seed reproduces the injected
noise sequence for the same ordered samples; different seeds test different
noise realizations. This is not a guarantee of identical ROS timing.

The varied tether fixture follows the same forward path plus bounded lateral
movement (target amplitude 0.18 m), vertical movement (0.025 m) and yaw
rotation (0.25 rad); actual torso motion depends on dynamics and contact. It is
still a mechanically driven fixture, not autonomous walking. The `moderate`
noise profile adds independent zero-mean Gaussian noise at each IMU publication:
standard deviation 0.01 rad/s per gyro axis and 0.1 m/s² per accelerometer axis.
It is an illustrative per-sample model, **not** a sensor noise density or a
hardware specification. There is no bias, random walk, saturation, or timestamp
jitter model. Both profiles keep the same assumed gyro and accelerometer
covariances, so the comparison does not also change those EKF settings. Camera
and LiDAR measurements are unchanged; all runs use simulation-only data.

`test_config` in the report identifies the trajectory, noise profile, seed,
standard deviations and estimator covariances. `initialization_diagnostics`
reports early orientation error at several simulation timestamps for the fused
estimate, ICP, control EKFs, and the filtered IMU orientation. Filtered IMU
orientation is compared with separately published ground-truth **IMU-frame**
orientation, not the torso frame. Neither ground-truth pose is an estimator
input. Each trace aligns its first matched pose; the anchor-sensitivity table
repeats the alignment from later timestamps to reveal sensitivity to startup.
Later anchors also shorten the evaluated interval, so differences are diagnostic,
not a causal proof or a fair ranking of configurations. A missing stream is
reported as an error instead of being treated as a zero error. Check common-time
coverage and excluded samples before comparing the runs. More seeds and different
motion/environment tests are still needed for conclusions.

### Delayed IMU-attitude startup experiment

Fusion ablation now also launches a **parallel delayed-attitude control EKF**.
It shares the same combined-cloud ICP and filtered IMU measurements as the
normal EKF. An experimental gate forwards IMU orientation to that control only
after **one simulated second from its first valid IMU message**; it does not
stop or restart the Madgwick filter. During that delay, gyro and acceleration
are still fused, and the un-gated filtered orientation is still used for gravity
removal. The normal fusion EKF and map are unchanged. The control EKF publishes
no TF and does not influence the normal estimator or mapper.

The gate accepts normalized, finite IMU orientation and increasing timestamps;
a backwards timestamp closes it until restart. It reports input/output counts,
first received and first forwarded timestamps, and failures. It is a **fixed
delay**, not a stationary detector, an IMU calibration, a bias estimator or a
proof that the IMU has settled. Beginning attitude updates can itself cause a
jump. The gate reuses the original stamped orientation without changing it;
separate ROS subscriptions can still introduce callback timing differences.

For ablation runs, the simulator now pauses **before the first physics step**
until the named experiment publishers and subscribers, including the evaluator,
appear in the root-namespace ROS graph with no known QoS incompatibility. While
waiting, it repeatedly publishes a fixed `/clock` value of one nanosecond so
robot_localization can initialize and create those endpoints. Physics and sensor
publication remain paused; the first normal clock follows the first physics step
at 10 milliseconds in the pinned model. The graph must remain complete for one wall-clock second; after 120 wall-clock
seconds without readiness, the simulator exits with missing links in its log.
This barrier applies only to `fusion_ablation:=true`, not ordinary mapping or
fusion. Graph discovery is not confirmation that each callback received every
message, that TF is available, or that an estimator is initialized. It does not
make scheduling deterministic, and it is not recorded-input replay. A publisher
or subscriber that later exits or loses messages is still possible.

The report's `startup_readiness` records the barrier result and the first stamp
observed for each estimator, truth, and filtered IMU. The evaluator requires the
barrier status and simulator configuration for launch-driven ablations; missing,
failed, or inconsistent readiness makes the evaluation fail. Compare the first
stamps and coverage across runs before comparing RMSE. A timed-out or otherwise
failed run may not reach a complete JSON report; inspect the full container log
for the simulator's missing endpoint list.

For a repeat of the previous noisy headless test, stop the old container,
update, rebuild and run:

```sh
docker --context default build --network=host -t autonomous-humanoid:sim .
docker --context default run --rm -it --name g1-sim -e G1_PHYSICS_BACKEND=cpu -v g1-rtabmap:/data \
  autonomous-humanoid:sim ros2 launch g1_sim mapping.launch.py \
  motion_mode:=tethered_test multi_lidar:=true sensor_fusion:=true \
  evaluate_fusion:=true fusion_ablation:=true fixture_profile:=varied \
  imu_noise_profile:=moderate imu_noise_seed:=17
```

Wait for the evaluator to finish, then **before stopping the container** save:

```sh
docker --context default logs g1-sim 2>&1 | grep 'g1_fusion_evaluation' > fusion-delayed-attitude.txt
```

In the report, `attitude_gate` shows whether the gate opened at the requested
simulation-time delay and how many gated messages the evaluator observed. An
invalid or missing gate causes the evaluator to report failure, not silently
fall back to the normal IMU. `common_time_ablation.imu_delayed` compares the
baseline, no-attitude control and delayed control at shared full-ICP timestamps;
`imu_delayed_post_gate` aligns and compares them again using timestamps at or
after opening. Post-gate alignment also changes the evaluation interval, so do
not compare its RMSE directly with the full interval as if they were identical.
Check excluded samples and tracking gaps, individual stream coverage, startup
traces and the actual opening timestamp before interpreting results. This is a
same-run comparison, not recorded-input replay, and does not prove accuracy for
other noise seeds, motion, loop closure or full SLAM.

### Record and replay fusion inputs (experimental)

Use an ablation run with `fusion_recording_path` to capture the **filtered IMU**,
combined ICP odometry, the `g1_tracking_link` → `imu_link` extrinsic TF, and
tracking-frame truth. The recorder joins the startup barrier before simulation
advances. It writes a new SQLite file containing ROS CDR messages and hashes;
it is not a rosbag. It refuses an existing output path, non-increasing stamps,
missing streams or gaps in the expected 100 Hz IMU/TF/truth sequence. These
coverage checks cannot prove no middleware loss or that any particular EKF
processed a message. Ground truth is stored only for evaluation and is never
published to or consumed by the EKFs.

Rebuild first; use a fresh recording name for each run. For example:

```sh
docker --context default run --rm -it --name g1-sim -e G1_PHYSICS_BACKEND=cpu -v g1-rtabmap:/data \
  autonomous-humanoid:sim ros2 launch g1_sim mapping.launch.py \
  motion_mode:=tethered_test multi_lidar:=true sensor_fusion:=true \
  evaluate_fusion:=true fusion_ablation:=true fixture_profile:=varied \
  imu_noise_profile:=moderate imu_noise_seed:=17 \
  fusion_recording_path:=/data/fusion-input-seed17.sqlite
```

Wait for **both** `g1_fusion_evaluation` and `g1_fusion_recorder` to finish
cleanly. The recorder drains late messages for two wall seconds after the end of
the trajectory. The simulator continues running; save the live report and
optionally copy the recording before stopping the container:

```sh
docker --context default logs g1-sim 2>&1 | grep 'g1_fusion_evaluation' > fusion-live-seed17.txt
docker --context default cp g1-sim:/data/fusion-input-seed17.sqlite ./fusion-input-seed17.sqlite
```

Stop the live container. Replay in a **separate, otherwise empty ROS domain**,
with no simulator or other `/clock` or `/tf` publishers. The input is already
in the shared `/data` volume. Give the JSON report a fresh name as well:

```sh
docker --context default run --name g1-replay -e ROS_DOMAIN_ID=53 -v g1-rtabmap:/data \
  autonomous-humanoid:sim ros2 launch g1_sim fusion_replay.launch.py \
  recording_path:=/data/fusion-input-seed17.sqlite \
  report_path:=/data/fusion-replay-seed17.json

docker --context default run --rm -v g1-rtabmap:/data autonomous-humanoid:sim \
  cat /data/fusion-replay-seed17.json > fusion-replay-seed17.json
docker --context default rm g1-replay
```

Playback runs at one-quarter simulated real time, so a 27-second recording takes
at least 108 wall seconds plus startup. It sorts messages by original header
stamp (TF before IMU and ICP at equal stamps), not the original callback-arrival
order. It sends identical recorded ICP and filtered-IMU samples to separate
baseline, no-IMU, no-attitude and delayed-attitude EKFs as appropriate; the
latter receives attitude after one simulated second. All replay EKFs disable TF
publication. Thus this tests identical *published inputs*, not an exact replay
of the original live execution or callback interleaving.

The JSON report provides input stream hashes, startup/gate details, publisher
counts and hashes, and independent witness-subscriber counts and hashes for each
EKF input topic. `valid` requires witnesses to match the published sequences;
a matching witness **does not prove that the EKF received or accepted the same
messages**. The report also gives common-time and post-gate comparisons against
recorded truth; their alignment intervals differ. Check coverage and maximum
wall-schedule lateness as well as errors. Missing/incomplete capture, a startup
or replay failure, an existing output file or conflicting ROS publishers fails
rather than silently producing a valid result. Large recordings and generated
reports belong in `/data` or external storage, not in Git.

For evidence **inside** robot_localization, run an additional replay with a
fresh `report_path` and a fresh `debug_directory:=/data/replay-debug-seed17`.
The launch creates that directory and enables the native debug stream separately
for each EKF. These logs contain callback and enqueue markers; they can be very
large and their I/O can alter scheduling. Wait until the replay container has
fully exited and closed its logs, then summarize them:

```sh
docker --context default run --rm -v g1-rtabmap:/data autonomous-humanoid:sim \
  ros2 run g1_sim g1_summarize_replay_debug \
  --directory /data/replay-debug-seed17 --output /data/replay-debug-summary-seed17.json

docker --context default run --rm -v g1-rtabmap:/data autonomous-humanoid:sim \
  cat /data/replay-debug-summary-seed17.json > replay-debug-summary-seed17.json
```

The summary counts recognized incoming IMU/odometry callback markers, enqueued
and not-enqueued measurement markers and timestamp markers. Check the raw logs
for reasons. A callback is not evidence a measurement was ultimately fused, and
results with debug enabled are not necessarily timing-equivalent to the normal
replay. The parser fails if a filter's log has no recognized callback markers;
log format can differ by robot_localization version.

### Compare the live map with the known scene

While the same sweep container is **still running**, wait for the completion
message and for the RViz map and graph to settle. In a second terminal run:

```sh
docker --context default exec g1-sim /humanoid-entrypoint.sh \
  ros2 run g1_sim g1_evaluate_map
```

This subscribes to the live `/rtabmap/cloud_map` (it does not read a saved DB),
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
docker --context default run --rm -e G1_PHYSICS_BACKEND=cpu -e G1_TEST_RENDER=1 -e G1_TEST_MAPPING=1 \
  autonomous-humanoid:sim python3 -m unittest discover -s /workspace/tests -v
```

The upstream ROS entrypoint behavior is preserved by `/humanoid-entrypoint.sh`,
which sources ROS and the built workspace. `docker compose run --rm humanoid`
requests an NVIDIA GPU; `docker compose run --rm humanoid-cpu` selects CPU
without GPU access. Neither service uses privileged mode or host networking.


## Troubleshooting interrupted package downloads

For the GPU dependencies, use `python3 scripts/fetch_wheels.py gpu` as
described in the GPU section above.

If your network drops large downloads during `docker build`, you can prefetch the
pinned x86-64 / Python 3.12 ONNX Runtime and MuJoCo wheels on the host:

```sh
python3 scripts/fetch_wheels.py
# Or fetch just one: python3 scripts/fetch_wheels.py onnxruntime
docker --context default build --network=host -t autonomous-humanoid:sim .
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

## Reproducible working images and backups

[`docs/reproducible-image.md`](docs/reproducible-image.md) describes how to
preserve a locally modified image and the `g1-rtabmap` volume, extract the
changes a working image contains relative to a repository build, and rebuild
the pinned `sim` → `glim` → `glim-gpu` stack with
`docker/build-glim-stack.sh`. The helpers (`docker/preserve-artifacts.sh`,
`docker/image-delta.sh`) never delete images, volumes, or maps, and
`docker/run-viewer.sh --image TAG` runs a variant tag without re-tagging
anything. The configuration record of the tested Mars/GLIM image is in
[`docs/mars-g1-glim-current-image.md`](docs/mars-g1-glim-current-image.md).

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

Private packages require GHCR authentication. CI builds and runs CPU tests for x86-64; it does not validate CUDA. Isaac Lab,
Newton, and policy-transfer validation remain separate future work.
