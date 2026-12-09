# Mars G1 GLIM: current experimental image

## Scope

This document records the simulation configuration and tests performed so far.
It is not a claim that localization, locomotion stability, or real-time
performance has been fully validated. The configuration is simulation-only.

The intended final image tag is `autonomous-humanoid:glim-gpu`. The tested
temporary image was
`autonomous-humanoid:glim-mars-holosoma-isolated-viewer-join-test`.
Verify the final tag locally with `docker image inspect`; promotion and
cleanup were not confirmed in the recorded test output.

## Scene and locomotion

- The scene uses the selected public Mars terrain from
  [Space Robotics Gazebo Environments](https://github.com/AndrejOrsula/space_robotics_gz_envs),
  with a collision heightfield and no raised starting pad.
- G1 uses Earth gravity and the experimental Holosoma FastSAC walking policy.
- The image contains terrain-contact and foot-collision changes made during
  testing. These changes affect simulation geometry and are not a claim of
  hardware fidelity.
- The GUI accepts forward commands from 0 to 1.0 m/s and yaw commands up to
  ±1.0 rad/s. A command is a target, not a guarantee of achieved speed.
- STOP requests zero velocity; it is not an emergency stop.

## Physics and visualization

The most recently reported smooth configuration used:

- CPU physics, with fixed 2 ms simulation steps and five steps per ROS tick.
- CUDA graph **off**, because graph mode requires the GPU physics backend.
- A separate MuJoCo viewer process with a latest-state mailbox and a 20 FPS
  synchronization cap. Camera controls are local to the viewer. Viewer-window
  physics perturbations and model edits do not control the simulation; use the
  G1 control panel.
- GPU GLIM and an NVIDIA-rendering request for MuJoCo and RViz. The environment
  request alone does not prove which renderer was active.
- Physics and sensor work still share the ROS tick. This is not a hard
  real-time scheduler.

In recent full-stack CPU-physics windows, real-time factor was approximately
0.65–0.77; the user reported the run as smooth and faster. Earlier state-sync
runs reached approximately 0.83–0.85 under different conditions. These are
observations, not a 0.90 real-time guarantee or a controlled benchmark.

## Sensors and mapping

- Two LiDARs each use 180 horizontal samples and 16 vertical channels, with
  individual MuJoCo first-return raycasts and a 0.10–10 m range.
- LiDAR scans are scheduled at 10 Hz in simulation time; IMU data is published
  at the simulator's sensor schedule. The LiDAR model is instantaneous and
  idealized.
- GLIM receives LiDAR and IMU data. Ground truth is diagnostic only and is not
  supplied to SLAM.
- RViz displays the GLIM map and the robot. Its global robot position uses an
  estimated transform; the articulated visual posture comes from simulation.
- Runs write under a fresh `/data` directory in the `g1-rtabmap` Docker volume.
  Stop a launch with Ctrl+C and allow GLIM time to save.

The parallel individual-ray implementation was checked against the serial
reference, including complete samples and BVH marks, on CPU and `warp_cuda`.
These tests cover selected states and do not prove correctness for every
possible scene or trajectory.

## Launch requirements

The working launch used the following settings:

- Image: the verified current image, intended to be tagged `glim-gpu`.
- `physics_backend:=cpu`, `cuda_graph:=false`, `glim_backend:=gpu`.
- `viewer:=true`, `viewer_max_fps:=20.0`, `map_viewer:=true`,
  `control_panel:=true`, and `performance_logging:=true`.
- NVIDIA Docker graphics/display capabilities and X11 authorization.
- NVIDIA RViz launch override; the stock launch file requests software RViz.
- A fresh absolute `run_directory` under `/data`, backed by `g1-rtabmap`.

The image tag alone does not encode all launch settings. The existing
repository viewer script may select different rendering or physics settings;
use a verified launch configuration rather than assuming defaults match this
test.

## Known limitations and next work

1. RViz robot markers and the MuJoCo viewer are not yet synchronized. The
   tested RViz markers use the latest estimated transform with an older
   articulated snapshot. A timestamp-aware, bounded visualization buffer
   remains to be implemented and tested.
2. Long-duration standing and rough-terrain walking stability are not
   established; stationary falls were observed.
3. GPU headless repeatability differed across short trials, so exact GPU
   trajectory parity with the isolated viewer has not been established.
4. Map geometry, loop closure, localization accuracy on varied routes, and
   sensor timing need further controlled validation. Ground-truth comparisons
   are diagnostic and first-pose aligned, not absolute map accuracy.
5. The working image contains image-local changes that have not yet been
   integrated into the repository build. Rebuilding the `glim-gpu` tag from
   the current repository could replace those changes. Make the build
   reproducible and validate it before treating this as a final release.
