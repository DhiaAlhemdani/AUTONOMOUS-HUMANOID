# Localization and SLAM

The selected distinct full-SLAM candidate is [GLIM](GLIM.md). The integration builds
upstream GLIM in an optional image, but has not been built or validated here. The RTAB-Map experiment
below is parked and is not the selected solution.

## Upstream 3D LiDAR SLAM reference integration

The current experiment runs an adaptation of IntRoLab's complete ROS 2
[3D LiDAR example](https://github.com/introlab/rtabmap_ros/blob/4c6e81caf952528e4701e800e4299dcfcce19fd3/rtabmap_examples/launch/lidar3d.launch.py):
RTAB-Map ICP odometry, graph mapping, geometric proximity loop constraints and
pose-graph optimization. RTAB-Map is an established open-source SLAM library;
see its [project](https://introlab.github.io/rtabmap/) and
[ROS 2 wrapper](https://github.com/introlab/rtabmap_ros). The upstream example
and ROS wrapper are BSD-licensed; see [RTABMAP_LICENSE.txt](RTABMAP_LICENSE.txt).
The launch file references the example at that exact revision; the actual
RTAB-Map runtime is the ROS Jazzy binary installed in the Docker image and is
not pinned to that source revision.

This is **not a new SLAM algorithm** and it is not a proven fix for this robot.
Our earlier customized RTAB-Map ICP and KISS runs drifted; the upstream profile
has not been validated with this simulator, its two-origin cloud, or its sparse
scene. ICP cannot recover unobservable geometry, and loop closure requires
correctly recognized revisits. Do not use for real hardware or safety decisions.
The prior Layer 0 mapping/KISS/recording work is parked in place, not deleted or
started by this launch. RGB-D remains disabled in this experiment.

The adapter uses the upstream example's LiDAR ICP and graph settings but changes:

- input to the simultaneous, fused XYZ LiDAR cloud in `g1_tracking_link`;
  instantaneous scans have no per-point times, so deskew is disabled;
- frames to `map -> odom -> g1_tracking_link`, with the graph and upstream ICP
  nodes as the sole respective publishers; simulator TF contains only
  tracking-to-body/sensor transforms, never ground-truth global TF;
- scan-only 3D local grids enabled (`Grid/Sensor=0`), ray tracing disabled
  because the merged cloud has two origins;
- a mandatory fresh map directory rather than upstream's `-d` (which deletes a
  default database); visualization node is omitted for headless use; null ICP
  odometry is published on tracking loss for diagnostics;
- simulated raw IMU remains published, but is **not fused** in this reference
  run. Upstream's optional IMU path requires orientation estimation and a
  stabilized frame. Passing raw IMU as orientation would be incorrect.

As in upstream, `Icp/Strategy=1` requests libpointmatcher; RTAB-Map logs a warning
and falls back to PCL if the installed binary lacks it. Check logs to know which
implementation actually ran. ROS, Docker, GPU and a live map have not been
validated here. The evaluation node compares odometry against simulation truth
only; truth is not passed to SLAM. It cannot prove map or loop-closure accuracy.

After rebuilding the image, this headless CPU example creates a fresh database
in the persistent `g1-rtabmap` volume. In a second terminal, the commands in
the same block can start and stop a gentle forward command. Watch the printed
`G1_WALKING_ICP_EVALUATION` report and test revisits before drawing conclusions.
Don't launch a second odometry/SLAM stack in the same ROS domain.

```bash
docker --context default build --network=host -t autonomous-humanoid:sim .
docker compose run --rm --name g1-reference -v g1-rtabmap:/data humanoid-cpu \
  ros2 launch g1_sim upstream_lidar_slam.launch.py \
  run_directory:=/data/reference-$(date +%Y%m%d-%H%M%S)
# In a second terminal while the first command runs:
docker exec -it g1-reference /humanoid-entrypoint.sh bash
# Inside the container, publish at 5 Hz while walking (Ctrl+C to stop):
ros2 topic pub -r 5 /g1/cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.3}, angular: {z: 0.0}}'
```

The controller watchdog stops motion after the command stream stops; this is
not a hardware safety function. Map is `map.db` in the new run directory.
