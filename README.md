# Autonomous Humanoid

A **simulation-only** humanoid project based on the [roadmap](docs/roadmap.md).
The first milestone runs the 29-actuator Unitree G1 model in headless MuJoCo,
publishes joint states and simulation time to ROS 2 Jazzy, and accepts joint
position targets. The model comes from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1),
pinned in the Dockerfile; its BSD-3-Clause license is included with the model
inside the image at `/opt/humanoid/models/unitree_g1/LICENSE`.

**Not a robot controller:** there is no balance controller, walking policy,
SLAM, safety supervisor, Isaac Lab training, or hardware interface yet. The G1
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
ROS domain. There is no viewer or RGB-D/LiDAR bridge yet.

To run all simulation and ROS integration tests inside the image:

```sh
docker compose run --rm humanoid python3 -m unittest discover -s /workspace/tests -v
```

The upstream ROS entrypoint behavior is preserved by `/humanoid-entrypoint.sh`,
which sources ROS and the built workspace. You can start a shell with
`docker compose run --rm humanoid`. There is no privileged mode, device access,
host networking, or GPU access by default.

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
