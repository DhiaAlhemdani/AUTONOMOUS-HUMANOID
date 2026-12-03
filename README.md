# Autonomous Humanoid

The [project roadmap](docs/roadmap.md) describes the proposed architecture.
This repository currently provides documentation and a **foundation** container,
not a working autonomous humanoid. It includes ROS 2 Jazzy, colcon, and CPU
ONNX Runtime. SLAM, policies, whole-body control, and the safety supervisor are
not implemented or configured. Do not connect this image to actuators as a robot
controller; a tested, independent safety system is required first.

## Build and run locally

With Docker installed:

```sh
docker build -t autonomous-humanoid:local .
docker run --rm -it autonomous-humanoid:local
```

The upstream ROS entrypoint sources ROS 2 automatically. Inside the shell, try
`ros2 pkg prefix rclpy` or `python3 -c 'import onnxruntime; print(onnxruntime.__version__)'`.
The roadmap is available at `/workspace/docs/roadmap.md`. Alternatively, run
`docker compose run --rm humanoid` to build and start the image via Compose.
No host networking, privileged mode, devices, or GPU access are enabled by default.

## GitHub Actions and GHCR

[The workflow](.github/workflows/docker.yml) builds and smoke-tests the image on
pull requests to `main`. Pushes to `main`, version tags such as `v1.0.0`, and
manual runs also publish to `ghcr.io/dhiaalhemdani/autonomous-humanoid`, using
`GITHUB_TOKEN` with `packages: write`; no personal access token is needed by the
workflow. Main gets `main`, `latest`, and SHA tags; version tags get semantic
version and SHA tags. Manual runs publish branch and SHA tags (and `latest` on
the default branch). A release version may also receive `latest`. Publishing
requires Actions to have package-write permission and, for an existing package,
repository access to that package. The workflow must exist on GitHub before it
can run; package visibility is managed in GitHub's package settings.

After a successful publish, pull the image with:

```sh
docker pull ghcr.io/dhiaalhemdani/autonomous-humanoid:latest
docker run --rm -it ghcr.io/dhiaalhemdani/autonomous-humanoid:latest
```

If the package is private, authenticate to GHCR with an appropriately authorized
GitHub credential first. The CI image is built for the GitHub-hosted runner's
architecture (x86-64); Jetson/ARM, NVIDIA GPU access, Isaac Lab, hardware drivers,
and deployment-specific dependencies require separate setup and testing.
