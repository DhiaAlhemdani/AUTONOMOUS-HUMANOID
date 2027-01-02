#!/usr/bin/env bash
# Launch Mars + GLIM + RViz with the PMT tracker (trained checkpoint ONNX)
# instead of the velocity locomotion policy, against the X11 display.
#
# This is the launcher used to record the working image's behaviour
# (docs/mars-g1-glim-current-image.md), ported from the laptop session:
# a throwaway Xauthority, the image's launch file rewritten at runtime from
# mesa to the NVIDIA PRIME override, a fresh /data run directory, and the
# exact ros2 arguments that produced the RTF 0.65-0.77 runs.
#
# Never deletes images, volumes, or maps; only creates files and containers
# that it removes with --rm on exit.
set -euo pipefail

image=autonomous-humanoid:glim-gpu
context_arg=
slam_directory=
pmt_onnx=
pmt_clip=
pmt_sha256=
vision_source=scan
blind_vision=0
collision_port=1

usage() {
    cat <<'EOF'
Usage: run-pmt-glim-viz.sh --onnx POLICY.onnx --clip CLIP_BFS.npz [--sha256 HEX] [--image TAG] [--context NAME] [--slam-directory DIR]

Start the working Mars/GLIM configuration: CPU physics, CUDA graph off,
GPU GLIM, NVIDIA OpenGL override, 20 FPS viewer cap, fresh /data run dir.

  --image TAG           Image to run (default: autonomous-humanoid:glim-gpu)
  --context NAME        Docker context to use (like `docker --context NAME`)
  --slam-directory DIR  Reuse a SLAM run directory instead of a fresh one
  --onnx PATH           PMT vision-policy ONNX (export_pmt_vision_onnx.py)
  --clip PATH           BFS-order motion clip (convert_clip_to_bfs.py)
  --sha256 HEX          Optional ONNX SHA256 pin (G1_PMT_ONNX_SHA256)
  --glim-vision         D4: policy grid from GLIM aligned points (G1_PMT_VISION_SOURCE=glim)
  --blind               D4 comparison: zeroed vision grid (G1_PMT_VISION_BLIND=1; wins over --glim-vision)
  --no-collision-port   Stock Menagerie collision plant instead of mjlab port (default on)
  -h, --help            Show this help
EOF
}

while (($#)); do
    case "$1" in
        --image)
            (($# >= 2)) || { echo '--image requires a value.' >&2; exit 1; }
            image="$2"; shift 2 ;;
        --context)
            (($# >= 2)) || { echo '--context requires a value.' >&2; exit 1; }
            context_arg="$2"; shift 2 ;;
        --slam-directory)
            (($# >= 2)) || { echo '--slam-directory requires a value.' >&2; exit 1; }
            slam_directory="$2"; shift 2 ;;
        --onnx)
            (($# >= 2)) || { echo '--onnx requires a value.' >&2; exit 1; }
            pmt_onnx="$2"; shift 2 ;;
        --clip)
            (($# >= 2)) || { echo '--clip requires a value.' >&2; exit 1; }
            pmt_clip="$2"; shift 2 ;;
        --sha256)
            (($# >= 2)) || { echo '--sha256 requires a value.' >&2; exit 1; }
            pmt_sha256="$2"; shift 2 ;;
        --glim-vision)
            vision_source=glim; shift ;;
        --blind)
            blind_vision=1; shift ;;
        --collision-port)
            collision_port=1; shift ;;
        --no-collision-port)
            collision_port=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

docker_cmd=(docker)
if [[ -n "$context_arg" ]]; then
    docker_cmd+=(--context "$context_arg")
fi

"${docker_cmd[@]}" image inspect "$image" >/dev/null
if "${docker_cmd[@]}" inspect g1-sim >/dev/null 2>&1; then
    echo 'Wait for the previous g1-sim run to finish shutting down.' >&2
    exit 1
fi
test -n "${DISPLAY:-}" || { echo 'DISPLAY is not set.' >&2; exit 1; }
command -v xauth >/dev/null || { echo 'xauth is required.' >&2; exit 1; }
test -d /tmp/.X11-unix || { echo '/tmp/.X11-unix is missing; no X display socket.' >&2; exit 1; }

# A container-local Xauthority: share only this display, and only with the
# container's magic family prefix, instead of the host's full authority file.
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
touch "$tmp/Xauthority"
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$tmp/Xauthority" nmerge -
test -n "$(xauth -f "$tmp/Xauthority" list)"

# Rewrite the repo's launch file (source of truth) from software mesa to
# the NVIDIA PRIME override, then bind-mount it back read-only for this
# run only, together with the GT display bridge module and the RViz
# config that consumes it. Nothing is written into the image.
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sed "s/'LIBGL_ALWAYS_SOFTWARE': '1', '__GLX_VENDOR_LIBRARY_NAME': 'mesa'/'LIBGL_ALWAYS_SOFTWARE': '0', '__GLX_VENDOR_LIBRARY_NAME': 'nvidia', '__NV_PRIME_RENDER_OFFLOAD': '1'/" \
    "$repo/src/g1_sim/launch/glim_slam.launch.py" \
    > "$tmp/glim_slam.launch.py"
test "$(grep -F -c "'__GLX_VENDOR_LIBRARY_NAME': 'nvidia'" "$tmp/glim_slam.launch.py")" = 1

if [[ -n "$slam_directory" ]]; then
    run="$slam_directory"
else
    run="/data/pmt-glim-viz-$(date +%Y%m%d-%H%M%S)-$$"
fi
echo "Image: $image"
echo "New run: $run"
echo "CPU physics, CUDA graph off, GPU GLIM, 20 FPS viewer."
test -n "$pmt_onnx" && test -f "$pmt_onnx" || { echo '--onnx PATH (existing file) is required.' >&2; exit 1; }
test -n "$pmt_clip" && test -f "$pmt_clip" || { echo '--clip PATH (existing file) is required.' >&2; exit 1; }
echo "PMT policy: $pmt_onnx  clip: $pmt_clip"

exec "${docker_cmd[@]}" run --rm -it --name g1-sim --gpus all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
    -e DISPLAY -e XAUTHORITY=/tmp/.g1-Xauthority \
    -e LIBGL_ALWAYS_SOFTWARE=0 \
    -e __NV_PRIME_RENDER_OFFLOAD=1 \
    -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
    -e G1_PHYSICS_BACKEND=cpu \
    -e G1_PMT_POLICY=/mnt/pmt/policy.onnx \
    -e G1_PMT_CLIP=/mnt/pmt/clip_bfs.npz \
    -e G1_PMT_ONNX_SHA256="$pmt_sha256" \
    -e G1_PMT_VISION_SOURCE="$vision_source" \
    -e G1_PMT_VISION_BLIND="$blind_vision" \
    -e G1_PMT_COLLISION_PORT="$collision_port" \
    -v "$pmt_onnx:/mnt/pmt/policy.onnx:ro" \
    -v "$pmt_clip:/mnt/pmt/clip_bfs.npz:ro" \
    -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
    -v "$tmp/Xauthority:/tmp/.g1-Xauthority:ro" \
    -v "$tmp/glim_slam.launch.py:/workspace/install/share/g1_sim/launch/glim_slam.launch.py:ro" \
    -v "$repo/src/g1_sim/g1_sim/gt_display_anchor.py:/workspace/install/lib/python3.12/site-packages/g1_sim/gt_display_anchor.py:ro" \
    -v "$repo/src/g1_sim/g1_sim/node.py:/workspace/install/lib/python3.12/site-packages/g1_sim/node.py:ro" \
    -v "$repo/src/g1_sim/g1_sim/glim_cloud.py:/workspace/install/lib/python3.12/site-packages/g1_sim/glim_cloud.py:ro" \
    -v "$repo/src/g1_sim/g1_sim/glim_elevation.py:/workspace/install/lib/python3.12/site-packages/g1_sim/glim_elevation.py:ro" \
    -v "$repo/src/g1_sim/g1_sim/pmt_policy.py:/workspace/install/lib/python3.12/site-packages/g1_sim/pmt_policy.py:ro" \
    -v "$repo/src/g1_sim/g1_sim/simulation.py:/workspace/install/lib/python3.12/site-packages/g1_sim/simulation.py:ro" \
    -v "$repo/src/g1_sim/rviz/glim_slam.rviz:/workspace/install/share/g1_sim/rviz/glim_slam.rviz:ro" \
    -v g1-rtabmap:/data \
    "$image" ros2 launch g1_sim glim_slam.launch.py \
        viewer:=true viewer_max_fps:=20.0 \
        physics_backend:=cpu cuda_graph:=false \
        glim_backend:=gpu performance_logging:=true locomotion:=false \
        map_viewer:=true control_panel:=true \
        "run_directory:=$run"
