#!/usr/bin/env bash
# Start a local, simulation-only GUI using the host's X11/XWayland display.
set -euo pipefail

if ! command -v xauth >/dev/null; then
    echo 'xauth is required on the host (Ubuntu: sudo apt install xauth).' >&2
    exit 1
fi
if [[ -z "${DISPLAY:-}" || ( "$DISPLAY" != :* && "$DISPLAY" != unix:* ) ]]; then
    echo 'A local X11/XWayland DISPLAY is required (for example :0).' >&2
    exit 1
fi
if [[ ! -d /tmp/.X11-unix ]]; then
    echo 'The host X11 socket directory /tmp/.X11-unix is missing.' >&2
    exit 1
fi

auth_dir=$(mktemp -d)
trap 'rm -rf "$auth_dir"' EXIT
auth_file="$auth_dir/Xauthority"
touch "$auth_file"
# FamilyWild allows the matching local display cookie inside the container.
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$auth_file" nmerge -
if [[ -z "$(xauth -f "$auth_file" list)" ]]; then
    echo 'No X11 authorization cookie found for DISPLAY. Check your desktop session and XAUTHORITY.' >&2
    exit 1
fi

# Software rendering avoids requiring NVIDIA Container Toolkit for this first viewer.
if [[ "${1:-}" == '--mapping' && $# -eq 1 ]]; then
    command=(ros2 launch g1_sim mapping.launch.py viewer:=true)
elif [[ "${1:-}" == '--mapping-sweep' && $# -eq 1 ]]; then
    command=(ros2 launch g1_sim mapping.launch.py viewer:=true motion_mode:=kinematic_sweep)
elif [[ $# -eq 0 ]]; then
    command=(ros2 run g1_sim g1_sim --ros-args -p viewer:=true)
else
    echo 'Usage: docker/run-viewer.sh [--mapping|--mapping-sweep]' >&2
    exit 1
fi

docker run --rm -it --name g1-sim \
    -e DISPLAY -e XAUTHORITY=/tmp/.g1-Xauthority -e LIBGL_ALWAYS_SOFTWARE=1 \
    -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
    -v "$auth_file:/tmp/.g1-Xauthority:ro" \
    -v g1-rtabmap:/data \
    autonomous-humanoid:local "${command[@]}"
