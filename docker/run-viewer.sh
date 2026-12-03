#!/usr/bin/env bash
# Start a local, simulation-only GUI using the host's X11/XWayland display.
set -euo pipefail

# Host IPC can work around MIT-SHM errors, but weakens container isolation.
# It is opt-in and applies only to this container.
mode=standalone
map_viewer=false
host_ipc=false
visual_odometry=false
plain_scene=false
while (($#)); do
    case "$1" in
        --mapping|--mapping-sweep)
            if [[ "$mode" != standalone ]]; then
                echo 'Choose only one mapping mode.' >&2
                exit 1
            fi
            mode="$1" ;;
        --map-viewer) map_viewer=true ;;
        --host-ipc) host_ipc=true ;;
        --visual-odometry) visual_odometry=true ;;
        --plain-scene) plain_scene=true ;;
        *)
            echo 'Usage: docker/run-viewer.sh [--mapping|--mapping-sweep] [--map-viewer] [--host-ipc] [--visual-odometry] [--plain-scene]' >&2
            exit 1 ;;
    esac
    shift
done
if [[ "$mode" == standalone && "$map_viewer" == true ]]; then
    echo '--map-viewer requires --mapping or --mapping-sweep.' >&2
    exit 1
fi

if [[ "$visual_odometry" == true && "$mode" != --mapping-sweep ]]; then
    echo '--visual-odometry currently requires --mapping-sweep.' >&2
    exit 1
fi

if [[ "$plain_scene" == true && "$visual_odometry" != true ]]; then
    echo '--plain-scene requires --visual-odometry.' >&2
    exit 1
fi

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
case "$mode" in
    standalone)
        command=(ros2 run g1_sim g1_sim --ros-args -p viewer:=true) ;;
    --mapping)
        command=(ros2 launch g1_sim mapping.launch.py viewer:=true) ;;
    --mapping-sweep)
        command=(ros2 launch g1_sim mapping.launch.py viewer:=true motion_mode:=kinematic_sweep) ;;
esac
if [[ "$visual_odometry" == true ]]; then
    command+=(odometry_source:=visual)
fi
if [[ "$map_viewer" == true ]]; then
    command+=(map_viewer:=true)
fi
if [[ "$plain_scene" == true ]]; then
    command+=(vo_textures:=false)
fi
ipc_options=()
if [[ "$host_ipc" == true ]]; then
    echo 'Warning: sharing the host IPC namespace reduces container isolation.' >&2
    ipc_options+=(--ipc=host)
fi

docker run --rm -it --name g1-sim "${ipc_options[@]}" \
    -e DISPLAY -e XAUTHORITY=/tmp/.g1-Xauthority -e LIBGL_ALWAYS_SOFTWARE=1 \
    -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
    -v "$auth_file:/tmp/.g1-Xauthority:ro" \
    -v g1-rtabmap:/data \
    autonomous-humanoid:local "${command[@]}"
