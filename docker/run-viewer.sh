#!/usr/bin/env bash
# Start a local, simulation-only GUI using the host's X11/XWayland display.
set -euo pipefail

# Host IPC can work around MIT-SHM errors, but weakens container isolation.
# It is opt-in and applies only to this container.
mode=standalone
map_viewer=false
viewer_max_fps=
image_override=
control_panel=false
host_ipc=false
gpu=true
cuda_graph=false
physics_profiling=false
icp_smooth_guess=false
use_kiss_icp=false
glim_backend=cpu
glim_backend_set=false
glim_debug=false
glim_fixture_image=false
glim_feature_fixture=false
kiss_registration_diagnostics=false
kiss_record_scans=false
icp_evaluate=false
icp_lidar_comparison=false
backend_selected=
locomotion=false
multi_lidar=false
sensor_fusion=false
evaluate_fusion=false
fusion_ablation=false
fixture_profile=straight
imu_noise_profile=none
imu_noise_seed=17
noise_seed_set=false
slam_directory=
localization_map=
slam_odometry=icp
slam_option_set=false
slam_start=origin
slam_evaluate=false
while (($#)); do
    case "$1" in
        --mapping|--mapping-sweep|--slam|--walking-slam|--glim-slam)
            if [[ "$mode" != standalone ]]; then
                echo 'Choose only one mapping mode.' >&2
                exit 1
            fi
            mode="$1" ;;
        --slam-directory|--localize-map|--slam-odometry|--slam-start|--glim-backend)
            if (($# < 2)) || [[ -z "$2" ]]; then
                echo "$1 requires a value." >&2
                exit 1
            fi
            case "$1" in
                --slam-directory) slam_directory="$2" ;;
                --localize-map) localization_map="$2" ;;
                --slam-odometry) slam_odometry="$2" ;;
                --slam-start) slam_start="$2" ;;
                --glim-backend) glim_backend="$2"; glim_backend_set=true ;;
            esac
            if [[ "$1" != --glim-backend ]]; then slam_option_set=true; fi; shift ;;
        --slam-evaluate) slam_evaluate=true; slam_option_set=true ;;
        --viewer-max-fps)
            if (($# < 2)) || [[ ! "${2:-}" =~ ^[0-9]{1,3}$ ]] || ((10#${2:-0} > 240)); then
                echo '--viewer-max-fps requires an integer from 0 to 240; 0 is uncapped.' >&2
                exit 1
            fi
            viewer_max_fps=$((10#$2)); shift ;;
        --image)
            if (($# < 2)) || [[ -z "${2:-}" || "${2}" == -* || "${2}" == *[[:space:]]* ]]; then
                echo '--image requires a non-empty image tag without leading dashes or whitespace.' >&2
                exit 1
            fi
            image_override="$2"; shift ;;
        --map-viewer) map_viewer=true ;;
        --control-panel) control_panel=true ;;
        --cuda-graph) cuda_graph=true ;;
        --glim-debug) glim_debug=true ;;
        --glim-fixture-image) glim_fixture_image=true ;;
        --glim-feature-fixture) glim_fixture_image=true; glim_feature_fixture=true ;;
        --physics-profile) physics_profiling=true ;;
        --icp-smooth-guess) icp_smooth_guess=true ;;
        --kiss-icp) use_kiss_icp=true ;;
        --kiss-registration-diagnostics) kiss_registration_diagnostics=true ;;
        --kiss-record-scans) kiss_record_scans=true ;;
        --icp-evaluate) icp_evaluate=true ;;
        --icp-lidar-comparison) icp_lidar_comparison=true; icp_evaluate=true ;;
        --icp-no-motion-guess)
            echo '--icp-no-motion-guess is disabled: ICP registration can fail with a null guess. Restart without this option.' >&2
            exit 1 ;;
        --host-ipc) host_ipc=true ;;
        --gpu|--cpu)
            if [[ -n "$backend_selected" && "$backend_selected" != "$1" ]]; then
                echo 'Choose either --gpu or --cpu, not both.' >&2
                exit 1
            fi
            backend_selected="$1"
            if [[ "$1" == --gpu ]]; then gpu=true; else gpu=false; fi ;;
        --locomotion) locomotion=true ;;
        --multi-lidar) multi_lidar=true ;;
        --sensor-fusion) sensor_fusion=true; multi_lidar=true ;;
        --evaluate-fusion) evaluate_fusion=true ;;
        --fusion-ablation) fusion_ablation=true ;;
        --varied-motion) fixture_profile=varied ;;
        --imu-noise) imu_noise_profile=moderate ;;
        --imu-seed)
            if (($# < 2)) || [[ ! "$2" =~ ^[0-9]+$ ]]; then
                echo '--imu-seed requires a nonnegative integer.' >&2
                exit 1
            fi
            imu_noise_seed="$2"; noise_seed_set=true; shift ;;
        *)
            echo 'Usage: docker/run-viewer.sh [--mapping|--mapping-sweep|--slam|--walking-slam|--glim-slam --slam-directory PATH] [--localize-map PATH] [--slam-odometry icp|fused] [--glim-backend cpu|gpu] [--glim-debug] [--glim-fixture-image] [--glim-feature-fixture] [--slam-start origin|offset] [--slam-evaluate] [--map-viewer] [--viewer-max-fps 0-240] [--image TAG] [--control-panel] [--host-ipc] [--gpu|--cpu] [--cuda-graph] [--physics-profile] [--icp-smooth-guess] [--kiss-icp] [--kiss-registration-diagnostics] [--kiss-record-scans] [--icp-evaluate] [--icp-lidar-comparison] [--locomotion] [--multi-lidar] [--sensor-fusion] [--evaluate-fusion] [--fusion-ablation] [--varied-motion] [--imu-noise] [--imu-seed N]' >&2
            exit 1 ;;
    esac
    shift
done
if [[ "$mode" == standalone && "$map_viewer" == true ]]; then
    echo '--map-viewer requires --mapping, --mapping-sweep or --slam.' >&2
    exit 1
fi
if [[ -n "$viewer_max_fps" && "$mode" != --glim-slam ]]; then
    echo '--viewer-max-fps currently requires --glim-slam.' >&2
    exit 1
fi

if [[ "$control_panel" == true && "$mode" != --walking-slam && "$mode" != --glim-slam && ( "$mode" != standalone || "$locomotion" != true ) ]]; then
    echo '--control-panel requires --walking-slam or standalone --locomotion.' >&2
    exit 1
fi

if [[ "$kiss_record_scans" == true && "$use_kiss_icp" != true ]]; then
    echo '--kiss-record-scans requires --walking-slam --kiss-icp.' >&2
    exit 1
fi
if [[ "$kiss_registration_diagnostics" == true && "$use_kiss_icp" != true ]]; then
    echo '--kiss-registration-diagnostics requires --walking-slam --kiss-icp.' >&2
    exit 1
fi
if [[ "$use_kiss_icp" == true && "$mode" != --walking-slam ]]; then
    echo '--kiss-icp requires --walking-slam.' >&2
    exit 1
fi
if [[ "$use_kiss_icp" == true && ( "$icp_smooth_guess" == true || "$icp_lidar_comparison" == true ) ]]; then
    echo '--kiss-icp cannot be combined with legacy RTAB-Map ICP comparison flags.' >&2
    exit 1
fi
if [[ "$icp_evaluate" == true && "$mode" != --walking-slam ]]; then
    echo '--icp-evaluate requires --walking-slam.' >&2
    exit 1
fi
if [[ "$icp_smooth_guess" == true && "$mode" != --walking-slam ]]; then
    echo '--icp-smooth-guess requires --walking-slam.' >&2
    exit 1
fi
if [[ "$physics_profiling" == true && "$gpu" != true ]]; then
    echo '--physics-profile requires --gpu (warp_cuda).' >&2
    exit 1
fi
if [[ "$cuda_graph" == true && "$gpu" != true ]]; then
    echo '--cuda-graph requires --gpu (warp_cuda); CPU fallback is not allowed.' >&2
    exit 1
fi
if [[ "$gpu" == true && ( "$mode" == --slam || "$mode" == --mapping-sweep || "$sensor_fusion" == true ) ]]; then
    echo 'GPU physics currently supports untethered physics only, not SLAM, sweeps, or tethered sensor fusion. Use --cpu for these modes.' >&2
    exit 1
fi

if [[ "$locomotion" == true && "$mode" != standalone ]]; then
    echo '--locomotion currently supports the standalone simulation only.' >&2
    exit 1
fi

if [[ "$slam_option_set" == true && "$mode" != --slam && "$mode" != --walking-slam && "$mode" != --glim-slam ]]; then
    echo 'SLAM options require --slam or --walking-slam.' >&2
    exit 1
fi
if [[ "$glim_backend" != cpu && "$glim_backend" != gpu ]]; then
    echo '--glim-backend must be cpu or gpu.' >&2
    exit 1
fi
if [[ "$glim_backend_set" == true && "$mode" != --glim-slam ]]; then
    echo '--glim-backend requires --glim-slam.' >&2
    exit 1
fi
if [[ "$glim_debug" == true && "$mode" != --glim-slam ]]; then
    echo '--glim-debug requires --glim-slam.' >&2
    exit 1
fi
if [[ "$glim_fixture_image" == true && ( "$mode" != --glim-slam || "$glim_backend" != gpu ) ]]; then
    echo '--glim-fixture-image and --glim-feature-fixture require --glim-slam --glim-backend gpu.' >&2
    exit 1
fi
if [[ "$mode" == --glim-slam ]]; then
    if [[ -z "$slam_directory" || "$slam_directory" != /* ]]; then
        echo '--glim-slam requires a new absolute --slam-directory.' >&2
        exit 1
    fi
    if [[ -n "$localization_map" || "$slam_odometry" != icp || "$slam_start" != origin || "$slam_evaluate" == true || "$sensor_fusion" == true || "$multi_lidar" == true || "$evaluate_fusion" == true || "$fusion_ablation" == true ]]; then
        echo '--glim-slam configures its own sensors; legacy SLAM and fusion options are not supported.' >&2
        exit 1
    fi
fi
if [[ "$mode" == --walking-slam ]]; then
    if [[ -z "$slam_directory" || "$slam_directory" != /* ]]; then
        echo '--walking-slam requires a new absolute --slam-directory.' >&2
        exit 1
    fi
    if [[ -n "$localization_map" || "$slam_odometry" != icp || "$slam_start" != origin || "$slam_evaluate" == true || "$sensor_fusion" == true || "$multi_lidar" == true || "$evaluate_fusion" == true || "$fusion_ablation" == true ]]; then
        echo '--walking-slam currently supports ICP mapping from origin only; do not combine with other SLAM or fusion options.' >&2
        exit 1
    fi
fi
if [[ "$mode" == --slam ]]; then
    if [[ -z "$slam_directory" || "$slam_directory" != /* || ( "$slam_odometry" != icp && "$slam_odometry" != fused ) ]]; then
        echo '--slam requires an absolute --slam-directory and --slam-odometry icp or fused.' >&2
        exit 1
    fi
    if [[ ( "$slam_start" != origin && "$slam_start" != offset ) || ( "$slam_start" == offset && -z "$localization_map" ) ]]; then
        echo '--slam-start must be origin, or offset with --localize-map.' >&2
        exit 1
    fi
    if [[ "$sensor_fusion" == true || "$multi_lidar" == true || "$evaluate_fusion" == true || "$fusion_ablation" == true ]]; then
        echo '--slam configures sensors itself; do not combine with mapping fusion/ablation flags.' >&2
        exit 1
    fi
fi

if [[ ( "$fixture_profile" != straight || "$imu_noise_profile" != none || "$noise_seed_set" == true ) && "$fusion_ablation" != true ]]; then
    echo '--varied-motion, --imu-noise and --imu-seed require --fusion-ablation.' >&2
    exit 1
fi
if [[ "$noise_seed_set" == true && "$imu_noise_profile" == none ]]; then
    echo '--imu-seed requires --imu-noise.' >&2
    exit 1
fi
if [[ "$fusion_ablation" == true && ( "$sensor_fusion" != true || "$evaluate_fusion" != true ) ]]; then
    echo '--fusion-ablation requires --sensor-fusion and --evaluate-fusion.' >&2
    exit 1
fi
if [[ "$evaluate_fusion" == true && "$sensor_fusion" != true ]]; then
    echo '--evaluate-fusion requires --sensor-fusion.' >&2
    exit 1
fi
if [[ "$sensor_fusion" == true && "$mode" != --mapping ]]; then
    echo '--sensor-fusion requires --mapping (tethered physical test); the kinematic sweep has no valid IMU.' >&2
    exit 1
fi
if [[ "$mode" == standalone && "$multi_lidar" == true ]]; then
    echo '--multi-lidar requires --mapping or --mapping-sweep.' >&2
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

# Choose the requested scenario; backend selection follows below.
case "$mode" in
    standalone)
        if [[ "$control_panel" == true ]]; then
            command=(ros2 launch g1_sim locomotion_panel.launch.py viewer:=true)
        else
            command=(ros2 run g1_sim g1_sim --ros-args -p viewer:=true)
        fi ;;
    --mapping)
        command=(ros2 launch g1_sim mapping.launch.py viewer:=true) ;;
    --mapping-sweep)
        command=(ros2 launch g1_sim mapping.launch.py viewer:=true motion_mode:=kinematic_sweep) ;;
    --glim-slam)
        command=(ros2 launch g1_sim glim_slam.launch.py viewer:=true "run_directory:=$slam_directory" "glim_backend:=$glim_backend" "glim_debug:=$glim_debug")
        if [[ "$glim_fixture_image" == true ]]; then command+=("feature_rich_fixture:=$glim_feature_fixture"); fi ;;
    --walking-slam)
        command=(ros2 launch g1_sim walking_slam.launch.py viewer:=true "run_directory:=$slam_directory") ;;
    --slam)
        command=(ros2 launch g1_sim slam.launch.py viewer:=true "run_directory:=$slam_directory" "odometry:=$slam_odometry" "start:=$slam_start" "evaluate:=$slam_evaluate")
        if [[ -n "$localization_map" ]]; then
            command+=(mode:=localization "source_map:=$localization_map")
        fi ;;
esac
if [[ "$locomotion" == true && "$control_panel" != true ]]; then
    command+=(-p locomotion:=true)
fi
if [[ "$multi_lidar" == true ]]; then
    command+=(multi_lidar:=true)
fi
if [[ "$sensor_fusion" == true ]]; then
    command+=(sensor_fusion:=true motion_mode:=tethered_test)
fi
if [[ "$evaluate_fusion" == true ]]; then
    command+=(evaluate_fusion:=true)
fi
if [[ "$fusion_ablation" == true ]]; then
    command+=(fusion_ablation:=true "fixture_profile:=$fixture_profile" "imu_noise_profile:=$imu_noise_profile" "imu_noise_seed:=$imu_noise_seed")
fi
if [[ "$map_viewer" == true ]]; then
    command+=(map_viewer:=true)
fi
if [[ -n "$viewer_max_fps" ]]; then
    command+=("viewer_max_fps:=${viewer_max_fps}.0")
fi
if [[ "$physics_profiling" == true ]]; then
    if [[ "$mode" == standalone && "$control_panel" != true ]]; then
        command+=(-p physics_profiling:=true)
    else
        command+=(physics_profiling:=true)
    fi
fi
if [[ "$cuda_graph" == true ]]; then
    if [[ "$mode" == standalone && "$control_panel" != true ]]; then
        command+=(-p cuda_graph:=true)
    else
        command+=(cuda_graph:=true)
    fi
fi
if [[ "$use_kiss_icp" == true ]]; then
    command+=(odometry_backend:=kiss)
fi
if [[ "$kiss_registration_diagnostics" == true ]]; then
    command+=(kiss_registration_diagnostics:=true)
fi
if [[ "$kiss_record_scans" == true ]]; then
    command+=(kiss_record_scans:=true)
fi
if [[ "$icp_smooth_guess" == true ]]; then
    command+=(icp_guess_smoothing:=0.5)
fi
if [[ "$icp_evaluate" == true ]]; then
    command+=(icp_evaluate:=true)
fi
if [[ "$icp_lidar_comparison" == true ]]; then
    command+=(icp_lidar_comparison:=true)
fi
if [[ "$control_panel" == true && ( "$mode" == --walking-slam || "$mode" == --glim-slam ) ]]; then
    command+=(control_panel:=true)
fi
if [[ ( "$mode" == --walking-slam || "$mode" == --glim-slam || ( "$mode" == standalone && "$control_panel" == true ) ) && "$gpu" != true ]]; then
    command+=(physics_backend:=cpu)
fi
image=autonomous-humanoid:sim
if [[ "$mode" == --glim-slam ]]; then
    if [[ "$glim_backend" == gpu ]]; then
        if [[ "$glim_fixture_image" == true ]]; then image=autonomous-humanoid:glim-fixture; else image=autonomous-humanoid:glim-gpu; fi
    else image=autonomous-humanoid:glim; fi
fi
if [[ -n "$image_override" ]]; then
    image="$image_override"
fi
gpu_options=()
render_software=1
physics_backend=cpu
if [[ "$gpu" == true || ( "$mode" == --glim-slam && "$glim_backend" == gpu ) ]]; then
    gpu_options+=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display)
fi
if [[ "$gpu" == true ]]; then
    gpu_options+=(-v g1-warp-cache:/var/cache/g1-warp)
    render_software=0
    physics_backend=warp_cuda
    if [[ "$mode" == standalone && "$control_panel" != true ]]; then
        command+=(-p physics_backend:=warp_cuda)
    else
        command+=(physics_backend:=warp_cuda)
    fi
fi
ipc_options=()
if [[ "$host_ipc" == true ]]; then
    echo 'Warning: sharing the host IPC namespace reduces container isolation.' >&2
    ipc_options+=(--ipc=host)
fi

docker run --rm -it --name g1-sim "${ipc_options[@]}" "${gpu_options[@]}" \
    -e DISPLAY -e XAUTHORITY=/tmp/.g1-Xauthority -e LIBGL_ALWAYS_SOFTWARE="$render_software" \
    -e G1_PHYSICS_BACKEND="$physics_backend" \
    -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
    -v "$auth_file:/tmp/.g1-Xauthority:ro" \
    -v g1-rtabmap:/data \
    "$image" "${command[@]}"
