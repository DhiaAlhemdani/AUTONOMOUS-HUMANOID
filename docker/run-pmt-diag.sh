#!/usr/bin/env bash
# Headless PMT diagnosis inside the glim image (no GLIM/RViz/X11/GPU).
#
#   policy mode (default): real PMT policy stepped headless; logs spawn
#     foot clearances, first action stats, root trajectory until fall.
#   hold mode: passive stand plant control (no ONNX/clip needed).
#
# Usage:
#   bash docker/run-pmt-diag.sh --onnx ~/g1_pmt/grafted_a.onnx \
#       --clip ~/g1_pmt/walkwin_bfs.npz [--mars 0|1] [--vision scan|blind|glim] \
#       [--seconds 12] [--image TAG] [--context NAME]
#   bash docker/run-pmt-diag.sh --mode hold --mars 1
set -euo pipefail

image=autonomous-humanoid:glim-gpu
context_arg=
pmt_onnx=
pmt_clip=
mars=1
mode=policy
vision_source=scan
seconds=12
ref_track=0
dump_feed0=0
dump_feed_frame=0
collision_port=1
dump_traj=0

usage() {
    cat <<'EOF'
Usage: run-pmt-diag.sh [--mode policy|hold] [--mars 0|1] [--vision scan|blind|glim]
                       [--seconds N] [--ref-track] [--dump-feed0] [--dump-feed-frame N] [--dump-traj] [--no-collision-port] [--image TAG] [--context NAME]
                       [--onnx POLICY.onnx --clip CLIP_BFS.npz]
  --collision-port     mjlab collision plant on (default; --no-collision-port opts out)
EOF
}

while (($#)); do
    case "$1" in
        --image)   (($# >= 2)) || { echo '--image requires a value.' >&2; exit 1; }; image="$2"; shift 2 ;;
        --context) (($# >= 2)) || { echo '--context requires a value.' >&2; exit 1; }; context_arg="$2"; shift 2 ;;
        --onnx)    (($# >= 2)) || { echo '--onnx requires a value.' >&2; exit 1; }; pmt_onnx="$2"; shift 2 ;;
        --clip)    (($# >= 2)) || { echo '--clip requires a value.' >&2; exit 1; }; pmt_clip="$2"; shift 2 ;;
        --mars)    (($# >= 2)) || { echo '--mars requires a value.' >&2; exit 1; }; mars="$2"; shift 2 ;;
        --mode)    (($# >= 2)) || { echo '--mode requires a value.' >&2; exit 1; }; mode="$2"; shift 2 ;;
        --vision)  (($# >= 2)) || { echo '--vision requires a value.' >&2; exit 1; }; vision_source="$2"; shift 2 ;;
        --seconds) (($# >= 2)) || { echo '--seconds requires a value.' >&2; exit 1; }; seconds="$2"; shift 2 ;;
        --ref-track) ref_track=1; shift ;;
        --dump-feed0) dump_feed0=1; shift ;;
        --dump-feed-frame)   (($# >= 2)) || { echo '--dump-feed-frame requires a value.' >&2; exit 1; }; dump_feed_frame="$2"; shift 2 ;;
        --collision-port) collision_port=1; shift ;;
        --no-collision-port) collision_port=0; shift ;;
        --dump-traj) dump_traj=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

docker_cmd=(docker)
if [[ -n "$context_arg" ]]; then
    docker_cmd+=(--context "$context_arg")
fi
"${docker_cmd[@]}" image inspect "$image" >/dev/null

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
site=/workspace/install/lib/python3.12/site-packages/g1_sim

env_args=(
    -e G1_PHYSICS_BACKEND=cpu
    -e "G1_MARS_SCENE=$mars"
    -e "G1_PMT_VISION_SOURCE=$vision_source"
    -e "G1_PMT_COLLISION_PORT=$collision_port"
)
mount_args=(
    -v "$repo/tools/whole_body_control/diag_pmt_spawn.py:/mnt/diag_pmt_spawn.py:ro"
    -v "$repo/src/g1_sim/g1_sim/pmt_policy.py:$site/pmt_policy.py:ro"
    -v "$repo/src/g1_sim/g1_sim/simulation.py:$site/simulation.py:ro"
    -v "$repo/src/g1_sim/g1_sim/mars_scene.py:$site/mars_scene.py:ro"
    -v "$repo/src/g1_sim/g1_sim/mars_foot_contact.py:$site/mars_foot_contact.py:ro"
    -v "$repo/src/g1_sim/g1_sim/scene.py:$site/scene.py:ro"
)
if [[ "$mode" == "policy" ]]; then
    test -n "$pmt_onnx" && test -f "$pmt_onnx" || { echo '--onnx PATH (existing file) is required in policy mode.' >&2; exit 1; }
    test -n "$pmt_clip" && test -f "$pmt_clip" || { echo '--clip PATH (existing file) is required in policy mode.' >&2; exit 1; }
    env_args+=(
        -e G1_PMT_POLICY=/mnt/pmt/policy.onnx
        -e G1_PMT_CLIP=/mnt/pmt/clip_bfs.npz
    )
    mount_args+=(
        -v "$pmt_onnx:/mnt/pmt/policy.onnx:ro"
        -v "$pmt_clip:/mnt/pmt/clip_bfs.npz:ro"
    )
elif [[ "$mode" != "hold" ]]; then
    echo "--mode must be policy|hold." >&2; exit 1
fi

if [[ "$dump_feed0" == "1" || "$dump_traj" == "1" ]]; then
    mkdir -p "$repo/diag_out"
    mount_args+=(-v "$repo/diag_out:/mnt/diag_out")
fi
echo "DIAG mode=$mode mars=$mars vision=$vision_source seconds=$seconds collision_port=$collision_port image=$image"
exec "${docker_cmd[@]}" run --rm \
    "${env_args[@]}" "${mount_args[@]}" \
    "$image" bash -lc "source /workspace/install/setup.bash && python3 /mnt/diag_pmt_spawn.py --mode $mode --seconds $seconds $([[ $ref_track == 1 ]] && echo --ref-track) $([[ $dump_feed0 == 1 ]] && echo --dump-feed0 /mnt/diag_out/runtime_feed0.npz --dump-feed-frame $dump_feed_frame) $([[ $dump_traj == 1 ]] && echo --dump-traj /mnt/diag_out/g1_traj.npz)"
