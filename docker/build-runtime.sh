#!/usr/bin/env bash
# Build the single-image runtime (docker/Dockerfile.runtime) and record the
# resulting provenance manifest. Preferred over the three-stage stack for
# routine rebuilds: stable native layers sit below volatile src/test layers,
# so src edits do not recompile GTSAM/GLIM.
#
# Usage:
#   ./docker/build-runtime.sh [--context NAME] [--build-arg NAME=VALUE ...] [--skip-existing]
#
# Requires exactly one Docker buildx build with the project's default local
# builder context. Never removes or re-tags an existing image; if the target
# tag exists, the new tag points at the freshly built content and the old
# content survives under its previous image ID.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: ./docker/build-runtime.sh [--context NAME] [--build-arg NAME=VALUE ...] [--skip-existing]

Builds the single runtime image (simulation + GLIM CPU/CUDA in one chain) and
writes a stack-build-manifest-<UTC>.json provenance manifest next to its log.

Options:
  --context NAME          Docker context to use (default: the active context,
                          preferring 'default' when present).
  --build-arg NAME=VALUE  Forward a Docker build argument (may repeat), e.g.
                          GLIM_BUILD_JOBS=8 or GLIM_CUDA_ARCHITECTURES=86.
  --skip-existing         Do nothing when autonomous-humanoid:glim-gpu exists.
  -h, --help              Show this help.
USAGE
}

context_name=""
build_args=()
skip_existing=false
while (($# > 0)); do
    case "$1" in
        --context)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--context requires a name.' >&2
                exit 2
            fi
            context_name="$2"; shift ;;
        --build-arg)
            if (($# < 2)) || [[ "$2" != *=* ]]; then
                echo '--build-arg requires KEY=VALUE.' >&2
                exit 2
            fi
            # Store the flag too: a bare KEY=VALUE would be parsed by
            # `docker build` as the context path, pushing `.` out of place.
            build_args+=("--build-arg" "$2"); shift ;;
        # Single-token forms: no branch-level shift (the loop shifts once).
        --build-arg=*)
            build_args+=("--build-arg" "${1#*=}") ;;
        --skip-existing) skip_existing=true ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if ! command -v docker >/dev/null 2>&1; then
    echo 'docker is required on PATH. Run this script on the laptop; the Arena sandbox has no docker daemon.' >&2
    exit 2
fi

# Resolve the repo root even when invoked via a symlink.
script_path="${BASH_SOURCE[0]:-$0}"
while [ -L "$script_path" ]; do
    script_link="$(readlink "$script_path")"
    case "$script_link" in
        /*) script_path="$script_link" ;;
        *) script_path="$(dirname "$script_path")/$script_link" ;;
    esac
done
repo_root="$(cd "$(dirname "$script_path")/.." && pwd)"
cd "$repo_root"

# Prefer an explicit --context; otherwise pin 'default' when it exists so an
# unrelated buildx builder never shadows the docker CLI's default engine
# (same selection rule as docker/preserve-artifacts.sh and run-glim-mars.sh).
docker_cmd=(docker)
if [[ -n "$context_name" ]]; then
    docker_cmd+=(--context "$context_name")
elif docker context ls --format '{{.Name}}' 2>/dev/null | grep -qx 'default'; then
    docker_cmd+=(--context default)
fi

tag=autonomous-humanoid:glim-gpu
stamp=$(date -u +%Y%m%dT%H%M%SZ)
manifest="$repo_root/stack-build-manifest-$stamp.json"
logfile="$repo_root/stack-build-runtime-$stamp.log"

write_manifest() { # $1 = stage entry JSON (single line)
    local git_commit git_dirty docker_version
    git_commit=$(git rev-parse HEAD 2>/dev/null || echo null)
    if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then
        git_dirty=true
    else
        git_dirty=false
    fi
    docker_version=$("${docker_cmd[@]}" version --format '{{.Server.Version}}' 2>/dev/null || echo unknown)
    printf '{\n  "date_utc": "%s",\n  "git_commit": "%s",\n  "git_dirty": %s,\n  "docker_version": "%s",\n  "stages": [\n    %s\n  ]\n}\n' \
        "$stamp" "$git_commit" "$git_dirty" "$docker_version" "$1" > "$manifest"
    echo
    echo "Manifest: $manifest"
    echo 'No existing image was removed or re-tagged by this script.'
}

if [[ "$skip_existing" == true ]] && id=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$tag" 2>/dev/null); then
    echo "Skipping runtime: $tag already exists as $id"
    write_manifest '{"stage": "runtime", "tag": "'"$tag"'", "id": "'"$id"'", "action": "skipped", "log": null}'
    exit 0
fi

echo "Building runtime from docker/Dockerfile.runtime -> $tag (log: $logfile)"
# --network=host keeps source clones working in restricted Docker Desktop
# networking environments. All source revisions remain immutable upstream
# commits; no build step fetches a mutable branch head.
"${docker_cmd[@]}" build --network=host \
    -f docker/Dockerfile.runtime \
    -t "$tag" \
    ${build_args[@]+"${build_args[@]}"} \
    . 2>&1 | tee "$logfile"

if ! id=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$tag" 2>/dev/null); then
    echo "Build reported success but $tag is missing." >&2
    exit 1
fi
echo "Built $tag as $id"

write_manifest '{"stage": "runtime", "tag": "'"$tag"'", "id": "'"$id"'", "action": "built", "log": "'$(basename "$logfile")'"}'
echo 'The old three-stage chain remains available: ./docker/build-glim-stack.sh'
