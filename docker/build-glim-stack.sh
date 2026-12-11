#!/usr/bin/env bash
# Build the pinned image stack in order and record a provenance manifest.
#
# Stages (each is a normal `docker build` of this repository):
#   sim      Dockerfile               -> autonomous-humanoid:sim
#   glim     docker/Dockerfile.glim   -> autonomous-humanoid:glim
#   glim-gpu docker/Dockerfile.glim-gpu -> autonomous-humanoid:glim-gpu
#
# The script only builds and tags. It never removes or retags an existing
# image behind your back: a failed build leaves the previous tag untouched,
# and re-tagging an existing name is always an explicit later step.
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: docker/build-glim-stack.sh [options] [stage ...]

Stages (default: all, in order): sim, glim, glim-gpu

Options:
  --context NAME        Docker context to build in (e.g. default). Without
                        it, the CLI's active context is used;
                        DOCKER_CONTEXT is honored as well.
  --skip-existing       Skip a stage whose tag already exists locally
  --build-arg K=V       Pass a build argument to every stage (repeatable),
                        e.g. --build-arg GLIM_CUDA_ARCHITECTURES=86
  --overlay FILE --tag TAG
                        After the stack, build FILE as an extra image tagged
                        TAG (for example docker/Dockerfile.glim-fixture)
  --output DIR          Where logs and the manifest go (default: .)

Writes stack-build-<stage>-<UTC>.log per stage and
stack-build-manifest-<UTC>.json with the git commit, dirty state, Docker
version and the resulting image IDs. Set DOCKER_CONTEXT if your active
Docker context is not the one you want (DOCKER_CONTEXT=default matches the
commands in the documentation). The git SHA and dirty flag record what the
build was attempted from; integrate and commit working changes first so the
manifest points at a real revision.
EOF
    exit 2
}

stages=()
skip_existing=false
build_args=()
output=.
overlay=
overlay_tag=
context_name=
while (($#)); do
    case "$1" in
        --context)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--context requires a Docker context name.' >&2
                exit 2
            fi
            context_name="$2"; shift ;;
        --skip-existing) skip_existing=true ;;
        --build-arg)
            if (($# < 2)) || [[ "$2" != *=* ]]; then
                echo '--build-arg requires KEY=VALUE.' >&2
                exit 2
            fi
            # Store the flag too: a bare KEY=VALUE would be parsed by
            # `docker build` as the context path, pushing `.` out of place.
            build_args+=("--build-arg" "$2"); shift ;;
        --overlay)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--overlay requires a Dockerfile path.' >&2
                exit 2
            fi
            overlay="$2"; shift ;;
        --tag)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--tag requires an image tag.' >&2
                exit 2
            fi
            overlay_tag="$2"; shift ;;
        --output)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--output requires a directory.' >&2
                exit 2
            fi
            output="$2"; shift ;;
        -h|--help) usage ;;
        sim|glim|glim-gpu) stages+=("$1") ;;
        *) echo "Unknown stage or argument: $1" >&2; usage ;;
    esac
    shift
done

if [[ -n "$overlay" && -z "$overlay_tag" ]]; then
    echo '--overlay requires --tag.' >&2
    exit 2
fi
if [[ -n "$overlay_tag" && -z "$overlay" ]]; then
    echo '--tag requires --overlay.' >&2
    exit 2
fi
if ((${#stages[@]} == 0)); then
    stages=(sim glim glim-gpu)
fi
if ! command -v docker >/dev/null 2>&1; then
    echo 'docker is required on PATH.' >&2
    exit 2
fi

docker_cmd=(docker)
if [[ -n "$context_name" ]]; then
    docker_cmd+=(--context "$context_name")
fi

repo_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo_root"
mkdir -p "$output"

stamp=$(date -u +%Y%m%dT%H%M%SZ)
manifest="$output/stack-build-manifest-$stamp.json"
manifest_stages=()
manifest_notes=()
build_one() {
    local name=$1 file=$2 tag=$3
    local logfile="$output/stack-build-$name-$stamp.log"
    local id=
    if [[ "$skip_existing" == true ]] && id=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$tag" 2>/dev/null); then
        echo "Skipping $name: $tag already exists as $id"
        manifest_notes+=("\"$name\": \"skipped-existing $id\"")
        manifest_stages+=("{\"stage\": \"$name\", \"tag\": \"$tag\", \"id\": \"$id\", \"action\": \"skipped\", \"log\": \"$(basename "$logfile")\"}")
        return 0
    fi
    echo "Building $name from $file -> $tag (log: $logfile)"
    "${docker_cmd[@]}" build --network=host -f "$file" -t "$tag" ${build_args[@]+"${build_args[@]}"} . 2>&1 | tee "$logfile"
    if ! id=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$tag" 2>/dev/null); then
        echo "Build reported success but $tag is missing." >&2
        exit 1
    fi
    echo "Built $tag as $id"
    manifest_stages+=("{\"stage\": \"$name\", \"tag\": \"$tag\", \"id\": \"$id\", \"action\": \"built\", \"log\": \"$(basename "$logfile")\"}")
}

for stage in "${stages[@]}"; do
    case "$stage" in
        sim) build_one sim Dockerfile autonomous-humanoid:sim ;;
        glim) build_one glim docker/Dockerfile.glim autonomous-humanoid:glim ;;
        glim-gpu) build_one glim-gpu docker/Dockerfile.glim-gpu autonomous-humanoid:glim-gpu ;;
    esac
done

if [[ -n "$overlay" ]]; then
    if [[ ! -f "$overlay" ]]; then
        echo "Overlay Dockerfile not found: $overlay" >&2
        exit 1
    fi
    build_one overlay "$overlay" "$overlay_tag"
fi

git_commit=$(git rev-parse HEAD 2>/dev/null || echo null)
if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then
    git_dirty=true
else
    git_dirty=false
fi
docker_version=$("${docker_cmd[@]}" version --format '{{.Server.Version}}' 2>/dev/null || echo unknown)
printf '{\n  "date_utc": "%s",\n  "git_commit": "%s",\n  "git_dirty": %s,\n  "docker_version": "%s",\n  "stages": [\n    %s\n  ]\n}\n' \
    "$stamp" "$git_commit" "$git_dirty" "$docker_version" \
    "$(IFS=,; echo "${manifest_stages[*]}")" > "$manifest"

echo
echo "Manifest: $manifest"
for line in ${manifest_stages[@]+"${manifest_stages[@]}"}; do
    echo "  $line"
done
echo 'No existing image was removed or re-tagged by this script.'
