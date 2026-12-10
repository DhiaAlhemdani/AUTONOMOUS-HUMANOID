#!/usr/bin/env bash
# Back up Docker images and volumes to host files.
#
# This script only reads from Docker and only creates files under the output
# directory. It never runs `docker rmi`, never removes a volume, never prunes,
# and never modifies an image, volume, or running container. Container-free
# helpers are not used for images; volume contents are read through a
# throwaway container that mounts the volume read-only.
#
# The output is large (image tars are roughly the uncompressed layer size),
# so write it to a disk with room and keep it out of Git.
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: docker/preserve-artifacts.sh --image TAG [--image TAG ...]
          [--volume NAME ...] [--context NAME] [--output DIR]
          [--no-space-check] [--no-verify]

  --context NAME   Docker context holding the images and volumes (e.g.
                   default). Without it, the CLI's active context is used;
                   DOCKER_CONTEXT is honored as well.

Writes into DIR (default: image-preserve-<UTC timestamp> in the current
directory):

  <tag>__<id>.tar             `docker image save` of the tag
  <tag>__<id>.inspect.json    `docker image inspect`
  <tag>__<id>.history.txt     `docker image history --no-trunc`
  <volume>.inspect.json       `docker volume inspect`
  <volume>__<stamp>.tar.gz    volume contents (mounted read-only)
  manifest.txt                timestamped record of every action

Defaults: --volume g1-rtabmap. The first image that exists is used as the
helper image for volume backups. Tags that share one image ID are saved once;
later tags record the shared ID instead of a second tar.

Nothing is deleted: no image, volume, container, or file outside DIR.
EOF
    exit 2
}

images=()
volumes=()
output=
context_name=
space_check=true
verify=true
while (($#)); do
    case "$1" in
        --context)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--context requires a Docker context name.' >&2
                exit 2
            fi
            context_name="$2"; shift ;;
        --image)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--image requires a non-empty tag.' >&2
                exit 2
            fi
            images+=("$2"); shift ;;
        --volume)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--volume requires a name.' >&2
                exit 2
            fi
            volumes+=("$2"); shift ;;
        --output)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--output requires a directory.' >&2
                exit 2
            fi
            output="$2"; shift ;;
        --no-space-check) space_check=false ;;
        --no-verify) verify=false ;;
        -h|--help) usage ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
    shift
done

if ((${#images[@]} == 0)); then
    echo 'At least one --image is required.' >&2
    usage
fi
if ((${#volumes[@]} == 0)); then
    volumes=(g1-rtabmap)
fi
if ! command -v docker >/dev/null 2>&1; then
    echo 'docker is required on PATH.' >&2
    exit 2
fi

docker_cmd=(docker)
if [[ -n "$context_name" ]]; then
    docker_cmd+=(--context "$context_name")
fi
# Shown in failure records so a wrong-context mistake is visible immediately.
active_context() {
    if [[ -n "$context_name" ]]; then
        printf '%s' "$context_name"
    else
        docker context show 2>/dev/null || true
    fi
}

stamp=$(date -u +%Y%m%dT%H%M%SZ)
if [[ -z "$output" ]]; then
    output="image-preserve-$stamp"
fi
mkdir -p "$output"
output=$(cd "$output" && pwd)

manifest="$output/manifest.txt"
: > "$manifest"
record() {
    printf '%s\t%s\t%s\n' "$(date -u +%Y%m%dT%H%M%SZ)" "$1" "$2" >> "$manifest"
    echo "[$1] $2"
}

failures=()
fail() {
    failures+=("$1")
    record failure "$1"
    echo "FAILED: $1" >&2
}

sanitized() {
    printf '%s' "${1//[:\/]/_}"
}

# The first image whose inspect succeeds becomes the volume-backup helper.
helper_image=
saved_ids=()
saved_id_tags=()

for tag in "${images[@]}"; do
    if ! id=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$tag" 2>/dev/null); then
        # Re-run without hiding stderr so the failure shows Docker's real
        # reason (no such image, wrong context, unreachable daemon, ...).
        detail=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$tag" 2>&1 >/dev/null | head -1) || true
        ctx=$(active_context)
        fail "image inspect failed for $tag${detail:+: $detail}${ctx:+ (docker context: $ctx)}"
        continue
    fi
    if [[ -z "$helper_image" ]]; then
        helper_image="$tag"
    fi
    base="$(sanitized "$tag")__${id#sha256:}"
    base="${base:0:120}"
    "${docker_cmd[@]}" image inspect "$tag" > "$output/$base.inspect.json"
    "${docker_cmd[@]}" image history --no-trunc "$tag" > "$output/$base.history.txt"
    record image_inspect "$tag id=$id inspect=$base.inspect.json history=$base.history.txt"

    shared_with=
    for i in "${!saved_ids[@]}"; do
        if [[ "${saved_ids[$i]}" == "$id" ]]; then
            shared_with="${saved_id_tags[$i]}"
            break
        fi
    done
    if [[ -n "$shared_with" ]]; then
        record image_save_skipped "$tag shares image ID with $shared_with (tar already saved)"
        continue
    fi

    if [[ "$space_check" == true ]]; then
        size=$("${docker_cmd[@]}" image inspect -f '{{.Size}}' "$tag")
        free_bytes=$(LC_ALL=C df -Pk "$output" | LC_ALL=C awk 'NR==2 {printf "%.0f", $4 * 1024}')
        free_bytes=${free_bytes:-0}
        if ((free_bytes < size + 1073741824)); then
            fail "insufficient space in $output for $tag (need about $(( (size + 1073741824) / 1073741824 )) GiB free plus the volume backup)"
            continue
        fi
    fi

    tar_path="$output/$base.tar"
    if ! "${docker_cmd[@]}" image save -o "$tar_path" "$tag"; then
        fail "image save failed: $tag"
        rm -f "$tar_path"
        continue
    fi
    if [[ "$verify" == true ]] && ! tar -tf "$tar_path" >/dev/null; then
        fail "saved tar failed verification: $tar_path"
        continue
    fi
    saved_ids+=("$id")
    saved_id_tags+=("$tag")
    record image_save "$tag -> $(basename "$tar_path") bytes=$(wc -c < "$tar_path")"
done

if [[ -z "$helper_image" ]]; then
    for _ in "${volumes[@]}"; do
        fail "volume backup skipped: no usable image to run tar"
    done
else
    for volume in "${volumes[@]}"; do
        if ! "${docker_cmd[@]}" volume inspect "$volume" > "$output/$volume.inspect.json" 2>/dev/null; then
            detail=$("${docker_cmd[@]}" volume inspect "$volume" 2>&1 >/dev/null | head -1) || true
            rm -f "$output/$volume.inspect.json"
            ctx=$(active_context)
            fail "volume inspect failed for $volume${detail:+: $detail}${ctx:+ (docker context: $ctx)}"
            continue
        fi
        record volume_inspect "$volume -> $volume.inspect.json"
        backup_name="${volume}__${stamp}.tar.gz"
        # The volume is mounted read-only; the helper only reads and writes
        # the gzipped tar into the bind-mounted output directory.
        if ! "${docker_cmd[@]}" run --rm --entrypoint tar \
                -v "$volume:/src:ro" -v "$output:/backup" \
                "$helper_image" -czf "/backup/$backup_name" -C /src .; then
            fail "volume backup failed: $volume"
            continue
        fi
        if [[ ! -s "$output/$backup_name" ]]; then
            fail "volume backup produced no file: $output/$backup_name"
            continue
        fi
        if [[ "$verify" == true ]] && ! tar -tzf "$output/$backup_name" >/dev/null; then
            fail "volume tar failed verification: $output/$backup_name"
            continue
        fi
        record volume_save "$volume -> $backup_name bytes=$(wc -c < "$output/$backup_name")"
    done
fi

record summary "output=$output images=${#images[@]} volumes=${#volumes[@]} failures=${#failures[@]}"
echo
echo "Output directory: $output"
if ((${#failures[@]} > 0)); then
    echo "Completed with ${#failures[@]} failure(s):" >&2
    printf '  - %s\n' "${failures[@]}" >&2
    exit 1
fi
echo 'All requested artifacts were written; nothing was deleted.'
