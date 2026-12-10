#!/usr/bin/env bash
# Compare a working image against a baseline image and extract the working
# side of every added or modified file into a portable directory that can be
# diffed against the repository checkout.
#
# Images and volumes are read only: helper containers are created, exported
# and removed without ever being started, and no image is removed or retagged.
# The extracted exports are temporary; the portable delta and reports remain.
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: docker/image-delta.sh [--context NAME] <working-image-tag>
          <baseline-image-tag> [output-directory]

  --context NAME   Docker context holding both images (e.g. default).
                   Without it, the CLI's active context is used;
                   DOCKER_CONTEXT is honored as well.

Compares the two images filesystem-wide and writes into the output directory
(default: image-delta-<UTC timestamp> in the current directory):

  delta-report.txt       full inventory: added / modified / removed / unparsed
  portable-delta/        working-side copies of added and modified files,
                         with container paths preserved
  files.diff             raw `diff -rq` output
  working-history.txt    `docker image history --no-trunc` of the working tag
  baseline-history.txt   same for the baseline tag

Extraction needs free space for both image filesystems (about the sum of the
two image sizes). Exports are deleted when the script exits; set DELTA_TMPDIR
to place them on a larger disk. Filenames containing newlines are not
supported. Nothing is deleted from Docker.
EOF
    exit 2
}

context_name=
positionals=()
while (($#)); do
    case "$1" in
        --context)
            if (($# < 2)) || [[ -z "${2:-}" ]]; then
                echo '--context requires a Docker context name.' >&2
                exit 2
            fi
            context_name="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) positionals+=("$1"); shift ;;
    esac
done
if ((${#positionals[@]} < 2 || ${#positionals[@]} > 3)); then
    usage
fi
working_tag=${positionals[0]}
baseline_tag=${positionals[1]}
output=${positionals[2]:-}

if ! command -v docker >/dev/null 2>&1; then
    echo 'docker is required on PATH.' >&2
    exit 2
fi

docker_cmd=(docker)
if [[ -n "$context_name" ]]; then
    docker_cmd+=(--context "$context_name")
fi
active_context() {
    if [[ -n "$context_name" ]]; then
        printf '%s' "$context_name"
    else
        docker context show 2>/dev/null || true
    fi
}

stamp=$(date -u +%Y%m%dT%H%M%SZ)
if [[ -z "$output" ]]; then
    output="image-delta-$stamp"
fi
mkdir -p "$output"
output=$(cd "$output" && pwd)

if ! working_id=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$working_tag" 2>/dev/null); then
    detail=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$working_tag" 2>&1 >/dev/null | head -1) || true
    ctx=$(active_context)
    echo "Working image inspect failed for $working_tag${detail:+: $detail}${ctx:+ (docker context: $ctx)}" >&2
    exit 1
fi
if ! baseline_id=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$baseline_tag" 2>/dev/null); then
    detail=$("${docker_cmd[@]}" image inspect -f '{{.Id}}' "$baseline_tag" 2>&1 >/dev/null | head -1) || true
    ctx=$(active_context)
    echo "Baseline image inspect failed for $baseline_tag${detail:+: $detail}${ctx:+ (docker context: $ctx)}" >&2
    exit 1
fi
"${docker_cmd[@]}" image history --no-trunc "$working_tag" > "$output/working-history.txt"
"${docker_cmd[@]}" image history --no-trunc "$baseline_tag" > "$output/baseline-history.txt"

write_identical_report() {
    {
        echo "image-delta report"
        echo "date_utc: $stamp"
        echo "working:  $working_tag ($working_id)"
        echo "baseline: $baseline_tag ($baseline_id)"
        echo
        echo 'The two tags resolve to the same image ID; there is no delta.'
    } > "$output/delta-report.txt"
    echo "Both tags resolve to $working_id; nothing to extract."
    echo "Report: $output/delta-report.txt"
}

if [[ "$working_id" == "$baseline_id" ]]; then
    write_identical_report
    exit 0
fi

tmproot=${DELTA_TMPDIR:-$output}
mkdir -p "$tmproot"
tmp=$(mktemp -d "$tmproot/.exports.XXXXXX")
keep_exports=false
cleanup() {
    if [[ "$keep_exports" == true ]]; then
        echo "Exported filesystems kept at: $tmp"
    else
        rm -rf "$tmp"
    fi
}
trap cleanup EXIT

working_size=$("${docker_cmd[@]}" image inspect -f '{{.Size}}' "$working_tag")
baseline_size=$("${docker_cmd[@]}" image inspect -f '{{.Size}}' "$baseline_tag")
free_bytes=$(LC_ALL=C df -Pk "$tmp" | LC_ALL=C awk 'NR==2 {printf "%.0f", $4 * 1024}')
free_bytes=${free_bytes:-0}
if ((free_bytes < working_size + baseline_size + 2147483648)); then
    echo "Insufficient space in $tmp: need about $(( (working_size + baseline_size + 2147483648) / 1073741824 )) GiB" >&2
    echo 'for both exports plus margin. Set DELTA_TMPDIR to a larger disk.' >&2
    exit 1
fi

export_image() {
    local tag=$1 dest=$2 cid
    cid=$("${docker_cmd[@]}" create "$tag")
    mkdir -p "$dest"
    "${docker_cmd[@]}" export "$cid" | tar -x -C "$dest"
    "${docker_cmd[@]}" rm "$cid" >/dev/null
}

echo "Exporting $working_tag ..."
export_image "$working_tag" "$tmp/working"
echo "Exporting $baseline_tag ..."
export_image "$baseline_tag" "$tmp/baseline"

work="$tmp/working"
base="$tmp/baseline"
diff_file="$output/files.diff"
# Parse diff's English "Only in"/"Files ... differ" lines regardless of the
# host locale.
LC_ALL=C diff -rq "$base" "$work" > "$diff_file" 2>&1 || true

added=() modified=() removed=() unparsed=()
while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" ]] && continue
    case "$line" in
        "Only in "*)
            rest=${line#Only in }
            dir=${rest%%: *}
            name=${rest#*: }
            case "$dir" in
                "$work") added+=("$name") ;;
                "$work"/*) added+=("${dir#"$work"/}/$name") ;;
                "$base"|"$base"/*) removed+=("${dir#"$base"/}/$name") ;;
                *) unparsed+=("$line") ;;
            esac ;;
        "Files "*)
            rest=${line#Files }
            second=${rest#* and }
            second=${second% differ}
            case "$second" in
                "$work"/*) modified+=("${second#"$work"/}") ;;
                *) unparsed+=("$line") ;;
            esac ;;
        *) unparsed+=("$line") ;;
    esac
done < "$diff_file"

# Expand added directories into their file and symlink inventory for the
# report; the copy step below archives the directory recursively anyway.
added_files=()
for rel in ${added[@]+"${added[@]}"}; do
    if [[ -d "$work/$rel" && ! -L "$work/$rel" ]]; then
        while IFS= read -r found; do
            added_files+=("${found#"$work"/}")
        done < <(find "$work/$rel" -mindepth 1 \( -type f -o -type l \) | LC_ALL=C sort)
    elif [[ -e "$work/$rel" || -L "$work/$rel" ]]; then
        added_files+=("$rel")
    fi
done

portable="$output/portable-delta"
copy_list="$tmp/copy-list"
: > "$copy_list"
for rel in ${added[@]+"${added[@]}"} ${modified[@]+"${modified[@]}"}; do
    printf '%s\n' "$rel" >> "$copy_list"
done
if [[ -s "$copy_list" ]]; then
    mkdir -p "$portable"
    tar -C "$work" -cf - -T "$copy_list" | tar -C "$portable" -xf -
fi

{
    echo "image-delta report"
    echo "date_utc: $stamp"
    echo "working:  $working_tag ($working_id)"
    echo "baseline: $baseline_tag ($baseline_id)"
    echo "note:     container paths; /workspace/<path> maps to the checkout <path>"
    echo
    echo "added: ${#added[@]} entries (${#added_files[@]} files/symlinks)"
    echo "modified: ${#modified[@]}"
    echo "removed: ${#removed[@]}"
    echo "unparsed: ${#unparsed[@]}"
    echo
    echo '== added =='
    printf '%s\n' ${added_files[@]+"${added_files[@]}"}
    echo
    echo '== added top-level entries (copied recursively) =='
    printf '%s\n' ${added[@]+"${added[@]}"}
    echo
    echo '== modified =='
    printf '%s\n' ${modified[@]+"${modified[@]}"}
    echo
    echo '== removed (present only in the baseline; not copied) =='
    printf '%s\n' ${removed[@]+"${removed[@]}"}
    if ((${#unparsed[@]} > 0)); then
        echo
        echo '== unparsed diff lines =='
        printf '%s\n' "${unparsed[@]}"
    fi
} > "$output/delta-report.txt"

echo
echo "Working-side files are in: $portable"
echo "Full report:               $output/delta-report.txt"
echo "added=${#added[@]} modified=${#modified[@]} removed=${#removed[@]} unparsed=${#unparsed[@]}"
