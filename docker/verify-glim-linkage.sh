#!/usr/bin/env bash
# Check both missing relocations and the exact GTSAM selected by the loader.
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 GLIM_DEPS_LIB LIBRARY_OR_EXECUTABLE..." >&2
    exit 2
fi
expected=$(readlink -f "$1/libgtsam.so.4")
test -f "$expected"
shift
report=$(mktemp)
trap 'rm -f "$report"' EXIT
for lib in "$@"; do
    if ! ldd -r "$lib" > "$report" 2>&1; then
        cat "$report" >&2
        exit 1
    fi
    if grep -Eq 'not found|undefined symbol:' "$report"; then
        cat "$report" >&2
        exit 1
    fi
    actual=$(awk '$1 == "libgtsam.so.4" && $2 == "=>" {print $3}' "$report")
    if [[ -z "$actual" || "$(readlink -f "$actual")" != "$expected" ]]; then
        echo "Wrong GTSAM selected for $lib: ${actual:-missing}; expected $expected" >&2
        cat "$report" >&2
        exit 1
    fi
    echo "Verified $lib uses $expected"
done
