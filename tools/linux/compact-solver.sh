#!/usr/bin/env bash
# Shrink gdsolver's per-level folders (runs/gdsolver/<run>/<level id>/), losslessly.
#   tools/linux/compact-solver.sh [--dry-run]
# Dec 16: 282 GB, 277 of it two files per level: dp_groups_boot.txt and grouptrace_last.txt (trigger-group traces
# of the solve; byte-identical copies of each other; gdsolver deletes them at the start of every new solve, and our
# pipeline only reads the small solution_lv*_dp.txt afterwards). This script, per level folder not touched for an
# hour (the solve in progress is left alone):
#   1. removes grouptrace_last.txt when `cmp` says it equals dp_groups_boot.txt (an exact duplicate);
#   2. zstd-compresses every file over 5 MB (zstd -d FILE.zst gives it back; ~12x on the traces).
# Idempotent: run it again any time (new levels add ~0.3 GB each until compacted).
set -euo pipefail
source "$(dirname "$0")/../env.sh" >/dev/null 2>&1 || true
ROOT="${GDZERO_SOLVER_ROOT:-${GDZERO_TRAINER:-$(cd "$(dirname "$0")/../../trainer" && pwd)}/runs/gdsolver}"
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
before=$(du -sb "$ROOT" | cut -f1)
dups=0; packed=0
for dir in "$ROOT"/*/*/; do
    [[ -d "$dir" ]] || continue
    # skip folders with anything modified in the last 60 minutes (a solve or import may be using them)
    if [[ -n "$(find "$dir" -maxdepth 1 -type f -mmin -60 -print -quit)" ]]; then continue; fi
    a="$dir/dp_groups_boot.txt"; b="$dir/grouptrace_last.txt"
    if [[ -f "$a" && -f "$b" ]] && cmp -s "$a" "$b"; then
        ((dups++)) || true
        ((DRY)) || rm -f -- "$b"
    fi
    while IFS= read -r -d '' f; do
        ((packed++)) || true
        ((DRY)) || zstd -q -3 -T2 --rm -- "$f" || echo "zstd failed: $f" >&2
    done < <(find "$dir" -maxdepth 1 -type f -size +5M ! -name '*.zst' -print0)
done
after=$(du -sb "$ROOT" | cut -f1)
awk -v t="$(date '+%F %T')" -v d="$dups" -v p="$packed" -v b="$before" -v a="$after" -v dry="$DRY" 'BEGIN {
    printf "%s compact-solver: %d duplicates removed, %d files compressed, %.1f GB -> %.1f GB%s\n",
        t, d, p, b / 1e9, a / 1e9, (dry ? " (dry run, nothing changed)" : "") }'
