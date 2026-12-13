#!/usr/bin/env bash
# One fake-game experiment: train from scratch in normal mode on one level, then summarise.
#
#   tools/experiment.sh <name> <seed> <port> <seconds> [trainer args...]
#
# Output in $EXP_DIR (default: ./experiments): <name>-<seed>.log and one summary line:
#   name seed | exact-run@attempt | first-exam-pass@attempt | attempts | backplay% | best avg
set -u
name=$1; seed=$2; port=$3; secs=$4; shift 4
dir=${EXP_DIR:-experiments}
mkdir -p "$dir"
log="$dir/$name-$seed.log"
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/../trainer" || exit 1
rm -rf "$dir/runs/$name-$seed"
(timeout "$secs" "$PY" -u -m gdzero train --run "$name-$seed" --runs-dir "$dir/runs" --port "$port" \
    --no-practice "$@" > "$log" 2>&1 &)
timeout $((secs - 5)) "$PY" -m gdzero fake --port "$port" --frame-skip 4 --levels 1 \
    --first-seed "$seed" --attempts-per-level 1000000 > /dev/null 2>&1
sleep 6
exact=$(grep -B1 -m1 "found an exact" "$log" | grep -o "after [0-9]*" | head -1 | tr -dc 0-9)
exam=$(grep -c "EXAM PASSED" "$log")
first_exam_line=$(grep -n -m1 "EXAM PASSED" "$log" | cut -d: -f1)
exam_at="-"
if [ -n "$first_exam_line" ]; then
    exam_at=$(head -n "$first_exam_line" "$log" | grep -o "([0-9]* att" | tail -1 | tr -dc 0-9)
fi
bp=$(grep "backplay:" "$log" | tail -1 | grep -o "from [0-9.]*%" | tr -dc 0-9.)
grep -q "whole level itself" "$log" && bp=0
summary=$(grep -E "^\s+Fake" "$log" | tail -1 | sed 's/^ *//')
printf "%-14s %s | exact@%s | exams %s (first@%s) | backplay %s%% | %s\n" \
    "$name" "$seed" "${exact:--}" "$exam" "$exam_at" "${bp:-100}" "$summary" | tee -a "$dir/summary.txt"
