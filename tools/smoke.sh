#!/usr/bin/env bash
# Fast trainer smoke test: short fake levels, small batches, stops the moment the
# expected log line appears (or on a traceback, or after a time cap).
#
#   [LENGTH=6000] [SEED=302] [SMOKE_GENERALIST=runs/generalist/generalist.pt] tools/smoke.sh "<regex to wait for>" [cap seconds=90] [trainer args...]
#   e.g. tools/smoke.sh "found an exact" 60
#        tools/smoke.sh "campaign: .* moving on" 120 --campaign 300-301 --arch mlp
#
# Prints PASS/FAIL, the elapsed time and the matching log lines.
set -u
want=$1; cap=${2:-90}; shift; shift || true
port=$((28500 + RANDOM % 400))
dir=${SMOKE_DIR:-/tmp/gdzero-smoke}
rm -rf "$dir"; mkdir -p "$dir"
# SMOKE_GENERALIST=<path to generalist.pt>: use it as the sight-reader (first look + explorer)
if [ -n "${SMOKE_GENERALIST:-}" ]; then mkdir -p "$dir/generalist"; cp "$SMOKE_GENERALIST" "$dir/generalist/generalist.pt"; fi
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/../trainer" || exit 1
log="$dir/train.log"
"$PY" -u -m gdzero train --run smoke --runs-dir "$dir" --port "$port" --no-practice \
    --rollout 512 --minibatch 256 --bc-pretrain-steps 200 --exam-every 5 "$@" > "$log" 2>&1 &
tpid=$!
"$PY" -m gdzero fake --port "$port" --frame-skip 4 --levels 1 --first-seed ${SEED:-300} --length ${LENGTH:-1500} \
    --attempts-per-level 1000000 > "$dir/fake.log" 2>&1 &
fpid=$!
start=$SECONDS; result=FAIL
while [ $((SECONDS - start)) -lt "$cap" ]; do
    if grep -qE "$want" "$log"; then result=PASS; break; fi
    if grep -q "Traceback" "$log" "$dir/fake.log"; then break; fi
    if ! kill -0 $tpid 2>/dev/null; then break; fi
    sleep 1
done
kill $fpid $tpid 2>/dev/null; wait 2>/dev/null
echo "$result after $((SECONDS - start))s (waiting for: $want)"
grep -E "$want|Traceback|Error" -A3 "$log" "$dir/fake.log" | head -15
