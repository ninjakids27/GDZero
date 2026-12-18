#!/usr/bin/env bash
# Train a generalist in resumable chunks (sightread only saves at the end of a run).
#   tools/linux/retrain.sh start OUT TARGET_STEPS [CHUNK]   freeze today's training levels into
#        runs/OUT/levels.json (first start only), then train until TARGET_STEPS, saving every CHUNK
#        (default 25000); rerun to resume. Log: runs/OUT/train.log
#   tools/linux/retrain.sh stop OUT      stop it (the last finished chunk stays saved)
#   tools/linux/retrain.sh status OUT
#   tools/linux/retrain.sh run OUT TARGET_STEPS [CHUNK]     (the loop itself; start runs it detached)
# Start from another model: copy its generalist.pt into runs/OUT/ before the first start.
set -u
SELF="$(readlink -f "$0")"
source "$(dirname "$SELF")/../env.sh"
cd "$GDZERO_TRAINER" || exit 1
cmd="${1:-status}"; out="${2:?model folder under runs/}"; dir="runs/$out"
steps_of() { "$PY" -c "import torch;print(torch.load('$dir/generalist.pt',map_location='cpu',weights_only=False).get('steps',0))" 2>/dev/null || echo 0; }
running() { [ -f "$dir/run.pid" ] && kill -0 "$(cat "$dir/run.pid")" 2>/dev/null; }
case "$cmd" in
start)
    target="${3:?target steps}"; chunk="${4:-25000}"
    if running; then echo "already training (pid $(cat "$dir/run.pid"))"; exit 0; fi
    mkdir -p "$dir"
    if [ ! -f "$dir/levels.json" ]; then
        "$PY" -c "
from pathlib import Path; import json
from gdzero import sightread as s
d = s.training_demos(Path('runs')); json.dump(sorted(d), open('$dir/levels.json', 'w'), indent=1)
print(f'froze {len(d)} training levels')" 2>/dev/null
    fi
    # own systemd unit gdzero-train-OUT (tools/linux/job.sh: capped, outside VS Code; memwatch stops
    # gdzero-train-* first when memory runs low: sightread checkpoints every 10 min, so little is lost)
    bash "$(dirname "$SELF")/job.sh" start "train-$out" "${GDZERO_TRAIN_MEM:-15G}" \
        bash -c "exec bash '$SELF' run '$out' '$target' '$chunk' >> '$dir/train.log' 2>&1 < /dev/null"
    sleep 1; echo "training $out to $target steps (now $(steps_of)); log $dir/train.log"
    ;;
run)
    target="${3}"; chunk="${4:-25000}"
    echo $$ > "$dir/run.pid"
    while :; do
        done_steps=$(steps_of)
        [ "${done_steps:-0}" -ge "$target" ] && break
        n=$(( target - done_steps < chunk ? target - done_steps : chunk ))
        nice -n 5 "$PY" -u -m gdzero sightread --out "$out" --level-list "$dir/levels.json" --steps "$n" 2>&1 \
            | grep --line-buffered -v RuntimeWarning
        [ "$(steps_of)" -le "${done_steps:-0}" ] && { echo "[retrain] no progress saved; stopping"; break; }
    done
    echo "[retrain] $out finished at $(steps_of) steps"
    ;;
stop)
    if running; then kill -- -"$(ps -o pgid= -p "$(cat "$dir/run.pid")" | tr -d ' ')"; echo "stopped ($(steps_of) steps saved)"
    else echo "not running"; fi
    ;;
status)
    running && echo "training" || echo "not running"; echo "saved: $(steps_of) steps"; tail -2 "$dir/train.log" 2>/dev/null
    ;;
esac
