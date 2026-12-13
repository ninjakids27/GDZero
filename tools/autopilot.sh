#!/usr/bin/env bash
# Linux version of autopilot.ps1. Unattended training: starts the trainer and GD (Steam's Geometry
# Dash under Proton, muted, 1 fps), with GD opening a main level by itself. Both run at nice 10
# so the PC stays usable.
#
#   tools/autopilot.sh [--run campaign] [--level 1] [--practice] [--campaign main]
#                      [--trainer-args "..."] [--port 27941] [--slow-visuals] [--sightread]
#                      [--layout-only] [--instances N] [--no-gd] [--gd-only]
#
# Same options as autopilot.ps1 (see there): -Run = --run, -TrainerArgs = --trainer-args, ...
# --no-gd: start only the trainer(s) (GD already open, or started from Steam with the launch
# options in the README). --gd-only: start only GD (e.g. for `python -m gdzero verify` / `exam`
# on --port, first level --level).
#
# GD gets these launch arguments, plus WINEDLLOVERRIDES="xinput1_4=n,b" (loads Geode), and runs in
# the Steam prefix with the same Proton + Steam Linux Runtime Steam uses. Steam must be running.
#
# Logs: trainer/runs/<run>.log (trainer), <run>.gd.log (Proton/GD output). Stop: close GD, then
# kill the trainer (pids are printed and saved in trainer/runs/<run>.pids).
set -u
source "$(dirname "$0")/env.sh"

run=campaign; level=1; practice=0; campaign=main; trainer_args=""; port=27941
slow_visuals=0; sightread=0; layout_only=0; instances=1; no_gd=0; gd_only=0
while [ $# -gt 0 ]; do
    case $1 in
        --run) run=$2; shift ;;
        --level) level=$2; shift ;;
        --practice) practice=1 ;;
        --campaign) campaign=$2; shift ;;
        --trainer-args) trainer_args=$2; shift ;;
        --port) port=$2; shift ;;
        --slow-visuals) slow_visuals=1 ;;
        --sightread) sightread=1 ;;
        --layout-only) layout_only=1 ;;
        --instances) instances=$2; shift ;;
        --no-gd) no_gd=1 ;;
        --gd-only) gd_only=1 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

runs="$GDZERO_TRAINER/runs"
mkdir -p "$runs"
fast="--geode:gdzero-fast-visuals=true"
[ $slow_visuals = 1 ] && fast=""
[ $layout_only = 1 ] && fast="$fast --geode:gdzero-layout-only=true"

gd_running() { pgrep -f '[G]eometryDash\.exe' > /dev/null; }

start_gd() {  # name port
    local name=$1 p=$2
    for f in "$GD_DIR/GeometryDash.exe" "$PROTON_DIR/proton" "$SLR_DIR/_v2-entry-point"; do
        [ -e "$f" ] || { echo "missing: $f" >&2; return 1; }
    done
    pgrep -x steam > /dev/null || pgrep -f 'steamrt64/[s]team' > /dev/null ||
        echo "warning: Steam doesn't seem to be running (GD needs it)" >&2
    # Proton's usual verb, waitforexitandrun, first waits for the prefix's wineserver to exit: a
    # second GD would wait for the first one to close. Later instances use "run" (Dec 12: two GDs
    # in the one prefix both replay exactly).
    local verb=waitforexitandrun
    gd_running && verb=run
    # shellcheck disable=SC2086  # $fast holds several arguments
    (cd "$GD_DIR" && env STEAM_COMPAT_CLIENT_INSTALL_PATH="$STEAM_ROOT" \
        STEAM_COMPAT_DATA_PATH="$GD_PREFIX" SteamAppId=322170 SteamGameId=322170 \
        WINEDLLOVERRIDES="xinput1_4=n,b" \
        setsid nice -n 10 "$SLR_DIR/_v2-entry-point" --verb=$verb -- \
        "$PROTON_DIR/proton" $verb "$GD_DIR/GeometryDash.exe" \
        --geode:gdzero-autopilot=true --geode:gdzero-level="$level" --geode:gdzero-run="$name" \
        --geode:gdzero-port="$p" $fast > "$runs/$name.gd.log" 2>&1 < /dev/null &
     echo $! > "$runs/$name.gd.pid")
    echo "GD launcher pid $(cat "$runs/$name.gd.pid") (port $p, log $runs/$name.gd.log)"
}

start_instance() {  # name port extra-trainer-args always-start-gd
    local name=$1 p=$2 extra=$3 always_gd=$4
    local log="$runs/$name.log"
    [ -f "$log" ] && mv "$log" "$runs/$name.$(date +%Y%m%d-%H%M%S).log"
    local mode="--no-practice" camp=""
    [ $practice = 1 ] && mode=""
    [ -n "$campaign" ] && [ $practice = 0 ] && camp="--campaign $campaign"
    # shellcheck disable=SC2086  # option strings are split on purpose
    (cd "$GDZERO_TRAINER" && setsid nice -n 10 "$PY" -u -m gdzero train --run "$name" --port "$p" \
        $mode $camp $trainer_args $extra > "$log" 2> "$runs/$name.err.log" < /dev/null &
     echo $! > "$runs/$name.pids")
    local tpid; tpid=$(cat "$runs/$name.pids")
    if [ $no_gd = 0 ]; then
        if [ "$always_gd" = 1 ] || ! gd_running; then
            start_gd "$name" "$p"
        else
            echo "GD already running (pid $(pgrep -f '[G]eometryDash\.exe' | tr '\n' ' ')): not starting another;" \
                 "it must be an autopilot GD on port $p, or use --instances / close it first"
        fi
    fi
    echo "trainer pid $tpid, log $log"
}

if [ $gd_only = 1 ]; then
    start_gd "$run" "$port"
    exit
fi

if [ $sightread = 1 ]; then
    if w=$(pgrep -f 'gdzero [s]ightread --watch'); then
        # two watchers would both train and overwrite generalist.pt (happened Dec 12)
        echo "sightread already running (pid $w)"
    else
        (cd "$GDZERO_TRAINER" && setsid nice -n 10 "$PY" -u -m gdzero sightread --watch \
            > "$runs/sightread.log" 2> "$runs/sightread.err.log" < /dev/null &
         echo "sightread pid $!")
    fi
fi

if [ "$instances" -le 1 ]; then
    start_instance "$run" "$port" "" 0
else
    for ((k = 0; k < instances; k++)); do
        start_instance "$run-$k" $((port + k)) "--ladder-shard $k/$instances" 1
        sleep 8  # let each GD finish loading before the next one starts
    done
fi
