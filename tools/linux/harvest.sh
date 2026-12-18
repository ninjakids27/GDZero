#!/usr/bin/env bash
# The solver harvest (gdzero solveharvest: native DP solve -> verified demos), from a desktop icon or a shell:
#   tools/linux/harvest.sh start    start (or resume) it in the background, then show progress
#   tools/linux/harvest.sh stop     KILL SWITCH: stops it, the solver GD, the DP, its own GD and the rescue
# start also starts the rescue (gdzero rescue: frontier search finishes late import failures, own GD).
#   tools/linux/harvest.sh watch    live progress + ETA (closing the window doesn't stop anything)
#   tools/linux/harvest.sh status   one printout
#   tools/linux/harvest.sh install  put Start / Progress / STOP icons on the desktop and in the app menu
set -u
SELF="$(readlink -f "$0")"
source "$(dirname "$SELF")/../env.sh"
cd "$GDZERO_TRAINER" || exit 1
DIR="$GDZERO_TRAINER/runs/solver-harvest"
notify() { command -v notify-send >/dev/null && notify-send -a GDZero "GDZero harvest" "$1"; echo "$1"; }
running() { [ -f "$DIR/harvest.pid" ] && kill -0 "$(cat "$DIR/harvest.pid")" 2>/dev/null; }
RDIR="$GDZERO_TRAINER/runs/solver-rescue"
rescuing() { [ -f "$RDIR/harvest.pid" ] && kill -0 "$(cat "$RDIR/harvest.pid")" 2>/dev/null; }
start_rescue() {
    rescuing && return
    mkdir -p "$RDIR"
    [ -f "$RDIR/rescue.log" ] && cat "$RDIR/rescue.log" >> "$RDIR/rescue.old.log" && : > "$RDIR/rescue.log"
    # own systemd unit, capped (tools/linux/job.sh; Dec 16: jobs started from VS Code died with it)
    GDZERO_CPU_WEIGHT=50 bash "$(dirname "$SELF")/job.sh" start rescue 8G --keep-children \
        bash -c "exec '$PY' -u -m gdzero rescue >> '$RDIR/rescue.log' 2>&1 < /dev/null"
}

case "${1:-watch}" in
start)
    if running; then
        notify "The harvest is already running (pid $(cat "$DIR/harvest.pid"))."
    else
        mkdir -p "$DIR"
        [ -f "$DIR/harvest.log" ] && cat "$DIR/harvest.log" >> "$DIR/harvest.old.log"
        : > "$DIR/harvest.log"
        GDZERO_CPU_WEIGHT=50 bash "$(dirname "$SELF")/job.sh" start harvest 12G --keep-children \
            bash -c "exec '$PY' -u -m gdzero solveharvest ${GDZERO_HARVEST_ARGS:-} >> '$DIR/harvest.log' 2>&1 < /dev/null"
        for _ in $(seq 30); do running && break; sleep 1; done
        if running; then notify "Harvest started: it opens the solver GD and one GD of ours, minimized. STOP icon ends it."
        else notify "The harvest didn't start: see $DIR/harvest.log"; tail -5 "$DIR/harvest.log"; exit 1; fi
    fi
    start_rescue
    ;;
stop)
    "$PY" -m gdzero solveharvest --stop 2>&1 | grep -v RuntimeWarning
    "$PY" -m gdzero rescue --stop 2>&1 | grep -v RuntimeWarning
    notify "Harvest stopped. Start again to resume where it left off."
    ;;
watch)
    exec "$PY" -m gdzero progress --watch 2> >(grep -v RuntimeWarning >&2)
    ;;
status)
    "$PY" -m gdzero solveharvest --status 2>&1 | grep -v RuntimeWarning
    "$PY" -m gdzero rescue --status 2>&1 | grep -v RuntimeWarning
    tail -5 "$DIR/harvest.log" 2>/dev/null
    ;;
install)
    apps="$HOME/.local/share/applications"
    desk="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
    mkdir -p "$apps" "$desk"
    mk() {  # file name, title, command, icon
        cat > "$apps/$1.desktop" <<EOD
[Desktop Entry]
Type=Application
Name=$2
Exec=$3
Icon=$4
Terminal=false
Categories=Utility;
EOD
        chmod +x "$apps/$1.desktop"
        cp "$apps/$1.desktop" "$desk/$1.desktop"
        chmod +x "$desk/$1.desktop"
        command -v gio >/dev/null && gio set "$desk/$1.desktop" metadata::trusted true 2>/dev/null
    }
    mk gdzero-harvest-start "GDZero Harvest: Start" "konsole --hold -e bash \"$SELF\" start-and-watch" media-playback-start
    mk gdzero-harvest-watch "GDZero Harvest: Progress" "konsole -e bash \"$SELF\" watch" utilities-system-monitor
    mk gdzero-harvest-stop "GDZero Harvest: STOP" "konsole --hold -e bash \"$SELF\" stop" process-stop
    echo "Icons in $desk and the app menu (search 'GDZero')."
    ;;
start-and-watch)
    bash "$SELF" start && exec bash "$SELF" watch
    ;;
*)
    sed -n 2,8p "$0"; exit 2
    ;;
esac
