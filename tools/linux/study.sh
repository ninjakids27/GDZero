#!/usr/bin/env bash
# The generalisation study, from a desktop icon or a shell:
#   tools/linux/study.sh start    start (or resume) it in the background, then show progress
#   tools/linux/study.sh stop     KILL SWITCH: stops the study, its training/eval jobs and its GDs
#   tools/linux/study.sh watch    live progress bars + ETA (closing the window doesn't stop anything)
#   tools/linux/study.sh status   one printout
#   tools/linux/study.sh install  put Start / Progress / STOP icons on the desktop and in the app menu
set -u
SELF="$(readlink -f "$0")"
source "$(dirname "$SELF")/../env.sh"
cd "$GDZERO_TRAINER" || exit 1
STUDY_DIR="$GDZERO_TRAINER/runs/study"
notify() { command -v notify-send >/dev/null && notify-send -a GDZero "GDZero study" "$1"; echo "$1"; }

running() { [ -f "$STUDY_DIR/study.pid" ] && kill -0 "$(cat "$STUDY_DIR/study.pid")" 2>/dev/null; }

case "${1:-watch}" in
start)
    if running; then
        notify "The study is already running (pid $(cat "$STUDY_DIR/study.pid"))."
    else
        mkdir -p "$STUDY_DIR"
        [ -f "$STUDY_DIR/study.log" ] && cat "$STUDY_DIR/study.log" >> "$STUDY_DIR/study.old.log"
        setsid nohup "$PY" -u -m gdzero study > "$STUDY_DIR/study.log" 2>&1 < /dev/null &
        sleep 3
        if running; then notify "Study started. It opens 4 minimized GDs; STOP icon or 'study.sh stop' ends it."
        else notify "The study didn't start: see $STUDY_DIR/study.log"; tail -5 "$STUDY_DIR/study.log"; exit 1; fi
    fi
    ;;
stop)
    "$PY" -m gdzero study --stop 2>&1 | grep -v RuntimeWarning
    code=${PIPESTATUS[0]}
    if [ "$code" = 0 ]; then notify "Study stopped: training, evaluations and its GDs are closed. Start again to resume."
    else notify "Study stop: something is still running, see the window."; fi
    exit "$code"
    ;;
watch)
    exec "$PY" -m gdzero progress --watch 2> >(grep -v RuntimeWarning >&2)
    ;;
status)
    "$PY" -m gdzero study --status 2>&1 | grep -v RuntimeWarning
    ;;
install)
    me="$SELF"
    apps="$HOME/.local/share/applications"
    desk="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
    mkdir -p "$apps" "$desk"
    mk() {  # file name, title, command, icon
        cat > "$apps/$1.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=$2
Exec=$3
Icon=$4
Terminal=false
Categories=Utility;
EOF
        chmod +x "$apps/$1.desktop"
        cp "$apps/$1.desktop" "$desk/$1.desktop"
        chmod +x "$desk/$1.desktop"
        command -v gio >/dev/null && gio set "$desk/$1.desktop" metadata::trusted true 2>/dev/null
    }
    mk gdzero-study-start "GDZero Study: Start" "konsole --hold -e bash \"$me\" start-and-watch" media-playback-start
    mk gdzero-study-watch "GDZero Study: Progress" "konsole -e bash \"$me\" watch" utilities-system-monitor
    mk gdzero-study-stop "GDZero Study: STOP" "konsole --hold -e bash \"$me\" stop" process-stop
    echo "Icons in $desk and the app menu (search 'GDZero')."
    ;;
start-and-watch)
    bash "$SELF" start && exec bash "$SELF" watch
    ;;
*)
    sed -n 2,8p "$0"; exit 2
    ;;
esac
