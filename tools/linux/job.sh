#!/usr/bin/env bash
# Run a long GDZero job in its own systemd user unit, inside gdzero.slice (all jobs together capped).
#   tools/linux/job.sh start NAME MEMMAX [--keep-children] CMD...
#        --keep-children (jobs that start GDs): stopping or finishing the unit kills only its main process.
#        All our GDs share one Wine prefix, so one wineserver, which lives in whichever unit started the
#        first GD; killing that unit's whole cgroup would take the other jobs' GDs down with it. Those
#        jobs kill their own GDs by port (their --stop / kill switches), as before.
#        GDZERO_CPU_WEIGHT=N: the unit's CPU weight (default 100; experiments higher, harvest lower)
#   tools/linux/job.sh stop NAME                  stop it (the whole unit: every process it started)
#   tools/linux/job.sh status                     every gdzero job, its memory now and its peak
#   tools/linux/job.sh logs NAME                  journal of the unit (the job's own log file is better)
#
# Why (Dec 15 23:02): the jobs were started from VS Code's terminal, so they lived in VS Code's systemd
# scope. The machine (38 GB, no swap) ran out of memory, the kernel killed the biggest python (the gen273
# training, 11.7 GB) and systemd then stopped the whole scope: VS Code closed and every job died with it.
# Here every job is its own unit (OOMPolicy=continue: a kill takes one process, not the unit), and
# gdzero.slice caps all jobs together, so whatever they do the desktop and the editor keep their memory.
set -u
SELF="$(readlink -f "$0")"
source "$(dirname "$SELF")/../env.sh"
SLICE_MAX=${GDZERO_SLICE_MAX:-26G}

ensure_slice() {
    local f="$HOME/.config/systemd/user/gdzero.slice"
    if [ ! -f "$f" ] || ! grep -q "MemoryMax=$SLICE_MAX" "$f"; then
        mkdir -p "$(dirname "$f")"
        cat > "$f" <<EOF
[Unit]
Description=GDZero jobs (all together capped, see tools/linux/job.sh)

[Slice]
MemoryMax=$SLICE_MAX
MemorySwapMax=0
EOF
        systemctl --user daemon-reload
    fi
}

case "${1:-status}" in
start)
    name="${2:?name}"; mem="${3:?memory cap, e.g. 8G}"; shift 3
    killmode=control-group
    [ "${1:-}" = "--keep-children" ] && { killmode=process; shift; }
    ensure_slice
    if systemctl --user is-active --quiet "gdzero-$name.service"; then
        echo "gdzero-$name is already running"; exit 0
    fi
    systemctl --user reset-failed "gdzero-$name.service" 2>/dev/null
    systemd-run --user --quiet --collect --unit="gdzero-$name" --slice=gdzero.slice \
        -p MemoryMax="$mem" -p MemorySwapMax=0 -p CPUWeight="${GDZERO_CPU_WEIGHT:-100}" -p OOMPolicy=continue -p KillMode=$killmode \
        -p WorkingDirectory="$GDZERO_TRAINER" -E PY="$PY" -E PYTHONUNBUFFERED=1 "$@"
    sleep 1
    systemctl --user is-active --quiet "gdzero-$name.service" && echo "started gdzero-$name (cap $mem)" \
        || { echo "gdzero-$name did not start:"; journalctl --user -u "gdzero-$name" -n 20 --no-pager; exit 1; }
    ;;
stop)
    systemctl --user stop "gdzero-${2:?name}.service" && echo "stopped gdzero-$2"
    ;;
logs)
    journalctl --user -u "gdzero-${2:?name}" -n "${3:-50}" --no-pager
    ;;
status)
    printf "%-28s %-9s %10s %10s %10s\n" UNIT STATE MEM PEAK CAP
    for u in $(systemctl --user list-units 'gdzero-*' --all --plain --no-legend | awk '{print $1}') gdzero.slice; do
        st=$(systemctl --user show "$u" -p ActiveState --value); cur=$(systemctl --user show "$u" -p MemoryCurrent --value)
        peak=$(systemctl --user show "$u" -p MemoryPeak --value); max=$(systemctl --user show "$u" -p MemoryMax --value)
        h() { [[ "$1" =~ ^[0-9]+$ ]] && numfmt --to=iec "$1" || echo "-"; }
        printf "%-28s %-9s %10s %10s %10s\n" "$u" "$st" "$(h "$cur")" "$(h "$peak")" "$(h "$max")"
    done
    ;;
*)
    sed -n 2,6p "$0"; exit 2
    ;;
esac
