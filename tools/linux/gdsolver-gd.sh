#!/usr/bin/env bash
# A separate Geometry Dash for gdsolver (github.com/gdsolver/gdsolver, MIT), the reachability-DP
# run finder: its own copy of the game folder (only gdsolver in geode/mods) and its own copy of the
# Wine prefix, so it never touches the study's GDs, their mods, or the user's save file.
#
#   tools/linux/gdsolver-gd.sh setup <gdsolver.solver.geode>   copy GD + prefix, install the mod
#   tools/linux/gdsolver-gd.sh run <data-root> [log]           launch it on a data root (autorun.cfg)
#   tools/linux/gdsolver-gd.sh pids                            the solver GD's processes
#   tools/linux/gdsolver-gd.sh build-fork                      build our fork of the DP (leveldp) natively
#
# The solver GD opens and closes once per level, so it runs on an invisible X display (Xvfb :$SOLVER_DISPLAY,
# default 99, started on first use and left running); SOLVER_VISIBLE=1 shows it on the desktop instead.
#
# Paths: SOLVER_GD (default ~/GDSolver/GD) and SOLVER_PREFIX (default ~/GDSolver/prefix).
set -eu
source "$(dirname "$(readlink -f "$0")")/../env.sh"
SOLVER_GD=${SOLVER_GD:-"$HOME/GDSolver/GD"}
SOLVER_PREFIX=${SOLVER_PREFIX:-"$HOME/GDSolver/prefix"}

case "${1:-}" in
setup)
    mod=${2:?path to gdsolver.solver.geode}
    if pgrep -f "[G]DSolver.GD.GeometryDash.exe" > /dev/null; then echo "the solver GD is running: close it first" >&2; exit 1; fi
    mkdir -p "$SOLVER_GD" "$SOLVER_PREFIX"
    # The game: everything but Geode's per-install state (mods, their unpacked copies, logs).
    rsync -a --delete --exclude geode/mods --exclude geode/unzipped --exclude geode/logs \
        --exclude geode/crashlogs --exclude geode/temp "$GD_DIR/" "$SOLVER_GD/"
    mkdir -p "$SOLVER_GD/geode/mods"
    rm -f "$SOLVER_GD/geode/mods/"*.geode
    cp "$mod" "$SOLVER_GD/geode/mods/gdsolver.solver.geode"
    # The prefix (Wine's C: drive with GD's save data and Geode's mod settings).
    rsync -a --delete "$GD_PREFIX/" "$SOLVER_PREFIX/"
    echo "solver GD in $SOLVER_GD (mods: $(ls "$SOLVER_GD/geode/mods" | tr '\n' ' ')), prefix $SOLVER_PREFIX"
    ;;
run)
    root=${2:?data root (absolute Linux path)}
    log=${3:-"$root/gd.log"}
    case "$root" in /*) ;; *) echo "data root must be absolute" >&2; exit 1 ;; esac
    for f in "$SOLVER_GD/GeometryDash.exe" "$PROTON_DIR/proton" "$SLR_DIR/_v2-entry-point"; do
        [ -e "$f" ] || { echo "missing: $f (run setup first?)" >&2; exit 1; }
    done
    disp_env=()
    if [ "${SOLVER_VISIBLE:-0}" != 1 ] && command -v Xvfb > /dev/null; then
        d=${SOLVER_DISPLAY:-99}
        if [ ! -S "/tmp/.X11-unix/X$d" ]; then
            # its own systemd unit when possible (Dec 16): started from a job's unit it pinned that unit's cgroup
            if command -v systemd-run > /dev/null && systemd-run --user --quiet --collect --unit="gdzero-xvfb$d" \
                    Xvfb ":$d" -screen 0 1280x720x24 -nolisten tcp 2>/dev/null; then :
            else setsid Xvfb ":$d" -screen 0 1280x720x24 -nolisten tcp > /dev/null 2>&1 < /dev/null &
            fi
            for _ in $(seq 50); do [ -S "/tmp/.X11-unix/X$d" ] && break; sleep 0.1; done
        fi
        disp_env=(-u WAYLAND_DISPLAY DISPLAY=":$d")
    fi
    # Its own prefix has its own wineserver, so the usual verb is right (no waiting on the study's GDs).
    (cd "$SOLVER_GD" && env "${disp_env[@]}" STEAM_COMPAT_CLIENT_INSTALL_PATH="$STEAM_ROOT" \
        STEAM_COMPAT_DATA_PATH="$SOLVER_PREFIX" SteamAppId=322170 SteamGameId=322170 \
        WINEDLLOVERRIDES="xinput1_4=n,b" \
        setsid nice -n 10 "$SLR_DIR/_v2-entry-point" --verb=waitforexitandrun -- \
        "$PROTON_DIR/proton" waitforexitandrun "$SOLVER_GD/GeometryDash.exe" \
        "--geode:gdsolver.solver.data-root=Z:$root" > "$log" 2>&1 < /dev/null &
     echo $! > "$root/gd.pid")
    echo "solver GD started (launcher pid $(cat "$root/gd.pid"), data root $root)"
    ;;
pids)
    pgrep -f "[G]DSolver.GD.GeometryDash.exe" || true
    ;;
build-fork)
    # Our fork of the DP solver (press-tick grid, click rhythm), native Linux build of leveldp only:
    # upstream v0.10.0 + tools/linux/gdsolver-fork.patch in ~/GDSolver/fork, binary build-dp2/dp/leveldp.
    # g++ (GCC needs -Wno-changes-meaning for upstream code); cmake from ~/GDSolver/venv if the system one is broken.
    FORK="$HOME/GDSolver/fork"
    if [ ! -d "$FORK" ]; then
        git clone https://github.com/gdsolver/gdsolver "$FORK"
        git -C "$FORK" checkout -b gdzero b177d75
        git -C "$FORK" apply "$(dirname "$(readlink -f "$0")")/gdsolver-fork.patch"
    fi
    CMAKE=cmake; "$CMAKE" --version >/dev/null 2>&1 || CMAKE="$HOME/GDSolver/venv/bin/cmake"
    if ! "$CMAKE" --version >/dev/null 2>&1; then
        python3 -m venv "$HOME/GDSolver/venv" && "$HOME/GDSolver/venv/bin/pip" install -q cmake ninja
        CMAKE="$HOME/GDSolver/venv/bin/cmake"
    fi
    "$CMAKE" -S "$FORK" -B "$FORK/build-dp2" -G Ninja -DGDSOLVER_BUILD_MOD=OFF -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CXX_FLAGS="-Wno-changes-meaning -fpermissive -w"
    nice ninja -C "$FORK/build-dp2" -j"${JOBS:-4}" leveldp
    ls -la "$FORK/build-dp2/dp/leveldp"
    ;;
*)
    sed -n 2,10p "$0"; exit 2
    ;;
esac
