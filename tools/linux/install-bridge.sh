#!/usr/bin/env bash
# One-time setup of the Linux bridge, so GD's pause-menu buttons (Practice / Normal / Watch AI /
# Watch best run) start the trainer although GD runs under Proton:
#   1. installs and starts the systemd user service gdzero-bridge (python -m gdzero bridge),
#      enabled at login;
#   2. points the mod's "Python executable" setting at tools/linux/gdzero-bridge.bat and its
#      trainer / models folders at this checkout (Wine paths, Z: = /).
# GD must be closed (it rewrites its settings file when it exits). Run again after moving the repo.
#
#   tools/linux/install-bridge.sh            install / update
#   tools/linux/install-bridge.sh --remove   stop and remove the service (settings stay)
set -eu
source "$(dirname "$0")/../env.sh"
unit="$HOME/.config/systemd/user/gdzero-bridge.service"

if [ "${1:-}" = "--remove" ]; then
    systemctl --user disable --now gdzero-bridge.service 2>/dev/null || true
    rm -f "$unit"
    systemctl --user daemon-reload
    echo "removed the gdzero-bridge service"
    exit 0
fi

if pgrep -f 'GeometryDash\.exe' > /dev/null; then
    echo "Close Geometry Dash first (it would overwrite the mod settings when it exits)." >&2
    exit 1
fi

mkdir -p "$(dirname "$unit")"
cat > "$unit" <<EOF
[Unit]
Description=GDZero bridge: GD's pause-menu buttons start the trainer (Proton -> Linux)

[Service]
WorkingDirectory=$GDZERO_TRAINER
ExecStart=$PY -u -m gdzero bridge
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable gdzero-bridge.service > /dev/null
systemctl --user restart gdzero-bridge.service
echo "service gdzero-bridge running (log: journalctl --user -u gdzero-bridge)"

winpath() { echo "Z:$1" | sed 's|/|\\|g'; }
settings="$GD_PREFIX/pfx/drive_c/users/steamuser/AppData/Local/GeometryDash/geode/mods/adam-ibrahim.gdzero/settings.json"
mkdir -p "$(dirname "$settings")"
"$PY" - "$settings" "$(winpath "$GDZERO_ROOT/tools/linux/gdzero-bridge.bat")" \
    "$(winpath "$GDZERO_TRAINER")" "$(winpath "$GDZERO_TRAINER/runs")" <<'EOF'
import json, os, sys
path, bat, trainer, runs = sys.argv[1:5]
try:
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
except (OSError, ValueError):
    s = {}
s.update({"python": bat, "trainer-folder": trainer, "models-folder": runs})
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(s, f, indent=4)
os.replace(tmp, path)
print(f"mod settings: python = {bat}\n              trainer folder = {trainer}\n              models folder = {runs}")
EOF
