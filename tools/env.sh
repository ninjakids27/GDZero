# Linux: sourced by the bash tools. Python of the repo's venv, ROCm settings, and the Steam /
# Proton paths used to start GD. Override any of these from the environment.

GDZERO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GDZERO_TRAINER="$GDZERO_ROOT/trainer"

# Python with the ROCm build of torch (python -m venv .venv; see README "Linux").
PY=${PY:-"$GDZERO_ROOT/.venv/bin/python"}
[ -x "$PY" ] || PY=python3

# Steam's Geometry Dash (app 322170) under Proton.
STEAM_ROOT=${STEAM_ROOT:-"$HOME/.local/share/Steam"}
GD_DIR=${GD_DIR:-"$STEAM_ROOT/steamapps/common/Geometry Dash"}
GD_PREFIX=${GD_PREFIX:-"$STEAM_ROOT/steamapps/compatdata/322170"}
# The Proton the prefix was made with (second line of config_info: <proton>/files/share/fonts/).
if [ -z "${PROTON_DIR:-}" ] && [ -f "$GD_PREFIX/config_info" ]; then
    PROTON_DIR=$(sed -n 2p "$GD_PREFIX/config_info")
    PROTON_DIR=${PROTON_DIR%/files/share/fonts/}
fi
PROTON_DIR=${PROTON_DIR:-"$STEAM_ROOT/steamapps/common/Proton - Experimental"}
# The container Proton Experimental runs in (Steam: "Steam Linux Runtime 4.0").
SLR_DIR=${SLR_DIR:-"$STEAM_ROOT/steamapps/common/SteamLinuxRuntime_4"}
