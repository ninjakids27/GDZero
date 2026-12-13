# A second Geometry Dash folder for training: the same game files (hard links: no extra disk
# space), but Geode loads only GDZero and the mods it depends on. Your own GD and its mods
# (Mega Hack, ...) stay untouched. Rerun it after every mod build (it copies the newest
# GDZero) or after a GD/Geode update.
#
#   powershell -File tools/training-gd.ps1 [-Dest C:\GDZero-GD]
#   powershell -File tools/autopilot.ps1 -GD C:\GDZero-GD ...
#
# Why: GD's perf line says ~81% (median) of each step is "other", GD's update outside the
# mod's timers, which includes every other installed mod's hooks (Mega Hack hooks update,
# postUpdate and updateVisibility). Compare decisions/s with and without them (tools/bench.ps1).
param(
    [string]$Src = "C:\Program Files (x86)\Steam\steamapps\common\Geometry Dash",
    [string]$Dest = "C:\GDZero-GD",
    [string[]]$Mods = @("adam-ibrahim.gdzero", "geode.node-ids")
)
$ErrorActionPreference = "Stop"
if ((Split-Path -Qualifier $Src) -ne (Split-Path -Qualifier $Dest)) { throw "hard links need the same drive as $Src" }
New-Item -ItemType Directory -Force $Dest | Out-Null

# Game files: hard links, except Geode's own folder (logs, config, mods) and Mega Hack's.
$skip = @("geode", "absolllute.megahack", "replays", "captures")
$n = 0
Get-ChildItem $Src -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($Src.Length + 1)
    if ($skip -contains ($rel -split '\\')[0]) { return }
    $to = Join-Path $Dest $rel
    if (Test-Path $to) { return }
    New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
    New-Item -ItemType HardLink -Path $to -Target $_.FullName | Out-Null
    $n++
}
"linked $n new files"

# Geode: settings copied (no first-run prompts), only the listed mods.
foreach ($d in @("geode\config", "geode\mods", "geode\resources")) { New-Item -ItemType Directory -Force "$Dest\$d" | Out-Null }
Copy-Item "$Src\geode\config\*" "$Dest\geode\config" -Recurse -Force
Get-ChildItem "$Dest\geode\mods" -Filter *.geode | Where-Object { $Mods -notcontains $_.BaseName } | Remove-Item -Force
foreach ($m in $Mods) { Copy-Item "$Src\geode\mods\$m.geode" "$Dest\geode\mods\" -Force }
"mods: $((Get-ChildItem "$Dest\geode\mods" -Filter *.geode).BaseName -join ', ')"
"ready: tools/autopilot.ps1 -GD $Dest ..."
