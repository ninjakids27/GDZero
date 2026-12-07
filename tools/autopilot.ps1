# Unattended training: starts the trainer and GD (minimized, muted, 1 fps), with GD opening
# a main level by itself. Both run at below-normal priority so the PC stays usable.
#
#   powershell -File tools/autopilot.ps1 [-Run stereo-madness] [-Level 1] [-Practice] [-TrainerArgs "..."]
#
# -SlowVisuals: keep GD's visual updates (visibility/particles/shaders) every step. By default
# they're skipped between drawn frames (+30% speed); saved runs still replay exactly with it
# (checked with `python -m gdzero verify`).
#
# Ladder (rated online levels by difficulty, trainer/levels/rated.json):
#   powershell -File tools/autopilot.ps1 -Run ladder -Campaign ladder -Sightread
# -Sightread also runs `python -m gdzero sightread --watch` (log trainer/runs/sightread.log): the
# all-levels model retrains on every new exact run and sits each new ladder level's first look.
#
# -LayoutOnly: decoration that can't affect play (no hitbox, no group) never activates.
# Exact (saved runs still win) but measured no faster (Dec 7): GD still loops over it.
#
# Logs: trainer/runs/<run>.log. Stop: close GD, or Stop-Process the trainer.
param(
    [string]$Run = "campaign",
    [int]$Level = 1,
    [switch]$Practice,
    [string]$Campaign = "main",
    [string]$TrainerArgs = "",
    [int]$Port = 27941,
    [switch]$SlowVisuals,
    [switch]$Sightread,
    [switch]$LayoutOnly,
    [string]$GD = "C:\Program Files (x86)\Steam\steamapps\common\Geometry Dash"
)
$trainer = Join-Path $PSScriptRoot "..\trainer" | Resolve-Path
New-Item -ItemType Directory -Force "$trainer\runs" | Out-Null
$log = "$trainer\runs\$Run.log"
if (Test-Path $log) { Move-Item $log "$trainer\runs\$Run.$(Get-Date -Format yyyyMMdd-HHmmss).log" }

$mode = if ($Practice) { "" } else { "--no-practice" }
$camp = if ($Campaign -and -not $Practice) { "--campaign $Campaign" } else { "" }
$t = Start-Process python -ArgumentList "-u -m gdzero train --run $Run --port $Port $mode $camp $TrainerArgs" `
    -WorkingDirectory $trainer -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError "$trainer\runs\$Run.err.log"
$t.PriorityClass = 'BelowNormal'
if ($Sightread) {
    $s = Start-Process python -ArgumentList "-u -m gdzero sightread --watch" -WorkingDirectory $trainer `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput "$trainer\runs\sightread.log" `
        -RedirectStandardError "$trainer\runs\sightread.err.log"
    $s.PriorityClass = 'BelowNormal'
    "sightread pid $($s.Id)"
}

if (-not (Get-Process GeometryDash -ErrorAction SilentlyContinue)) {
    $fast = if ($SlowVisuals) { "" } else { "--geode:gdzero-fast-visuals=true" }
    if ($LayoutOnly) { $fast += " --geode:gdzero-layout-only=true" }
    $g = Start-Process "$GD\GeometryDash.exe" -WorkingDirectory $GD -WindowStyle Minimized -PassThru `
        -ArgumentList "--geode:gdzero-autopilot=true --geode:gdzero-level=$Level --geode:gdzero-run=$Run --geode:gdzero-port=$Port $fast"
    Start-Sleep 2
    try { $g.PriorityClass = 'BelowNormal' } catch {}
    "GD pid $($g.Id)"
}
"trainer pid $($t.Id), log $log"
