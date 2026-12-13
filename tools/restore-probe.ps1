# Is GD's checkpoint restore exact? (prerequisite for branching the search from saved states)
# Starts a GD, replays each saved exact run with `gdzero verify`; in every replay the mod saves
# the state at -Percent of the run, finishes the run, restores the state and plays the rest
# again, and logs where the two playthroughs first differ. verify then prints WON only for
# levels whose *restored* playthrough still wins.
#
#   powershell -File tools/restore-probe.ps1 [-Percent 50] [-Levels 1-21] [-Run campaign]
param(
    [int]$Percent = 50,
    [string]$Levels = "1-21",
    [string]$Run = "campaign",
    [int]$Port = 27942,
    [string]$GD = "C:\Program Files (x86)\Steam\steamapps\common\Geometry Dash"
)
$trainer = Join-Path $PSScriptRoot "..\trainer" | Resolve-Path
$first = ($Levels -split '[-,]')[0]
$t0 = Get-Date
$g = Start-Process "$GD\GeometryDash.exe" -WorkingDirectory $GD -WindowStyle Minimized -PassThru `
    -ArgumentList "--geode:gdzero-autopilot=true --geode:gdzero-level=$first --geode:gdzero-port=$Port --geode:gdzero-fast-visuals=true --geode:gdzero-restore-probe=$Percent"
try {
    Push-Location $trainer
    python -m gdzero verify --run $Run --levels $Levels --repeats 1 --port $Port
} finally {
    Pop-Location
    if (-not $g.HasExited) { Stop-Process -Id $g.Id -Force }
}
$log = Get-ChildItem "$GD\geode\logs" -Filter *.log | Where-Object { $_.LastWriteTime -gt $t0 } | Sort-Object LastWriteTime | Select-Object -Last 1
if ($log) { Select-String -Path $log.FullName -Pattern 'restore probe' | ForEach-Object { $_.Line -replace '^.*restore probe: ', '' } }
