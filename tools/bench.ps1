# Search-speed A/B on real GD: a fresh run on fixed main levels, timed until an exact 0-100% run
# is found on each (journal "exact" minutes), then GD and the trainer it started are closed.
# Same levels + fresh frontier every time, so runs with different settings are comparable.
#
#   powershell -File tools/bench.ps1 -Name base
#   powershell -File tools/bench.ps1 -Name clones16 -TrainerArgs "--clones 16"
#   powershell -File tools/bench.ps1 -Name nomods -GD C:\GDZero-GD          (tools/training-gd.ps1)
#
# Defaults: levels 15-17 (Electrodynamix, Hexagon Force, Blast Processing: 6-7 min each on Dec 6),
# sight-reader off (it has trained on these levels' runs), clones off. Needs no other GD running
# on -Port. Results: trainer/runs/bench-<Name>/ (python -m gdzero report --run bench-<Name>).
param(
    [Parameter(Mandatory)] [string]$Name,
    [string]$Levels = "15-17",
    [string]$TrainerArgs = "",
    [string]$GDArgs = "",
    [int]$Port = 27950,
    [double]$CapMinutes = 45,
    [string]$GD = "C:\Program Files (x86)\Steam\steamapps\common\Geometry Dash"
)
$trainer = Join-Path $PSScriptRoot "..\trainer" | Resolve-Path
$run = "bench-$Name"
if (Test-Path "$trainer\runs\$run") { throw "runs\$run exists: pick another -Name (benchmarks start from scratch)" }
$first = ($Levels -split '[-,]')[0]
$t0 = Get-Date
$t = Start-Process python -WorkingDirectory $trainer -WindowStyle Hidden -PassThru `
    -ArgumentList "-u -m gdzero train --run $run --port $Port --no-practice --campaign $Levels --frontier-sight 0 --clones 0 $TrainerArgs" `
    -RedirectStandardOutput "$trainer\runs\$run.log" -RedirectStandardError "$trainer\runs\$run.err.log"
$t.PriorityClass = 'BelowNormal'
Start-Sleep 3
$g = Start-Process "$GD\GeometryDash.exe" -WorkingDirectory $GD -WindowStyle Minimized -PassThru `
    -ArgumentList "--geode:gdzero-autopilot=true --geode:gdzero-level=$first --geode:gdzero-run=$run --geode:gdzero-port=$Port --geode:gdzero-fast-visuals=true $GDArgs"
"bench ${run}: trainer pid $($t.Id), GD pid $($g.Id), cap $CapMinutes min"

$camp = "$trainer\runs\$run\campaign.json"
try {
    while (((Get-Date) - $t0).TotalMinutes -lt $CapMinutes -and -not $t.HasExited -and -not $g.HasExited) {
        Start-Sleep 15
        try { $rows = (Get-Content $camp -Raw | ConvertFrom-Json).levels } catch { continue }
        $found = @($rows | Where-Object { $null -ne $_.exact_minutes })
        if ($rows.Count -gt 0 -and $found.Count -eq $rows.Count) { break }
    }
} finally {
    foreach ($p in @($g, $t)) { if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force } }
}

# Per level: minutes to the exact run; plus GD's median decisions/s for this session.
$rows = (Get-Content $camp -Raw | ConvertFrom-Json).levels
$rows | ForEach-Object { "{0,-24} exact run: {1,6} min  attempts {2}" -f $_.name, $(if ($null -ne $_.exact_minutes) { $_.exact_minutes } else { "none" }), $_.attempts }
$log = Get-ChildItem "$GD\geode\logs" -Filter *.log | Where-Object { $_.LastWriteTime -gt $t0 } | Sort-Object LastWriteTime | Select-Object -Last 1
if ($log) {
    $dps = Select-String -Path $log.FullName -Pattern 'GDZero perf: (\d+) decisions/s' | ForEach-Object { [int]$_.Matches[0].Groups[1].Value } | Sort-Object
    if ($dps) { "GD decisions/s: median $($dps[[int]($dps.Count / 2)]) over $($dps.Count) perf lines ($($log.Name))" }
}
