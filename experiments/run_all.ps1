# Drive the grid to completion, then regenerate every table and figure.
#
# Launched detached so it survives the session that started it:
#   powershell -ExecutionPolicy Bypass -File experiments\run_all.ps1 [-WaitForPid <id>]
#
# Resumable in the same sense run_suite.py is: a run whose JSON exists is
# skipped, so this can be killed and relaunched at any point.

param(
    [int]$WaitForPid = 0,
    [int]$Workers = 11,
    [int]$MaxPasses = 3,
    # Which results tree to fill and then analyse.  The device is not encoded in
    # a run name, so a grid on a new device goes in its own root rather than
    # being skipped as already-done against results from the old one.
    [string]$ResultsRoot = "results"
)

$ErrorActionPreference = "Continue"
$proj = Split-Path -Parent $PSScriptRoot
$py = Join-Path (Split-Path -Parent $proj) ".venv\Scripts\python.exe"
$root = Join-Path $proj $ResultsRoot
New-Item -ItemType Directory -Force -Path $root | Out-Null
$log = Join-Path $root "run_all.log"
Set-Location $proj

function Say($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $log -Value $line -Encoding utf8
}

function CountJson {
    @(Get-ChildItem -Path $root -Recurse -Filter *.json -ErrorAction SilentlyContinue).Count
}

Say "run_all starting; workers=$Workers waitForPid=$WaitForPid root=$ResultsRoot"

# 1. If a grid is already running, let it finish rather than racing it.
if ($WaitForPid -gt 0) {
    try {
        Wait-Process -Id $WaitForPid -ErrorAction Stop
        Say "grid pid $WaitForPid exited"
    } catch {
        Say "grid pid $WaitForPid not running; continuing"
    }
}

# 2. Extra passes pick up runs that crashed mid-grid.  Stop as soon as a pass
#    produces nothing new -- either everything is done, or the remainder is
#    failing deterministically and retrying is pointless.
for ($pass = 1; $pass -le $MaxPasses; $pass++) {
    $before = CountJson
    Say "pass $pass starting with $before result files"
    # Piped straight into Add-Content, the log is held open with an exclusive
    # lock for the whole pass, so nobody -- including a later session trying to
    # see whether runs are failing -- can read it for hours.  Writing line by
    # line opens and closes the file per line instead, which keeps it readable.
    & $py -u "experiments\run_suite.py" --suite all --workers $Workers --results-root $root 2>&1 |
        ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
    $after = CountJson
    Say "pass $pass finished: $before -> $after result files"
    if ($after -eq $before) { Say "no progress in pass $pass; stopping retries"; break }
}

# 3. Tables, figures, and the numbers the Results prose has to quote.
Say "regenerating tables"
& $py "experiments\analyze.py" --results-root $root 2>&1 | Add-Content -Path $log -Encoding utf8
Say "regenerating figures"
& $py "experiments\plot.py" --results-root $root 2>&1 | Add-Content -Path $log -Encoding utf8
Say "writing docs\findings_output.txt"
& $py "experiments\findings.py" --results-root $root 2>&1 |
    Out-File -FilePath (Join-Path $proj "docs\findings_output.txt") -Encoding utf8

$final = CountJson
Say "run_all done: $final / 340 result files; see docs\findings_output.txt"
