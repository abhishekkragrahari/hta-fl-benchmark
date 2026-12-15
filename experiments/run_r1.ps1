# Revision 1 grid: (optional reuse check), the grid, then analysis.
#
# On a NEW machine (different GPU) use -Fresh: every one of the 1,660 runs is
# run there, into results_fresh/, so the whole grid comes from one device.
#   powershell -NoProfile -ExecutionPolicy Bypass -File experiments\run_r1.ps1 -Fresh -Workers 12
#
# On the original laptop (RTX 3050), without -Fresh: reuses the 263 v1.0 runs
# in results_r1/ after checking they reproduce bit for bit.
#
# Resumable: rerunning skips every run whose JSON already exists.
param(
    [int]$Workers = 6,
    [string]$Python = "python",
    [switch]$Fresh,
    [string]$ResultsRoot = ""
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = $Python
if (-not $ResultsRoot) { $ResultsRoot = if ($Fresh) { "results_fresh" } else { "results_r1" } }
New-Item -ItemType Directory -Force (Join-Path $root $ResultsRoot) | Out-Null
$env:PYTHONWARNINGS = "ignore"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
$log = Join-Path $root "$ResultsRoot\run_r1.log"

function Write-Log([string]$m) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Out-File -FilePath $log -Append -Encoding utf8
}
function Invoke-Py([string[]]$a) {
    # Through Out-File so the log stays one encoding (UTF-8).
    & $py @a 2>&1 | ForEach-Object { "$_" } | Out-File -FilePath $log -Append -Encoding utf8
}

Write-Log "START workers=$Workers root=$ResultsRoot fresh=$Fresh pid=$PID python=$py"

# Block idle sleep while this process lives.  A closed lid still sleeps.
Add-Type -Namespace R1 -Name Power -MemberDefinition `
    '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][R1.Power]::SetThreadExecutionState([uint32]"0x80000001")

& $py -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) { Write-Log "ERROR: torch cannot see a CUDA GPU - see RUN_ON_NEW_PC.md step 2"; exit 1 }

# 1. Reuse check: only on the original device.
if (-not $Fresh -and -not (Test-Path (Join-Path $root "$ResultsRoot\VERIFIED"))) {
    Write-Log "verify: re-running one reused configuration per suite"
    Invoke-Py @("experiments/prepare_revision.py", "--verify")
    if ($LASTEXITCODE -eq 0) {
        "ok" | Out-File (Join-Path $root "$ResultsRoot\VERIFIED")
        Write-Log "verify: IDENTICAL - reused runs kept"
    } else {
        Write-Log "verify: DIFFERENT - moving reused runs aside, running full grid"
        $aside = Join-Path $root "${ResultsRoot}_v1reused"
        New-Item -ItemType Directory -Force $aside | Out-Null
        Get-ChildItem (Join-Path $root $ResultsRoot) -Directory | Where-Object { $_.Name -ne "_verify" } |
            ForEach-Object { Move-Item $_.FullName (Join-Path $aside $_.Name) }
        "different" | Out-File (Join-Path $root "$ResultsRoot\VERIFIED")
    }
    Remove-Item -Recurse -Force (Join-Path $root "$ResultsRoot\_verify") -ErrorAction SilentlyContinue
}

# 2. The grid.  Up to three passes, so a run that crashed is retried.
for ($pass = 1; $pass -le 3; $pass++) {
    Write-Log "grid pass $pass"
    # The grid runs in its own hidden console and writes straight to a file,
    # so nothing that happens to this launcher's console can stop it.
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $out = Join-Path $root "$ResultsRoot\grid_$stamp.out"
    $env:PYTHONUNBUFFERED = "1"
    $p = Start-Process -FilePath $py -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -ArgumentList "experiments/run_suite.py", "--suite", "all", "--workers", "$Workers", "--results-root", $ResultsRoot `
        -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    Write-Log "grid pid $($p.Id), progress in $out"
    $p.WaitForExit()
    $todo = & $py experiments/run_suite.py --suite all --list --results-root $ResultsRoot 2>$null | Select-Object -First 1
    Write-Log "after pass ${pass}: $todo"
    if ($todo -match "todo=0") { break }
}

# 3. Tables, trust separation and figures.
Write-Log "analysis"
Invoke-Py @("experiments/trust_analysis.py", "--results-root", $ResultsRoot)
Invoke-Py @("experiments/analyze.py", "--results-root", $ResultsRoot)
Invoke-Py @("experiments/plot.py", "--results-root", $ResultsRoot)
Write-Log "DONE"
