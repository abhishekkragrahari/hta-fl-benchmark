# Detached launcher for run_realism.py; blocks idle sleep while it runs.
param([string]$Python = "python")
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
Add-Type -Namespace RZ -Name Power -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][RZ.Power]::SetThreadExecutionState([uint32]"0x80000001")
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONWARNINGS = "ignore"
New-Item -ItemType Directory -Force "results_r1\realism" | Out-Null
& $Python experiments/run_realism.py *>&1 | Out-File -FilePath "results_r1\realism\run_realism.log" -Append -Encoding utf8
