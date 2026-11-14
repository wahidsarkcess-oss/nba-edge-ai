<#
.SYNOPSIS
  Manually run one NBA EDGE AI daily-pipeline job (same entry point the scheduled tasks use).

.DESCRIPTION
  Jobs:  prepare | predict | run | monitor | postgame | status | report
  The scheduled tasks start .venv\Scripts\pythonw.exe -m nba_edge.scheduler_job <job> directly; this
  script calls the same entry point, so manual and scheduled runs log identically to
  logs\scheduler\<UTC date>.log (START/END lines in UTC, exit code).
  - monitor and postgame are self-gating (postgame runs with --gate): no API call when nothing is due.
  - Overlapping jobs are refused by the pipeline lock (exit code 6).
  No credentials are used or logged. Read-only with respect to bookmakers: nothing is ever placed.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\run_daily_job.ps1 -Job run
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('prepare', 'predict', 'run', 'monitor', 'postgame', 'status', 'report')]
    [string]$Job
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    Write-Error "python not found at $Python"
    exit 2
}
$Log = Join-Path $Root ('logs\scheduler\{0}.log' -f (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd'))

$env:PYTHONIOENCODING = 'utf-8'
Push-Location $Root
try {
    & $Python -m nba_edge.scheduler_job $Job
    $code = $LASTEXITCODE
}
finally {
    Pop-Location
}
Write-Output "daily $Job finished with exit code $code - log: $Log"
exit $code
