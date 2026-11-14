<#
.SYNOPSIS
  Register the NBA EDGE AI daily-pipeline tasks in Windows Task Scheduler (folder "\NBA EDGE AI\").

.DESCRIPTION
  Tasks (all run as the current user, only while logged on; times are LOCAL time):
    Daily run            once a day at -DailyRunTime      prepare -> predict -> assess -> results/settle
    Pregame monitor      every -MonitorMinutes            self-gating odds refresh: routine pregame refresh at most
                                                          every NBA_EDGE_PREGAME_REFRESH_MINUTES, closing capture when
                                                          a tipoff is within NBA_EDGE_CLOSING_CAPTURE_MINUTES
    Postgame results     every -PostgameHours             self-gating: imports results and settles only when a pending
                                                          prediction's game has had time to finish
    Health status        every -HealthMinutes             local only (no API calls)
    Daily report         once a day at -ReportTime        writes logs\reports\daily_report_<date>.json
  Settings: MultipleInstances=IgnoreNew (never overlap), 1 h execution limit, StartWhenAvailable.
  The pipeline's own database lock also refuses overlapping jobs.

  Choose -DailyRunTime so that it is BEFORE the day's first tipoff (NBA evening games start ~19:00 US Eastern)
  and after injury reports are typically published.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install_tasks.ps1 -DryRun
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install_tasks.ps1 -DailyRunTime 16:00
#>
param(
    [string]$DailyRunTime = '16:00',
    [string]$ReportTime = '09:00',
    [int]$MonitorMinutes = 15,
    [int]$PostgameHours = 3,
    [int]$HealthMinutes = 60,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$TaskPath = '\NBA EDGE AI\'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# Tasks start the project's own pythonw.exe directly (no console window, no PowerShell at run time:
# on this machine Windows PowerShell launched by Task Scheduler hangs, while direct processes run).
$PythonW = Join-Path $Root '.venv\Scripts\pythonw.exe'
if (-not (Test-Path $PythonW)) { throw "pythonw.exe not found at $PythonW" }

$start = (Get-Date).Date.AddMinutes(1)
$repeatFor = New-TimeSpan -Days 3650
$tasks = @(
    @{ Name = 'Daily run'; Job = 'run'; Trigger = (New-ScheduledTaskTrigger -Daily -At $DailyRunTime);
       Schedule = "daily at $DailyRunTime" },
    @{ Name = 'Pregame monitor'; Job = 'monitor';
       Trigger = (New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval (New-TimeSpan -Minutes $MonitorMinutes) -RepetitionDuration $repeatFor);
       Schedule = "every $MonitorMinutes min (self-gating)" },
    @{ Name = 'Postgame results'; Job = 'postgame';
       Trigger = (New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval (New-TimeSpan -Hours $PostgameHours) -RepetitionDuration $repeatFor);
       Schedule = "every $PostgameHours h (self-gating)" },
    @{ Name = 'Health status'; Job = 'status';
       Trigger = (New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval (New-TimeSpan -Minutes $HealthMinutes) -RepetitionDuration $repeatFor);
       Schedule = "every $HealthMinutes min (local only)" },
    @{ Name = 'Daily report'; Job = 'report'; Trigger = (New-ScheduledTaskTrigger -Daily -At $ReportTime);
       Schedule = "daily at $ReportTime" }
)

$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

foreach ($t in $tasks) {
    $argument = "-m nba_edge.scheduler_job $($t.Job)"
    if ($DryRun) {
        Write-Output ("[dry-run] {0}{1,-18} {2,-30} {3} {4}" -f $TaskPath, $t.Name, $t.Schedule, $PythonW, $argument)
        continue
    }
    $action = New-ScheduledTaskAction -Execute $PythonW -Argument $argument -WorkingDirectory $Root
    Register-ScheduledTask -TaskName $t.Name -TaskPath $TaskPath -Action $action -Trigger $t.Trigger `
        -Settings $settings -Description "NBA EDGE AI daily pipeline: $($t.Job) ($($t.Schedule)). Read-only; no betting." `
        -Force | Out-Null
    Write-Output ("registered {0}{1}  ({2})" -f $TaskPath, $t.Name, $t.Schedule)
}
if (-not $DryRun) {
    Write-Output "Done. Logs: $Root\logs\scheduler. Remove with scripts\windows\uninstall_tasks.ps1"
}
