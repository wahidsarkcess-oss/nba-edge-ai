<#
.SYNOPSIS
  Remove every NBA EDGE AI task from Windows Task Scheduler (folder "\NBA EDGE AI\").
  Data, logs and models are not touched.
#>
param([switch]$DryRun)
$TaskPath = '\NBA EDGE AI\'
$tasks = Get-ScheduledTask -TaskPath $TaskPath -ErrorAction SilentlyContinue
if (-not $tasks) {
    Write-Output "No NBA EDGE AI tasks are registered."
    exit 0
}
foreach ($t in $tasks) {
    if ($DryRun) {
        Write-Output "[dry-run] would remove $($t.TaskPath)$($t.TaskName)"
    }
    else {
        Unregister-ScheduledTask -TaskName $t.TaskName -TaskPath $t.TaskPath -Confirm:$false
        Write-Output "removed $($t.TaskPath)$($t.TaskName)"
    }
}
