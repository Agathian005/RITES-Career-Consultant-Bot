# setup_scheduler.ps1
# Creates a daily Windows Scheduled Task to run the RITES monitor (pipeline + change detection).
# Run this script as Administrator.

$TaskName = "RITES Pipeline Daily"
$ScriptDir = Split-Path -Parent $PSCommandPath
$PythonExe = "C:\Program Files\Python311\python.exe"
$MonitorPy = Join-Path $ScriptDir "monitor.py"
$LogFile = Join-Path (Join-Path $ScriptDir "output") "scheduler_log.txt"

# Ensure log directory exists
$LogDir = Split-Path $LogFile -Parent
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument "`"$MonitorPy`"" -WorkingDirectory "`"$ScriptDir`""
$Trigger = New-ScheduledTaskTrigger -Daily -At 08:00AM
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
$Principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest

try {
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal -Force -ErrorAction Stop
    Write-Host "Scheduled task '$TaskName' created successfully." -ForegroundColor Green
    Write-Host "Runs daily at 08:00 AM as SYSTEM." -ForegroundColor Green
    Write-Host "Logs: $LogFile" -ForegroundColor Green
} catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    Write-Host "Try running this script as Administrator." -ForegroundColor Yellow
}
