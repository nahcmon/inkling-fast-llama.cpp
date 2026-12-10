# Used by start.bat: stops the server when the start window goes away (closed with the X, or after a key press).
#   stop-with-window.ps1 -Stop <stop script>
param([string]$Stop, [int]$Wait = 0)
if ($Wait) {
    Wait-Process -Id $Wait -ErrorAction SilentlyContinue
    & $Stop *> $null
    exit 0
}
# the window is the cmd.exe that runs start.bat, the parent of this process; the watcher gets its own hidden console
$window = (Get-CimInstance Win32_Process -Filter "ProcessId=$PID").ParentProcessId
Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Stop `"$Stop`" -Wait $window"
