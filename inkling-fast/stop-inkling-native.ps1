# Stops the server started by run-inkling-native.ps1
param([string]$Engine = (Join-Path $PSScriptRoot "..\build-cuda\bin\llama-server.exe"))

$pidFile = Join-Path $PSScriptRoot "inkling-native.pid"
$exes    = @([IO.Path]::GetFullPath($Engine))
$stopped = 0
$id = -1

if (Test-Path $pidFile) {
    $id = [int](Get-Content $pidFile -Raw).Trim()
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -eq 'llama-server') { Stop-Process -Id $id -Force; $stopped++ }
    Remove-Item $pidFile -Force
}
Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $exes -contains $_.Path -and $_.Id -ne $id } | ForEach-Object {
    Stop-Process -Id $_.Id -Force; $stopped++
}
if ($stopped) { Write-Host "Inkling native server stopped ($stopped process(es)). VRAM and RAM are free again." -ForegroundColor Green }
else          { Write-Host "No Inkling native server was running." -ForegroundColor Yellow }
