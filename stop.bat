@echo off
rem Stops the Inkling-2-Mini server started by start.bat or the launchers in inkling-fast\.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0inkling-fast\stop-inkling.ps1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0inkling-fast\stop-inkling-native.ps1"
ping -n 4 127.0.0.1 >nul
