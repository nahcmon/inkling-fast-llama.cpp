@echo off
rem One-click start for Inkling-2-Mini on a 12 GB NVIDIA GPU.
rem Builds the engine on the first run, asks which preset to use, offers to download the files that
rem preset needs, starts the server in the background and opens the web UI.
rem Options of the launchers in inkling-fast\ work here too, e.g.  start.bat -Ctx 32768 -LocalOnly
setlocal
title Inkling-2-Mini
cd /d "%~dp0"
if exist "build-cuda\bin\llama-server.exe" goto menu
echo The engine is not built yet. Building it now, this takes 10-30 minutes...
call "%~dp0build.bat"
if errorlevel 1 goto fail
:menu
echo Inkling-2-Mini - pick a preset:
echo   1) Fast      9 GB quant of the uncensored fine-tune, all in VRAM : ~88 tok/s, prefill ~1,800-1,900 tok/s, 128k context, 8 chats at once
echo   2) Lossless  the original experts, Q8 trunk, top-1 98.3 %%          : ~42 tok/s, prefill ~1,100 tok/s, 64k context
echo   3) Exact     the original experts, BF16 trunk, top-1 99.0 %%        : ~30 tok/s, prefill ~850 tok/s, 64k context
echo   all presets take images; top-1 = agreement with the model in float math, whose own noise floor is 99.15 %%
set "PICK=1"
set /p "PICK=Preset [1]: "
set "RUN=run-inkling.ps1"
set "MODE="
set "STOP=stop-inkling.ps1"
set "OTHER=stop-inkling-native.ps1"
if "%PICK%"=="2" set "MODE=-Mode Lossless"
if "%PICK%"=="3" set "MODE=-Mode Exact"
if not defined MODE goto run
set "RUN=run-inkling-native.ps1"
set "STOP=stop-inkling-native.ps1"
set "OTHER=stop-inkling.ps1"
:run
rem both kinds of preset use the same port: stop a server of the other kind first
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0inkling-fast\%OTHER%" >nul 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0inkling-fast\%RUN%" %MODE% -Open %*
if errorlevel 1 goto fail
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0inkling-fast\stop-with-window.ps1" -Stop "%~dp0inkling-fast\%STOP%"
echo The server runs in the background. Press a key or close this window to stop it.
pause >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0inkling-fast\%STOP%"
ping -n 4 127.0.0.1 >nul
exit /b 0
:fail
echo.
echo Not started. Press a key to close this window.
pause >nul
exit /b 1
