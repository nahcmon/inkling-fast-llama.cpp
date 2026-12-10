@echo off
rem Builds the engine (llama-server with CUDA) into build-cuda\. start.bat calls this on the first run.
rem Needs: Visual Studio 2022 Build Tools with "Desktop development with C++", and the NVIDIA CUDA Toolkit 12 or 13.
rem   build.bat        for the GPU in this PC
rem   build.bat 89     for a GPU generation you name (86 = RTX 30xx, 89 = RTX 40xx, 120 = RTX 50xx)
setlocal
cd /d "%~dp0"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto novs
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto novs
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 goto novs
set "VSCMAKE=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake"
if exist "%VSCMAKE%\CMake\bin\cmake.exe" set "PATH=%VSCMAKE%\CMake\bin;%VSCMAKE%\Ninja;%PATH%"
where cmake >nul 2>nul
if errorlevel 1 goto nocmake
where ninja >nul 2>nul
if errorlevel 1 goto nocmake
if not defined CUDA_PATH goto nocuda
if not exist "%CUDA_PATH%\bin\nvcc.exe" goto nocuda
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "ARCH="
if not "%~1"=="" set "ARCH=-DCMAKE_CUDA_ARCHITECTURES=%~1"
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF "-DCUDAToolkit_ROOT=%CUDA_PATH%" %ARCH%
if errorlevel 1 goto failed
cmake --build build-cuda --target llama-server
if errorlevel 1 goto failed
echo BUILD OK
exit /b 0
:novs
echo Visual Studio 2022 Build Tools with the C++ workload were not found.
echo Install "Build Tools for Visual Studio 2022" and tick "Desktop development with C++".
exit /b 1
:nocmake
echo cmake or ninja were not found. Add "C++ CMake tools for Windows" in the Visual Studio Installer.
exit /b 1
:nocuda
echo The NVIDIA CUDA Toolkit was not found (CUDA_PATH is not set). Install it from developer.nvidia.com/cuda-downloads.
exit /b 1
:failed
echo BUILD FAILED
exit /b 1
