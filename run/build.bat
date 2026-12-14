@echo off
setlocal

set SCRIPT_DIR=%~dp0
set SRC=%SCRIPT_DIR%..\src
set TRAINAPP_SRC=%SRC%\Neuro.Attention.TrainApp
set DEMOAPP_SRC=%SRC%\Neuro.Attention.Demo
set PUBLISH_NOGPU=%SCRIPT_DIR%publish\train-nogpu
set PUBLISH_GPU=%SCRIPT_DIR%publish\train-gpu
set PUBLISH_DEMO=%SCRIPT_DIR%publish\demo

:: ── Detect CUDA first, before any dotnet call overwrites ERRORLEVEL ───────────
set HAS_CUDA=0
nvidia-smi >nul 2>&1
if %ERRORLEVEL% equ 0 set HAS_CUDA=1
if %HAS_CUDA% equ 0 (
    if exist "%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe" set HAS_CUDA=1
)
echo CUDA detected: %HAS_CUDA%

:: ── Restore once up front (avoids repeated restore per build call) ───────────
echo Restoring packages...
dotnet restore "%TRAINAPP_SRC%"
if errorlevel 1 ( echo ERROR: Restore failed. & pause & exit /b 1 )
dotnet restore "%DEMOAPP_SRC%"
if errorlevel 1 ( echo ERROR: Restore failed. & pause & exit /b 1 )

:: ── Always build NoGpu TrainApp (no ML/CUDA refs) ────────────────────────────
echo Building NoGpu TrainApp (train-nogpu)...
dotnet build "%TRAINAPP_SRC%" -c Release --no-restore -p:NoGpu=true ^
    -p:OutputPath="%PUBLISH_NOGPU%"
if errorlevel 1 ( echo ERROR: NoGpu TrainApp build failed. & pause & exit /b 1 )

:: ── Build GPU TrainApp only if CUDA is present ────────────────────────────────
if %HAS_CUDA% equ 0 goto :skip_gpu
echo Building GPU TrainApp (train-gpu)...
dotnet build "%TRAINAPP_SRC%" -c Release --no-restore ^
    -p:OutputPath="%PUBLISH_GPU%"
if errorlevel 1 ( echo ERROR: GPU TrainApp build failed. & pause & exit /b 1 )
goto :build_demo
:skip_gpu
echo CUDA not detected -- skipping train-gpu build.
:build_demo

:: ── Build Demo (CPU-only, no GPU dependency) ──────────────────────────────────
echo Building Demo...
dotnet build "%DEMOAPP_SRC%" -c Release --no-restore ^
    -p:OutputPath="%PUBLISH_DEMO%"
if errorlevel 1 ( echo ERROR: Demo build failed. & pause & exit /b 1 )

echo.
echo Build complete.
echo   train-nogpu : %PUBLISH_NOGPU%
echo   train-gpu   : %PUBLISH_GPU% (if CUDA present)
echo   demo        : %PUBLISH_DEMO%

endlocal
