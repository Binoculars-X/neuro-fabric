@echo off
setlocal

:: ── Configuration ────────────────────────────────────────────────────────────
set EXPERIMENT_DIR=%~dp0
call "%EXPERIMENT_DIR%_.config.bat"

:: ── Guards ───────────────────────────────────────────────────────────────────
if not exist "%DEMOAPP_DLL%" (
    echo ERROR: Demo binary not found: %DEMOAPP_DLL%
    echo        Run build.bat first.
    pause & exit /b 1
)
if not exist "%CHECKPOINT%" (
    echo ERROR: Checkpoint not found: %CHECKPOINT%
    echo        Run 1.train.bat first.
    pause & exit /b 1
)

:: ── Launch ───────────────────────────────────────────────────────────────────
echo Running demo: %EXPERIMENT_NAME%
echo.

dotnet "%DEMOAPP_DLL%" ^
    "%CHECKPOINT%" ^
    --dataset shakespeare ^
    --temperature 0.8 ^
    --length 300 ^
    --seed 42

if %ERRORLEVEL% neq 0 (
    echo.
    echo ERROR: Demo failed with exit code %ERRORLEVEL%
    pause
)

endlocal
