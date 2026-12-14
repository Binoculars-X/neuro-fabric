@echo off
setlocal

:: ── Configuration ────────────────────────────────────────────────────────────
set EXPERIMENT_DIR=%~dp0
call "%EXPERIMENT_DIR%_.config.bat"
set OUT_DIR=%EXPERIMENT_DIR%

:: ── Guard ────────────────────────────────────────────────────────────────────
if not exist "%LOGFILE%" (
    echo ERROR: Log not found: %LOGFILE%
    echo        Run 1.train.bat first.
    pause & exit /b 1
)

:: ── Resolve Python + matplotlib ──────────────────────────────────────────────
call "%RUN_DIR%ensure-python.bat"
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

:: ── Plot ─────────────────────────────────────────────────────────────────────
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
"%PYTHON%" "%RUN_DIR%plot_loss.py" "%LOGFILE%" ^
    --title "%EXPERIMENT_NAME%" ^
    --out "%OUT_DIR%loss_curve.png" ^
    --bpc

if %ERRORLEVEL% neq 0 (
    echo ERROR: plot_loss.py failed.
    pause
)

endlocal
