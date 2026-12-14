@echo off
setlocal

:: ── Configuration ──────────────────────────────────────────────────────────
set EXPERIMENT_DIR=%~dp0
call "%EXPERIMENT_DIR%_.config.bat"

:: ── Guards ───────────────────────────────────────────────────────────────────
nvidia-smi >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo ERROR: CUDA not available -- cannot run GPU training.
    pause & exit /b 1
)
if not exist "%TRAINAPP_DLL%" (
    echo ERROR: train-gpu binary not found: %TRAINAPP_DLL%
    echo        Run build.bat first.
    pause & exit /b 1
)
if exist "%CHECKPOINT%" (
    echo ERROR: Checkpoint already exists: %CHECKPOINT%
    echo        Delete the results folder to re-run.
    pause & exit /b 1
)
:: ── Estimate time ────────────────────────────────────────────────────────────
set /a EST_SECS=%SAMPLES% * 60 / 1000
set /a EST_HOURS=%EST_SECS% / 3600
set /a EST_MINS=(%EST_SECS% %% 3600) / 60

echo Experiment : %EXPERIMENT_NAME%
echo Checkpoint : %CHECKPOINT%
echo Log        : %LOGFILE%
echo Est. time  : ~%EST_HOURS%h %EST_MINS%m  (%SAMPLES% samples x 60 ms/sample, CPU bf16w)
echo.

:: ── Launch ───────────────────────────────────────────────────────────────────
dotnet "%TRAINAPP_DLL%" ^
    "%CHECKPOINT%" %SAMPLES% ^
    --embed-dim %EMBED_DIM% ^
    --num-heads %NUM_HEADS% ^
    --ff-dim %FF_DIM% ^
    --num-layers %NUM_LAYERS% ^
    --batch-size %BATCH_SIZE% ^
    --dataset %DATASET% ^
    %OPTIMIZER% ^
    --lr %LR% ^
    --lr-schedule %LR_SCHEDULE% ^
    --warmup-steps %WARMUP_STEPS% ^
    --log-every %LOG_EVERY% 2>&1 | powershell -Command "$PSDefaultParameterValues['Out-File:Encoding']='UTF8'; $input | Tee-Object -FilePath '%LOGFILE%'"

pause