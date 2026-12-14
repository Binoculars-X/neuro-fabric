:: ── Experiment configuration ─────────────────────────────────────────────────
:: Called by 1.train.bat, 2.demochat.bat, 3.plot.bat via:  call "%~dp0_.config.bat"
:: Do NOT call this file directly.

:: Hyperparameters
set SAMPLES=80000
set EMBED_DIM=88
set NUM_HEADS=4
set FF_DIM=264
set NUM_LAYERS=4
set BATCH_SIZE=1
set DATASET=shakespeare
set OPTIMIZER=--adam-cpu-bf16w
set LR=0.003
set LR_SCHEDULE=linear
set WARMUP_STEPS=200
set LOG_EVERY=1000

:: Paths (EXPERIMENT_DIR must already be set by the caller via %~dp0)
set RUN_DIR=%EXPERIMENT_DIR%..\
set CHECKPOINT=%EXPERIMENT_DIR%checkpoint.neuro
set LOGFILE=%EXPERIMENT_DIR%checkpoint.neuro.log
set TRAINAPP_DLL=%RUN_DIR%publish\train-nogpu\Neuro.Attention.TrainApp.dll
set DEMOAPP_DLL=%RUN_DIR%publish\demo\Neuro.Attention.Demo.dll
set PYTHON=%RUN_DIR%..\..\.venv\Scripts\python.exe
set EXPERIMENT_NAME=cpu-bf16w-shakespeare-334k-b1-80k
