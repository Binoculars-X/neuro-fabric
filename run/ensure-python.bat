:: ensure-python.bat — shared helper called by plot.bat scripts
:: Expects: %PYTHON% already set to preferred venv path by caller's _.config.bat
:: Ensures: %PYTHON% is set to a working python.exe on exit (or aborts)
:: Also ensures: matplotlib is installed for that python

:: ── Resolve Python ───────────────────────────────────────────────────────────
if exist "%PYTHON%" goto :python_ok
for /f "delims=" %%p in ('where python 2^>nul') do (
    echo %%p | findstr /i "WindowsApps" >nul
    if errorlevel 1 (
        set PYTHON=python
        goto :python_ok
    )
)
echo Python not found.
echo The venv expected at: %PYTHON%
echo.
set /p _INSTALL_PY="Install Python 3.12 via winget? [y/N] "
if /i "%_INSTALL_PY%"=="y" goto :install_python
echo Aborted. Install Python and re-run.
pause & exit /b 1
:install_python
winget install --id Python.Python.3.12 --source winget --silent --accept-package-agreements --accept-source-agreements
if %ERRORLEVEL% neq 0 (
    echo ERROR: winget install failed. Install Python manually: https://www.python.org/downloads/
    pause & exit /b 1
)
:: PATH not refreshed in current session; probe known install location
set PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PYTHON%" set PYTHON=python
:python_ok

:: ── Check matplotlib ─────────────────────────────────────────────────────────
"%PYTHON%" -c "import matplotlib" >nul 2>&1
if %ERRORLEVEL% equ 0 goto :matplotlib_ok
echo matplotlib not found for: %PYTHON%
echo.
set /p _INSTALL_MPL="Install matplotlib now? [y/N] "
if /i "%_INSTALL_MPL%"=="y" goto :install_mpl
echo Aborted. Run:  pip install matplotlib
pause & exit /b 1
:install_mpl
"%PYTHON%" -m pip install matplotlib
if %ERRORLEVEL% neq 0 (
    echo ERROR: pip install matplotlib failed.
    pause & exit /b 1
)
:matplotlib_ok
