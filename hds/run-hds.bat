@echo off
:: SPDX-License-Identifier: MIT
:: run-hds.bat -- builds, tests and runs the hanging-drop-spheroid model (hdsgpu) on the GPU, ENTIRELY INSIDE DOCKER (no Python, CUDA, Visual Studio or Windows SDK on the host).
::   run-hds.bat [tier] [minutes] [seed]     tier: fp32 (default) or fp64; minutes of simulated time (default 60); random seed (default 1)
::   run-hds.bat test                        the self-contained tests
::   run-hds.bat validate [minutes]          fp32 against fp64 (default 120 minutes); writes validation-results.json
::   run-hds.bat bench                       timing of both tiers (diffusion step and full simulation); writes benchmark-results.json
::   run-hds.bat benchmarks [options]        the comparison with Gell (benchmarks\README.md); needs network access to fetch Gell
::   run-hds.bat build                       (re)build the CUDA kernels into build\
::   run-hds.bat image                       (re)build the Docker image hds-gpu
::   run-hds.bat shell                       an interactive shell in the container
:: Needs: Docker Desktop (or Docker Engine) with GPU support (NVIDIA driver; "docker run --gpus all" must work). Set ARCH (for example sm_80) to override the GPU architecture,
:: HDS_NOPAUSE=1 to skip the final pause. The source directory is mounted into the container; the kernels are built into build\ on the first run.
setlocal
set "HERE=%~dp0"
if "%HERE:~-1%"=="\" set "HERE=%HERE:~0,-1%"
where docker >nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker was not found. Install Docker Desktop with GPU support: https://docs.docker.com/desktop/
    goto :fail
)
docker info >nul 2>&1
if errorlevel 1 (
    echo ERROR: the Docker engine is not running. Start Docker Desktop and run this script again.
    goto :fail
)
if /i "%~1"=="image" (
    docker build -t hds-gpu "%HERE%"
    if errorlevel 1 goto :fail
    goto :done
)
docker image inspect hds-gpu >nul 2>&1
if errorlevel 1 (
    echo Building the Docker image hds-gpu ^(first run: downloads the PyTorch CUDA base image^)...
    docker build -t hds-gpu "%HERE%"
    if errorlevel 1 goto :fail
)
set "FLAGS=--rm --gpus all"
if defined ARCH set "FLAGS=%FLAGS% -e ARCH=%ARCH%"
if /i "%~1"=="shell" set "FLAGS=%FLAGS% -it"
docker run %FLAGS% -v "%HERE%:/hds" hds-gpu bash -c "tr -d '\r' < /hds/docker-entry.sh > /tmp/entry.sh && bash /tmp/entry.sh %*"
if errorlevel 1 goto :fail
goto :done

:fail
if not defined HDS_NOPAUSE pause
exit /b 1

:done
if not defined HDS_NOPAUSE pause
exit /b 0
