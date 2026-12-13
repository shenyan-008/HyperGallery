@echo off
setlocal
title AISmart Gallery - Universal Compute Worker (CPU + GPU)
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHON=%~dp0.envs\rtx3050\python.exe"
if exist "%PYTHON%" goto launch
set "PYTHON=%USERPROFILE%\miniconda3\python.exe"
if exist "%PYTHON%" goto launch
set "PYTHON=%USERPROFILE%\anaconda3\python.exe"
if exist "%PYTHON%" goto launch
echo [worker-launcher] ERROR: No project or current-user Conda Python was found.
set "LAUNCH_RC=1"
goto finish
:launch
"%PYTHON%" -E -s -B -X utf8 "%~dp0scripts\local_worker_launcher.py" %*
set "LAUNCH_RC=%ERRORLEVEL%"
:finish
if /i "%~1"=="--check" goto done
if /i "%~1"=="--print-token" goto done
echo [worker-launcher] Exit code: %LAUNCH_RC%
pause
:done
exit /b %LAUNCH_RC%
