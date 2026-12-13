@echo off
chcp 65001 >nul
title AISmart Gallery - Docker 一键部署控制台
setlocal
cd /d "%~dp0"

if "%~1"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy\docker\deploy.ps1" -Action menu
    echo.
    pause
    exit /b %ERRORLEVEL%
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy\docker\deploy.ps1" %*
exit /b %ERRORLEVEL%
