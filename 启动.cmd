@echo off
setlocal
if /i "%~1"=="v2" (
    echo The V2 voice profile has been retired. Run this launcher without v2.
    exit /b 1
)
powershell.exe -NoProfile -File "%~dp0scripts\start_hazel.ps1"
if errorlevel 1 (
    pause
    exit /b 1
)
