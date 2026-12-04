@echo off
chcp 65001 >nul
title Tomoe AI 模拟器 ADB 配置向导
cd /d "%~dp0"
if exist ".stackvenv-313\Scripts\python.exe" (
    ".stackvenv-313\Scripts\python.exe" -B "%~dp0tools\configure_emulator.py"
) else (
    python -B "%~dp0tools\configure_emulator.py"
)
echo.
pause
