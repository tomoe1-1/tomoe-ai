@echo off
chcp 65001 >nul
title 停止 Tomoe AI 与 Tomoe Bot 全部服务
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch_tomoe.ps1" -Stop
pause
