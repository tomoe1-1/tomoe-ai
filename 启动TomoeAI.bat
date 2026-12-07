@echo off
chcp 65001 >nul
title 启动 Tomoe AI
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch_tomoe.ps1" -OpenWebConsole
if errorlevel 1 pause
