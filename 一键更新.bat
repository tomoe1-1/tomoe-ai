@echo off
chcp 65001 >nul
title Tomoe AI 一键拉取最新代码与模型
cd /d "%~dp0"
echo 正在从 Git 仓库拉取最新更新 (git pull --ff-only)...
git pull --ff-only
if errorlevel 1 (
    echo.
    echo [警告] 自动快速合并失败，请检查本地是否有未提交改动或网络连接。
    pause
    exit /b 1
)
echo.
echo [OK] 已更新到最新版本！如依赖有变动，可重新双击「一键安装环境.bat」同步依赖。
pause
