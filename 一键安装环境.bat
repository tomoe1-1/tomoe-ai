@echo off
chcp 65001 >nul
title Tomoe AI 一键安装 Python 运行环境
cd /d "%~dp0"

echo ========================================================
echo   Tomoe AI 环境初始化 (创建 .stackvenv-313 并安装依赖)
echo ========================================================
echo.

if exist ".stackvenv-313\Scripts\python.exe" (
    echo [1/3] 检测到已有 .stackvenv-313，跳过创建虚拟环境。
) else (
    echo [1/3] 正在查找 Python 3.13 并创建虚拟环境 .stackvenv-313 ...
    py -3.13 -m venv .stackvenv-313 2>nul
    if errorlevel 1 (
        python -m venv .stackvenv-313
    )
    if not exist ".stackvenv-313\Scripts\python.exe" (
        echo [ERROR] 未检测到 Python 3.13，请先安装 Python 3.13 (64位) 并勾选 Add to PATH！
        pause
        exit /b 1
    )
)

echo [2/3] 正在安装运行依赖 (requirements.txt) ...
".stackvenv-313\Scripts\python.exe" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
".stackvenv-313\Scripts\python.exe" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo [提示] 清华源安装出现异常，尝试切换官方 PyPI 源重试...
    ".stackvenv-313\Scripts\python.exe" -m pip install -r requirements.txt
)

echo [3/3] 正在初始化本地默认配置（不覆盖已有文件）...
if not exist "data" mkdir "data"
if not exist "oas_embedded\log" mkdir "oas_embedded\log"
if not exist "webui\llm_config.json" if exist "webui\llm_config.example.json" copy /y "webui\llm_config.example.json" "webui\llm_config.json" >nul
if not exist "oas_embedded\config\tomoe1.json" if exist "oas_embedded\config\template.json" copy /y "oas_embedded\config\template.json" "oas_embedded\config\tomoe1.json" >nul
if not exist "oas_embedded\config\deploy.yaml" if exist "oas_embedded\config\deploy.yaml.example" copy /y "oas_embedded\config\deploy.yaml.example" "oas_embedded\config\deploy.yaml" >nul

echo.
echo [完成] 环境初始化成功！
echo   1. 请先双击「配置模拟器.bat」绑定模拟器 ADB 端口
echo   2. 再双击「启动TomoeAI.bat」启动后台服务与 Web 控制台（独立桌面端 Tomoe Bot 可单独下载连接）
echo   3. 后续更新只需双击「一键更新.bat」即可 git pull 同步
echo.
pause
