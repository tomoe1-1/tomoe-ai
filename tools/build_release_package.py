"""Build a SOURCE-INCLUDED, standalone Windows x64 Release Package for Tomoe AI (without Bot).

Features:
1. FULL PYTHON SOURCE CODE in distributed package:
   - Ships clean `.py` source for `run_server.py`, `server/`, `vision/`, `standalone/`,
     `chess_pro/`, `trace/`, `tools/`, `e2e_policy/`, `webui/`, `oas_embedded/`.
   - Eliminates sourceless `.pyc` / `.pyd` pitfalls (such as GameUi `page_192` fallback).
   - Pure Tomoe AI backend engine (does NOT bundle `bot/` / `tomoe-bot.exe`; desktop UI
     is distributed independently via `https://github.com/tomoe1-1/tomoe-bot`).
2. Self-Contained Runtime & Models:
   - Bundles isolated Python 3.13 runtime + lean site-packages + VC++ runtime DLLs.
   - Includes PP-OCRv6_medium (ONNX), OpenCV, bundled ADB, core models, 58 active CfC
     checkpoints, S4 chess_pro templates, and pre-baked `models/oas_knowledge_bundle.json`.
   - Strictly redacts all API keys / dev paths and keeps contribution sync OPT-IN (`enabled: false`).
3. Hard Integrity & Runtime Smoke Gates:
   - Verifies zero `bot/` artifacts, zero leaked secrets, full `.py` source integrity,
     and runs an isolated subprocess check asserting all `PageRegistry` pages resolve
     with real names (`page_main`, `page_exploration`, `page_area_boss`, etc.) and 0
     broken `page_<lineno>` fallbacks.

Usage:
    python tools/build_release_package.py --version 1.0.9
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from tools.build_deploy_package import (
    _copy_app_and_models,
    _copy_python_runtime,
    _detect_python_base,
    _detect_site_packages,
    _sha256_file,
    _PRECOMPRESSED_EXTS,
)

TZ = timezone(timedelta(hours=8))

CODE_PACKAGES = (
    "server",
    "vision",
    "standalone",
    "chess_pro",
    "trace",
    "tools",
    "e2e_policy",
)


def _prune_dev_only_files(engine_dir: Path) -> dict:
    """Remove unit tests & packaging scripts from the release tree while keeping ALL production .py source."""
    removed = 0
    for pkg_name in CODE_PACKAGES:
        pkg_dir = engine_dir / pkg_name
        if not pkg_dir.is_dir():
            continue
        for p in list(pkg_dir.rglob("*.py")):
            if (
                p.name.startswith("test_")
                or p.name.endswith("_test.py")
                or p.name in ("build_deploy_package.py", "build_release_package.py")
            ):
                p.unlink(missing_ok=True)
                removed += 1
    # Remove any stray compiled artifacts outside runtime/
    for ext in ("*.pyc", "*.pyo", "*.pyd", "*.c", "*.exp", "*.lib", "*.obj"):
        for stray in engine_dir.rglob(ext):
            if "runtime" in stray.parts:
                continue
            stray.unlink(missing_ok=True)
    # Reset schedules.json runtime flags/dynamic_next_runs so fresh installs never carry dev-machine state
    sched_json = engine_dir / "server" / "schedules.json"
    if sched_json.is_file():
        try:
            sdata = json.loads(sched_json.read_text(encoding="utf-8-sig"))
            if isinstance(sdata, dict):
                sdata["enabled"] = False
                sdata["dynamic_next_runs"] = {}
                sched_json.write_text(json.dumps(sdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
    return {"pruned_dev_scripts": removed}


def _prebake_oas_knowledge(engine_dir: Path) -> dict:
    """Pre-bake OAS AST knowledge JSON while keeping ALL oas_embedded .py source intact."""
    from server.oas_knowledge import export_knowledge_bundle

    bundle = export_knowledge_bundle(engine_dir / "oas_embedded")
    bundle_path = engine_dir / "models" / "oas_knowledge_bundle.json"
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    return {
        "prebaked_tasks": len(bundle.get("task_knowledge") or {}),
        "prebaked_graph_nodes": len(bundle.get("page_graph") or {}),
        "oas_source_kept": True,
    }


def _record_baseline_and_version(
    engine_dir: Path,
    *,
    version: str,
    hub_url: str,
    update_manifest_url: str,
    upload_key: str,
    repo_display: str,
) -> dict:
    now_iso = datetime.now(TZ).replace(microsecond=0).isoformat()
    data_dir = engine_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    ver_info = {
        "version": version,
        "engine_version": version,
        "models_version": version,
        "channel": "stable",
        "built_at": now_iso,
        "updated_at": now_iso,
        "zero_source": False,
        "source_included": True,
        "bundle_kind": "tomoe-ai-only",
    }
    (data_dir / "installed_version.json").write_text(
        json.dumps(ver_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    channel_info = {
        "hub_url": hub_url.strip().rstrip("/"),
        "update_manifest_url": update_manifest_url.strip(),
        "upload_key": upload_key.strip(),
        "repo_display": repo_display.strip(),
    }
    (data_dir / "release_channel.json").write_text(
        json.dumps(channel_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    contrib_cfg = {
        "enabled": False,
        "share_training_data": True,
        "share_model_iterations": True,
        "auto_sync": True,
        "sync_interval_minutes": 30,
        "hub_url": hub_url.strip().rstrip("/"),
        "update_manifest_url": update_manifest_url.strip(),
        "upload_key": upload_key.strip(),
        "repo_display": repo_display.strip(),
        "consent_updated_at": None,
        "consent_source": "default_off",
    }
    (data_dir / "contribution_config.json").write_text(
        json.dumps(contrib_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    baseline: dict[str, str] = {}
    for sub in ("models", "experiments"):
        base = engine_dir / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".npz", ".pt", ".json"}:
                rel = p.relative_to(engine_dir).as_posix()
                if rel.startswith("models/ocr/"):
                    continue
                baseline[rel] = _sha256_file(p)
    (data_dir / "baseline_models_sha256.json").write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"baseline_models_hashed": len(baseline), "version": version}


def _write_launchers_and_docs(release_dir: Path, build_meta: dict) -> None:
    # 1. start.ps1 (applies pending updates -> starts control :22271 + chat :22300 -> optional browser)
    start_ps1 = r'''<#
.SYNOPSIS
  Tomoe AI 便携源码版统一启动器 (Windows 10/11 x64，纯后端引擎，不含 Bot)
#>
param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 22271,
    [int]$ChatPort = 22300,
    [switch]$Background,
    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"
$Root      = $PSScriptRoot
$PyConsole = Join-Path $Root "runtime\python\python.exe"
$PyHidden  = Join-Path $Root "runtime\python\pythonw.exe"
$ServerPy  = Join-Path $Root "run_server.py"
$ChatPy    = Join-Path $Root "webui\chat_server.py"
$HealthUrl = "http://${HostAddr}:${Port}/tomoe-ai/health"
$WebUrl    = "http://${HostAddr}:${Port}/"

# 0. Apply any pending updates staged before restart
$PendingDir = Join-Path $Root "data\pending_update"
if (Test-Path $PendingDir) {
    Write-Host "[UPDATE] 检测到待完成的更新文件，正在安全切换..." -ForegroundColor Cyan
    Get-ChildItem -Path $PendingDir -Recurse -File | Where-Object { $_.Name -ne "_pending_meta.json" } | ForEach-Object {
        $rel = $_.FullName.Substring($PendingDir.Length).TrimStart('\','/')
        if ($rel -match '^engine[\\/]') { $rel = $rel -replace '^engine[\\/]', '' }
        $dst = Join-Path $Root $rel
        $dstParent = Split-Path -Parent $dst
        if (-not (Test-Path $dstParent)) { New-Item -ItemType Directory -Path $dstParent -Force | Out-Null }
        Copy-Item -Path $_.FullName -Destination $dst -Force
    }
    Remove-Item -Path $PendingDir -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "[UPDATE] 更新切换完成！" -ForegroundColor Green
}

if (-not (Test-Path $PyConsole)) {
    Write-Host "[ERROR] 未找到内置 Python 运行时: $PyConsole" -ForegroundColor Red
    exit 1
}

# Isolate from target PC's system Python
$env:PYTHONHOME = ""
$env:PYTHONPATH = ""
$env:PYTHONUTF8 = "1"
$env:TOMOE_PORT = "$Port"
$env:TOMOE_AI_HOME = $Root

$exe = if (Test-Path $PyHidden) { $PyHidden } else { $PyConsole }

# 1. Start Tomoe AI Control & Vision Engine (:22271) if not already healthy
$engineUp = $false
try {
    $h = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
    if ($h.status -eq "ok") { $engineUp = $true }
} catch {}

if (-not $engineUp) {
    Start-Process -FilePath $exe `
        -ArgumentList @("-B", $ServerPy, "--host", $HostAddr, "--port", "$Port") `
        -WorkingDirectory $Root `
        -WindowStyle Hidden
    Write-Host "正在启动 Tomoe AI 引擎 (PP-OCRv6 + OpenCV)，首次预热约需 3~8 秒..." -ForegroundColor Cyan
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 1
        try {
            $h = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
            if ($h.status -eq "ok") {
                $engineUp = $true
                Write-Host ""
                Write-Host "[OK] 引擎就绪: $($h.ocr_version) | OpenCV $($h.opencv_version) | $WebUrl" -ForegroundColor Green
                break
            }
        } catch {
            Write-Host -NoNewline "."
        }
    }
}

if (-not $engineUp) {
    Write-Host ""
    Write-Host "[ERROR] 引擎启动超时，请查看日志: $(Join-Path $Root 'models\server.log')" -ForegroundColor Red
    exit 1
}

# 2. Start optional local Chat Gateway (:22300) for Web/Tomoe Bot connections
if (Test-Path $ChatPy) {
    $chatUp = $false
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:${ChatPort}/health" -TimeoutSec 1
        $chatUp = $true
    } catch {}
    if (-not $chatUp) {
        Start-Process -FilePath $exe `
            -ArgumentList @("-B", $ChatPy) `
            -WorkingDirectory $Root `
            -WindowStyle Hidden
    }
}

if ($OpenBrowser -and -not $Background) {
    Start-Process $WebUrl
}
'''
    (release_dir / "start.ps1").write_text(start_ps1, encoding="utf-8-sig")

    # 2. stop.ps1
    stop_ps1 = r'''$Root = $PSScriptRoot
$Escaped = [Regex]::Escape($Root)
$procs = Get-CimInstance Win32_Process |
    Where-Object {
        ($_.Name -in @("python.exe", "pythonw.exe")) -and (
            ($_.CommandLine -and $_.CommandLine -match $Escaped) -or
            ($_.ExecutablePath -and $_.ExecutablePath -match $Escaped)
        )
    }

if (-not $procs) {
    Write-Host "[INFO] 当前目录没有正在运行的 Tomoe AI 进程。" -ForegroundColor Yellow
    exit 0
}

foreach ($p in $procs) {
    try {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
        Write-Host "[OK] 已停止 PID=$($p.ProcessId) ($($p.Name))" -ForegroundColor Green
    } catch {
        Write-Host "[WARN] 停止 PID=$($p.ProcessId) 失败: $_" -ForegroundColor Yellow
    }
}
'''
    (release_dir / "stop.ps1").write_text(stop_ps1, encoding="utf-8-sig")

    # 3. 启动TomoeAI.bat
    (release_dir / "启动TomoeAI.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 引擎启动器\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if \"%TOMOE_PORT%\"==\"\" set TOMOE_PORT=22271\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0start.ps1\" -Port %TOMOE_PORT% -OpenBrowser\r\n"
        "if errorlevel 1 (\r\n"
        "    echo.\r\n"
        "    echo 启动失败，请查看 models\\server.log 后按任意键退出...\r\n"
        "    pause >nul\r\n"
        "    exit /b 1\r\n"
        ")\r\n"
        "echo.\r\n"
        "echo Tomoe AI 服务已在后台就绪（控制端 :%TOMOE_PORT%，对话网关 :22300）。按任意键关闭此窗口...\r\n"
        "pause >nul\r\n",
        encoding="utf-8",
    )

    # 4. 后台启动TomoeAI.bat
    (release_dir / "后台启动TomoeAI.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if \"%TOMOE_PORT%\"==\"\" set TOMOE_PORT=22271\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0start.ps1\" -Port %TOMOE_PORT% -Background\r\n",
        encoding="utf-8",
    )

    # 5. 配置模拟器.bat
    (release_dir / "配置模拟器.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 模拟器连接向导\r\n"
        "cd /d \"%~dp0\"\r\n"
        "\"%~dp0runtime\\python\\python.exe\" -B \"%~dp0tools\\configure_emulator.py\"\r\n"
        "echo.\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 6. 检查更新.bat
    (release_dir / "检查更新.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 检查并拉取最新更新\r\n"
        "cd /d \"%~dp0\"\r\n"
        "\"%~dp0runtime\\python\\python.exe\" -B -c \""
        "from server import contribution_sync as cs; "
        "r = cs.check_for_updates(); "
        "print('当前版本:', r.get('installed',{}).get('version'), '| 检查结果:', r.get('has_update')); "
        "lat = r.get('latest') or {}; "
        "print('远端版本:', lat.get('version'), '| 说明:', lat.get('notes') or r.get('message') or r.get('error')); "
        "ans = input('是否立即下载并应用更新？(y/N): ').strip().lower() if r.get('has_update') else 'n'; "
        "print(cs.apply_update(confirm=True)) if ans == 'y' else None\"\r\n"
        "echo.\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 7. 查看状态.bat
    (release_dir / "查看状态.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 运行状态\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if \"%TOMOE_PORT%\"==\"\" set TOMOE_PORT=22271\r\n"
        "echo ================= Tomoe AI 服务状态 =================\r\n"
        "\"%~dp0runtime\\python\\python.exe\" -B -c \""
        "import urllib.request, json; "
        "h=json.loads(urllib.request.urlopen('http://127.0.0.1:%TOMOE_PORT%/tomoe-ai/health', timeout=3).read()); "
        "o=json.loads(urllib.request.urlopen('http://127.0.0.1:%TOMOE_PORT%/tomoe-ai/ocr/health', timeout=5).read()); "
        "c=json.loads(urllib.request.urlopen('http://127.0.0.1:%TOMOE_PORT%/tomoe-ai/contribution/config', timeout=5).read()); "
        "print('服务状态 :', h.get('status'), '| 版本:', (c.get('installed_version') or {}).get('version')); "
        "print('OCR 引擎 :', o.get('ocr_version'), '| 字典:', o.get('dict_size'), '| 预热:', (o.get('stats') or {}).get('warmed_up')); "
        "print('OpenCV   :', o.get('opencv_version')); "
        "print('协同贡献 :', '已勾选开启' if (c.get('config') or {}).get('enabled') else '默认关闭（未勾选）')\"\r\n"
        "if errorlevel 1 echo [未运行] 未能连接到 http://127.0.0.1:%TOMOE_PORT%/tomoe-ai/health\r\n"
        "echo.\r\n"
        "echo ================= ADB 模拟器设备 =================\r\n"
        "\"%~dp0standalone\\bin\\adb.exe\" devices\r\n"
        "echo.\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 8. 停止全部服务.bat
    (release_dir / "停止全部服务.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title 停止 Tomoe AI 服务\r\n"
        "cd /d \"%~dp0\"\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0stop.ps1\"\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 9. 安装可选PyTorch_CPU.bat
    (release_dir / "安装可选PyTorch_CPU.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title 安装可选 PyTorch (CPU 版)\r\n"
        "cd /d \"%~dp0\"\r\n"
        "echo 主服务、PP-OCRv6、OpenCV、Web 控制台、百鬼棋局均不需要 PyTorch 即可使用。\r\n"
        "echo 仅当你需要启用 58 个 CfC (.pt) 策略模型或 page_server 分类器时才需要安装（约 220 MB）。\r\n"
        "pause\r\n"
        "\"%~dp0runtime\\python\\python.exe\" -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 10. 部署说明.md
    readme = f"""# Tomoe AI 绿色源码发行包（Windows x64 · v{build_meta['version']}）

> 构建时间：`{build_meta['built_at']}`
> 视觉引擎：**PP-OCRv6_medium (ONNX)** + **OpenCV {build_meta['opencv_version']}**
> 发行形态：**完整 Python 源码 + 隔离 Python {build_meta['python_version']} 运行时**（纯 Tomoe AI 后端引擎，不含 Bot 桌面端）

---

## 一、三步开箱即用

1. **解压到任意目录**（例如 `D:\\TomoeAI\\`），无需安装 Python，开箱即用。
2. **首次连接模拟器**：启动模拟器（设为 **1280×720 横屏、开启 ADB 调试**），双击 **`配置模拟器.bat`** 自动探测并保存端口。
3. **启动服务**：直接双击 **`启动TomoeAI.bat`**（或静默版 **`后台启动TomoeAI.bat`**），自动在后台预热视觉与控制引擎（`:22271`）及对话网关（`:22300`），并打开 Web 控制台 `http://127.0.0.1:22271/`。

> 如需配合独立桌面客户端 **Tomoe Bot** 使用，请前往独立仓库 [tomoe-bot Releases](https://github.com/tomoe1-1/tomoe-bot/releases/latest) 下载；在 Tomoe Bot 设置中将 **Tomoe AI 目录** 指向本解压目录即可直接拉起与连接。

---

## 二、协同进化（数据/模型贡献）与拉取官方更新

在 Web 控制台 `http://127.0.0.1:22271/`（或独立版 Tomoe Bot →「自动学习」→「协同进化 · 更新」）中：

1. **自主勾选贡献训练数据与本地模型迭代（默认关闭）**：
   - 默认**不勾选**，绝不私自上传任何数据。
   - 用户主动勾选后，仅上传脱敏操作轨迹与本地训练改进的模型权重（绝不上传账号、密码、API 密钥、本机绝对路径或未脱敏截图）。
2. **一键拉取官方最新源码与模型迭代**：
   - 双击根目录 **`检查更新.bat`**（或在界面点击「检查最新更新 → 拉取并应用更新」）；
   - 自动校验 SHA256、自动备份旧版本（支持一键回滚），且**绝不覆盖你的模拟器端口、大模型密钥与勾选设置**。

---

## 三、快捷脚本速查

| 脚本 | 用途 |
| --- | --- |
| `启动TomoeAI.bat` | 一键启动控制/视觉引擎（`:22271`）与对话网关（`:22300`）并打开 Web 控制台 |
| `后台启动TomoeAI.bat` | 使用 `pythonw.exe` 静默后台启动（适合配合独立版 Tomoe Bot 使用） |
| `配置模拟器.bat` | 自动检测 MuMu / 雷电 / 蓝叠 ADB 端口并测试 1280×720 截屏 |
| `检查更新.bat` | 检查并拉取官方最新源码与模型迭代更新 |
| `查看状态.bat` | 查看引擎版本、PP-OCRv6 / OpenCV 状态、协同开关与 ADB 设备 |
| `停止全部服务.bat` | 仅停止本目录启动的 Tomoe AI 进程 |
| `安装可选PyTorch_CPU.bat` | （可选）为内置环境安装 PyTorch CPU 版以运行 `.pt` CfC 权重 |
"""
    (release_dir / "部署说明.md").write_text(readme, encoding="utf-8")


def _assert_source_release_integrity(release_dir: Path) -> dict:
    """Hard integrity & safety gate for the source-included Tomoe-AI-only release."""
    # 1. Confirm ZERO bundled bot artifacts
    if (release_dir / "bot").exists() or any(release_dir.rglob("tomoe-bot.exe")):
        raise AssertionError("INTEGRITY GATE FAILED! Bundled bot/ or tomoe-bot.exe must NOT be present.")

    # 2. Confirm zero stray .pyd/.pyc outside runtime/
    py_count = 0
    stray_compiled: list[str] = []
    for p in release_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(release_dir)
        if rel.parts and rel.parts[0] == "runtime":
            continue
        ext = p.suffix.lower()
        if ext == ".py":
            py_count += 1
        elif ext in {".pyd", ".pyc", ".pyo"}:
            stray_compiled.append(rel.as_posix())
    if stray_compiled:
        raise AssertionError(f"INTEGRITY GATE FAILED! Unexpected compiled artifacts: {stray_compiled[:10]}")

    # 3. Verify default opt-out consent & redacted secrets
    cfg = json.loads((release_dir / "data" / "contribution_config.json").read_text(encoding="utf-8"))
    assert cfg.get("enabled") is False, "contribution_config.json MUST default to enabled=False!"
    llm = json.loads((release_dir / "webui" / "llm_config.json").read_text(encoding="utf-8"))
    assert llm.get("api_key") == "" and llm.get("ofm_settings_path") == "", "Leaked LLM secrets!"

    # 4. Verify critical source files exist
    required_files = (
        release_dir / "run_server.py",
        release_dir / "webui" / "chat_server.py",
        release_dir / "server" / "app.py",
        release_dir / "trace" / "live.py",
        release_dir / "e2e_policy" / "runtime.py",
        release_dir / "oas_embedded" / "script.py",
        release_dir / "oas_embedded" / "module" / "config" / "config.py",
        release_dir / "oas_embedded" / "module" / "config" / "config_model.py",
        release_dir / "oas_embedded" / "module" / "config" / "argument" / "args.json",
        release_dir / "oas_embedded" / "module" / "config" / "i18n" / "zh-CN.json",
        release_dir / "oas_embedded" / "tasks" / "GameUi" / "common.py",
        release_dir / "oas_embedded" / "tasks" / "GameUi" / "default_pages.py",
        release_dir / "oas_embedded" / "tasks" / "AreaBoss" / "script_task.py",
    )
    missing = [str(p.relative_to(release_dir)) for p in required_files if not p.is_file()]
    if missing:
        raise AssertionError(f"INTEGRITY GATE FAILED! Missing critical source files: {missing}")

    return {
        "source_py_files": py_count,
        "stray_compiled": 0,
        "bot_bundled": False,
        "default_contrib_opt_in": False,
        "secrets_redacted": True,
        "oas_source_present": True,
    }


def _verify_release_runtime(release_dir: Path) -> dict:
    """Isolated smoke test using the bundled Python runtime inside release_dir.

    Verifies:
    - server.app, LiveRunner, HybridTeacherPolicy, e2e_policy import cleanly
    - oas_embedded Config("tomoe1") & task loading work
    - ALL registered GameUi pages resolve to real names (ZERO broken `page_<lineno>` keys!)
    """
    py_exe = release_dir / "runtime" / "python" / "python.exe"
    oas_dir = release_dir / "oas_embedded"
    env = dict(os.environ)
    env["PYTHONHOME"] = ""
    env["PYTHONPATH"] = ""
    env["PYTHONUTF8"] = "1"
    env["TOMOE_OAS_DIR"] = str(oas_dir)
    smoke_code = r'''
import json, os, sys
from pathlib import Path

engine = Path(sys.argv[1]).resolve()
oas = engine / "oas_embedded"
os.chdir(oas)
sys.path.insert(0, str(engine))
sys.path.insert(1, str(oas))

from script import Script
from module.config.config import Config
from module.base.utils import load_module
from tasks.GameUi import page as game_page
from tasks.GameUi.registry import PageRegistry
from trace.live import LiveRunner
from server.operation_skills import catalog
from server.oas_knowledge import load_page_graph, extract_task_knowledge
from server.teacher_student import HybridTeacherPolicy
import server.app as server_app
import webui.chat_server as chat_server
import e2e_policy.recorder

assert server_app.app is not None
assert chat_server.app is not None
assert HybridTeacherPolicy is not None

cfg = Config("template")
assert cfg.config_name == "template"

# Hard regression check: NO broken page_<lineno> keys!
PageRegistry.load_all_pages()
all_keys = sorted(p.key for p in PageRegistry.all())
bad_keys = [k for k in all_keys if k.startswith("page_") and k[5:].isdigit()]
assert not bad_keys, f"Broken page_<lineno> keys found: {bad_keys[:15]}"
assert game_page.page_main.key == "page_main", game_page.page_main.key
assert game_page.page_exploration.key == "page_exploration", game_page.page_exploration.key
assert game_page.page_area_boss.key == "page_area_boss", game_page.page_area_boss.key
assert game_page.page_battle.key == "page_battle", game_page.page_battle.key
assert game_page.page_login.key == "page_login", game_page.page_login.key

m1 = load_module("smoke_areaboss", str(oas / "tasks" / "AreaBoss" / "script_task.py"))
assert hasattr(m1, "ScriptTask")

lr = LiveRunner("AreaBoss", oas, "template")
m2 = lr._load_task_module()
assert hasattr(m2, "ScriptTask")

graph = load_page_graph(str(oas))
assert len(graph) >= 20, f"page_graph too small: {len(graph)}"
kn = extract_task_knowledge("AreaBoss", oas)
assert kn.get("ordered_actions"), "AreaBoss knowledge missing"
cat = catalog(oas)
assert len(cat.get("assets") or {}) == 4, f"operation_skills catalog assets mismatch: {cat.get('assets')}"

print(json.dumps({
    "ok": True,
    "config_serial": str(cfg.script.device.serial),
    "registered_pages": len(all_keys),
    "broken_page_keys": len(bad_keys),
    "page_main_key": game_page.page_main.key,
    "graph_nodes": len(graph),
    "catalog_assets": len(cat["assets"]),
}, ensure_ascii=False))
'''
    res = subprocess.run(
        [str(py_exe), "-B", "-c", smoke_code, str(release_dir)],
        cwd=str(release_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"RELEASE RUNTIME SMOKE TEST FAILED (rc={res.returncode})!\n"
            f"STDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )
    last_line = [ln for ln in res.stdout.splitlines() if ln.strip()][-1]
    return json.loads(last_line)


def _zip_release(release_dir: Path, zip_path: Path) -> tuple[int, int]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    root_name = release_dir.name
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        for p in sorted(release_dir.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(release_dir).parts
            if "__pycache__" in rel_parts:
                continue
            arcname = f"{root_name}/{p.relative_to(release_dir).as_posix()}"
            ctype = zipfile.ZIP_STORED if p.suffix.lower() in _PRECOMPRESSED_EXTS else zipfile.ZIP_DEFLATED
            zf.write(p, arcname, compress_type=ctype)
            count += 1
    return count, zip_path.stat().st_size


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Build Source-Included Tomoe AI Windows Release Package (no Bot)")
    ap.add_argument("--version", default="1.0.9")
    ap.add_argument("--hub-url", default="https://tomoe-ai-hub.tomoe-ai.workers.dev", help="Default Owner Hub URL for opt-in sync & pull-updates")
    ap.add_argument(
        "--update-manifest-url",
        default="https://github.com/tomoe1-1/tomoe-ai/releases/latest/download/latest.json",
        help="Default GitHub Releases latest.json URL for one-click pull updates",
    )
    ap.add_argument("--upload-key", default="", help="Optional shared upload key")
    ap.add_argument("--repo-display", default="tomoe1-1/tomoe-ai", help="Display name of Owner repository")
    ap.add_argument("--out-dir", type=Path, default=WORKSPACE / "dist" / "TomoeAI-Release-win64")
    ap.add_argument("--zip-path", type=Path, default=WORKSPACE / "dist" / "TomoeAI-Release-win64.zip")
    ap.add_argument("--skip-zip", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    py_base = _detect_python_base(None)
    venv_sp = _detect_site_packages(None)

    import cv2
    import onnxruntime as ort

    release_dir = args.out_dir.resolve()
    if release_dir.exists():
        print(f"[1/6] Cleaning previous release dir: {release_dir}")
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)

    print("[2/6] Bundling isolated Python 3.13 runtime + lean site-packages ...")
    rt_stats = _copy_python_runtime(py_base, venv_sp, release_dir)
    print(f"      runtime/python: {rt_stats['files']} files, {rt_stats['size_mb']:.1f} MB")

    print("[3/6] Copying Tomoe AI full Python source, assets, models & active CfC checkpoints ...")
    app_stats = _copy_app_and_models(release_dir)
    prune_stats = _prune_dev_only_files(release_dir)
    oas_stats = _prebake_oas_knowledge(release_dir)
    print(f"      oas_embedded: {oas_stats} | pruned: {prune_stats}")

    ver_stats = _record_baseline_and_version(
        release_dir,
        version=args.version,
        hub_url=args.hub_url,
        update_manifest_url=args.update_manifest_url,
        upload_key=args.upload_key,
        repo_display=args.repo_display,
    )

    build_meta = {
        "package": "TomoeAI-Release-win64",
        "version": args.version,
        "built_at": datetime.now(TZ).replace(microsecond=0).isoformat(),
        "zero_source": False,
        "source_included": True,
        "bundle_kind": "tomoe-ai-only",
        "python_version": sys.version.split()[0],
        "opencv_version": cv2.__version__,
        "onnxruntime_version": ort.__version__,
        "default_ocr": "PP-OCRv6_medium",
        "uses_oas_22268": False,
        "runtime": rt_stats,
        "oas_prebaked": oas_stats,
        "baseline": ver_stats,
        "components": app_stats,
    }

    print("[4/6] Writing launchers, docs & enforcing SOURCE INTEGRITY + RUNTIME gates ...")
    _write_launchers_and_docs(release_dir, build_meta)
    gate_stats = _assert_source_release_integrity(release_dir)
    build_meta["integrity_gate"] = gate_stats
    print(f"      INTEGRITY GATE PASSED: {gate_stats}")
    smoke_stats = _verify_release_runtime(release_dir)
    build_meta["runtime_smoke_gate"] = smoke_stats
    print(f"      RUNTIME SMOKE GATE PASSED: {smoke_stats}")

    total_files = 0
    total_bytes = 0
    for p in release_dir.rglob("*"):
        if p.is_file():
            total_files += 1
            total_bytes += p.stat().st_size
    build_meta["total_unpacked_files"] = total_files
    build_meta["total_unpacked_mb"] = round(total_bytes / (1024 * 1024), 2)
    (release_dir / "release_manifest.json").write_text(
        json.dumps(build_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if not args.skip_zip:
        print(f"[5/6] Creating final compressed release archive: {args.zip_path} ...")
        z_files, z_bytes = _zip_release(release_dir, args.zip_path)
        z_sha = _sha256_file(args.zip_path)
        (args.zip_path.parent / "TomoeAI-Release-win64.sha256.txt").write_text(
            f"{z_sha}  {args.zip_path.name}\n", encoding="utf-8"
        )
        print(f"      archive: {z_files} files, {z_bytes / (1024 * 1024):.1f} MB, sha256={z_sha}")
    else:
        print("[5/6] Skipped zip (--skip-zip).")

    print(f"[6/6] SOURCE-INCLUDED TOMOE-AI RELEASE READY in {time.monotonic() - t0:.1f}s -> {release_dir} "
          f"({build_meta['total_unpacked_mb']:.1f} MB, {total_files} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
