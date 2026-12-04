"""Build a ZERO-SOURCE unified Windows x64 Release Package for Tomoe AI + Tomoe Bot.

Features:
1. ZERO SOURCE CODE in distributed package:
   - Compiles proprietary Tomoe AI modules (server/, vision/, standalone/,
     chess_pro/, trace/, tools/, run_server, chat_server) to native x64
     Windows `.pyd` binaries via Cython + MSVC 2022 (`cl.exe`).
   - Automatically falls back to stripped `-OO` sourceless `.pyc` only for any
     individual file that cannot be cythonized (and deletes ALL `.py` / `.c`).
   - Pre-bakes OAS AST knowledge into `engine/models/oas_knowledge_bundle.json`,
     compiles `oas_embedded/` to `-OO` `.pyc` and deletes all `.py` files.
   - Bundles compiled Flutter Windows Release `bot/tomoe-bot.exe` (zero `.dart`).
   - Never touches frozen `F:\\tomoe-ai\\trace\\live.py` (compiles from temp copy).
2. Opt-in Contribution & Two-Way Pull-Update Ready:
   - Ships `contribution_config.json` with `enabled: false` (strict opt-in).
   - Ships `installed_version.json`, `release_channel.json` (with optional
     `--hub-url`), and `baseline_models_sha256.json` so only newly trained local
     iterations are uploaded when the user opts in.
   - Launcher `start_all.ps1` automatically applies staged binary updates from
     `engine/data/pending_update/` before starting services.

Usage:
    python tools/build_release_package.py --version 1.0.0 [--hub-url https://...]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tempfile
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

# Packages whose Python modules will be compiled to native MSVC `.pyd` binaries
CYTHON_PACKAGES = (
    "server",
    "vision",
    "standalone",
    "chess_pro",
    "trace",
    "tools",
)

# Standalone scripts launched directly by filename (`python.exe <script>.pyc`):
# Their logic is compiled to `<impl_mod>.cp313-win_amd64.pyd`, and a 3-line
# `.pyc` launcher invokes it so zero `.py` source remains.
ENTRY_SCRIPT_SHIMS = {
    "run_server.py": "_tomoe_server_main",
    "webui/chat_server.py": "webui._tomoe_chat_main",
    "tools/model_run_worker.py": "tools._model_run_worker_impl",
    "tools/native_run_worker.py": "tools._native_run_worker_impl",
    "tools/skill_worker.py": "tools._skill_worker_impl",
    "tools/configure_emulator.py": "tools._configure_emulator_impl",
    "tools/cfc_play_tomoe1.py": "tools._cfc_play_tomoe1_impl",
    "tools/watchdog.py": "tools._watchdog_impl",
    "tools/gate.py": "tools._gate_impl",
    "tools/run_task.py": "tools._run_task_impl",
    "tools/tomoe_ocr_rpc_server.py": "tools._tomoe_ocr_rpc_impl",
    "tools/chess_live_driver.py": "tools._chess_live_driver_impl",
    "tools/teacher_distill_oas.py": "tools._teacher_distill_oas_impl",
    "tools/liquid_experiment.py": "tools._liquid_experiment_impl",
}

# Skip compiling unit test files into the release package at all
SKIP_RELEASE_PATTERNS = (
    "test_",
    "_test.py",
    "build_deploy_package.py",
    "build_release_package.py",
)


def _compile_sourceless_pyc(src_py: Path, dst_pyc: Path, dfile: str = "<tomoe>") -> None:
    dst_pyc.parent.mkdir(parents=True, exist_ok=True)
    py_compile.compile(
        str(src_py),
        cfile=str(dst_pyc),
        dfile=dfile,
        doraise=True,
        optimize=2,
    )


def _write_pyc_shim(dst_pyc: Path, module_name: str, call_expr: str = "main()") -> None:
    """Create a tiny compiled .pyc entry script that invokes and re-exports a native .pyd module."""
    code = (
        "import sys\n"
        f"import {module_name} as _m\n"
        "globals().update({k: v for k, v in vars(_m).items() if not (k.startswith('__') and k.endswith('__'))})\n"
        "if __name__ == '__main__':\n"
        f"    _rc = _m.{call_expr}\n"
        "    if isinstance(_rc, int):\n"
        "        raise SystemExit(_rc)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_py = Path(tf.name)
    try:
        _compile_sourceless_pyc(tmp_py, dst_pyc, dfile="<entry>")
    finally:
        tmp_py.unlink(missing_ok=True)


def _compile_cython_tree(engine_dir: Path, workers: int = 8) -> dict:
    """Compile all proprietary Python modules in `engine_dir` to native .pyd DLLs
    using Cython + MSVC 2022, falling back cleanly to -OO .pyc if any edge file fails."""
    # First remove test files & packaging scripts from release engine
    for pkg_name in CYTHON_PACKAGES:
        pkg_dir = engine_dir / pkg_name
        if not pkg_dir.is_dir():
            continue
        for p in list(pkg_dir.rglob("*.py")):
            if p.name.startswith("test_") or p.name.endswith("_test.py") or p.name in (
                "build_deploy_package.py",
                "build_release_package.py",
            ):
                p.unlink()

    # Prepare entry script shims: move original `.py` to `<impl>.py` before cythonizing
    shim_targets: list[tuple[Path, str, Path]] = []
    for rel_py, impl_mod in ENTRY_SCRIPT_SHIMS.items():
        src = engine_dir / Path(rel_py)
        if not src.is_file():
            continue
        parts = impl_mod.split(".")
        impl_py = engine_dir.joinpath(*parts).with_suffix(".py")
        shutil.move(str(src), str(impl_py))
        shim_targets.append((src.with_suffix(".pyc"), impl_mod, impl_py))

    # Ensure webui is importable as a package if webui._tomoe_chat_main exists
    webui_dir = engine_dir / "webui"
    if webui_dir.is_dir() and not (webui_dir / "__init__.py").exists():
        (webui_dir / "__init__.py").write_text("", encoding="utf-8")

    # Collect all `.py` files to compile into `.pyd`
    to_compile: list[tuple[str, Path]] = []
    init_files: list[Path] = []

    top_impl = engine_dir / "_tomoe_server_main.py"
    if top_impl.is_file():
        to_compile.append(("_tomoe_server_main", top_impl))

    for pkg_name in (*CYTHON_PACKAGES, "webui"):
        pkg_dir = engine_dir / pkg_name
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(engine_dir)
            if py_file.name == "__init__.py":
                init_files.append(py_file)
                continue
            mod_name = ".".join(rel.with_suffix("").parts)
            to_compile.append((mod_name, py_file))

    build_tmp = Path(tempfile.mkdtemp(prefix="tomoe_cybuild_"))
    print(f"      Cython+MSVC compiling {len(to_compile)} proprietary modules (workers={workers}) ...")

    # Build a helper script executed per batch/module via setuptools+Cython
    # Running a single setup.py with parallel build_ext is MUCH faster & shares MSVC env!
    setup_script = build_tmp / "_build_all_pyd.py"
    manifest_in = build_tmp / "_modules.json"
    manifest_in.write_text(
        json.dumps([{"name": m, "path": str(p)} for m, p in to_compile], ensure_ascii=False),
        encoding="utf-8",
    )

    # First cythonize every module individually so one syntax quirk never aborts the whole batch
    from Cython.Build import cythonize
    from setuptools import Extension

    cy_directives = {
        "language_level": "3",
        "binding": True,
        "always_allow_keywords": True,
        "annotation_typing": False,
        "embedsignature": False,
        "emit_code_comments": False,
    }

    c_ready: list[tuple[str, Path, Path]] = []
    cython_failed: list[tuple[str, Path, str]] = []
    c_out_dir = build_tmp / "c_src"
    c_out_dir.mkdir(parents=True, exist_ok=True)

    for mod_name, py_path in to_compile:
        try:
            exts = cythonize(
                [Extension(mod_name, [str(py_path)])],
                build_dir=str(c_out_dir),
                compiler_directives=cy_directives,
                quiet=True,
                force=True,
            )
            c_file = Path(exts[0].sources[0])
            if c_file.is_file():
                c_ready.append((mod_name, py_path, c_file))
            else:
                cython_failed.append((mod_name, py_path, "no_c_output"))
        except Exception as exc:
            cython_failed.append((mod_name, py_path, f"cythonize: {type(exc).__name__}: {str(exc)[:140]}"))

    print(f"      Cythonized: {len(c_ready)}/{len(to_compile)} -> compiling C to x64 .pyd via MSVC 2022 ...")

    # Compile all generated C files in parallel via setuptools build_ext --inplace --parallel
    setup_code = f'''
import json, os, sys
from pathlib import Path
from setuptools import setup, Extension

items = json.loads(Path(r"{build_tmp / '_c_ready.json'}").read_text(encoding="utf-8"))
exts = [
    Extension(
        it["name"],
        [it["c_file"]],
        extra_compile_args=["/O2", "/GL-", "/W1"],
    )
    for it in items
]
setup(
    name="tomoe_native_release",
    ext_modules=exts,
)
'''
    (build_tmp / "_c_ready.json").write_text(
        json.dumps([{"name": m, "c_file": str(cf)} for m, _, cf in c_ready], ensure_ascii=False),
        encoding="utf-8",
    )
    setup_script.write_text(setup_code, encoding="utf-8")

    # Run batch parallel MSVC build
    build_lib = build_tmp / "build_lib"
    build_temp = build_tmp / "build_temp"
    cmd = [
        sys.executable,
        str(setup_script),
        "build_ext",
        "--inplace",
        f"--build-lib={build_lib}",
        f"--build-temp={build_temp}",
        f"--parallel={workers}",
    ]
    res = subprocess.run(cmd, cwd=str(engine_dir), capture_output=True, text=True, encoding="utf-8", errors="replace")

    pyd_ok: list[tuple[str, Path]] = []
    msvc_failed: list[tuple[str, Path, str]] = []

    if res.returncode == 0:
        for mod_name, py_path, _ in c_ready:
            pyds = list(py_path.parent.glob(f"{py_path.stem}.cp*-win_amd64.pyd"))
            if pyds:
                pyd_ok.append((mod_name, py_path))
            else:
                msvc_failed.append((mod_name, py_path, "pyd_not_found_after_batch"))
    else:
        # If one C file broke the batch, isolate by compiling each individually in parallel
        print("      [WARN] Batch MSVC had an error; isolating per-module in parallel ...")

        def _compile_one(item: tuple[str, Path, Path]) -> tuple[str, Path, bool, str]:
            m, pyp, cf = item
            sub_dir = build_tmp / "iso" / m.replace(".", "_")
            sub_dir.mkdir(parents=True, exist_ok=True)
            s_py = sub_dir / "setup.py"
            s_py.write_text(
                "from setuptools import setup, Extension\n"
                f"setup(name='m', ext_modules=[Extension({m!r}, [{str(cf)!r}], extra_compile_args=['/O2', '/W1'])])\n",
                encoding="utf-8",
            )
            r = subprocess.run(
                [sys.executable, str(s_py), "build_ext", "--inplace", f"--build-temp={sub_dir / 't'}"],
                cwd=str(engine_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            pyds = list(pyp.parent.glob(f"{pyp.stem}.cp*-win_amd64.pyd"))
            if r.returncode == 0 and pyds:
                return (m, pyp, True, "")
            return (m, pyp, False, (r.stderr or r.stdout)[-200:])

        with ThreadPoolExecutor(max_workers=min(workers, 6)) as pool:
            futs = [pool.submit(_compile_one, it) for it in c_ready]
            for f in as_completed(futs):
                m, pyp, ok, err = f.result()
                if ok:
                    pyd_ok.append((m, pyp))
                else:
                    msvc_failed.append((m, pyp, err))

    # Delete original `.py` for every `.pyd`-compiled module; fallback to -OO `.pyc` for any failed ones
    pyc_fallbacks: list[str] = []
    for _, py_path in pyd_ok:
        py_path.unlink(missing_ok=True)

    for mod_name, py_path, reason in cython_failed + msvc_failed:
        _compile_sourceless_pyc(py_path, py_path.with_suffix(".pyc"), dfile="<tomoe>")
        py_path.unlink(missing_ok=True)
        pyc_fallbacks.append(f"{mod_name} ({reason[:60]})")

    # Compile `__init__.py` files to sourceless `-OO` `.pyc` and remove `.py`
    for init_py in init_files:
        _compile_sourceless_pyc(init_py, init_py.with_suffix(".pyc"), dfile="<pkg>")
        init_py.unlink(missing_ok=True)

    # Write thin `.pyc` entry launchers for entry-point scripts
    for dst_pyc, impl_mod, _ in shim_targets:
        if impl_mod.endswith("_tomoe_chat_main"):
            code = (
                "import uvicorn\n"
                f"import {impl_mod} as _m\n"
                "if __name__ == '__main__':\n"
                "    uvicorn.run(_m.app, host='127.0.0.1', port=_m.PORT, log_level='info')\n"
            )
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(code)
                tmp_py = Path(tf.name)
            try:
                _compile_sourceless_pyc(tmp_py, dst_pyc, dfile="<entry>")
            finally:
                tmp_py.unlink(missing_ok=True)
        elif impl_mod.endswith(("_gate_impl", "_run_task_impl", "_chess_live_driver_impl")):
            _write_pyc_shim(dst_pyc, impl_mod, call_expr="main(sys.argv[1:])")
        else:
            _write_pyc_shim(dst_pyc, impl_mod, call_expr="main()")

    # Remove any stray `.c` / `.exp` / `.lib` / `.def` build artifacts inside engine_dir
    for ext in ("*.c", "*.exp", "*.lib", "*.obj"):
        for stray in engine_dir.rglob(ext):
            if "runtime" in stray.parts:
                continue
            stray.unlink(missing_ok=True)
    shutil.rmtree(build_tmp, ignore_errors=True)

    return {
        "pyd_compiled": len(pyd_ok),
        "pyc_fallbacks": len(pyc_fallbacks),
        "pyc_fallback_details": pyc_fallbacks[:20],
        "init_pyc_count": len(init_files),
        "entry_shims": len(shim_targets),
    }


def _strip_oas_embedded_sources(engine_dir: Path) -> dict:
    """Pre-bake OAS AST knowledge JSON, compile all oas_embedded .py -> -OO .pyc, delete .py."""
    from server.oas_knowledge import export_knowledge_bundle

    bundle = export_knowledge_bundle(engine_dir / "oas_embedded")
    bundle_path = engine_dir / "models" / "oas_knowledge_bundle.json"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")

    oas_dir = engine_dir / "oas_embedded"
    compiled = 0
    failed = 0
    for py_file in sorted(oas_dir.rglob("*.py")):
        try:
            _compile_sourceless_pyc(py_file, py_file.with_suffix(".pyc"), dfile="<oas>")
            compiled += 1
        except Exception:
            failed += 1
        py_file.unlink(missing_ok=True)
    return {
        "prebaked_tasks": len(bundle.get("task_knowledge") or {}),
        "prebaked_graph_nodes": len(bundle.get("page_graph") or {}),
        "oas_pyc_compiled": compiled,
        "oas_compile_skipped": failed,
    }


def _copy_flutter_bot_release(bot_release_src: Path, bot_dst: Path) -> dict:
    if not (bot_release_src / "tomoe-bot.exe").is_file():
        raise FileNotFoundError(f"Missing compiled Flutter release tomoe-bot.exe in {bot_release_src}")
    bot_dst.mkdir(parents=True, exist_ok=True)
    files = 0
    size = 0
    for p in sorted(bot_release_src.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".pdb", ".exp", ".lib", ".dart"}:
            continue
        rel = p.relative_to(bot_release_src)
        dst = bot_dst / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        files += 1
        size += dst.stat().st_size
    return {"files": files, "size_mb": round(size / (1024 * 1024), 2)}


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

    # 1. installed_version.json
    ver_info = {
        "version": version,
        "engine_version": version,
        "models_version": version,
        "channel": "stable",
        "built_at": now_iso,
        "updated_at": now_iso,
        "zero_source": True,
    }
    (data_dir / "installed_version.json").write_text(
        json.dumps(ver_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 2. release_channel.json (default Hub / GitHub Releases manifest; NO secrets or Git write tokens)
    channel_info = {
        "hub_url": hub_url.strip().rstrip("/"),
        "update_manifest_url": update_manifest_url.strip(),
        "upload_key": upload_key.strip(),
        "repo_display": repo_display.strip(),
    }
    (data_dir / "release_channel.json").write_text(
        json.dumps(channel_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Default contribution_config.json (strictly OPT-OUT by default until user ticks checkbox!)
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

    # 4. Baseline SHA256 for shipped models so only NEW local iterations are uploaded if user opts in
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


def _write_unified_launchers(release_dir: Path, build_meta: dict) -> None:
    # 1. start_all.ps1 (applies pending binary updates -> starts engine :22271 + chat :22300 -> launches tomoe-bot.exe)
    start_ps1 = r'''<#
.SYNOPSIS
  Tomoe AI + Tomoe Bot 统一启动器 (Windows 10/11 x64)
#>
param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 22271,
    [int]$ChatPort = 22300,
    [switch]$EngineOnly,
    [switch]$OpenWebConsole,
    [switch]$NoBot
)

$ErrorActionPreference = "Stop"
$Root      = $PSScriptRoot
$EngineDir = Join-Path $Root "engine"
$BotDir    = Join-Path $Root "bot"
$PyConsole = Join-Path $EngineDir "runtime\python\python.exe"
$PyHidden  = Join-Path $EngineDir "runtime\python\pythonw.exe"
$ServerPyc = Join-Path $EngineDir "run_server.pyc"
$ChatPyc   = Join-Path $EngineDir "webui\chat_server.pyc"
$BotExe    = Join-Path $BotDir "tomoe-bot.exe"
$HealthUrl = "http://${HostAddr}:${Port}/tomoe-ai/health"
$WebUrl    = "http://${HostAddr}:${Port}/"

# 0. Apply any pending binary update (.pyd/.exe/.dll) staged before restart
$PendingDir = Join-Path $EngineDir "data\pending_update"
if (Test-Path $PendingDir) {
    Write-Host "[UPDATE] 检测到待完成的二进制更新，正在安全切换..." -ForegroundColor Cyan
    Get-ChildItem -Path $PendingDir -Recurse -File | Where-Object { $_.Name -ne "_pending_meta.json" } | ForEach-Object {
        $rel = $_.FullName.Substring($PendingDir.Length).TrimStart('\','/')
        $dst = Join-Path $Root $rel
        $dstParent = Split-Path -Parent $dst
        if (-not (Test-Path $dstParent)) { New-Item -ItemType Directory -Path $dstParent -Force | Out-Null }
        Copy-Item -Path $_.FullName -Destination $dst -Force
    }
    Remove-Item -Path $PendingDir -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "[UPDATE] 二进制更新切换完成！" -ForegroundColor Green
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
$env:TOMOE_AI_HOME = $EngineDir
$env:TOMOE_BOT_HOME = $BotDir

$exe = if (Test-Path $PyHidden) { $PyHidden } else { $PyConsole }

# 1. Start Tomoe AI Control & Vision Engine (:22271) if not already healthy
$engineUp = $false
try {
    $h = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
    if ($h.status -eq "ok") { $engineUp = $true }
} catch {}

if (-not $engineUp) {
    Start-Process -FilePath $exe `
        -ArgumentList @("-B", $ServerPyc, "--host", $HostAddr, "--port", "$Port") `
        -WorkingDirectory $EngineDir `
        -WindowStyle Hidden
    Write-Host "正在启动 Tomoe AI 引擎 (PP-OCRv6 + OpenCV 5.0)，首次预热约需 3~8 秒..." -ForegroundColor Cyan
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 1
        try {
            $h = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
            if ($h.status -eq "ok") {
                $engineUp = $true
                Write-Host ""
                Write-Host "[OK] 引擎就绪: $($h.ocr_version) | OpenCV $($h.opencv_version) | 端口 $Port" -ForegroundColor Green
                break
            }
        } catch {
            Write-Host -NoNewline "."
        }
    }
}

if (-not $engineUp) {
    Write-Host ""
    Write-Host "[ERROR] 引擎启动超时，请查看日志: $(Join-Path $EngineDir 'models\server.log')" -ForegroundColor Red
    exit 1
}

# 2. Start optional local Chat Gateway (:22300) if not already listening
if (Test-Path $ChatPyc) {
    $chatUp = $false
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:${ChatPort}/health" -TimeoutSec 1
        $chatUp = $true
    } catch {}
    if (-not $chatUp) {
        Start-Process -FilePath $exe `
            -ArgumentList @("-B", $ChatPyc) `
            -WorkingDirectory $EngineDir `
            -WindowStyle Hidden
    }
}

if ($OpenWebConsole -or $EngineOnly) {
    Start-Process $WebUrl
}

# 3. Launch compiled Flutter Desktop Client (tomoe-bot.exe)
if (-not $EngineOnly -and -not $NoBot -and (Test-Path $BotExe)) {
    Write-Host "[OK] 正在打开 Tomoe Bot 桌面客户端..." -ForegroundColor Green
    Start-Process -FilePath $BotExe -WorkingDirectory $BotDir
}
'''
    (release_dir / "start_all.ps1").write_text(start_ps1, encoding="utf-8-sig")

    # 2. stop_all.ps1
    stop_ps1 = r'''$Root = $PSScriptRoot
$Escaped = [Regex]::Escape($Root)
$procs = Get-CimInstance Win32_Process |
    Where-Object {
        ($_.Name -in @("python.exe", "pythonw.exe", "tomoe-bot.exe")) -and (
            ($_.CommandLine -and $_.CommandLine -match $Escaped) -or
            ($_.ExecutablePath -and $_.ExecutablePath -match $Escaped)
        )
    }

if (-not $procs) {
    Write-Host "[INFO] 当前目录没有正在运行的 Tomoe AI / Tomoe Bot 进程。" -ForegroundColor Yellow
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
    (release_dir / "stop_all.ps1").write_text(stop_ps1, encoding="utf-8-sig")

    # 3. 启动TomoeBot.bat (Primary one-click launcher!)
    (release_dir / "启动TomoeBot.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI + Tomoe Bot\r\n"
        "cd /d \"%~dp0\"\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0start_all.ps1\"\r\n"
        "if errorlevel 1 (\r\n"
        "    echo.\r\n"
        "    echo 启动失败，请查看 engine\\models\\server.log 后按任意键退出...\r\n"
        "    pause >nul\r\n"
        "    exit /b 1\r\n"
        ")\r\n",
        encoding="utf-8",
    )

    # 4. 仅启动后台引擎.bat
    (release_dir / "仅启动后台引擎.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 后台引擎\r\n"
        "cd /d \"%~dp0\"\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0start_all.ps1\" -EngineOnly -OpenWebConsole\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 5. 配置模拟器.bat
    (release_dir / "配置模拟器.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 模拟器连接向导\r\n"
        "cd /d \"%~dp0engine\"\r\n"
        "\"%~dp0engine\\runtime\\python\\python.exe\" -B \"%~dp0engine\\tools\\configure_emulator.pyc\"\r\n"
        "echo.\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 6. 检查更新.bat
    (release_dir / "检查更新.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 检查并拉取最新更新\r\n"
        "cd /d \"%~dp0engine\"\r\n"
        "\"%~dp0engine\\runtime\\python\\python.exe\" -B -c \""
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
        "cd /d \"%~dp0engine\"\r\n"
        "echo ================= Tomoe AI 服务状态 =================\r\n"
        "\"%~dp0engine\\runtime\\python\\python.exe\" -B -c \""
        "import urllib.request, json; "
        "h=json.loads(urllib.request.urlopen('http://127.0.0.1:22271/tomoe-ai/health', timeout=3).read()); "
        "o=json.loads(urllib.request.urlopen('http://127.0.0.1:22271/tomoe-ai/ocr/health', timeout=5).read()); "
        "c=json.loads(urllib.request.urlopen('http://127.0.0.1:22271/tomoe-ai/contribution/config', timeout=5).read()); "
        "print('服务状态 :', h.get('status'), '| 版本:', (c.get('installed_version') or {}).get('version')); "
        "print('OCR 引擎 :', o.get('ocr_version'), '| 字典:', o.get('dict_size'), '| 预热:', (o.get('stats') or {}).get('warmed_up')); "
        "print('OpenCV   :', o.get('opencv_version')); "
        "print('协同贡献 :', '已勾选开启' if (c.get('config') or {}).get('enabled') else '默认关闭（未勾选）')\"\r\n"
        "if errorlevel 1 echo [未运行] 未能连接到 http://127.0.0.1:22271/tomoe-ai/health\r\n"
        "echo.\r\n"
        "echo ================= ADB 模拟器设备 =================\r\n"
        "\"%~dp0engine\\standalone\\bin\\adb.exe\" devices\r\n"
        "echo.\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 8. 停止全部服务.bat
    (release_dir / "停止全部服务.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title 停止 Tomoe AI 与 Tomoe Bot\r\n"
        "cd /d \"%~dp0\"\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0stop_all.ps1\"\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 9. 安装可选PyTorch_CPU.bat
    (release_dir / "安装可选PyTorch_CPU.bat").write_text(
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title 安装可选 PyTorch (CPU 版)\r\n"
        "cd /d \"%~dp0engine\"\r\n"
        "echo 主服务、Tomoe Bot、PP-OCRv6、OpenCV 5.0、百鬼棋局均不需要 PyTorch 即可使用。\r\n"
        "echo 仅当你需要启用 58 个 CfC (.pt) 策略模型或 page_server 分类器时才需要安装（约 220 MB）。\r\n"
        "pause\r\n"
        "\"%~dp0engine\\runtime\\python\\python.exe\" -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    # 10. 部署说明.md
    readme = f"""# Tomoe AI + Tomoe Bot 绿色发行包（Windows x64 · v{build_meta['version']}）

> 构建时间：`{build_meta['built_at']}`
> 视觉引擎：**PP-OCRv6_medium (ONNX)** + **OpenCV {build_meta['opencv_version']}**

---

## 一、三步开箱即用

1. **解压到任意目录**（例如 `D:\\TomoeAI\\`），无需安装 Python，开箱即用。
2. **首次连接模拟器**：启动模拟器（设为 **1280×720 横屏、开启 ADB 调试**），双击 **`配置模拟器.bat`** 自动探测并保存端口。
3. **启动程序**：直接双击 **`启动TomoeBot.bat`**，会自动在后台预热引擎并打开 **Tomoe Bot** 桌面客户端。

---

## 二、协同进化（数据/模型贡献）与拉取官方更新

在 **Tomoe Bot →「自动学习」→「协同进化 · 更新」** 标签页（或 Web 控制台 `http://127.0.0.1:22271/`）中：

1. **自主勾选贡献训练数据与本地模型迭代（默认关闭）**：
   - 默认**不勾选**，绝不私自上传任何数据。
   - 用户主动勾选「我同意共享脱敏训练数据与本地模型迭代」后，才会将脱敏操作轨迹与本地训练改进的模型权重同步到官方仓库中转服务，用于持续优化模型。
   - 严格脱敏：绝不上传账号、密码、API 密钥、本机绝对路径或未脱敏截图。
2. **一键拉取官方最新模型与引擎迭代**：
   - 点击 **「检查最新更新」**（或双击根目录 **`检查更新.bat`**）即可检测官方新版本；
   - 点击 **「拉取并应用更新」** 会自动校验 SHA256、自动备份旧版本（支持随时一键回滚），并且**绝不覆盖你的模拟器端口、大模型密钥与勾选设置**；
   - 仅模型更新立即热生效；如含二进制更新，下次重启 `启动TomoeBot.bat` 时自动无缝切换。

---

## 三、快捷脚本速查

| 脚本 | 用途 |
| --- | --- |
| `启动TomoeBot.bat` | 一键启动全部后台服务并打开 Tomoe Bot 桌面客户端 |
| `仅启动后台引擎.bat` | 仅启动后端并打开浏览器 Web 控制台（`http://127.0.0.1:22271/`） |
| `配置模拟器.bat` | 自动检测 MuMu / 雷电 / 蓝叠 ADB 端口并测试截屏 |
| `检查更新.bat` | 检查并拉取官方最新迭代更新 |
| `查看状态.bat` | 查看引擎版本、PP-OCRv6 / OpenCV 状态、协同开关与 ADB 设备 |
| `停止全部服务.bat` | 仅停止本目录启动的引擎与客户端进程 |
| `安装可选PyTorch_CPU.bat` | （可选）为内置环境安装 PyTorch CPU 版以运行 `.pt` CfC 权重 |
"""
    (release_dir / "部署说明.md").write_text(readme, encoding="utf-8")


def _assert_zero_source(release_dir: Path) -> dict:
    """Hard security gate: guarantee ZERO proprietary source code files exist anywhere."""
    leaked_py: list[str] = []
    leaked_other: list[str] = []
    pyd_count = 0
    pyc_count = 0

    for p in release_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(release_dir)
        parts = rel.parts
        # Third-party Python stdlib & site-packages inside engine/runtime/python/Lib are external runtime, not Tomoe source
        if len(parts) >= 3 and parts[0] == "engine" and parts[1] == "runtime":
            continue
        ext = p.suffix.lower()
        if ext == ".py":
            leaked_py.append(rel.as_posix())
        elif ext in {".dart", ".pyx", ".pxd", ".c", ".cpp", ".h"}:
            leaked_other.append(rel.as_posix())
        elif ext == ".pyd":
            pyd_count += 1
        elif ext == ".pyc":
            pyc_count += 1

    if leaked_py or leaked_other:
        raise AssertionError(
            f"ZERO-SOURCE GATE FAILED! leaked_py={leaked_py[:10]} leaked_other={leaked_other[:10]}"
        )

    # Verify default opt-out consent & redacted secrets
    cfg = json.loads((release_dir / "engine" / "data" / "contribution_config.json").read_text(encoding="utf-8"))
    assert cfg.get("enabled") is False, "contribution_config.json MUST default to enabled=False!"
    llm = json.loads((release_dir / "engine" / "webui" / "llm_config.json").read_text(encoding="utf-8"))
    assert llm.get("api_key") == "" and llm.get("ofm_settings_path") == "", "Leaked LLM secrets!"

    # Verify critical oas_embedded modules/assets were NOT stripped by copy filters
    oas_root = release_dir / "engine" / "oas_embedded"
    required_oas_files = (
        oas_root / "script.pyc",
        oas_root / "module" / "config" / "config.pyc",
        oas_root / "module" / "config" / "config_model.pyc",
        oas_root / "module" / "config" / "argument" / "args.json",
        oas_root / "module" / "config" / "i18n" / "zh-CN.json",
        oas_root / "tasks" / "AreaBoss" / "script_task.pyc",
    )
    missing_oas = [str(p.relative_to(release_dir)) for p in required_oas_files if not p.is_file()]
    if missing_oas:
        raise AssertionError(f"PACKAGING INTEGRITY GATE FAILED! Missing oas_embedded files: {missing_oas}")

    return {
        "leaked_py": 0,
        "leaked_other_source": 0,
        "native_pyd_binaries": pyd_count,
        "sourceless_pyc_files": pyc_count,
        "default_contrib_opt_in": False,
        "secrets_redacted": True,
        "oas_module_config_present": True,
    }


def _verify_release_runtime(release_dir: Path) -> dict:
    """Isolated smoke test using the bundled Python runtime inside release_dir.

    Catches missing modules, sourceless .pyc loading bugs, and accidental fallbacks
    to dev-machine paths BEFORE zipping/publishing.
    """
    engine_dir = release_dir / "engine"
    py_exe = engine_dir / "runtime" / "python" / "python.exe"
    oas_dir = engine_dir / "oas_embedded"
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
from trace.live import LiveRunner
from server.operation_skills import catalog
from server.oas_knowledge import load_page_graph, extract_task_knowledge

cfg = Config("tomoe1")
assert cfg.config_name == "tomoe1"

# Verify OAS load_module handles .py path -> .pyc fallback
m1 = load_module("smoke_areaboss", str(oas / "tasks" / "AreaBoss" / "script_task.py"))
assert hasattr(m1, "ScriptTask")

# Verify LiveRunner sourceless task loader handles .pyc
lr = LiveRunner("AreaBoss", oas, "tomoe1")
m2 = lr._load_task_module()
assert hasattr(m2, "ScriptTask")

# Verify prebaked OAS knowledge & operation_skills catalog work without .py files
graph = load_page_graph(str(oas))
assert len(graph) >= 20, f"page_graph too small: {len(graph)}"
kn = extract_task_knowledge("AreaBoss", oas)
assert kn.get("ordered_actions"), "AreaBoss knowledge missing"
cat = catalog(oas)
assert len(cat.get("assets") or {}) == 4, f"operation_skills catalog assets mismatch: {cat.get('assets')}"

print(json.dumps({
    "ok": True,
    "config_serial": str(cfg.script.device.serial),
    "graph_nodes": len(graph),
    "catalog_assets": len(cat["assets"]),
}, ensure_ascii=False))
'''
    res = subprocess.run(
        [str(py_exe), "-B", "-c", smoke_code, str(engine_dir)],
        cwd=str(engine_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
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

    ap = argparse.ArgumentParser(description="Build Zero-Source Tomoe AI + Tomoe Bot Windows Release Package")
    ap.add_argument("--version", default="1.0.0")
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
    ap.add_argument("--bot-release", type=Path, default=Path(r"F:\tomoe-bot\src\build\windows\x64\runner\Release"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--skip-zip", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    py_base = _detect_python_base(None)
    venv_sp = _detect_site_packages(None)

    import cv2
    import onnxruntime as ort

    release_dir = args.out_dir.resolve()
    engine_dir = release_dir / "engine"
    bot_dir = release_dir / "bot"

    if release_dir.exists():
        print(f"[1/8] Cleaning previous release dir: {release_dir}")
        shutil.rmtree(release_dir)
    engine_dir.mkdir(parents=True, exist_ok=True)

    print("[2/8] Bundling isolated Python 3.13 runtime + lean site-packages ...")
    rt_stats = _copy_python_runtime(py_base, venv_sp, engine_dir)
    print(f"      runtime/python: {rt_stats['files']} files, {rt_stats['size_mb']:.1f} MB")

    print("[3/8] Staging Tomoe AI code, assets, models & 58 active CfC checkpoints ...")
    app_stats = _copy_app_and_models(engine_dir)

    print("[4/8] Pre-baking OAS knowledge JSON & stripping oas_embedded .py -> -OO .pyc ...")
    oas_stats = _strip_oas_embedded_sources(engine_dir)
    print(f"      oas_embedded: {oas_stats}")

    print("[5/8] Compiling proprietary Tomoe AI modules to native x64 .pyd via Cython + MSVC 2022 ...")
    cy_stats = _compile_cython_tree(engine_dir, workers=args.workers)
    print(f"      compiled: {cy_stats['pyd_compiled']} native .pyd, "
          f"{cy_stats['pyc_fallbacks']} .pyc fallbacks, {cy_stats['entry_shims']} entry shims")
    if cy_stats["pyc_fallback_details"]:
        for fb in cy_stats["pyc_fallback_details"][:8]:
            print(f"        fallback -> {fb}")

    print(f"[6/8] Bundling compiled Flutter desktop client (tomoe-bot.exe) from {args.bot_release} ...")
    bot_stats = _copy_flutter_bot_release(args.bot_release, bot_dir)
    print(f"      bot/: {bot_stats['files']} files, {bot_stats['size_mb']:.1f} MB (zero Dart source)")

    ver_stats = _record_baseline_and_version(
        engine_dir,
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
        "zero_source": True,
        "python_version": sys.version.split()[0],
        "opencv_version": cv2.__version__,
        "onnxruntime_version": ort.__version__,
        "default_ocr": "PP-OCRv6_medium",
        "uses_oas_22268": False,
        "runtime": rt_stats,
        "compilation": cy_stats,
        "oas_prebaked": oas_stats,
        "bot": bot_stats,
        "baseline": ver_stats,
        "components": app_stats,
    }

    print("[7/8] Writing unified launchers, docs & enforcing ZERO-SOURCE + RUNTIME gates ...")
    _write_unified_launchers(release_dir, build_meta)
    gate_stats = _assert_zero_source(release_dir)
    build_meta["zero_source_gate"] = gate_stats
    print(f"      ZERO-SOURCE GATE PASSED: {gate_stats}")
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
        print(f"[8/8] Creating final compressed release archive: {args.zip_path} ...")
        z_files, z_bytes = _zip_release(release_dir, args.zip_path)
        z_sha = _sha256_file(args.zip_path)
        (args.zip_path.parent / "TomoeAI-Release-win64.sha256.txt").write_text(
            f"{z_sha}  {args.zip_path.name}\n", encoding="utf-8"
        )
        print(f"      archive: {z_files} files, {z_bytes / (1024 * 1024):.1f} MB, sha256={z_sha}")
    else:
        print("[8/8] Skipped zip (--skip-zip).")

    print(f"\nZERO-SOURCE RELEASE READY in {time.monotonic() - t0:.1f}s -> {release_dir} "
          f"({build_meta['total_unpacked_mb']:.1f} MB, {total_files} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
