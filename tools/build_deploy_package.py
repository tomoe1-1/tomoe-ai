"""Build a self-contained, portable Windows x64 deployment package for Tomoe AI.

Produces:
  1. Unpacked portable folder:  dist/tomoe-ai-portable/
  2. Compressed archive:        dist/tomoe-ai-portable-win64.zip
  3. Checksum file:             dist/SHA256SUMS.txt

The resulting package runs on ANY Windows 10/11 x64 PC without pre-installed
Python, without OAS (port 22268 eliminated), and with integrated PP-OCRv6_medium
ONNX + OpenCV 5.0.0 + bundled ADB + all inference models + 58 active CfC
checkpoints + one-click Chinese launchers.

Usage:
    python tools/build_deploy_package.py [--skip-zip]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

WORKSPACE = Path(__file__).resolve().parents[1]
TZ = timezone(timedelta(hours=8))

# Training / CUDA packages excluded from the portable base runtime (~7.8 GB saved).
# NOTE: scipy IS KEPT because oas_embedded/module/base/utils/points.py imports it.
EXCLUDED_SITE_PREFIXES = (
    "torch",
    "torchgen",
    "torchvision",
    "torchaudio",
    "functorch",
    "triton",
    "bitsandbytes",
    "transformers",
    "tokenizers",
    "huggingface_hub",
    "hf_xet",
    "safetensors",
    "peft",
    "accelerate",
    "datasets",
    "sentencepiece",
    "pandas",
    "sympy",
    "mpmath",
    "skimage",
    "scikit_image",
    "imageio",
    "tifffile",
    "lazy_loader",
    "av",
    "sqlalchemy",
    "networkx",
    "cython",
    "pyximport",
)

EXCLUDED_SITE_EXACT = {
    "PyWin32.chm",
    "__pycache__",
}

EXCLUDED_STDLIB_DIRS = {
    "site-packages",
    "test",
    "idlelib",
    "tkinter",
    "turtledemo",
    "ensurepip",
    "__pycache__",
}

EXCLUDED_DLL_PREFIXES = (
    "tcl",
    "tk",
    "_tkinter",
)

# Core model files under models/ to bundle (excludes backups/ and dev *.log files)
MODEL_FILES = (
    "model_v1.npz",
    "model_v1.json",
    "model_v2.npz",
    "model_v2.json",
    "current.json",
    "gate_report.json",
    "liquid_acceptance_report.json",
    "cfc_selected.json",
    "cfc_tomoe1_distilled.json",
    "task_readiness.json",
    "task_readiness.md",
    "learned_tasks.json",
    "live_43_acceptance_ledger.json",
)

MODEL_DIRS = (
    "ocr",
    "chess_brain",
    "chess_pro",
    "chess_specialist",
)


def _should_exclude_site_entry(name: str) -> bool:
    low = name.lower()
    if name in EXCLUDED_SITE_EXACT or low.endswith((".pyc", ".pyo")):
        return True
    for pref in EXCLUDED_SITE_PREFIXES:
        p = pref.lower()
        if (
            low == p
            or low.startswith(p + "-")
            or low.startswith(p + ".")
            or low.startswith(p + "_")
        ):
            # Keep packages like `uvicorn`, `starlette`, `annotated_types` untouched
            # Guard short prefix `av` so we only exclude `av`, `av.libs`, `av-*.dist-info`
            if p == "av" and not (
                low == "av" or low == "av.libs" or low.startswith("av-")
            ):
                continue
            return True
    return False


def _copy_tree_filtered(
    src: Path,
    dst: Path,
    *,
    skip_dirs: set[str] | None = None,
    skip_top_dirs: set[str] | None = None,
    skip_dir_substrings: tuple[str, ...] = (),
    skip_file_pred=None,
) -> tuple[int, int]:
    """Copy directory tree recursively while skipping unwanted files/folders."""
    skip_dirs = skip_dirs or set()
    skip_top_dirs = skip_top_dirs or set()
    files_copied = 0
    bytes_copied = 0
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        is_top = rel_root == Path(".")
        kept_dirs = []
        for d in dirs:
            if d in skip_dirs or d == "__pycache__":
                continue
            if is_top and d in skip_top_dirs:
                continue
            if any(sub in d.lower() for sub in skip_dir_substrings):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        target_root = dst / rel_root
        target_root.mkdir(parents=True, exist_ok=True)

        for fname in files:
            src_file = Path(root) / fname
            if fname.endswith((".pyc", ".pyo")):
                continue
            if skip_file_pred and skip_file_pred(src_file, rel_root / fname):
                continue
            dst_file = target_root / fname
            shutil.copy2(src_file, dst_file)
            files_copied += 1
            bytes_copied += dst_file.stat().st_size
    return files_copied, bytes_copied


def _detect_python_base(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if (p / "python.exe").is_file():
            return p
        raise FileNotFoundError(f"Invalid --python-base: {p}")
    cands = [
        Path(sys.base_prefix),
        Path(r"C:\Users\12296\AppData\Local\Programs\Python\Python313"),
    ]
    for c in cands:
        if (c / "python.exe").is_file() and (c / "python313.dll").is_file():
            return c
    raise FileNotFoundError("Could not locate Python 3.13 base installation")


def _detect_site_packages(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return p
        raise FileNotFoundError(f"Invalid --venv-site-packages: {p}")
    p = WORKSPACE / ".stackvenv-313" / "Lib" / "site-packages"
    if p.is_dir():
        return p
    raise FileNotFoundError(f"Missing .stackvenv-313 site-packages: {p}")


def _copy_python_runtime(py_base: Path, venv_sp: Path, out_dir: Path) -> dict:
    rt = out_dir / "runtime" / "python"
    rt.mkdir(parents=True, exist_ok=True)
    files_copied = 0
    bytes_copied = 0

    # 1. Core executables & runtime DLLs from Python 3.13 base
    core_files = (
        "python.exe",
        "pythonw.exe",
        "python3.dll",
        "python313.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "pythoncom313.dll",
        "pywintypes313.dll",
        "LICENSE.txt",
    )
    for name in core_files:
        src = py_base / name
        if src.is_file():
            dst = rt / name
            shutil.copy2(src, dst)
            files_copied += 1
            bytes_copied += dst.stat().st_size

    # 2. Bundle VC++ C++ runtime DLLs so fresh Windows PCs without VC++ Redist can load onnxruntime & cv2
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for dll in ("msvcp140.dll", "msvcp140_1.dll", "concrt140.dll"):
        src = sys32 / dll
        dst = rt / dll
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
            files_copied += 1
            bytes_copied += dst.stat().st_size

    # 3. DLLs/ (skip tkinter/tcl/pdb)
    def _skip_dll(p: Path, _rel: Path) -> bool:
        low = p.name.lower()
        return low.endswith(".pdb") or low.startswith(EXCLUDED_DLL_PREFIXES)

    fc, bc = _copy_tree_filtered(py_base / "DLLs", rt / "DLLs", skip_file_pred=_skip_dll)
    files_copied += fc
    bytes_copied += bc

    # 4. Stdlib Lib/ (skip site-packages, test, tkinter, idlelib, ensurepip)
    fc, bc = _copy_tree_filtered(
        py_base / "Lib",
        rt / "Lib",
        skip_dirs=EXCLUDED_STDLIB_DIRS,
    )
    files_copied += fc
    bytes_copied += bc

    # 5. Lean site-packages from .stackvenv-313
    dst_sp = rt / "Lib" / "site-packages"
    dst_sp.mkdir(parents=True, exist_ok=True)
    kept_pkgs = []
    skipped_pkgs = []
    for entry in sorted(venv_sp.iterdir(), key=lambda x: x.name.lower()):
        if _should_exclude_site_entry(entry.name):
            skipped_pkgs.append(entry.name)
            continue
        kept_pkgs.append(entry.name)
        target = dst_sp / entry.name
        if entry.is_dir():
            fc, bc = _copy_tree_filtered(entry, target, skip_dirs={"__pycache__"})
            files_copied += fc
            bytes_copied += bc
        else:
            shutil.copy2(entry, target)
            files_copied += 1
            bytes_copied += target.stat().st_size

    # Also ensure pywin32 DLLs exist next to python.exe if not already present
    pywin_sys = dst_sp / "pywin32_system32"
    if pywin_sys.is_dir():
        for dll in pywin_sys.glob("*.dll"):
            dst_dll = rt / dll.name
            if not dst_dll.exists():
                shutil.copy2(dll, dst_dll)
                files_copied += 1
                bytes_copied += dst_dll.stat().st_size

    # 6. Isolated python313._pth: shields portable runtime from target PC's system Python/PYTHONPATH
    # Put `..\..` FIRST so Tomoe AI's `trace/` package precedes stdlib `Lib/trace.py`.
    pth_content = "\n".join([
        r"..\..",
        "DLLs",
        "Lib",
        r"Lib\site-packages",
        r"Lib\site-packages\win32",
        r"Lib\site-packages\win32\lib",
        r"Lib\site-packages\pythonwin",
        "import site",
        "",
    ])
    (rt / "python313._pth").write_text(pth_content, encoding="utf-8")
    files_copied += 1

    return {
        "files": files_copied,
        "size_mb": round(bytes_copied / (1024 * 1024), 2),
        "kept_site_entries": len(kept_pkgs),
        "skipped_site_entries": len(skipped_pkgs),
    }


def _sanitize_llm_config(src: Path, dst: Path) -> None:
    cfg = json.loads(src.read_text(encoding="utf-8-sig"))
    for key in list(cfg.keys()):
        low = key.lower()
        if any(s in low for s in ("api_key", "token", "secret", "password")):
            cfg[key] = ""
        if low == "ofm_settings_path":
            cfg[key] = ""
    # Ship public release pre-configured to Kilo free pool (zero API keys embedded in package;
    # users can also configure any custom OpenAI-compatible API Base URL & Key inside Bot UI).
    kilo_base = str(cfg.get("kilo_base_url") or "https://api.kilo.ai/api/gateway").rstrip("/")
    kilo_models = [
        m for m in (cfg.get("kilo_models") or [])
        if str(m).strip() and str(m).strip() != "reflection/beam-free"
    ] or [
        "baidu/ernie-5.5-flash-preview:free",
        "kilo-auto/free",
        "nvidia/nemotron-3.5-super-vl:free",
        "stealth/glyph-cluster",
        "nvidia/nemotron-3.5-lightning:free",
    ]
    cfg["provider"] = "kilo"
    cfg["base_url"] = kilo_base
    cfg["api_key"] = ""
    cfg["model"] = kilo_models[0]
    cfg["agent_model"] = "kilo-auto/free" if "kilo-auto/free" in kilo_models else kilo_models[0]
    cfg["teacher_model"] = kilo_models[0]
    cfg["models"] = list(kilo_models)
    cfg["profiles"] = []
    cfg["fallback_to_kilo"] = True
    cfg["kilo_base_url"] = kilo_base
    cfg["kilo_models"] = list(kilo_models)
    cfg["timeout"] = 45
    cfg["teacher_timeout"] = 20
    cfg["supports_vision"] = True
    cfg["supports_tools"] = True
    cfg["agent_tools_enabled"] = True
    cfg["_comment"] = (
        "Default uses Kilo free pool (no API key needed). Users can also customize any OpenAI-compatible "
        "API Base URL & Key inside Tomoe Bot -> 自定义 API 接口."
    )
    text = json.dumps(cfg, ensure_ascii=False, indent=2) + "\n"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
    (dst.parent / "llm_config.example.json").write_text(text, encoding="utf-8")


def _sanitize_oas_profile_config(src: Path, dst: Path) -> None:
    cfg = json.loads(src.read_text(encoding="utf-8-sig"))
    dev = cfg.get("script", {}).get("device")
    if isinstance(dev, dict):
        if isinstance(dev.get("emulatorinfo_path"), str) and (
            ":/" in dev["emulatorinfo_path"] or ":\\" in dev["emulatorinfo_path"]
        ):
            dev["emulatorinfo_path"] = ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _collect_active_cfc_dirs() -> list[Path]:
    refs: set[str] = set()
    for fname in ("cfc_selected.json", "cfc_tomoe1_distilled.json"):
        p = WORKSPACE / "models" / fname
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8-sig"))

        def walk(obj):
            if isinstance(obj, dict):
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)
            elif isinstance(obj, str) and obj.startswith("experiments/"):
                refs.add(obj)

        walk(data)
    dirs: list[Path] = []
    for ref in sorted(refs):
        p = WORKSPACE / Path(ref)
        if p.is_dir():
            dirs.append(p)
        elif p.is_file():
            dirs.append(p.parent)
    return dirs


def _copy_app_and_models(out_dir: Path) -> dict:
    stats: dict[str, dict] = {}

    # 1. Top-level entry point
    shutil.copy2(WORKSPACE / "run_server.py", out_dir / "run_server.py")

    # 2. server/ (skip __pycache__, testdata/, and personal runtime schedules.json)
    fc, bc = _copy_tree_filtered(
        WORKSPACE / "server",
        out_dir / "server",
        skip_dirs={"__pycache__", "testdata"},
        skip_file_pred=lambda p, _: (
            ".bak" in p.name.lower()
            or p.name.endswith((".log", ".tmp"))
            or p.name == "schedules.json"
        ),
    )
    stats["server"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 3. vision/ (skip .venv, *.prev, *.log, _setup_*)
    fc, bc = _copy_tree_filtered(
        WORKSPACE / "vision",
        out_dir / "vision",
        skip_dirs={"__pycache__", ".venv"},
        skip_file_pred=lambda p, _: (
            p.name.endswith((".prev", ".log"))
            or p.name.startswith("_setup_")
            or ".bak" in p.name.lower()
        ),
    )
    stats["vision"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 4. standalone/ (includes bundled bin/adb.exe + assets/)
    fc, bc = _copy_tree_filtered(
        WORKSPACE / "standalone",
        out_dir / "standalone",
        skip_dirs={"__pycache__"},
        skip_file_pred=lambda p, _: ".bak" in p.name.lower() or p.name.endswith(".log"),
    )
    stats["standalone"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 5. chess_pro/
    fc, bc = _copy_tree_filtered(
        WORKSPACE / "chess_pro",
        out_dir / "chess_pro",
        skip_dirs={"__pycache__"},
        skip_file_pred=lambda p, _: ".bak" in p.name.lower() or p.name.endswith(".log"),
    )
    stats["chess_pro"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 6. trace/ (KEEP untouched live.py, skip all live.bak* / live.py.bak*)
    fc, bc = _copy_tree_filtered(
        WORKSPACE / "trace",
        out_dir / "trace",
        skip_dirs={"__pycache__"},
        skip_file_pred=lambda p, _: ".bak" in p.name.lower() or p.name.endswith(".log"),
    )
    stats["trace"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 7. tools/ (skip one-off _* scratch scripts, deoas_night*, logs, images)
    def _skip_tool(p: Path, _rel: Path) -> bool:
        n = p.name.lower()
        if n.startswith(("_", "deoas_night", "wait_and_")) or ".bak" in n:
            return True
        if p.suffix.lower() in {".log", ".png", ".jpg", ".jpeg", ".bmp", ".tmp"}:
            return True
        if n.endswith("_patch_watcher.ps1"):
            return True
        return False

    fc, bc = _copy_tree_filtered(
        WORKSPACE / "tools",
        out_dir / "tools",
        skip_dirs={"__pycache__"},
        skip_file_pred=_skip_tool,
    )
    stats["tools"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 7b. e2e_policy/ (optional E2E visual/CfC policy & trajectory recorder modules)
    e2e_src = WORKSPACE / "e2e_policy"
    if e2e_src.is_dir():
        fc, bc = _copy_tree_filtered(
            e2e_src,
            out_dir / "e2e_policy",
            skip_dirs={"__pycache__"},
            skip_file_pred=lambda p, _: ".bak" in p.name.lower() or p.name.endswith(".log"),
        )
        stats["e2e_policy"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 8. web/ + knowledge/
    for folder in ("web", "knowledge"):
        src = WORKSPACE / folder
        if src.is_dir():
            fc, bc = _copy_tree_filtered(src, out_dir / folder, skip_dirs={"__pycache__"})
            stats[folder] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 9. webui/ (redacted llm_config.json, no *.bak.py)
    webui_dst = out_dir / "webui"
    webui_dst.mkdir(parents=True, exist_ok=True)
    if (WORKSPACE / "webui" / "chat_server.py").is_file():
        shutil.copy2(WORKSPACE / "webui" / "chat_server.py", webui_dst / "chat_server.py")
    if (WORKSPACE / "webui" / "llm_config.json").is_file():
        _sanitize_llm_config(WORKSPACE / "webui" / "llm_config.json", webui_dst / "llm_config.json")
    stats["webui"] = {"files": len(list(webui_dst.iterdir())), "redacted_secrets": True}

    # 10. oas_embedded/ (clean: exclude top-level log/ & config/ — NEVER skip nested module/config/!)
    oas_src = WORKSPACE / "oas_embedded"
    oas_dst = out_dir / "oas_embedded"
    fc, bc = _copy_tree_filtered(
        oas_src,
        oas_dst,
        skip_dirs={"__pycache__", ".git"},
        skip_top_dirs={"log", "config"},
        skip_dir_substrings=("backup",),
        skip_file_pred=lambda p, _: ".bak" in p.name.lower() or p.name.endswith(".log"),
    )
    # Copy clean oas_embedded/config/ (never bundle machine-specific profile JSONs like tomoe1.json / tomoe2.json)
    cfg_src = oas_src / "config"
    cfg_dst = oas_dst / "config"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    for item in ("deploy.yaml", "template.json"):
        if (cfg_src / item).is_file():
            shutil.copy2(cfg_src / item, cfg_dst / item)
            fc += 1
            bc += (cfg_dst / item).stat().st_size
    if (cfg_src / "findjade").is_dir():
        f2, b2 = _copy_tree_filtered(cfg_src / "findjade", cfg_dst / "findjade")
        fc += f2
        bc += b2
    (oas_dst / "log").mkdir(parents=True, exist_ok=True)
    stats["oas_embedded"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}

    # 11. models/ (OCR v6+v4, model_v1/v2, chess models, reports — NO backups/ or *.log)
    models_dst = out_dir / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    m_files = 0
    m_bytes = 0
    for mf in MODEL_FILES:
        src = WORKSPACE / "models" / mf
        if src.is_file():
            shutil.copy2(src, models_dst / mf)
            m_files += 1
            m_bytes += (models_dst / mf).stat().st_size
    for md in MODEL_DIRS:
        src = WORKSPACE / "models" / md
        if src.is_dir():
            fc, bc = _copy_tree_filtered(src, models_dst / md, skip_dirs={"__pycache__"})
            m_files += fc
            m_bytes += bc
    stats["models"] = {"files": m_files, "size_mb": round(m_bytes / (1024 * 1024), 2)}

    # 12. Active CfC checkpoints in experiments/ (58 active dirs referenced by cfc_selected & cfc_tomoe1_distilled)
    cfc_dirs = _collect_active_cfc_dirs()
    c_files = 0
    c_bytes = 0
    for cdir in cfc_dirs:
        rel = cdir.relative_to(WORKSPACE)
        fc, bc = _copy_tree_filtered(cdir, out_dir / rel, skip_dirs={"__pycache__"})
        c_files += fc
        c_bytes += bc
    stats["experiments_active_cfc"] = {
        "checkpoints": len(cfc_dirs),
        "files": c_files,
        "size_mb": round(c_bytes / (1024 * 1024), 2),
    }

    # 13. Clean initial data/ (+ S4 chess_pro shop/card templates for instant recognition on fresh PCs)
    data_dir = out_dir / "data"
    (data_dir / "cfc_play").mkdir(parents=True, exist_ok=True)
    (data_dir / "standalone-locks").mkdir(parents=True, exist_ok=True)
    (data_dir / "model-runs").mkdir(parents=True, exist_ok=True)
    s4_tmpl_src = WORKSPACE / "data" / "chess_pro" / "s4_templates"
    if s4_tmpl_src.is_dir():
        fc, bc = _copy_tree_filtered(
            s4_tmpl_src,
            data_dir / "chess_pro" / "s4_templates",
            skip_file_pred=lambda p, _: p.suffix.lower() != ".png",
        )
        stats["chess_pro_s4_templates"] = {"files": fc, "size_mb": round(bc / (1024 * 1024), 2)}
    profiles_cfg = {
        "_comment": "留空时会自动发现本机 MuMu / 雷电 / ADB 模拟器；如需手动绑定自定义设备，请在客户端「管理多开/雷电/ADB」或双击根目录「配置模拟器.bat」添加。",
    }
    (data_dir / "profiles.json").write_text(
        json.dumps(profiles_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    control_cfg = {
        "desired": "paused",
        "updated": datetime.now(TZ).replace(microsecond=0).isoformat(),
        "tz": "Asia/Shanghai",
        "reason": "fresh_portable_package",
        "source": "build_deploy_package",
    }
    (data_dir / "cfc_play" / "control.json").write_text(
        json.dumps(control_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return stats


def _write_launchers_and_docs(out_dir: Path, build_meta: dict) -> None:
    # 1. start.ps1 (portable PowerShell launcher using $PSScriptRoot)
    start_ps1 = r'''<#
.SYNOPSIS
  Tomoe AI Portable Launcher (Windows 10/11 x64, zero-install)
.EXAMPLE
  .\start.ps1
  .\start.ps1 -Port 22271 -Background -OpenBrowser
#>
param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 22271,
    [switch]$Background,
    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$PyConsole = Join-Path $Root "runtime\python\python.exe"
$PyHidden  = Join-Path $Root "runtime\python\pythonw.exe"
$Entry     = Join-Path $Root "run_server.py"
$HealthUrl = "http://${HostAddr}:${Port}/tomoe-ai/health"
$ConsoleUrl = "http://${HostAddr}:${Port}/"

if (-not (Test-Path $PyConsole)) {
    Write-Host "[ERROR] 未找到内置 Python 运行时: $PyConsole" -ForegroundColor Red
    exit 1
}

# Check if already healthy on target port
try {
    $resp = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
    if ($resp.status -eq "ok") {
        Write-Host "[OK] Tomoe AI 服务已在运行: $ConsoleUrl" -ForegroundColor Green
        Write-Host "     OCR: $($resp.ocr_version) | OpenCV: $($resp.opencv_version) | OAS-22268: $($resp.uses_oas_22268)"
        if ($OpenBrowser) { Start-Process $ConsoleUrl }
        exit 0
    }
} catch {}

# Clean environment variables that could leak host Python
$env:PYTHONHOME = ""
$env:PYTHONPATH = ""
$env:PYTHONUTF8 = "1"
$env:TOMOE_PORT = "$Port"

if ($Background) {
    $exe = if (Test-Path $PyHidden) { $PyHidden } else { $PyConsole }
    Start-Process -FilePath $exe `
        -ArgumentList @("-B", $Entry, "--host", $HostAddr, "--port", "$Port") `
        -WorkingDirectory $Root `
        -WindowStyle Hidden
} else {
    Start-Process -FilePath $PyConsole `
        -ArgumentList @("-B", $Entry, "--host", $HostAddr, "--port", "$Port") `
        -WorkingDirectory $Root `
        -WindowStyle Minimized
}

Write-Host "正在启动 Tomoe AI 服务 ($ConsoleUrl)，首次预热 PP-OCRv6_medium 模型约需 3~8 秒..." -ForegroundColor Cyan

$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    Start-Sleep -Seconds 1
    try {
        $resp = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $ready = $true
            Write-Host ""
            Write-Host "[OK] Tomoe AI 启动成功!" -ForegroundColor Green
            Write-Host "     控制台地址: $ConsoleUrl"
            Write-Host "     接口文档  : http://${HostAddr}:${Port}/docs"
            Write-Host "     OCR 引擎  : $($resp.ocr_version) (OpenCV $($resp.opencv_version))"
            Write-Host "     运行日志  : $(Join-Path $Root 'models\server.log')"
            break
        }
    } catch {
        Write-Host -NoNewline "."
    }
}

if (-not $ready) {
    Write-Host ""
    Write-Host "[ERROR] 服务启动超时，请检查日志: $(Join-Path $Root 'models\server.log')" -ForegroundColor Red
    exit 1
}

if ($OpenBrowser) {
    Start-Process $ConsoleUrl
}
'''
    (out_dir / "start.ps1").write_text(start_ps1, encoding="utf-8-sig")

    # 2. stop.ps1 (only stops Tomoe AI processes belonging to THIS install directory)
    stop_ps1 = r'''param(
    [int]$Port = 22271
)
$Root = $PSScriptRoot
$Escaped = [Regex]::Escape($Root)
$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
    Where-Object {
        $_.CommandLine -and (
            $_.CommandLine -match $Escaped -or
            ($_.CommandLine -like "*run_server.py*" -and $_.CommandLine -like "*$Port*")
        )
    }

if (-not $procs) {
    Write-Host "[INFO] 当前目录没有正在运行的 Tomoe AI 服务。" -ForegroundColor Yellow
    exit 0
}

foreach ($p in $procs) {
    try {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
        Write-Host "[OK] 已停止进程 PID=$($p.ProcessId) ($($p.Name))" -ForegroundColor Green
    } catch {
        Write-Host "[WARN] 停止 PID=$($p.ProcessId) 失败: $_" -ForegroundColor Yellow
    }
}
'''
    (out_dir / "stop.ps1").write_text(stop_ps1, encoding="utf-8-sig")

    # 3. 启动TomoeAI.bat (one-click foreground/startup + opens browser)
    start_bat = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 启动器\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if \"%TOMOE_PORT%\"==\"\" set TOMOE_PORT=22271\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0start.ps1\" -Port %TOMOE_PORT% -OpenBrowser\r\n"
        "if errorlevel 1 (\r\n"
        "    echo.\r\n"
        "    echo 启动失败，请按任意键退出并查看 models\\server.log ...\r\n"
        "    pause >nul\r\n"
        "    exit /b 1\r\n"
        ")\r\n"
        "echo.\r\n"
        "echo 服务已在后台就绪。按任意键关闭此提示窗口（不会停止服务）...\r\n"
        "pause >nul\r\n"
    )
    (out_dir / "启动TomoeAI.bat").write_text(start_bat, encoding="utf-8")

    # 4. 后台启动TomoeAI.bat (silent pythonw background launch)
    bg_bat = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if \"%TOMOE_PORT%\"==\"\" set TOMOE_PORT=22271\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0start.ps1\" -Port %TOMOE_PORT% -Background -OpenBrowser\r\n"
    )
    (out_dir / "后台启动TomoeAI.bat").write_text(bg_bat, encoding="utf-8")

    # 5. 停止TomoeAI.bat
    stop_bat = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title 停止 Tomoe AI\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if \"%TOMOE_PORT%\"==\"\" set TOMOE_PORT=22271\r\n"
        "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"%~dp0stop.ps1\" -Port %TOMOE_PORT%\r\n"
        "echo.\r\n"
        "pause\r\n"
    )
    (out_dir / "停止TomoeAI.bat").write_text(stop_bat, encoding="utf-8")

    # 6. 查看状态.bat
    status_bat = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 运行状态\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if \"%TOMOE_PORT%\"==\"\" set TOMOE_PORT=22271\r\n"
        "echo ================= Tomoe AI 服务状态 =================\r\n"
        "\"%~dp0runtime\\python\\python.exe\" -c \"import urllib.request, json; "
        "h=json.loads(urllib.request.urlopen('http://127.0.0.1:%TOMOE_PORT%/tomoe-ai/health', timeout=3).read()); "
        "o=json.loads(urllib.request.urlopen('http://127.0.0.1:%TOMOE_PORT%/tomoe-ai/ocr/health', timeout=5).read()); "
        "print('服务状态 :', h.get('status'), '| 版本:', h.get('version')); "
        "print('OCR 引擎 :', o.get('ocr_version'), '| 字典:', o.get('dict_size'), '| 已加载:', o.get('loaded'), '| 预热:', (o.get('stats') or {}).get('warmed_up')); "
        "print('OpenCV   :', o.get('opencv_version')); "
        "print('控制台   : http://127.0.0.1:%TOMOE_PORT%/')\"\r\n"
        "if errorlevel 1 echo [未运行] 未能连接到 http://127.0.0.1:%TOMOE_PORT%/tomoe-ai/health\r\n"
        "echo.\r\n"
        "echo ================= ADB 模拟器设备 =================\r\n"
        "\"%~dp0standalone\\bin\\adb.exe\" devices\r\n"
        "echo.\r\n"
        "pause\r\n"
    )
    (out_dir / "查看状态.bat").write_text(status_bat, encoding="utf-8")

    # 7. 配置模拟器.bat
    cfg_emu_bat = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Tomoe AI 模拟器配置向导\r\n"
        "cd /d \"%~dp0\"\r\n"
        "\"%~dp0runtime\\python\\python.exe\" -B \"%~dp0tools\\configure_emulator.py\"\r\n"
        "echo.\r\n"
        "pause\r\n"
    )
    (out_dir / "配置模拟器.bat").write_text(cfg_emu_bat, encoding="utf-8")

    # 8. 安装可选PyTorch_CPU.bat
    torch_bat = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title 安装可选 PyTorch (CPU 版)\r\n"
        "cd /d \"%~dp0\"\r\n"
        "echo =============================================================\r\n"
        "echo   Tomoe AI 可选组件安装：PyTorch CPU (约 220 MB)\r\n"
        "echo =============================================================\r\n"
        "echo 说明：\r\n"
        "echo   - 主服务、PP-OCRv6_medium、OpenCV 5.0、Web 控制台、\r\n"
        "echo     model_v1/v2、百鬼棋局策略引擎均【不需要】PyTorch 即可运行。\r\n"
        "echo   - 仅当你需要启用 58 个 CfC (.pt) 神经网络策略或 page_server.py\r\n"
        "echo     页面视觉分类器时，才需要安装 PyTorch CPU 版。\r\n"
        "echo.\r\n"
        "pause\r\n"
        "\"%~dp0runtime\\python\\python.exe\" -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu\r\n"
        "echo.\r\n"
        "if errorlevel 1 (\r\n"
        "    echo [失败] 安装未成功，请检查网络连接。\r\n"
        ") else (\r\n"
        "    echo [完成] PyTorch CPU 已安装到内置 runtime\\python 环境！\r\n"
        ")\r\n"
        "pause\r\n"
    )
    (out_dir / "安装可选PyTorch_CPU.bat").write_text(torch_bat, encoding="utf-8")

    # 9. requirements.txt & requirements-optional-torch.txt
    req_core = """# Tomoe AI Portable Core Dependencies (already pre-bundled in runtime/python)
fastapi>=0.115
uvicorn[standard]>=0.30
pydantic>=2.8
numpy>=2.0
scipy>=1.14
opencv-python>=5.0
onnxruntime>=1.20
Pillow>=10.4
pyclipper>=1.3
shapely>=2.0
PyYAML>=6.0
requests>=2.31
httpx>=0.27
websockets>=12.0
cn2an>=0.5
zerorpc>=0.6
pyzmq>=26.0
gevent>=24.0
adbutils>=0.11
uiautomator2>=2.16
pywin32>=308
"""
    (out_dir / "requirements.txt").write_text(req_core, encoding="utf-8")
    (out_dir / "requirements-optional-torch.txt").write_text(
        "# Optional: only needed for CfC (.pt) checkpoints & vision/page_server.py\n"
        "--extra-index-url https://download.pytorch.org/whl/cpu\n"
        "torch\n"
        "torchvision\n",
        encoding="utf-8",
    )

    # 10. 部署说明.md (clear Chinese deployment guide)
    readme = f"""# Tomoe AI 绿色便携部署包（Windows x64）

> 构建时间：`{build_meta["built_at"]}`
> 集成引擎：**PP-OCRv6_medium (ONNX)** + **OpenCV {build_meta["opencv_version"]}** + **ONNX Runtime {build_meta["onnxruntime_version"]}**
> 独立运行：**无需安装 Python**，解压到任意电脑任意目录即可使用。

---

## 一、环境要求

- 操作系统：**Windows 10 / Windows 11（64 位）**
- 内存：建议 **4 GB 及以上**可用内存
- 模拟器：MuMu 12 / MuMu 15（推荐）、雷电、蓝叠等支持 ADB 调试的安卓模拟器
- 游戏画面分辨率：**1280 × 720 横屏（DPI 240）**

---

## 二、三步快速启动

1. **解压到任意纯英文或中文目录**（建议路径不要太长，例如 `D:\\tomoe-ai-portable\\`）。
2. **（首次使用）配置模拟器连接**：
   - 先启动你的安卓模拟器并确认开启 ADB 调试；
   - 双击 **`配置模拟器.bat`**，程序会自动扫描已启动的模拟器 ADB 端口，写入 `data\\profiles.json` 并测试截屏。
   - 常见模拟器默认 ADB 端口：
     - MuMu 12 / 15 实例 0：`127.0.0.1:16384`
     - MuMu 12 / 15 实例 2：`127.0.0.1:16448`
     - 雷电 / 蓝叠：`127.0.0.1:5555`
3. **启动服务**：
   - 双击 **`启动TomoeAI.bat`**（或静默无窗口版本 **`后台启动TomoeAI.bat`**）；
   - 等待 3~8 秒预热 PP-OCRv6_medium 模型后，浏览器会自动打开控制台：`http://127.0.0.1:22271/`。

---

## 三、常用快捷脚本说明

| 脚本 | 作用 |
| --- | --- |
| `启动TomoeAI.bat` | 启动 Tomoe AI 服务（默认端口 `22271`），等待就绪并打开 Web 控制台 |
| `后台启动TomoeAI.bat` | 使用 `pythonw.exe` 静默后台启动，不留黑框窗口 |
| `查看状态.bat` | 检查服务健康状态、PP-OCRv6 / OpenCV 版本，以及内置 ADB 已连接设备 |
| `配置模拟器.bat` | 自动探测模拟器 ADB 端口、修改 `data\\profiles.json` 并验证 1280×720 截屏 |
| `停止TomoeAI.bat` | 仅停止当前安装目录下的 Tomoe AI 服务进程 |
| `安装可选PyTorch_CPU.bat` | （可选）给内置环境安装 PyTorch CPU 版（约 220 MB） |

> 如需更换服务端口，可在命令行先设置 `set TOMOE_PORT=22280` 再运行启动脚本，或直接运行：
> `powershell -ExecutionPolicy Bypass -File start.ps1 -Port 22280 -OpenBrowser`

---

## 四、可选配置

### 1. 大模型带教 / 对话配置（`webui\\llm_config.json`）

- 打包时已**自动清空所有私密 API Key 与本机路径**，确保安全可分发。
- 如需接入自己的 OpenAI 兼容接口或中转站，编辑 `webui\\llm_config.json` 填入 `base_url`、`api_key`、`model` 后重启服务即可。

### 2. 可选安装 PyTorch CPU（仅在需要 CfC `.pt` / 页面视觉分类器时）

- **不安装 PyTorch 也能完整使用**：主服务、Web 控制台、PP-OCRv6_medium OCR、OpenCV 5.0 模板匹配与图文联合识别、`model_v1` / `model_v2` 策略模型、百鬼棋局 `chess_pro` 策略引擎、嵌入式任务资产库。
- 本部署包已内置 **58 个精选 CfC 策略权重**（`experiments\\`）与 `vision\\page_classifier.pt`。如果你希望在这台新电脑上启用它们，双击 **`安装可选PyTorch_CPU.bat`** 一键安装 PyTorch CPU 版即可（为避免部署包膨胀 7 GB，未预装 CUDA 版 PyTorch）。

---

## 五、核心 HTTP 接口一览（默认 `http://127.0.0.1:22271`）

- Web 控制台：`GET /`
- Swagger 接口文档：`GET /docs`
- 服务健康检查：`GET /tomoe-ai/health`
- OCR 引擎健康与预热状态：`GET /tomoe-ai/ocr/health`
- 单行 OCR（PP-OCRv6_medium）：`POST /tomoe-ai/ocr/single-line`
- 全图/ROI 检测+识别：`POST /tomoe-ai/ocr/detect`
- OpenCV 模板匹配：`POST /tomoe-ai/vision/match`
- OpenCV + PP-OCRv6 联合画面识别：`POST /tomoe-ai/vision/recognize`
- 任务列表与状态：`GET /tomoe-ai/tasks`

---

## 六、常见问题排障

1. **双击启动后浏览器打不开 / 提示超时**
   - 打开 `models\\server.log` 查看具体报错；
   - 确认 `22271` 端口未被其他程序占用（可用 `TOMOE_PORT=22275` 换端口）。
2. **杀毒软件误报 / 拦截 `adb.exe` 或 `python.exe`**
   - 本包内的 `runtime\\python\\python.exe` 与 `standalone\\bin\\adb.exe` 均为官方原版二进制，将解压目录加入 Windows Defender 排除项即可。
3. **模拟器连不上**
   - 确认模拟器已完全启动并在模拟器设置中打开「ADB 调试」；
   - 重新双击 `配置模拟器.bat` 查看 `adb devices` 输出。
4. **完全脱离旧电脑路径**
   - 本包所有状态文件均保存在当前目录的 `data\\` 与 `models\\` 下，不读取也不写入旧电脑的 `F:\\tomoe-ai`、`F:\\tomoe-bot` 或桌面 OAS 目录。
"""
    (out_dir / "部署说明.md").write_text(readme, encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


_PRECOMPRESSED_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".zip", ".gz", ".bz2", ".xz",
    ".whl", ".pt", ".npz", ".7z",
})


def _create_zip(out_dir: Path, zip_path: Path) -> tuple[int, int]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    root_name = out_dir.name
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        for p in sorted(out_dir.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(out_dir).parts
            if "__pycache__" in rel_parts or p.suffix.lower() in {".pyc", ".pyo"}:
                continue
            arcname = f"{root_name}/{p.relative_to(out_dir).as_posix()}"
            ctype = zipfile.ZIP_STORED if p.suffix.lower() in _PRECOMPRESSED_EXTS else zipfile.ZIP_DEFLATED
            zf.write(p, arcname, compress_type=ctype)
            count += 1
    return count, zip_path.stat().st_size


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Build portable Windows deployment package for Tomoe AI")
    ap.add_argument("--out-dir", type=Path, default=WORKSPACE / "dist" / "tomoe-ai-portable")
    ap.add_argument("--zip-path", type=Path, default=WORKSPACE / "dist" / "tomoe-ai-portable-win64.zip")
    ap.add_argument("--python-base", type=str, default=None)
    ap.add_argument("--venv-site-packages", type=str, default=None)
    ap.add_argument("--skip-zip", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    py_base = _detect_python_base(args.python_base)
    venv_sp = _detect_site_packages(args.venv_site_packages)

    import cv2
    import onnxruntime as ort

    out_dir: Path = args.out_dir.resolve()
    if out_dir.exists():
        print(f"[1/5] Cleaning previous build dir: {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[2/5] Bundling portable Python 3.13 runtime from {py_base} + lean site-packages ...")
    rt_stats = _copy_python_runtime(py_base, venv_sp, out_dir)
    print(f"      runtime/python: {rt_stats['files']} files, {rt_stats['size_mb']:.1f} MB "
          f"(kept {rt_stats['kept_site_entries']} site entries, skipped {rt_stats['skipped_site_entries']} training bloat)")

    print("[3/5] Copying Tomoe AI code, assets, models (PP-OCRv6 + v4 + 58 active CfC) & clean configs ...")
    app_stats = _copy_app_and_models(out_dir)
    for k, v in app_stats.items():
        print(f"      {k:24s}: {v}")

    build_meta = {
        "package": "tomoe-ai-portable-win64",
        "built_at": datetime.now(TZ).replace(microsecond=0).isoformat(),
        "python_version": sys.version.split()[0],
        "opencv_version": cv2.__version__,
        "onnxruntime_version": ort.__version__,
        "default_ocr": "PP-OCRv6_medium",
        "uses_oas_22268": False,
        "runtime": rt_stats,
        "components": app_stats,
    }

    print("[4/5] Generating portable Windows launchers, scripts & 部署说明.md ...")
    _write_launchers_and_docs(out_dir, build_meta)

    total_files = 0
    total_bytes = 0
    for p in out_dir.rglob("*"):
        if p.is_file():
            total_files += 1
            total_bytes += p.stat().st_size
    build_meta["total_unpacked_files"] = total_files
    build_meta["total_unpacked_mb"] = round(total_bytes / (1024 * 1024), 2)
    (out_dir / "package_manifest.json").write_text(
        json.dumps(build_meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if not args.skip_zip:
        print(f"[5/5] Creating compressed archive: {args.zip_path} ...")
        z_files, z_bytes = _create_zip(out_dir, args.zip_path)
        z_sha = _sha256_file(args.zip_path)
        checksum_file = args.zip_path.parent / "SHA256SUMS.txt"
        checksum_file.write_text(f"{z_sha}  {args.zip_path.name}\n", encoding="utf-8")
        print(f"      archive: {z_files} files, {z_bytes / (1024 * 1024):.1f} MB, sha256={z_sha[:16]}...")
    else:
        print("[5/5] Skipped zip creation (--skip-zip).")

    elapsed = time.monotonic() - t0
    print(f"\nDONE in {elapsed:.1f}s -> unpacked: {out_dir} ({build_meta['total_unpacked_mb']:.1f} MB, {total_files} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
