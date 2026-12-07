"""Device profiles for tomoe-ai standalone (no OAS).

Supports machine-specific overrides via ``data/profiles.json`` or environment
variables (``TOMOE_TOMOE1_SERIAL``, ``TOMOE_TOMOE2_SERIAL``, ``TOMOE_ADB_PATH``)
so portable deployments on other Windows PCs can bind any emulator ADB serial.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
STANDALONE = Path(__file__).resolve().parent
BUNDLED_ADB = STANDALONE / "bin" / "adb.exe"
PROFILES_CONFIG = ROOT / "data" / "profiles.json"
OAS_CONFIG_DIR = ROOT / "oas_embedded" / "config"

PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")

# No machine-specific emulator profiles are hardcoded here.
# Local instances are discovered automatically (MuMu / LDPlayer / ADB) and
# optional user bindings are read from ``data/profiles.json`` or local
# ``oas_embedded/config/*.json``.
PROFILES: dict[str, dict] = {}


def _load_file_overrides(config_path: Optional[Path] = None) -> dict:
    p = Path(config_path) if config_path is not None else PROFILES_CONFIG
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_file_overrides(data: dict, config_path: Optional[Path] = None) -> Path:
    p = Path(config_path) if config_path is not None else PROFILES_CONFIG
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def _infer_oas_provider_and_index(dev: dict, serial: str) -> tuple[str, Optional[str]]:
    emu_type = str(dev.get("emulatorinfo_type") or "").strip().lower()
    emu_name = str(dev.get("emulatorinfo_name") or "").strip()
    m_mumu_port = re.fullmatch(r"127\.0\.0\.1:(\d+)", serial)
    if "mumu" in emu_type or emu_name.lower().startswith("mumu"):
        vm_idx: Optional[str] = None
        m_idx = re.search(r"-(\d+)$", emu_name)
        if m_idx:
            vm_idx = m_idx.group(1)
        elif m_mumu_port:
            port = int(m_mumu_port.group(1))
            if port >= 16384 and (port - 16384) % 32 == 0 and 0 <= (port - 16384) // 32 < 64:
                vm_idx = str((port - 16384) // 32)
        return "mumu", vm_idx
    if "ldplayer" in emu_type or emu_name.lower().startswith("ldplayer"):
        m_idx = re.search(r"-(\d+)$", emu_name)
        return "ldplayer", (m_idx.group(1) if m_idx else None)
    if m_mumu_port:
        port = int(m_mumu_port.group(1))
        if port >= 16384 and (port - 16384) % 32 == 0 and 0 <= (port - 16384) // 32 < 64:
            return "mumu", str((port - 16384) // 32)
    return "adb", None


def _load_oas_serials() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not OAS_CONFIG_DIR.is_dir():
        return out
    for cfg_file in sorted(OAS_CONFIG_DIR.glob("*.json")):
        if cfg_file.name == "template.json":
            continue
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
            dev = ((raw or {}).get("script") or {}).get("device") or {}
            serial = str(dev.get("serial") or "").strip()
            if serial and serial.lower() != "auto":
                provider, vm_idx = _infer_oas_provider_and_index(dev, serial)
                entry: dict = {
                    "serial": serial,
                    "label": str(dev.get("emulatorinfo_name") or cfg_file.stem).strip() or cfg_file.stem,
                    "provider": provider,
                    "adb": str(BUNDLED_ADB),
                }
                if vm_idx is not None:
                    entry["vm_index"] = vm_idx
                    if provider == "mumu":
                        entry["mumu_instance"] = vm_idx
                out[cfg_file.stem] = entry
        except Exception:
            continue
    return out


def save_profile_override(
    name: str,
    serial: str,
    *,
    label: Optional[str] = None,
    provider: str = "adb",
    vm_index: Optional[str] = None,
    mumu_root: Optional[str] = None,
    ld_console: Optional[str] = None,
    adb: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> dict:
    clean_name = str(name or "").strip()
    clean_serial = str(serial or "").strip()
    if not PROFILE_NAME_RE.fullmatch(clean_name):
        raise ValueError("实例名称仅支持字母/数字/下划线/点/短横线，长度 1~48")
    if not clean_serial or clean_serial.lower() == "auto" or any(ch.isspace() for ch in clean_serial):
        raise ValueError("ADB 序列号不能为空，不能为 auto，且不能包含空白字符")
    clean_provider = str(provider or "adb").strip().lower()
    if clean_provider not in ("mumu", "ldplayer", "adb", "profile"):
        clean_provider = "adb"

    data = _load_file_overrides(config_path)
    entry: dict = {
        "serial": clean_serial,
        "label": str(label or clean_name).strip() or clean_name,
        "provider": clean_provider,
    }
    if vm_index is not None and str(vm_index).strip() != "":
        entry["vm_index"] = str(vm_index).strip()
        if clean_provider == "mumu":
            entry["mumu_instance"] = str(vm_index).strip()
    if mumu_root:
        entry["mumu_root"] = str(mumu_root).strip()
    if ld_console:
        entry["ld_console"] = str(ld_console).strip()
    if adb:
        entry["adb"] = str(adb).strip()
    data[clean_name] = entry
    _save_file_overrides(data, config_path)
    return {clean_name: entry}


def delete_profile_override(name: str, *, config_path: Optional[Path] = None) -> bool:
    clean_name = str(name or "").strip()
    if not clean_name:
        return False
    data = _load_file_overrides(config_path)
    if clean_name not in data:
        return False
    del data[clean_name]
    _save_file_overrides(data, config_path)
    return True


def all_profiles(
    *,
    include_mumu_discovery: bool = True,
    include_ld_discovery: bool = True,
    include_oas_configs: bool = True,
    config_path: Optional[Path] = None,
) -> dict[str, dict]:
    merged: dict[str, dict] = {k: dict(v) for k, v in PROFILES.items()}
    if include_oas_configs:
        for name, cfg in _load_oas_serials().items():
            if name not in merged:
                merged[name] = dict(cfg)
    if include_mumu_discovery:
        try:
            from server.emulator_manager import (
                find_mumu_manager,
                query_mumu_instances,
                _mumu_serial_for_row,
                _safe_profile_name,
            )
            mgr = find_mumu_manager()
            if mgr is not None:
                known_serials = {str(v.get("serial") or "") for v in merged.values()}
                for row in query_mumu_instances(mgr):
                    vm_idx = str(row.get("index") if row.get("index") is not None else "").strip()
                    name = str(row.get("name") or f"MuMu-{vm_idx}").strip()
                    serial = _mumu_serial_for_row(row)
                    if not serial:
                        continue
                    prof_name = name if name in merged else _safe_profile_name(name, vm_idx)
                    if prof_name not in merged and serial not in known_serials:
                        merged[prof_name] = {
                            "serial": serial,
                            "label": name,
                            "provider": "mumu",
                            "adb": str(BUNDLED_ADB),
                            "mumu_instance": vm_idx,
                            "vm_index": vm_idx,
                        }
                        known_serials.add(serial)
        except Exception:
            pass
    if include_ld_discovery:
        try:
            from server.emulator_manager import (
                find_ld_console,
                query_ld_instances,
                _safe_profile_name,
            )
            ldc = find_ld_console()
            if ldc is not None:
                known_serials = {str(v.get("serial") or "") for v in merged.values()}
                for row in query_ld_instances(ldc):
                    vm_idx = str(row.get("index") if row.get("index") is not None else "").strip()
                    name = str(row.get("name") or f"LDPlayer-{vm_idx}").strip()
                    serial = str(row.get("serial") or "").strip()
                    if not serial:
                        continue
                    prof_name = name if name in merged else _safe_profile_name(name, vm_idx, prefix="ld")
                    if prof_name not in merged and serial not in known_serials:
                        merged[prof_name] = {
                            "serial": serial,
                            "label": name,
                            "provider": "ldplayer",
                            "adb": str(BUNDLED_ADB),
                            "vm_index": vm_idx,
                            "ld_console": str(ldc),
                        }
                        known_serials.add(serial)
        except Exception:
            pass
    overrides = _load_file_overrides(config_path)
    for name, cfg in overrides.items():
        if name.startswith("_") or not isinstance(cfg, dict):
            continue
        base = dict(merged.get(name, {"label": name, "provider": "adb", "adb": str(BUNDLED_ADB)}))
        for key in ("serial", "label", "adb", "provider", "vm_index", "mumu_root", "mumu_instance", "ld_console"):
            if key in cfg and cfg[key] not in (None, ""):
                base[key] = cfg[key]
        if str(base.get("adb", "")).strip().lower() in ("", "auto", "bundled"):
            base["adb"] = str(BUNDLED_ADB)
        merged[name] = base
    env_adb = os.environ.get("TOMOE_ADB_PATH", "").strip()
    for name, cfg in merged.items():
        env_key = re.sub(r"[^A-Za-z0-9]+", "_", name.upper())
        env_serial = os.environ.get(f"TOMOE_{env_key}_SERIAL", "").strip()
        if env_serial:
            cfg["serial"] = env_serial
        if env_adb:
            cfg["adb"] = env_adb
    return merged


def resolve_serial(name: str, *, allow_discovery: bool = False) -> Optional[str]:
    """Resolve the exact configured ADB serial for a profile (never returns 'auto')."""
    clean = str(name or "").strip()
    if not clean:
        return None
    merged = all_profiles(
        include_mumu_discovery=allow_discovery,
        include_ld_discovery=allow_discovery,
        include_oas_configs=True,
    )
    row = merged.get(clean)
    if not row:
        return None
    serial = str(row.get("serial") or "").strip()
    return serial if serial and serial.lower() != "auto" else None


def profile(name: str) -> dict:
    merged = all_profiles()
    if name not in merged:
        raise KeyError(f"unknown profile {name!r}; known={sorted(merged)}")
    p = dict(merged[name])
    adb = Path(p["adb"])
    if not adb.is_file():
        raise FileNotFoundError(f"bundled adb missing: {adb}")
    return p
