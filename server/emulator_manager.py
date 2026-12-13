"""Multi-emulator discovery and automatic emulator + Onmyoji game launcher.

Supports multiple MuMu emulator instances running in parallel, where each
emulator runs its own Onmyoji game client (e.g. tomoe1 on 127.0.0.1:16384,
tomoe2 on 127.0.0.1:16448, and any additional MuMu instances).

Safety guarantees:
- Read-only `list_instances()` never launches or clicks anything.
- `ensure_ready()` ONLY launches the target emulator VM (via MuMuManager)
  and/or brings its installed Onmyoji app package to foreground (via ADB /
  MuMuManager). It NEVER sends in-game touch inputs (no login/pay/shop/gacha).
- Per-instance locks prevent concurrent double-launches of the same emulator.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Optional

WORKSPACE = Path(__file__).resolve().parents[1]
OAS_CONFIG_DIR = WORKSPACE / "oas_embedded" / "config"
BUNDLED_ADB = WORKSPACE / "standalone" / "bin" / "adb.exe"

ONMYOJI_PKG_PRIORITY = (
    "com.netease.onmyoji.wyzymnqsd_cps",
    "com.netease.onmyoji",
    "com.netease.onmyoji.bili",
    "com.netease.onmyoji.huawei",
    "com.netease.onmyoji.mi",
    "com.netease.onmyoji.nearme.gamecenter",
    "com.netease.onmyoji.vivo",
    "com.netease.onmyoji.m4399",
    "com.tencent.tmgp.yys.zqb",
    "com.netease.onmyoji.uc",
    "com.netease.onmyoji.qihoo",
)

# Valid values accepted by oas_embedded.tasks.Script.config_device.PackageName enum
_OAS_VALID_PACKAGE_NAMES = frozenset({
    "auto",
    "com.netease.onmyoji.wyzymnqsd_cps",
    "com.netease.onmyoji.mi",
    "com.netease.onmyoji",
    "com.netease.onmyoji.huawei",
    "com.netease.onmyoji.bili",
    "com.netease.onmyoji.vivo",
    "com.netease.onmyoji.m4399",
    "com.netease.onmyoji.nearme.gamecenter",
    "com.tencent.tmgp.yys.zqb",
})

_INSTANCE_LOCKS_GUARD = threading.Lock()
_INSTANCE_LOCKS: dict[str, threading.Lock] = {}


def _lock_for(key: str) -> threading.Lock:
    with _INSTANCE_LOCKS_GUARD:
        lock = _INSTANCE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INSTANCE_LOCKS[key] = lock
        return lock


def _run_hidden(cmd: list[str], *, timeout: float = 15.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        capture_output=True,
        timeout=timeout,
        check=False,
        cwd=str(WORKSPACE),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _decode(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    for enc in ("utf-8", "gbk"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace")


def resolve_adb_path() -> Optional[str]:
    env_adb = (os.environ.get("TOMOE_ADB_PATH") or "").strip().strip('"')
    if env_adb and Path(env_adb).is_file():
        return str(Path(env_adb).resolve())
    if BUNDLED_ADB.is_file():
        return str(BUNDLED_ADB.resolve())
    found = shutil.which("adb")
    return found


def _manager_from_root(root: Path) -> Optional[Path]:
    for rel in (
        Path("nx_main") / "MuMuManager.exe",
        Path("shell") / "MuMuManager.exe",
        Path("MuMuManager.exe"),
    ):
        cand = root / rel
        if cand.is_file():
            return cand.resolve()
    return None


def _registry_mumu_roots() -> list[Path]:
    if os.name != "nt":
        return []
    roots: list[Path] = []
    try:
        import winreg  # type: ignore[import-not-found]
    except Exception:
        return roots
    hives = (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    for hive, subkey in hives:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                n_sub, _, _ = winreg.QueryInfoKey(key)
                for idx in range(n_sub):
                    try:
                        name = winreg.EnumKey(key, idx)
                        with winreg.OpenKey(key, name) as item:
                            disp, _ = winreg.QueryValueEx(item, "DisplayName")
                            if "mumu" not in str(disp).lower():
                                continue
                            loc, _ = winreg.QueryValueEx(item, "InstallLocation")
                            loc_str = str(loc or "").strip().strip('"')
                            if loc_str:
                                roots.append(Path(loc_str))
                    except OSError:
                        continue
        except OSError:
            continue
    return roots


def find_mumu_manager() -> Optional[Path]:
    env_mgr = (os.environ.get("TOMOE_MUMU_MANAGER") or "").strip().strip('"')
    if env_mgr and Path(env_mgr).is_file():
        return Path(env_mgr).resolve()

    candidate_roots: list[Path] = []
    env_root = (os.environ.get("TOMOE_MUMU_ROOT") or "").strip().strip('"')
    if env_root:
        candidate_roots.append(Path(env_root))

    # Profiles file overrides
    prof_path = WORKSPACE / "data" / "profiles.json"
    if prof_path.is_file():
        try:
            raw = json.loads(prof_path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                for cfg in raw.values():
                    if isinstance(cfg, dict) and cfg.get("mumu_root"):
                        candidate_roots.append(Path(str(cfg["mumu_root"])))
        except Exception:
            pass

    # Embedded OAS config files (e.g. D:/MuMuPlayer/nx_main/MuMuNxMain.exe -> D:/MuMuPlayer)
    if OAS_CONFIG_DIR.is_dir():
        for cfg_file in sorted(OAS_CONFIG_DIR.glob("*.json")):
            if cfg_file.name == "template.json":
                continue
            try:
                raw = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
                emu_path = str((((raw or {}).get("script") or {}).get("device") or {}).get("emulatorinfo_path") or "").strip()
                if emu_path:
                    p = Path(emu_path)
                    candidate_roots.append(p.parent)
                    if p.parent.parent != p.parent:
                        candidate_roots.append(p.parent.parent)
            except Exception:
                continue

    candidate_roots.extend(_registry_mumu_roots())
    candidate_roots.extend([
        Path(r"D:\MuMuPlayer"),
        Path(r"C:\Program Files\Netease\MuMuPlayer-12.0"),
        Path(r"C:\Program Files\Netease\MuMu Player 12"),
        Path(r"D:\Program Files\Netease\MuMuPlayer-12.0"),
        Path(r"D:\Program Files\Netease\MuMu Player 12"),
        Path(r"C:\MuMuPlayer"),
    ])

    seen: set[str] = set()
    for root in candidate_roots:
        key = str(root).lower()
        if key in seen:
            continue
        seen.add(key)
        mgr = _manager_from_root(root)
        if mgr is not None:
            return mgr
    return None


def parse_mumu_info_output(text: str) -> list[dict[str, Any]]:
    raw_text = (text or "").strip()
    if not raw_text:
        return []
    start = raw_text.find("{")
    if start < 0:
        return []
    try:
        data = json.loads(raw_text[start:])
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    # Single-instance JSON response has "index" at top-level; multi-instance is {"0": {...}, "2": {...}}.
    if "index" in data and ("name" in data or "player_state" in data or "is_process_started" in data):
        rows = [data]
    else:
        rows = [v for v in data.values() if isinstance(v, dict) and ("index" in v or "name" in v)]
    rows.sort(key=lambda r: int(str(r.get("index", "9999"))) if str(r.get("index", "")).isdigit() else 9999)
    return rows


def query_mumu_instances(
    manager_path: Optional[Path] = None,
    *,
    vm_index: Optional[str | int] = None,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> list[dict[str, Any]]:
    mgr = manager_path or find_mumu_manager()
    if mgr is None or not Path(mgr).is_file():
        return []
    target = "all" if vm_index is None else str(vm_index)
    try:
        res = runner([str(mgr), "info", "-v", target], timeout=10.0)
    except Exception:
        return []
    return parse_mumu_info_output(_decode(res.stdout))


def _mumu_serial_for_row(row: dict[str, Any]) -> str:
    host = str(row.get("adb_host_ip") or "127.0.0.1").strip() or "127.0.0.1"
    port = row.get("adb_port")
    if isinstance(port, int) and port > 0:
        return f"{host}:{port}"
    if isinstance(port, str) and port.isdigit() and int(port) > 0:
        return f"{host}:{int(port)}"
    idx_raw = str(row.get("index") or "").strip()
    if idx_raw.isdigit():
        return f"127.0.0.1:{16384 + 32 * int(idx_raw)}"
    return ""


def _vm_index_from_serial(serial: str) -> Optional[str]:
    m = re.fullmatch(r"127\.0\.0\.1:(\d+)", str(serial or "").strip())
    if not m:
        return None
    port = int(m.group(1))
    if port >= 16384 and (port - 16384) % 32 == 0:
        idx = (port - 16384) // 32
        if 0 <= idx < 64:
            return str(idx)
    return None


def _ld_console_from_root(root: Path) -> Optional[Path]:
    for name in ("ldconsole.exe", "dnconsole.exe"):
        cand = root / name
        if cand.is_file():
            return cand.resolve()
    return None


def _registry_ld_roots() -> list[Path]:
    if os.name != "nt":
        return []
    roots: list[Path] = []
    try:
        import winreg  # type: ignore[import-not-found]
    except Exception:
        return roots
    hives = (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    for hive, subkey in hives:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                n_sub, _, _ = winreg.QueryInfoKey(key)
                for idx in range(n_sub):
                    try:
                        name = winreg.EnumKey(key, idx)
                        with winreg.OpenKey(key, name) as item:
                            disp, _ = winreg.QueryValueEx(item, "DisplayName")
                            low = str(disp).lower()
                            if not any(tok in low for tok in ("ldplayer", "leidian", "雷电")):
                                continue
                            loc, _ = winreg.QueryValueEx(item, "InstallLocation")
                            loc_str = str(loc or "").strip().strip('"')
                            if loc_str:
                                roots.append(Path(loc_str))
                    except OSError:
                        continue
        except OSError:
            continue
    return roots


def find_ld_console() -> Optional[Path]:
    env_ld = (os.environ.get("TOMOE_LD_CONSOLE") or "").strip().strip('"')
    if env_ld and Path(env_ld).is_file():
        return Path(env_ld).resolve()

    candidate_roots: list[Path] = []
    env_root = (os.environ.get("TOMOE_LD_ROOT") or "").strip().strip('"')
    if env_root:
        candidate_roots.append(Path(env_root))

    prof_path = WORKSPACE / "data" / "profiles.json"
    if prof_path.is_file():
        try:
            raw = json.loads(prof_path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                for cfg in raw.values():
                    if not isinstance(cfg, dict):
                        continue
                    ldc = str(cfg.get("ld_console") or "").strip()
                    if ldc:
                        p = Path(ldc)
                        if p.is_file():
                            return p.resolve()
                        candidate_roots.append(p)
        except Exception:
            pass

    candidate_roots.extend(_registry_ld_roots())
    candidate_roots.extend([
        Path(r"D:\leidian\LDPlayer9"),
        Path(r"C:\leidian\LDPlayer9"),
        Path(r"D:\LDPlayer\LDPlayer9"),
        Path(r"C:\LDPlayer\LDPlayer9"),
        Path(r"D:\leidian\LDPlayer4.0"),
        Path(r"C:\leidian\LDPlayer4.0"),
        Path(r"E:\leidian\LDPlayer9"),
        Path(r"F:\leidian\LDPlayer9"),
    ])

    seen: set[str] = set()
    for root in candidate_roots:
        key = str(root).lower()
        if key in seen:
            continue
        seen.add(key)
        found = _ld_console_from_root(root)
        if found is not None:
            return found
    return None


def _ld_serial_candidates(vm_index: str | int) -> list[str]:
    try:
        idx = int(str(vm_index).strip())
    except (TypeError, ValueError):
        return []
    if idx < 0:
        return []
    return [f"emulator-{5554 + 2 * idx}", f"127.0.0.1:{5555 + 2 * idx}"]


def parse_ld_list2_output(text: str) -> list[dict[str, Any]]:
    """Parse `ldconsole.exe list2` CSV output: index,title,top_hwnd,bind_hwnd,android_started,pid,vbox_pid,w,h,dpi."""
    rows: list[dict[str, Any]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or "," not in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        idx = parts[0]
        title = parts[1] or f"LDPlayer-{idx}"
        android_started = parts[4] == "1"
        pid = int(parts[5]) if len(parts) > 5 and parts[5].lstrip("-").isdigit() and int(parts[5]) > 0 else None
        vbox_pid = int(parts[6]) if len(parts) > 6 and parts[6].lstrip("-").isdigit() and int(parts[6]) > 0 else None
        width = int(parts[7]) if len(parts) > 7 and parts[7].isdigit() else 0
        height = int(parts[8]) if len(parts) > 8 and parts[8].isdigit() else 0
        running = android_started or pid is not None or vbox_pid is not None
        cands = _ld_serial_candidates(idx)
        res_str = f"{width}x{height}" if width > 0 and height > 0 else ""
        res_ok = (width == 1280 and height == 720) or (width == 720 and height == 1280) if res_str else None
        rows.append({
            "index": idx,
            "name": title,
            "serial": cands[0] if cands else "",
            "serial_candidates": cands,
            "is_process_started": running,
            "is_android_started": android_started,
            "player_state": "start_finished" if android_started else ("running" if running else "stopped"),
            "pid": pid or vbox_pid,
            "resolution": res_str,
            "resolution_ok": res_ok,
        })
    rows.sort(key=lambda r: int(r["index"]))
    return rows


def query_ld_instances(
    ld_console_path: Optional[Path] = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> list[dict[str, Any]]:
    ldc = ld_console_path or find_ld_console()
    if ldc is None or not Path(ldc).is_file():
        return []
    try:
        res = runner([str(ldc), "list2"], timeout=10.0)
    except Exception:
        return []
    return parse_ld_list2_output(_decode(res.stdout))


def _safe_profile_name(name: str, vm_index: Optional[str], *, prefix: str = "mumu") -> str:
    clean = str(name or "").strip()
    if clean and re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", clean):
        return clean
    if vm_index is not None and str(vm_index).strip().isdigit():
        return f"{prefix}-{int(str(vm_index).strip())}"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", clean).strip("._-")
    if safe:
        return safe[:48]
    return f"{prefix}-0"


def read_vm_boot_id(
    serial: str,
    *,
    adb_path: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> str:
    """Read the Android kernel's per-boot UUID (/proc/sys/kernel/random/boot_id).

    Two ADB serials (e.g. MuMu's 127.0.0.1:16384, 127.0.0.1:5555, and 127.0.0.1:7555)
    that forward to the exact same running VM always return the exact same boot_id,
    whereas two distinct VMs (even cloned ones) always have different boot_ids.
    """
    rc, out = adb_shell(
        serial,
        "cat",
        "/proc/sys/kernel/random/boot_id",
        adb_path=adb_path,
        timeout=4.0,
        runner=runner,
    )
    if rc != 0 or not out:
        return ""
    for line in out.splitlines():
        token = line.strip()
        if token and re.fullmatch(r"[0-9a-fA-F-]{8,64}", token):
            return token.lower()
    return ""


def _instance_dedup_rank(entry: dict[str, Any]) -> int:
    source = str(entry.get("source") or "").strip().lower()
    profile = str(entry.get("profile") or "").strip()
    if source in ("mumu", "ldplayer"):
        return 0
    if source == "profile" and not profile.startswith("adb-"):
        return 1
    if source == "profile":
        return 2
    return 3


def _deduplicate_instances(
    instances: list[dict[str, Any]],
    *,
    mumu_soft_aliases: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Collapse multiple ADB port aliases pointing to the exact same running Android VM."""
    soft = mumu_soft_aliases or set()
    by_boot_id: dict[str, int] = {}
    kept: list[dict[str, Any]] = []

    for entry in instances:
        boot_id = str(entry.pop("_boot_id", "") or "").strip()
        serial = str(entry.get("serial") or "").strip()
        source = str(entry.get("source") or "").strip().lower()

        if boot_id:
            prev_idx = by_boot_id.get(boot_id)
            if prev_idx is None:
                by_boot_id[boot_id] = len(kept)
                kept.append(entry)
                continue
            existing = kept[prev_idx]
            if _instance_dedup_rank(entry) < _instance_dedup_rank(existing):
                # Prefer native MuMu/LDPlayer entry over an earlier profile/ADB entry.
                dropped_serial = str(existing.get("serial") or "").strip()
                aliases = list(existing.get("alias_serials") or [])
                if dropped_serial and dropped_serial != serial and dropped_serial not in aliases:
                    aliases.append(dropped_serial)
                if aliases:
                    entry["alias_serials"] = aliases
                kept[prev_idx] = entry
            else:
                if serial and serial != str(existing.get("serial") or "").strip():
                    aliases = list(existing.get("alias_serials") or [])
                    if serial not in aliases:
                        aliases.append(serial)
                    existing["alias_serials"] = aliases
            continue

        # Fallback when boot_id could not be read (e.g. mock runner / offline fallback):
        # suppress generic ADB discovery entries on known MuMu compatibility ports.
        if source == "adb" and serial in soft:
            continue
        kept.append(entry)

    return kept


def inspect_resolution(
    serial: str,
    *,
    adb_path: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> dict[str, Any]:
    rc, out = adb_shell(serial, "wm", "size", adb_path=adb_path, timeout=5.0, runner=runner)
    if rc != 0 or not out:
        return {}
    # Prefer Override size over Physical size when both are reported.
    m = re.search(r"Override size:\s*(\d+)x(\d+)", out) or re.search(r"Physical size:\s*(\d+)x(\d+)", out)
    if not m:
        return {}
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0:
        return {}
    return {
        "resolution": f"{w}x{h}",
        "resolution_ok": (w == 1280 and h == 720) or (w == 720 and h == 1280),
    }


def adb_devices(
    adb_path: Optional[str] = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> dict[str, str]:
    adb = adb_path or resolve_adb_path()
    if not adb:
        return {}
    try:
        res = runner([adb, "devices"], timeout=8.0)
    except Exception:
        return {}
    if res.returncode != 0:
        return {}
    out: dict[str, str] = {}
    for line in _decode(res.stdout).splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and not line.startswith("*"):
            out[parts[0]] = parts[1]
    return out


def adb_connect(
    serial: str,
    adb_path: Optional[str] = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> bool:
    adb = adb_path or resolve_adb_path()
    if not adb or not serial:
        return False
    if re.fullmatch(r"127\.0\.0\.1:\d+", serial):
        cur_state = adb_devices(adb, runner=runner).get(serial)
        if cur_state == "offline":
            try:
                runner([adb, "disconnect", serial], timeout=6.0)
            except Exception:
                pass
        try:
            runner([adb, "connect", serial], timeout=8.0)
        except Exception:
            pass
    return adb_devices(adb, runner=runner).get(serial) == "device"


def adb_shell(
    serial: str,
    *args: str,
    adb_path: Optional[str] = None,
    timeout: float = 8.0,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> tuple[int, str]:
    adb = adb_path or resolve_adb_path()
    if not adb or not serial:
        return -1, ""
    try:
        res = runner([adb, "-s", serial, "shell", *args], timeout=timeout)
        return res.returncode, (_decode(res.stdout) + "\n" + _decode(res.stderr)).strip()
    except Exception as exc:
        return -1, str(exc)


def choose_onmyoji_package(packages: list[str], preferred: Optional[str] = None) -> Optional[str]:
    cleaned = [p.strip() for p in packages if p and p.strip()]
    if not cleaned:
        return None
    if preferred and preferred in cleaned:
        return preferred
    for cand in ONMYOJI_PKG_PRIORITY:
        if cand in cleaned:
            return cand
    for pkg in cleaned:
        if pkg.startswith("com.netease.onmyoji"):
            return pkg
    return cleaned[0]


def _detect_onmyoji_packages_checked(
    serial: str,
    adb_path: Optional[str] = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> tuple[list[str], bool, str]:
    rc, text = adb_shell(serial, "pm", "list", "packages", "onmyoji", adb_path=adb_path, timeout=8.0, runner=runner)
    pkgs: list[str] = []
    if rc == 0:
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("package:"):
                pkg = line.split("package:", 1)[1].strip()
                if pkg and pkg not in pkgs:
                    pkgs.append(pkg)
    if pkgs:
        return pkgs, True, ""
    rc2, text2 = adb_shell(serial, "pm", "list", "packages", adb_path=adb_path, timeout=10.0, runner=runner)
    if rc2 == 0:
        for line in text2.splitlines():
            line = line.strip()
            if line.startswith("package:"):
                pkg = line.split("package:", 1)[1].strip()
                low = pkg.lower()
                if ("onmyoji" in low or pkg == "com.tencent.tmgp.yys.zqb") and pkg not in pkgs:
                    pkgs.append(pkg)
    shell_ok = (rc == 0) or (rc2 == 0)
    err = "" if shell_ok else (text2 or text or f"adb_shell_rc={rc2}")
    return pkgs, shell_ok, err


def detect_onmyoji_packages(
    serial: str,
    adb_path: Optional[str] = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> list[str]:
    pkgs, _, _ = _detect_onmyoji_packages_checked(serial, adb_path=adb_path, runner=runner)
    return pkgs


def _foreground_has_package(dump_text: str, pkg: str) -> bool:
    if not dump_text or not pkg:
        return False
    for line in dump_text.splitlines():
        if any(marker in line for marker in ("mCurrentFocus", "mFocusedApp", "mResumedActivity", "topResumedActivity")):
            if pkg in line:
                return True
    return False


def inspect_game_state(
    serial: str,
    *,
    preferred_package: Optional[str] = None,
    adb_path: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> dict[str, Any]:
    pkgs, shell_ok, shell_err = _detect_onmyoji_packages_checked(serial, adb_path=adb_path, runner=runner)
    pkg = choose_onmyoji_package(pkgs, preferred=preferred_package)
    if not pkg:
        if not shell_ok:
            return {
                "game_package": None,
                "installed_onmyoji_packages": [],
                "game_alive": False,
                "game_foreground": False,
                "game_pids": [],
                "game_state": "adb_offline",
                "adb_shell_error": shell_err,
            }
        return {
            "game_package": None,
            "installed_onmyoji_packages": [],
            "game_alive": False,
            "game_foreground": False,
            "game_pids": [],
            "game_state": "not_installed",
        }

    # If multiple Onmyoji packages are installed and no explicit preference was given,
    # prefer whichever package is actually running / in foreground right now.
    candidates = [pkg]
    if not preferred_package and len(pkgs) > 1:
        candidates = [pkg] + [p for p in pkgs if p != pkg]

    chosen_pkg = pkg
    pids: list[str] = []
    alive = False
    foreground = False
    win_out_cache: Optional[str] = None
    act_out_cache: Optional[str] = None

    for cand in candidates:
        rc_pid, out_pid = adb_shell(serial, "pidof", cand, adb_path=adb_path, timeout=6.0, runner=runner)
        cand_pids = [tok for tok in out_pid.split() if tok.isdigit()] if rc_pid == 0 else []
        if not cand_pids:
            continue
        if win_out_cache is None:
            _, win_out_cache = adb_shell(serial, "dumpsys", "window", adb_path=adb_path, timeout=8.0, runner=runner)
        cand_fg = _foreground_has_package(win_out_cache, cand)
        if not cand_fg:
            if act_out_cache is None:
                _, act_out_cache = adb_shell(serial, "dumpsys", "activity", "activities", adb_path=adb_path, timeout=8.0, runner=runner)
            cand_fg = _foreground_has_package(act_out_cache, cand)
        if cand_fg:
            chosen_pkg, pids, alive, foreground = cand, cand_pids, True, True
            break
        if not alive:
            chosen_pkg, pids, alive, foreground = cand, cand_pids, True, False

    state = "foreground" if (alive and foreground) else ("background" if alive else "not_running")
    return {
        "game_package": chosen_pkg,
        "installed_onmyoji_packages": pkgs,
        "game_alive": alive,
        "game_foreground": foreground,
        "game_pids": pids,
        "game_state": state,
    }


def _resolve_mumu_vm_name(vm_index: str | int, mumu_manager: Optional[Path] = None) -> str:
    idx = int(str(vm_index))
    if mumu_manager is not None:
        try:
            vms_dir = mumu_manager.parent.parent / "vms"
            if vms_dir.is_dir():
                suffix = f"-{idx}"
                matches = sorted(
                    d.name for d in vms_dir.iterdir()
                    if d.is_dir() and d.name.endswith(suffix)
                    and (d.name.startswith("MuMuPlayer") or d.name.startswith("YXArkNights"))
                )
                if matches:
                    return matches[0]
        except Exception:
            pass
        if mumu_manager.parent.name.lower() == "shell":
            return f"MuMuPlayer-12.0-{idx}"
    return f"MuMuPlayer-15.0-{idx}"


def _load_oas_device_configs() -> dict[str, dict[str, Any]]:
    from standalone.profiles import _infer_oas_provider_and_index

    configs: dict[str, dict[str, Any]] = {}
    if not OAS_CONFIG_DIR.is_dir():
        return configs
    for cfg_file in sorted(OAS_CONFIG_DIR.glob("*.json")):
        if cfg_file.name == "template.json":
            continue
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
            dev = ((data or {}).get("script") or {}).get("device") or {}
            serial = str(dev.get("serial") or "").strip()
            if isinstance(dev, dict) and serial and serial.lower() != "auto":
                provider, vm_idx = _infer_oas_provider_and_index(dev, serial)
                configs[cfg_file.stem] = {
                    "profile": cfg_file.stem,
                    "serial": serial,
                    "label": str(dev.get("emulatorinfo_name") or cfg_file.stem).strip() or cfg_file.stem,
                    "provider": provider,
                    "vm_index": vm_idx,
                    "package_name": str(dev.get("package_name") or "").strip(),
                    "emulatorinfo_name": str(dev.get("emulatorinfo_name") or "").strip(),
                    "emulatorinfo_path": str(dev.get("emulatorinfo_path") or "").strip(),
                }
        except Exception:
            continue
    return configs


def ensure_oas_config(
    profile_name: str,
    serial: str,
    *,
    vm_index: Optional[str] = None,
    mumu_manager: Optional[Path] = None,
    provider: str = "mumu",
    ld_console: Optional[Path] = None,
    package_name: Optional[str] = None,
) -> Optional[Path]:
    """Ensure oas_embedded/config/<profile>.json exists and stays synced with the live serial, package & emulator path."""
    if not OAS_CONFIG_DIR.is_dir() or not profile_name or not serial:
        return None
    target = OAS_CONFIG_DIR / f"{profile_name}.json"
    clean_provider = str(provider or "mumu").strip().lower()
    valid_pkg = str(package_name or "").strip()
    if valid_pkg not in _OAS_VALID_PACKAGE_NAMES or valid_pkg == "auto":
        valid_pkg = ""
    emu_exe_str = ""
    if clean_provider == "mumu" and mumu_manager is not None:
        for exe_name in ("MuMuNxMain.exe", "MuMuPlayer.exe"):
            cand = mumu_manager.parent / exe_name
            if cand.is_file():
                emu_exe_str = str(cand).replace("\\", "/")
                break
    elif clean_provider == "ldplayer" and ld_console is not None:
        for exe_name in ("dnplayer.exe", "ldconsole.exe"):
            cand = ld_console.parent / exe_name
            if cand.is_file():
                emu_exe_str = str(cand).replace("\\", "/")
                break
    if target.is_file():
        try:
            data = json.loads(target.read_text(encoding="utf-8-sig"))
            dev = data.setdefault("script", {}).setdefault("device", {})
            changed = False
            if str(dev.get("serial") or "").strip() != serial:
                dev["serial"] = serial
                dev["handle"] = ""
                changed = True
            if valid_pkg and str(dev.get("package_name") or "").strip() in ("", "auto"):
                dev["package_name"] = valid_pkg
                changed = True
            if clean_provider == "mumu" and vm_index is not None and str(vm_index).isdigit() and mumu_manager is not None:
                want_name = _resolve_mumu_vm_name(vm_index, mumu_manager)
                if str(dev.get("emulatorinfo_name") or "").strip() != want_name:
                    dev["emulatorinfo_name"] = want_name
                    changed = True
            elif clean_provider == "ldplayer" and vm_index is not None and str(vm_index).isdigit():
                want_name = f"LDPlayer-{int(str(vm_index))}"
                if str(dev.get("emulatorinfo_name") or "").strip() != want_name:
                    dev["emulatorinfo_name"] = want_name
                    changed = True
            cur_emu_path = str(dev.get("emulatorinfo_path") or "").strip()
            if emu_exe_str and (not cur_emu_path or not Path(cur_emu_path).is_file()):
                dev["emulatorinfo_path"] = emu_exe_str
                changed = True
            if changed:
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(target)
        except Exception:
            pass
        return target
    template = next(
        (p for p in (OAS_CONFIG_DIR / "template.json", OAS_CONFIG_DIR / "tomoe1.json") if p.is_file()),
        None,
    )
    if template is None:
        return None
    try:
        data = json.loads(template.read_text(encoding="utf-8-sig"))
        data["config_name"] = profile_name
        dev = data.setdefault("script", {}).setdefault("device", {})
        dev["serial"] = serial
        dev["handle"] = ""
        if valid_pkg:
            dev["package_name"] = valid_pkg
        if clean_provider == "mumu" and vm_index is not None and str(vm_index).isdigit():
            dev["emulatorinfo_name"] = _resolve_mumu_vm_name(vm_index, mumu_manager)
            dev["emulatorinfo_type"] = "MuMuPlayer12"
        elif clean_provider == "ldplayer" and vm_index is not None and str(vm_index).isdigit():
            dev["emulatorinfo_name"] = f"LDPlayer-{int(str(vm_index))}"
            dev["emulatorinfo_type"] = "LDPlayer9"
            dev["screenshot_method"] = "ADB"
        else:
            dev["emulatorinfo_name"] = profile_name
            dev["emulatorinfo_type"] = "auto"
            if clean_provider != "mumu":
                dev["screenshot_method"] = "ADB"
        if emu_exe_str:
            dev["emulatorinfo_path"] = emu_exe_str
        elif clean_provider != "mumu":
            dev["emulatorinfo_path"] = ""
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return target
    except Exception:
        return None


def _adb_profile_name_for_serial(serial: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(serial or "").strip()).strip("._-")
    return f"adb-{safe}"[:48] if safe else "adb-device"


def list_instances(
    *,
    include_game: bool = True,
    manager_path: Optional[Path] = None,
    ld_console_path: Optional[Path] = None,
    adb_path: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> list[dict[str, Any]]:
    """Discover all local emulator instances (MuMu / LDPlayer / generic ADB) and Onmyoji status (read-only)."""
    from standalone.profiles import all_profiles

    mgr = manager_path if manager_path is not None else find_mumu_manager()
    ldc = ld_console_path if ld_console_path is not None else find_ld_console()
    adb = adb_path or resolve_adb_path()
    mumu_rows = query_mumu_instances(mgr, runner=runner) if mgr else []
    ld_rows = query_ld_instances(ldc, runner=runner) if ldc else []
    known_profiles = all_profiles(
        include_mumu_discovery=False,
        include_ld_discovery=False,
        include_oas_configs=False,
    )
    oas_configs = _load_oas_device_configs()
    current_devs = adb_devices(adb, runner=runner) if adb else {}

    serial_to_profile: dict[str, str] = {}
    for prof_name, cfg in known_profiles.items():
        s = str(cfg.get("serial") or "").strip()
        if s:
            serial_to_profile[s] = prof_name
    for prof_name, cfg in oas_configs.items():
        s = str(cfg.get("serial") or "").strip()
        if s and s not in serial_to_profile:
            serial_to_profile[s] = prof_name

    instances: list[dict[str, Any]] = []
    seen_profiles: set[str] = set()
    seen_serials: set[str] = set()
    mumu_alias_serials: set[str] = set()
    mumu_soft_aliases: set[str] = set()
    any_mumu_running = False

    # 1. MuMu instances
    for row in mumu_rows:
        vm_idx = str(row.get("index") if row.get("index") is not None else "").strip()
        name = str(row.get("name") or f"MuMu-{vm_idx}").strip()
        serial = _mumu_serial_for_row(row)
        prof = (
            name if name in known_profiles or name in oas_configs
            else serial_to_profile.get(serial) or _safe_profile_name(name, vm_idx, prefix="mumu")
        )
        emu_running = bool(row.get("is_process_started"))
        android_ready = bool(row.get("is_android_started")) or str(row.get("player_state") or "") == "start_finished"
        entry: dict[str, Any] = {
            "vm_index": vm_idx,
            "name": name,
            "profile": prof,
            "serial": serial,
            "provider": "mumu",
            "android_version": str(row.get("android_version") or ""),
            "pid": row.get("pid"),
            "player_state": str(row.get("player_state") or ("running" if emu_running else "stopped")),
            "emulator_running": emu_running,
            "android_ready": android_ready,
            "adb_online": False,
            "resolution": "",
            "resolution_ok": None,
            "game_package": None,
            "installed_onmyoji_packages": [],
            "game_alive": False,
            "game_foreground": False,
            "game_pids": [],
            "game_state": "emulator_offline",
            "oas_config_exists": prof in oas_configs,
            "is_configured_profile": prof in known_profiles or prof in oas_configs,
            "source": "mumu",
        }
        instances.append(entry)
        seen_profiles.add(prof)
        if serial:
            seen_serials.add(serial)
        # MuMu 12/15 exposes multiple ADB ports for the SAME MuMuNxDevice VM:
        # - Primary: 127.0.0.1:(16384+32*idx)
        # - Always-alias: emulator-(5554+2*idx)
        # - Compat ports (verified by VM boot_id when include_game=True so a separate
        #   BlueStacks/Nox instance on 5555 is never hidden): 127.0.0.1:(5555+2*idx) and 127.0.0.1:7555.
        if (emu_running or android_ready) and vm_idx.isdigit():
            any_mumu_running = True
            idx_i = int(vm_idx)
            mumu_alias_serials.add(f"emulator-{5554 + 2 * idx_i}")
            mumu_soft_aliases.add(f"127.0.0.1:{5555 + 2 * idx_i}")
    if any_mumu_running:
        mumu_soft_aliases.add("127.0.0.1:7555")

    # 2. LDPlayer (雷电) instances
    for row in ld_rows:
        vm_idx = str(row.get("index") if row.get("index") is not None else "").strip()
        name = str(row.get("name") or f"LDPlayer-{vm_idx}").strip()
        cands = list(row.get("serial_candidates") or _ld_serial_candidates(vm_idx))
        # Prefer an already-online ADB candidate serial or a previously bound serial.
        serial = next((s for s in cands if current_devs.get(s) == "device"), None)
        if not serial:
            serial = next((s for s in cands if s in serial_to_profile), None)
        if not serial:
            serial = str(row.get("serial") or (cands[0] if cands else ""))
        prof = (
            name if name in known_profiles or name in oas_configs
            else next((serial_to_profile[s] for s in cands if s in serial_to_profile), None)
            or _safe_profile_name(name, vm_idx, prefix="ld")
        )
        if prof in seen_profiles or (serial and serial in seen_serials):
            continue
        emu_running = bool(row.get("is_process_started"))
        android_ready = bool(row.get("is_android_started"))
        entry = {
            "vm_index": vm_idx,
            "name": name,
            "profile": prof,
            "serial": serial,
            "serial_candidates": cands,
            "provider": "ldplayer",
            "android_version": "",
            "pid": row.get("pid"),
            "player_state": str(row.get("player_state") or ("running" if emu_running else "stopped")),
            "emulator_running": emu_running,
            "android_ready": android_ready,
            "adb_online": False,
            "resolution": str(row.get("resolution") or ""),
            "resolution_ok": row.get("resolution_ok"),
            "game_package": None,
            "installed_onmyoji_packages": [],
            "game_alive": False,
            "game_foreground": False,
            "game_pids": [],
            "game_state": "emulator_offline",
            "oas_config_exists": prof in oas_configs,
            "is_configured_profile": prof in known_profiles or prof in oas_configs,
            "source": "ldplayer",
        }
        instances.append(entry)
        seen_profiles.add(prof)
        for cand_s in cands:
            seen_serials.add(cand_s)
        if serial:
            seen_serials.add(serial)

    # 3. Configured profiles / OAS configs not returned by MuMuManager or ldconsole
    for prof_name, cfg in {**oas_configs, **known_profiles}.items():
        serial = str(cfg.get("serial") or "").strip()
        if prof_name in seen_profiles or (serial and serial in seen_serials):
            continue
        vm_idx = str(cfg.get("vm_index") or cfg.get("mumu_instance") or _vm_index_from_serial(serial) or "") or None
        provider = str(cfg.get("provider") or ("mumu" if vm_idx is not None and _vm_index_from_serial(serial) is not None else "adb")).strip().lower()
        instances.append({
            "vm_index": vm_idx,
            "name": str(cfg.get("label") or prof_name),
            "profile": prof_name,
            "serial": serial,
            "provider": provider,
            "android_version": "",
            "pid": None,
            "player_state": "unknown",
            "emulator_running": False,
            "android_ready": False,
            "adb_online": False,
            "resolution": "",
            "resolution_ok": None,
            "game_package": None,
            "installed_onmyoji_packages": [],
            "game_alive": False,
            "game_foreground": False,
            "game_pids": [],
            "game_state": "emulator_offline",
            "oas_config_exists": prof_name in oas_configs,
            "is_configured_profile": True,
            "source": "profile",
        })
        seen_profiles.add(prof_name)
        if serial:
            seen_serials.add(serial)

    # 4. Generic online ADB devices not claimed by MuMu, LDPlayer, or configured profiles
    for dev_serial, dev_state in sorted(current_devs.items()):
        if dev_state != "device" or dev_serial in seen_serials or dev_serial in mumu_alias_serials:
            continue
        if (not include_game or not adb) and dev_serial in mumu_soft_aliases:
            continue
        prof = serial_to_profile.get(dev_serial) or _adb_profile_name_for_serial(dev_serial)
        if prof in seen_profiles:
            continue
        instances.append({
            "vm_index": None,
            "name": dev_serial,
            "profile": prof,
            "serial": dev_serial,
            "provider": "adb",
            "android_version": "",
            "pid": None,
            "player_state": "running",
            "emulator_running": True,
            "android_ready": True,
            "adb_online": True,
            "resolution": "",
            "resolution_ok": None,
            "game_package": None,
            "installed_onmyoji_packages": [],
            "game_alive": False,
            "game_foreground": False,
            "game_pids": [],
            "game_state": "not_running",
            "oas_config_exists": prof in oas_configs,
            "is_configured_profile": prof in known_profiles or prof in oas_configs,
            "source": "adb",
        })
        seen_profiles.add(prof)
        seen_serials.add(dev_serial)

    if not include_game or not adb:
        return instances

    def _probe_one(entry: dict[str, Any]) -> None:
        serial = entry.get("serial") or ""
        cands = list(entry.get("serial_candidates") or ([serial] if serial else []))
        if not cands:
            return
        online_serial = next((s for s in cands if current_devs.get(s) == "device"), None)
        online = online_serial is not None
        if online_serial:
            entry["serial"] = online_serial
            serial = online_serial
        if not online and (entry["android_ready"] or entry["source"] == "profile"):
            # Only attempt exact loopback adb connect when the emulator is known running
            # or when its native manager wasn't available to report status.
            if entry["android_ready"] or (entry.get("provider") == "mumu" and not mgr) or (entry.get("provider") == "ldplayer" and not ldc) or entry.get("provider") == "adb":
                for cand_s in cands:
                    if adb_connect(cand_s, adb_path=adb, runner=runner):
                        entry["serial"] = cand_s
                        serial = cand_s
                        online = True
                        break
        entry["adb_online"] = online
        if online:
            entry["emulator_running"] = True
            entry["android_ready"] = True
            entry["_boot_id"] = read_vm_boot_id(serial, adb_path=adb, runner=runner)
            pref_pkg = (oas_configs.get(entry["profile"]) or {}).get("package_name") or None
            if pref_pkg == "auto":
                pref_pkg = None
            entry.update(inspect_game_state(serial, preferred_package=pref_pkg, adb_path=adb, runner=runner))
            if not entry.get("resolution"):
                res_info = inspect_resolution(serial, adb_path=adb, runner=runner)
                if res_info:
                    entry.update(res_info)
        else:
            entry["game_state"] = "emulator_offline"

    if len(instances) <= 1:
        for inst in instances:
            _probe_one(inst)
    else:
        with ThreadPoolExecutor(max_workers=min(6, len(instances))) as pool:
            list(pool.map(_probe_one, instances))

    return _deduplicate_instances(instances, mumu_soft_aliases=mumu_soft_aliases)


def resolve_targets(
    target: str | list[str] | None,
    instances: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not instances:
        return []
    if target is None:
        return [i for i in instances if i.get("is_configured_profile")] or list(instances)

    if isinstance(target, list):
        tokens = [str(t).strip() for t in target if str(t).strip()]
    else:
        raw = str(target).strip()
        if not raw or raw.lower() in ("all", "*", "全部", "所有"):
            return list(instances)
        if raw.lower() in ("configured", "profiles", "已配置"):
            return [i for i in instances if i.get("is_configured_profile")] or list(instances)
        if raw.lower() in ("running", "online", "运行中"):
            return [i for i in instances if i.get("emulator_running") or i.get("adb_online")]
        tokens = [p.strip() for p in re.split(r"[,，\s]+", raw) if p.strip()]

    matched: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        for inst in instances:
            keys = {
                str(inst.get("profile") or "").lower(),
                str(inst.get("name") or "").lower(),
                str(inst.get("serial") or "").lower(),
                str(inst.get("vm_index") or "").lower(),
            }
            if low in keys:
                uid = f"{inst.get('vm_index')}:{inst.get('profile')}:{inst.get('serial')}"
                if uid not in seen_keys:
                    seen_keys.add(uid)
                    matched.append(inst)
    return matched


def _launch_onmyoji_on_device(
    serial: str,
    package: str,
    *,
    vm_index: Optional[str] = None,
    manager_path: Optional[Path] = None,
    adb_path: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
) -> tuple[bool, str]:
    """Start or bring Onmyoji to foreground on a specific emulator instance."""
    # 1. Explicit main activity via `am start` (fast, also brings background app cleanly to front)
    rc, out = adb_shell(
        serial, "am", "start", "-W", "-n", f"{package}/com.netease.onmyoji.Client",
        adb_path=adb_path, timeout=15.0, runner=runner,
    )
    if rc == 0 and "Error" not in out and "Exception" not in out:
        return True, "adb_am_start"

    # 2. Universal launcher intent via `monkey` (works even if a channel uses a different main activity)
    rc2, out2 = adb_shell(
        serial, "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1",
        adb_path=adb_path, timeout=15.0, runner=runner,
    )
    if rc2 == 0 and "No activities found" not in out2:
        return True, "adb_monkey_launcher"

    # 3. MuMuManager native app launch fallback
    if manager_path is not None and vm_index is not None and str(vm_index).isdigit():
        try:
            res = runner([str(manager_path), "control", "-v", str(vm_index), "app", "launch", "-pkg", package], timeout=15.0)
            if res.returncode == 0:
                return True, "mumu_manager_app_launch"
        except Exception:
            pass

    return False, out2 or out or "failed_to_launch_onmyoji"


def _ensure_single_instance(
    inst: dict[str, Any],
    *,
    launch_emulator: bool = True,
    launch_game: bool = True,
    wait_emulator_s: float = 90.0,
    wait_game_s: float = 25.0,
    preferred_package: Optional[str] = None,
    manager_path: Optional[Path] = None,
    ld_console_path: Optional[Path] = None,
    adb_path: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    t0 = time.monotonic()
    profile = str(inst.get("profile") or inst.get("serial") or "emulator-0")
    name = str(inst.get("name") or profile)
    vm_index = inst.get("vm_index")
    provider = str(inst.get("provider") or inst.get("source") or "mumu").strip().lower()
    serial = str(inst.get("serial") or "")
    serial_candidates = list(inst.get("serial_candidates") or ([serial] if serial else []))
    mgr = manager_path if manager_path is not None else find_mumu_manager()
    ldc = ld_console_path if ld_console_path is not None else find_ld_console()
    adb = adb_path or resolve_adb_path()

    lock_key = f"{provider}:{vm_index}:{serial}:{profile}"
    with _lock_for(lock_key):
        emulator_launched = False
        game_launched = False
        launch_method = None

        # Step 1: Check / Launch Emulator VM if offline
        android_ready = bool(inst.get("android_ready"))
        adb_online = bool(inst.get("adb_online"))

        if not adb_online and serial_candidates and adb:
            for cand_s in serial_candidates:
                if adb_connect(cand_s, adb_path=adb, runner=runner):
                    serial = cand_s
                    adb_online = True
                    android_ready = True
                    break

        if not android_ready:
            if not launch_emulator:
                return {
                    "ok": False,
                    "profile": profile,
                    "name": name,
                    "provider": provider,
                    "vm_index": vm_index,
                    "serial": serial,
                    "emulator_running": False,
                    "android_ready": False,
                    "adb_online": False,
                    "emulator_launched": False,
                    "game_launched": False,
                    "game_state": "emulator_offline",
                    "already_ready": False,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "error": "emulator_not_running: 模拟器未启动（且未允许自动拉起）",
                }

            if provider == "ldplayer":
                if ldc is None or vm_index is None or not str(vm_index).isdigit():
                    return {
                        "ok": False,
                        "profile": profile,
                        "name": name,
                        "provider": provider,
                        "vm_index": vm_index,
                        "serial": serial,
                        "emulator_running": False,
                        "android_ready": False,
                        "adb_online": False,
                        "emulator_launched": False,
                        "game_launched": False,
                        "game_state": "emulator_offline",
                        "already_ready": False,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "error": "ld_console_unavailable: 未找到 ldconsole.exe 或雷电实例索引无效，无法拉起模拟器",
                    }
                res = runner([str(ldc), "launch", "--index", str(vm_index)], timeout=20.0)
                if res.returncode != 0:
                    detail = (_decode(res.stderr) or _decode(res.stdout)).strip()
                    return {
                        "ok": False,
                        "profile": profile,
                        "name": name,
                        "provider": provider,
                        "vm_index": vm_index,
                        "serial": serial,
                        "emulator_running": False,
                        "android_ready": False,
                        "adb_online": False,
                        "emulator_launched": False,
                        "game_launched": False,
                        "game_state": "emulator_offline",
                        "already_ready": False,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "error": f"ld_launch_failed: {detail or f'exit {res.returncode}'}",
                    }
                emulator_launched = True
                deadline = time.monotonic() + max(5.0, float(wait_emulator_s))
                while time.monotonic() < deadline:
                    rows = query_ld_instances(ldc, runner=runner)
                    row = next((r for r in rows if str(r.get("index")) == str(vm_index)), None)
                    if row:
                        for cs in (row.get("serial_candidates") or []):
                            if cs not in serial_candidates:
                                serial_candidates.append(cs)
                        android_ready = bool(row.get("is_android_started"))
                        if android_ready:
                            break
                    sleep_fn(2.0)
            elif provider == "adb":
                return {
                    "ok": False,
                    "profile": profile,
                    "name": name,
                    "provider": provider,
                    "vm_index": vm_index,
                    "serial": serial,
                    "emulator_running": False,
                    "android_ready": False,
                    "adb_online": False,
                    "emulator_launched": False,
                    "game_launched": False,
                    "game_state": "emulator_offline",
                    "already_ready": False,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "error": f"adb_device_offline: 通用 ADB 设备 {serial or profile} 当前不在线，请先手动开启设备/模拟器",
                }
            else:
                if mgr is None or vm_index is None or not str(vm_index).isdigit():
                    return {
                        "ok": False,
                        "profile": profile,
                        "name": name,
                        "provider": provider,
                        "vm_index": vm_index,
                        "serial": serial,
                        "emulator_running": False,
                        "android_ready": False,
                        "adb_online": False,
                        "emulator_launched": False,
                        "game_launched": False,
                        "game_state": "emulator_offline",
                        "already_ready": False,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "error": "mumu_manager_unavailable: 未找到 MuMuManager.exe 或实例索引无效，无法拉起模拟器",
                    }

                res = runner([str(mgr), "control", "-v", str(vm_index), "launch"], timeout=20.0)
                if res.returncode != 0:
                    detail = (_decode(res.stderr) or _decode(res.stdout)).strip()
                    return {
                        "ok": False,
                        "profile": profile,
                        "name": name,
                        "provider": provider,
                        "vm_index": vm_index,
                        "serial": serial,
                        "emulator_running": False,
                        "android_ready": False,
                        "adb_online": False,
                        "emulator_launched": False,
                        "game_launched": False,
                        "game_state": "emulator_offline",
                        "already_ready": False,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "error": f"emulator_launch_failed: {detail or f'exit {res.returncode}'}",
                    }
                emulator_launched = True
                deadline = time.monotonic() + max(5.0, float(wait_emulator_s))
                while time.monotonic() < deadline:
                    rows = query_mumu_instances(mgr, vm_index=vm_index, runner=runner)
                    if rows:
                        row = rows[0]
                        new_serial = _mumu_serial_for_row(row)
                        if new_serial:
                            serial = new_serial
                            if new_serial not in serial_candidates:
                                serial_candidates.insert(0, new_serial)
                        android_ready = bool(row.get("is_android_started")) or str(row.get("player_state") or "") == "start_finished"
                        if android_ready:
                            break
                    sleep_fn(2.0)

            if not android_ready:
                return {
                    "ok": False,
                    "profile": profile,
                    "name": name,
                    "provider": provider,
                    "vm_index": vm_index,
                    "serial": serial,
                    "emulator_running": True,
                    "android_ready": False,
                    "adb_online": False,
                    "emulator_launched": True,
                    "game_launched": False,
                    "game_state": "emulator_booting",
                    "already_ready": False,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "error": f"emulator_boot_timeout: 模拟器 {name}({vm_index}) 已发出启动命令，但 {wait_emulator_s:.0f}s 内未完成开机",
                }

        # Step 2: Ensure ADB connected and Android sys.boot_completed == 1
        adb_deadline = time.monotonic() + (30.0 if emulator_launched else 10.0)
        probe_list = serial_candidates if serial_candidates else ([serial] if serial else [])
        while time.monotonic() < adb_deadline:
            connected_s = None
            for cand_s in probe_list:
                if adb_connect(cand_s, adb_path=adb, runner=runner):
                    connected_s = cand_s
                    break
            if connected_s:
                serial = connected_s
                adb_online = True
                if not emulator_launched:
                    break
                rc_boot, boot_out = adb_shell(serial, "getprop", "sys.boot_completed", adb_path=adb, timeout=6.0, runner=runner)
                if rc_boot == 0 and boot_out.strip() == "1":
                    break
            sleep_fn(1.5)

        if not adb_online:
            return {
                "ok": False,
                "profile": profile,
                "name": name,
                "provider": provider,
                "vm_index": vm_index,
                "serial": serial,
                "emulator_running": True,
                "android_ready": android_ready,
                "adb_online": False,
                "emulator_launched": emulator_launched,
                "game_launched": False,
                "game_state": "adb_offline",
                "already_ready": False,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "error": f"adb_connect_failed: 模拟器已运行，但 ADB 无法连接 {serial}",
            }

        # Step 3: Inspect Onmyoji game & sync OAS config (including detected package_name)
        game = inspect_game_state(serial, preferred_package=preferred_package, adb_path=adb, runner=runner)
        ensure_oas_config(
            profile,
            serial,
            vm_index=vm_index,
            mumu_manager=mgr if provider == "mumu" else None,
            provider=provider,
            ld_console=ldc if provider == "ldplayer" else None,
            package_name=game.get("game_package"),
        )
        if not launch_game:
            return {
                "ok": True,
                "profile": profile,
                "name": name,
                "provider": provider,
                "vm_index": vm_index,
                "serial": serial,
                "emulator_running": True,
                "android_ready": True,
                "adb_online": True,
                "emulator_launched": emulator_launched,
                "game_launched": False,
                "already_ready": not emulator_launched,
                "elapsed_s": round(time.monotonic() - t0, 2),
                **game,
            }

        pkg = game.get("game_package")
        if not pkg:
            if game.get("game_state") == "adb_offline":
                shell_err = str(game.get("adb_shell_error") or "device offline").strip()
                return {
                    "ok": False,
                    "profile": profile,
                    "name": name,
                    "provider": provider,
                    "vm_index": vm_index,
                    "serial": serial,
                    "emulator_running": True,
                    "android_ready": False,
                    "adb_online": False,
                    "emulator_launched": emulator_launched,
                    "game_launched": False,
                    "already_ready": False,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "error": f"adb_offline: 模拟器 {name}({serial}) ADB 已离线或无响应（{shell_err}），请重启模拟器",
                    **game,
                }
            return {
                "ok": False,
                "profile": profile,
                "name": name,
                "provider": provider,
                "vm_index": vm_index,
                "serial": serial,
                "emulator_running": True,
                "android_ready": True,
                "adb_online": True,
                "emulator_launched": emulator_launched,
                "game_launched": False,
                "already_ready": False,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "error": f"onmyoji_not_installed: 模拟器 {name}({serial}) 内未检测到阴阳师安装包",
                **game,
            }

        if game["game_state"] == "foreground":
            return {
                "ok": True,
                "profile": profile,
                "name": name,
                "provider": provider,
                "vm_index": vm_index,
                "serial": serial,
                "emulator_running": True,
                "android_ready": True,
                "adb_online": True,
                "emulator_launched": emulator_launched,
                "game_launched": False,
                "already_ready": not emulator_launched,
                "elapsed_s": round(time.monotonic() - t0, 2),
                **game,
            }

        ok_launch, launch_method = _launch_onmyoji_on_device(
            serial,
            pkg,
            vm_index=vm_index,
            manager_path=mgr if provider == "mumu" else None,
            adb_path=adb,
            runner=runner,
        )
        if not ok_launch:
            return {
                "ok": False,
                "profile": profile,
                "name": name,
                "provider": provider,
                "vm_index": vm_index,
                "serial": serial,
                "emulator_running": True,
                "android_ready": True,
                "adb_online": True,
                "emulator_launched": emulator_launched,
                "game_launched": False,
                "already_ready": False,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "error": f"game_launch_failed: 无法拉起 {pkg} ({launch_method})",
                **game,
            }

        game_launched = True
        game_deadline = time.monotonic() + max(5.0, float(wait_game_s))
        while time.monotonic() < game_deadline:
            sleep_fn(1.5)
            game = inspect_game_state(serial, preferred_package=pkg, adb_path=adb, runner=runner)
            if game["game_alive"] and game["game_foreground"]:
                break

        ready = bool(game["game_alive"] and game["game_foreground"])
        return {
            "ok": ready,
            "profile": profile,
            "name": name,
            "provider": provider,
            "vm_index": vm_index,
            "serial": serial,
            "emulator_running": True,
            "android_ready": True,
            "adb_online": True,
            "emulator_launched": emulator_launched,
            "game_launched": game_launched,
            "launch_method": launch_method,
            "already_ready": False,
            "elapsed_s": round(time.monotonic() - t0, 2),
            **game,
            **({} if ready else {"error": f"game_start_timeout: 已发起启动 {pkg}，但 {wait_game_s:.0f}s 内尚未进入前台（当前状态：{game['game_state']}）"}),
        }


def ensure_ready(
    target: str | list[str] | None = "all",
    *,
    launch_emulator: bool = True,
    launch_game: bool = True,
    wait_emulator_s: float = 90.0,
    wait_game_s: float = 25.0,
    preferred_package: Optional[str] = None,
    manager_path: Optional[Path] = None,
    ld_console_path: Optional[Path] = None,
    adb_path: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = _run_hidden,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Ensure one or multiple emulator instances and their Onmyoji game clients are running."""
    instances = list_instances(
        include_game=True,
        manager_path=manager_path,
        ld_console_path=ld_console_path,
        adb_path=adb_path,
        runner=runner,
    )
    selected = resolve_targets(target, instances)
    if not selected:
        return {
            "ok": False,
            "target": target,
            "error": f"未找到匹配的模拟器实例：{target}（当前共发现 {len(instances)} 个实例）",
            "results": [],
            "instances": instances,
        }

    def _run_one(inst: dict[str, Any]) -> dict[str, Any]:
        return _ensure_single_instance(
            inst,
            launch_emulator=launch_emulator,
            launch_game=launch_game,
            wait_emulator_s=wait_emulator_s,
            wait_game_s=wait_game_s,
            preferred_package=preferred_package,
            manager_path=manager_path,
            ld_console_path=ld_console_path,
            adb_path=adb_path,
            runner=runner,
            sleep_fn=sleep_fn,
        )

    if len(selected) == 1:
        results = [_run_one(selected[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(6, len(selected))) as pool:
            results = list(pool.map(_run_one, selected))

    ok_count = sum(1 for r in results if r.get("ok"))
    emu_started = sum(1 for r in results if r.get("emulator_launched"))
    game_started = sum(1 for r in results if r.get("game_launched"))
    all_ok = ok_count == len(results)
    summary_parts = [f"共处理 {len(results)} 个模拟器实例，就绪 {ok_count}/{len(results)}"]
    if emu_started:
        summary_parts.append(f"新拉起模拟器 {emu_started} 个")
    if game_started:
        summary_parts.append(f"新启动阴阳师 {game_started} 个")
    return {
        "ok": all_ok,
        "target": target,
        "ready_count": ok_count,
        "total_count": len(results),
        "emulator_launched_count": emu_started,
        "game_launched_count": game_started,
        "summary": "，".join(summary_parts),
        "results": results,
        "error": None if all_ok else "; ".join(
            f"{r.get('name') or r.get('profile')}: {r.get('error')}"
            for r in results if not r.get("ok") and r.get("error")
        ),
    }


def attach_routes(app) -> None:
    from fastapi import Body, HTTPException, Query

    @app.get("/tomoe-ai/emulators")
    def get_emulators(include_game: bool = Query(default=True)):
        mgr = find_mumu_manager()
        ldc = find_ld_console()
        rows = list_instances(include_game=include_game, manager_path=mgr, ld_console_path=ldc)
        running_n = sum(1 for r in rows if r.get("emulator_running") or r.get("adb_online"))
        game_fg_n = sum(1 for r in rows if r.get("game_state") == "foreground")
        game_alive_n = sum(1 for r in rows if r.get("game_alive"))
        providers: dict[str, int] = {}
        for r in rows:
            p = str(r.get("provider") or r.get("source") or "adb")
            providers[p] = providers.get(p, 0) + 1
        return {
            "ok": True,
            "mumu_manager": str(mgr) if mgr else None,
            "ld_console": str(ldc) if ldc else None,
            "adb_path": resolve_adb_path(),
            "count": len(rows),
            "running_count": running_n,
            "game_alive_count": game_alive_n,
            "game_foreground_count": game_fg_n,
            "providers": providers,
            "instances": rows,
        }

    @app.post("/tomoe-ai/emulators/ensure")
    def post_emulators_ensure(body: dict = Body(default={})):
        body = body or {}
        target = body.get("targets") if body.get("targets") else body.get("target", "all")
        res = ensure_ready(
            target,
            launch_emulator=bool(body.get("launch_emulator", True)),
            launch_game=bool(body.get("launch_game", True)),
            wait_emulator_s=float(body.get("wait_emulator_s", 90.0)),
            wait_game_s=float(body.get("wait_game_s", 25.0)),
            preferred_package=(body.get("package") or "").strip() or None,
        )
        res["instances"] = list_instances(include_game=True)
        return res

    @app.post("/tomoe-ai/emulators/profiles")
    def post_emulator_profile(body: dict = Body(default={})):
        """Bind or update a custom emulator / ADB device profile (persisted in data/profiles.json)."""
        from standalone.profiles import save_profile_override

        body = body or {}
        prof = str(body.get("profile") or body.get("name") or "").strip()
        serial = str(body.get("serial") or "").strip()
        label = str(body.get("label") or prof).strip() or prof
        provider = str(body.get("provider") or "adb").strip().lower()
        vm_index = body.get("vm_index")
        mumu_root = (body.get("mumu_root") or "").strip() or None
        ld_console = (body.get("ld_console") or "").strip() or None
        try:
            saved = save_profile_override(
                prof,
                serial,
                label=label,
                provider=provider,
                vm_index=str(vm_index).strip() if vm_index is not None and str(vm_index).strip() != "" else None,
                mumu_root=mumu_root,
                ld_console=ld_console,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        mgr = find_mumu_manager() if provider == "mumu" else None
        ldc = Path(ld_console) if ld_console and Path(ld_console).is_file() else (find_ld_console() if provider == "ldplayer" else None)
        oas_path = ensure_oas_config(
            prof,
            serial,
            vm_index=str(vm_index).strip() if vm_index is not None else None,
            mumu_manager=mgr,
            provider=provider,
            ld_console=ldc,
        )
        return {
            "ok": True,
            "profile": prof,
            "saved": saved[prof],
            "oas_config": str(oas_path) if oas_path else None,
            "instances": list_instances(include_game=True),
        }

    @app.delete("/tomoe-ai/emulators/profiles/{profile}")
    def delete_emulator_profile(profile: str):
        """Remove a custom profile binding from data/profiles.json and optional oas_embedded/config/<profile>.json."""
        from standalone.profiles import delete_profile_override
        from .loop_control import device_owners

        clean = str(profile or "").strip()
        if not clean:
            raise HTTPException(400, "profile required")
        if device_owners(clean):
            raise HTTPException(409, f"实例 {clean} 当前有运行中进程，请先停止后再移除配置")
        deleted = delete_profile_override(clean)
        oas_deleted = False
        if clean.lower() != "template" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}", clean):
            oas_cfg = OAS_CONFIG_DIR / f"{clean}.json"
            if oas_cfg.is_file():
                try:
                    oas_cfg.unlink()
                    oas_deleted = True
                except OSError:
                    pass
        if not deleted and not oas_deleted:
            raise HTTPException(404, f"未在自定义配置中找到实例：{clean}")
        return {
            "ok": True,
            "deleted": clean,
            "deleted_override": deleted,
            "deleted_oas_config": oas_deleted,
            "instances": list_instances(include_game=True),
        }
