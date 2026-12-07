"""Interactive emulator ADB configurator for portable Tomoe AI deployments.

Scans connected ADB devices (and probes common emulator ports for MuMu12/15,
LDPlayer, BlueStacks, Nox), updates ``data/profiles.json`` and syncs
``oas_embedded/config/<profile>.json`` from ``template.json``, and optionally
tests a screenshot capture.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADB_EXE = ROOT / "standalone" / "bin" / "adb.exe"
PROFILES_PATH = ROOT / "data" / "profiles.json"

COMMON_PORTS = [
    ("MuMu 12/15 实例0", "127.0.0.1:16384"),
    ("MuMu 12/15 实例1", "127.0.0.1:16416"),
    ("MuMu 12/15 实例2", "127.0.0.1:16448"),
    ("MuMu 6 / 通用", "127.0.0.1:7555"),
    ("雷电模拟器 实例0", "127.0.0.1:5555"),
    ("雷电模拟器 实例1", "127.0.0.1:5557"),
    ("蓝叠模拟器", "127.0.0.1:5555"),
]


def _run_adb(*args: str, timeout: float = 8.0) -> subprocess.CompletedProcess:
    exe = str(ADB_EXE) if ADB_EXE.is_file() else "adb"
    return subprocess.run(
        [exe, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def list_devices() -> list[tuple[str, str]]:
    res = _run_adb("devices")
    devices: list[tuple[str, str]] = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2:
            devices.append((parts[0], parts[1]))
    return devices


def _read_boot_id(serial: str) -> str:
    try:
        res = _run_adb("-s", serial, "shell", "cat", "/proc/sys/kernel/random/boot_id", timeout=4.0)
        if res.returncode != 0:
            return ""
        for line in res.stdout.splitlines():
            tok = line.strip()
            if tok and re.fullmatch(r"[0-9a-fA-F-]{8,64}", tok):
                return tok.lower()
    except Exception:
        pass
    return ""


def _serial_priority(serial: str) -> int:
    m = re.fullmatch(r"127\.0\.0\.1:(\d+)", serial)
    if m:
        port = int(m.group(1))
        if port >= 16384 and (port - 16384) % 32 == 0:
            return 0  # Prefer MuMu 12/15 primary port over 5555/7555 compat aliases
        if port in (7555,) or (5555 <= port <= 5683 and (port - 5555) % 2 == 0):
            return 2
    if serial.startswith("emulator-"):
        return 2
    return 1


def probe_common_ports() -> list[tuple[str, str]]:
    print("正在自动扫描常见模拟器 ADB 端口...")
    seen_addrs: set[str] = set()
    for _, addr in COMMON_PORTS:
        if addr in seen_addrs:
            continue
        seen_addrs.add(addr)
        try:
            _run_adb("connect", addr, timeout=2.5)
        except Exception:
            pass

    raw = list_devices()
    online = sorted([s for s, st in raw if st == "device"], key=_serial_priority)
    kept_by_boot: dict[str, str] = {}
    dup_serials: set[str] = set()
    for ser in online:
        bid = _read_boot_id(ser)
        if not bid:
            continue
        if bid in kept_by_boot:
            dup_serials.add(ser)
            if ":" in ser:
                try:
                    _run_adb("disconnect", ser, timeout=2.5)
                except Exception:
                    pass
        else:
            kept_by_boot[bid] = ser

    if dup_serials:
        return [(s, st) for s, st in list_devices() if s not in dup_serials]
    return raw


def test_screenshot(serial: str) -> tuple[bool, str]:
    exe = str(ADB_EXE) if ADB_EXE.is_file() else "adb"
    try:
        res = subprocess.run(
            [exe, "-s", serial, "exec-out", "screencap", "-p"],
            capture_output=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0 or not res.stdout.startswith(b"\x89PNG"):
            return False, f"screencap failed (rc={res.returncode}, bytes={len(res.stdout)})"
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(res.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return False, "PNG decode failed"
        h, w = img.shape[:2]
        ok_res = (w, h) == (1280, 720)
        note = "分辨率完美匹配 (1280x720)" if ok_res else f"当前分辨率 {w}x{h}（建议在模拟器内设为 1280x720 横屏 240dpi）"
        return True, note
    except Exception as exc:
        return False, str(exc)


def _default_profile_for_serial(serial: str) -> tuple[str, str, str | None]:
    clean = str(serial or "").strip()
    m_mumu = re.fullmatch(r"127\.0\.0\.1:(\d+)", clean)
    if m_mumu:
        port = int(m_mumu.group(1))
        if port >= 16384 and (port - 16384) % 32 == 0 and 0 <= (port - 16384) // 32 < 64:
            idx = str((port - 16384) // 32)
            return f"mumu-{idx}", "mumu", idx
        if port >= 5555 and (port - 5555) % 2 == 0 and 0 <= (port - 5555) // 2 < 64:
            idx = str((port - 5555) // 2)
            return f"ld-{idx}", "ldplayer", idx
    m_emu = re.fullmatch(r"emulator-(\d+)", clean)
    if m_emu:
        port = int(m_emu.group(1))
        if port >= 5554 and (port - 5554) % 2 == 0 and 0 <= (port - 5554) // 2 < 64:
            idx = str((port - 5554) // 2)
            return f"ld-{idx}", "ldplayer", idx
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", clean).strip("._-")
    return (f"adb-{safe}"[:48] if safe else "emulator-0"), "adb", None


def update_configs(serial: str, mumu_root: str = "", profile_name: str = "") -> str:
    inferred_prof, provider, vm_idx = _default_profile_for_serial(serial)
    prof = str(profile_name or "").strip() or inferred_prof
    mgr = None
    if not mumu_root and provider == "mumu":
        try:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from server.emulator_manager import find_mumu_manager
            mgr = find_mumu_manager()
            if mgr is not None:
                mumu_root = str(mgr.parent.parent)
        except Exception:
            pass
    PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if PROFILES_PATH.is_file():
        try:
            data = json.loads(PROFILES_PATH.read_text(encoding="utf-8-sig"))
        except Exception:
            data = {}
    entry = dict(data.get(prof) or {})
    entry["serial"] = serial
    entry.setdefault("label", prof)
    entry["provider"] = provider
    entry["adb"] = "auto"
    if vm_idx is not None:
        entry["vm_index"] = vm_idx
        if provider == "mumu":
            entry["mumu_instance"] = vm_idx
    if mumu_root:
        entry["mumu_root"] = mumu_root
    data[prof] = entry
    PROFILES_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from server.emulator_manager import ensure_oas_config, find_ld_console, find_mumu_manager
        if mgr is None and provider == "mumu":
            mgr = find_mumu_manager()
        ldc = find_ld_console() if provider == "ldplayer" else None
        ensure_oas_config(
            prof,
            serial,
            vm_index=vm_idx,
            mumu_manager=mgr,
            provider=provider,
            ld_console=ldc,
        )
    except Exception as exc:
        print(f"[提示] 同步更新 oas_embedded/config/{prof}.json 失败: {exc}")
    return prof


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 56)
    print("  Tomoe AI 模拟器 ADB 连接向导")
    print("=" * 56)
    print(f"内置 ADB: {ADB_EXE} ({'可用' if ADB_EXE.is_file() else '缺失'})")

    devices = probe_common_ports()
    online = [(s, st) for s, st in devices if st == "device"]

    if online:
        print("\n已检测到在线模拟器设备:")
        for idx, (s, st) in enumerate(online, 1):
            print(f"  [{idx}] {s} ({st})")
    else:
        print("\n暂未检测到在线 ADB 设备（请确认模拟器已启动并开启 ADB 调试）。")
        print("常见地址参考: MuMu12/15=127.0.0.1:16384, 雷电/蓝叠=127.0.0.1:5555")

    current = "127.0.0.1:16384"
    if PROFILES_PATH.is_file():
        try:
            cur = json.loads(PROFILES_PATH.read_text(encoding="utf-8-sig"))
            for k, v in cur.items():
                if not str(k).startswith("_") and isinstance(v, dict) and v.get("serial"):
                    current = str(v["serial"])
                    break
        except Exception:
            pass

    default_choice = online[0][0] if online else current
    prompt = f"\n请输入模拟器 ADB 地址或上方序号 [默认 {default_choice}]: "
    raw = input(prompt).strip()
    if not raw:
        serial = default_choice
    elif raw.isdigit() and 1 <= int(raw) <= len(online):
        serial = online[int(raw) - 1][0]
    else:
        serial = raw

    if ":" in serial:
        _run_adb("connect", serial, timeout=4.0)

    default_prof, _, _ = _default_profile_for_serial(serial)
    raw_prof = input(f"请输入实例配置名称（仅英文/数字/_/-）[默认 {default_prof}]: ").strip()
    saved_prof = update_configs(serial, profile_name=raw_prof or default_prof)
    print(f"\n[OK] 已保存设备配置 {saved_prof} = {serial} -> {PROFILES_PATH}")

    ok, msg = test_screenshot(serial)
    if ok:
        print(f"[OK] 实机截图测试通过: {msg}")
    else:
        print(f"[警告] 截图测试未通过: {msg}")
        print("请确认模拟器处于运行状态、开启了 ADB 调试，并在模拟器内设为 1280x720 横屏。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
