"""全局多模拟器「协助悬赏封印」后台监听守护服务。

目标：无论用户在庭院挂机、手动游玩、在任意界面，或正在跑任何任务/棋局，
只要任意已启动的模拟器弹出好友「协助悬赏封印」浮窗，均可在 ~1.5 秒内自动按策略（默认接受）接取，
包括连续排队的第二张/多张浮窗。

架构与安全边界：
1. 读取画面优先走 MuMu15 `external_renderer_ipc.dll`（~12ms/帧，零子进程、零窗口闪烁），
   非 MuMu 或失败时自动回退 ADB `screencap`；
2. 非弹窗画面 `<0.1ms` 像素预筛直接跳过，几乎零 CPU/IO 开销；
3. 仅在确认弹窗真实存在时才尝试获取非阻塞 `DeviceLease`（绝不与运行中的任务抢占冲突）：
   - 若 `RunManager` 等任务持有设备锁，由该执行器自身的全局 `screenshot()` 钩子处理；
   - 若存在无锁 CLI 进程（如命令行直接跑的 `chess_pro.runner`），先做 0.35s 二帧复核，
     仍弹窗则立即兜底接取；
   - 若设备空闲/手动游玩，立刻接取；
4. 严格遵守 `bot_permissions`（需 `screenshot_vision=True` 且 `direct_game_op=True`）；
5. 单测环境（`unittest`/`pytest`）或 `TOMOE_DISABLE_WANTED_WATCHER=1` 时禁止自动启动，不碰真实 ADB。
"""
from __future__ import annotations

from collections import deque
import ctypes
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .bot_permissions import get_permissions
from .device_guard import DeviceBusy, DeviceLease
from standalone.wanted_invite import (
    detect_wanted_invite,
    get_wanted_invite_policy,
    handle_wanted_invite,
    load_policy_config,
    save_policy_config,
)

logger = logging.getLogger("tomoe.wanted_watcher")

WORKSPACE = Path(__file__).resolve().parents[1]
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _detect_mumu_root() -> Optional[Path]:
    env = os.environ.get("TOMOE_MUMU_ROOT", "").strip()
    if env and Path(env).is_dir():
        return Path(env)
    for cand in (
        Path(r"D:\MuMuPlayer"),
        Path(r"C:\Program Files\Netease\MuMuPlayer-12.0"),
        Path(r"C:\Program Files\Netease\MuMu Player 12"),
        Path(r"D:\MuMuPlayer-12.0"),
    ):
        if cand.is_dir():
            return cand
    return None


def _find_mumu_ipc_dll(mumu_root: Optional[Path]) -> Optional[Path]:
    if mumu_root is None:
        return None
    for rel in (
        Path("nx_device") / "15.0" / "shell" / "sdk" / "external_renderer_ipc.dll",
        Path("nx_main") / "sdk" / "external_renderer_ipc.dll",
        Path("shell") / "sdk" / "external_renderer_ipc.dll",
    ):
        cand = mumu_root / rel
        if cand.is_file():
            return cand
    return None


class _MuMuIpcPool:
    """Lightweight persistent MuMu15 renderer IPC handle pool for ~12ms read-only captures."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mumu_root = _detect_mumu_root()
        self._dll_path = _find_mumu_ipc_dll(self._mumu_root)
        self._lib = None
        self._handles: dict[int, int] = {}

    def _ensure_lib(self):
        if self._lib is not None:
            return self._lib
        if self._dll_path is None or self._mumu_root is None:
            return None
        try:
            lib = ctypes.CDLL(str(self._dll_path))
            lib.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
            lib.nemu_connect.restype = ctypes.c_int
            lib.nemu_disconnect.argtypes = [ctypes.c_int]
            lib.nemu_capture_display.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p,
            ]
            lib.nemu_capture_display.restype = ctypes.c_int
            self._lib = lib
            return lib
        except Exception:
            self._lib = None
            return None

    def capture_bgr(self, vm_index: int) -> Optional[np.ndarray]:
        with self._lock:
            lib = self._ensure_lib()
            if lib is None or self._mumu_root is None:
                return None
            handle = self._handles.get(vm_index, 0)
            if handle <= 0:
                try:
                    handle = int(lib.nemu_connect(str(self._mumu_root), int(vm_index)))
                except Exception:
                    handle = 0
                if handle <= 0:
                    return None
                self._handles[vm_index] = handle
            try:
                w, h = ctypes.c_int(0), ctypes.c_int(0)
                rc = lib.nemu_capture_display(handle, 0, 0, ctypes.byref(w), ctypes.byref(h), None)
                if rc != 0 or w.value < 320 or h.value < 180 or w.value > 4096 or h.value > 2160:
                    self._drop_locked(vm_index)
                    return None
                length = w.value * h.value * 4
                buf = (ctypes.c_ubyte * length)()
                rc = lib.nemu_capture_display(handle, 0, length, ctypes.byref(w), ctypes.byref(h), buf)
                if rc != 0:
                    self._drop_locked(vm_index)
                    return None
                rgba = np.ctypeslib.as_array(buf).reshape((h.value, w.value, 4))
                bgr = cv2.cvtColor(np.flipud(rgba), cv2.COLOR_RGBA2BGR)
                return np.ascontiguousarray(bgr)
            except Exception:
                self._drop_locked(vm_index)
                return None

    def _drop_locked(self, vm_index: int) -> None:
        handle = self._handles.pop(vm_index, 0)
        if handle > 0 and self._lib is not None:
            try:
                self._lib.nemu_disconnect(handle)
            except Exception:
                pass

    def close_all(self) -> None:
        with self._lock:
            for vm_idx in list(self._handles.keys()):
                self._drop_locked(vm_idx)


def _adb_bin() -> str:
    try:
        from .emulator_manager import resolve_adb_path
        p = resolve_adb_path()
        if p:
            return str(p)
    except Exception:
        pass
    bundled = WORKSPACE / "standalone" / "bin" / "adb.exe"
    return str(bundled) if bundled.is_file() else "adb"


def _adb_devices_map(adb_path: str) -> dict[str, str]:
    try:
        out = subprocess.run(
            [adb_path, "devices"],
            capture_output=True,
            timeout=5,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
        text = (out.stdout or b"").decode("utf-8", "replace")
        res: dict[str, str] = {}
        for line in text.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and not line.startswith("*"):
                res[parts[0]] = parts[1]
        return res
    except Exception:
        return {}


def _adb_capture_bgr(adb_path: str, serial: str) -> Optional[np.ndarray]:
    try:
        out = subprocess.run(
            [adb_path, "-s", serial, "exec-out", "screencap", "-p"],
            capture_output=True,
            timeout=8,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
        if out.returncode != 0 or not out.stdout.startswith(b"\x89PNG"):
            return None
        img = cv2.imdecode(np.frombuffer(out.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def _adb_tap(adb_path: str, serial: str, x: int, y: int) -> bool:
    try:
        out = subprocess.run(
            [adb_path, "-s", serial, "shell", "input", "tap", str(int(x)), str(int(y))],
            capture_output=True,
            timeout=6,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
        return out.returncode == 0
    except Exception:
        return False


def _ensure_adb_serial(adb_path: str, target: dict[str, Any], online_map: dict[str, str]) -> Optional[str]:
    """Resolve an online ADB serial for tapping (exact serial, paired emulator-555X, or adb connect)."""
    serial = str(target.get("serial") or "").strip()
    if serial and online_map.get(serial) == "device":
        return serial
    vm_idx = target.get("vm_index")
    if vm_idx is not None:
        try:
            emu_serial = f"emulator-{5554 + 2 * int(vm_idx)}"
            if online_map.get(emu_serial) == "device":
                return emu_serial
        except (TypeError, ValueError):
            pass
    if serial and serial.startswith("127.0.0.1:"):
        try:
            subprocess.run(
                [adb_path, "connect", serial],
                capture_output=True,
                timeout=4,
                check=False,
                creationflags=CREATE_NO_WINDOW,
            )
            refreshed = _adb_devices_map(adb_path)
            if refreshed.get(serial) == "device":
                return serial
        except Exception:
            pass
    return None


def discover_online_targets() -> list[dict[str, Any]]:
    """Discover all running emulators (deduplicated across MuMu IPC and ADB serials)."""
    adb_path = _adb_bin()
    online_adb = {s: st for s, st in _adb_devices_map(adb_path).items() if st == "device"}
    targets: list[dict[str, Any]] = []
    seen_serials: set[str] = set()
    seen_emu_aliases: set[str] = set()

    # 1. Running MuMu/LD instances from emulator_manager
    try:
        from .emulator_manager import list_instances
        for inst in list_instances(include_game=False):
            if not inst.get("emulator_running") and not inst.get("adb_online"):
                continue
            prof = str(inst.get("profile") or inst.get("name") or "").strip()
            serial = str(inst.get("serial") or "").strip()
            provider = str(inst.get("provider") or "adb").strip().lower()
            vm_raw = inst.get("vm_index")
            vm_idx: Optional[int] = None
            if vm_raw is not None and str(vm_raw).strip() != "":
                try:
                    vm_idx = int(vm_raw)
                except ValueError:
                    vm_idx = None
            if not prof or not serial or serial in seen_serials:
                continue
            seen_serials.add(serial)
            emu_alias = f"emulator-{5554 + 2 * vm_idx}" if (provider == "mumu" and vm_idx is not None) else None
            if emu_alias:
                seen_emu_aliases.add(emu_alias)
            if provider == "mumu" and vm_idx is not None:
                seen_emu_aliases.add(f"127.0.0.1:{5555 + 2 * vm_idx}")
                seen_emu_aliases.add("127.0.0.1:7555")
            for extra_alias in (inst.get("alias_serials") or []):
                if extra_alias:
                    seen_emu_aliases.add(str(extra_alias))
            adb_serial = (
                serial if serial in online_adb
                else (emu_alias if emu_alias and emu_alias in online_adb else None)
            )
            targets.append({
                "profile": prof,
                "serial": serial,
                "provider": provider,
                "vm_index": vm_idx,
                "adb_serial": adb_serial,
                "adb_path": adb_path,
            })
    except Exception:
        pass

    # 2. Any extra online ADB devices not covered above (e.g. USB / LDPlayer / manual emulator)
    for adb_ser in sorted(online_adb.keys()):
        if adb_ser in seen_serials or adb_ser in seen_emu_aliases:
            continue
        prof = f"adb_{adb_ser.replace(':', '_').replace('.', '_')}"
        targets.append({
            "profile": prof,
            "serial": adb_ser,
            "provider": "adb",
            "vm_index": None,
            "adb_serial": adb_ser,
            "adb_path": adb_path,
        })
        seen_serials.add(adb_ser)

    return targets


def should_auto_start() -> bool:
    if os.environ.get("TOMOE_DISABLE_WANTED_WATCHER", "").strip().lower() in ("1", "true", "yes"):
        return False
    if "unittest" in sys.modules or "pytest" in sys.modules:
        return False
    return bool(load_policy_config().get("auto_watch", True))


class GlobalWantedInviteWatcher:
    """Background daemon monitoring ALL running emulators for '协助悬赏封印' popups."""

    def __init__(
        self,
        *,
        discover_fn: Optional[Callable[[], list[dict[str, Any]]]] = None,
        capture_fn: Optional[Callable[[dict[str, Any]], Optional[np.ndarray]]] = None,
        tap_fn: Optional[Callable[[dict[str, Any], int, int], bool]] = None,
        perm_path: Optional[Path] = None,
        config_path: Optional[Path] = None,
        use_lease: bool = True,
        check_owners: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ipc_pool = _MuMuIpcPool()
        self._discover_fn = discover_fn or discover_online_targets
        self._custom_capture_fn = capture_fn
        self._custom_tap_fn = tap_fn
        self._perm_path = perm_path
        self._config_path = config_path
        self._use_lease = bool(use_lease)
        self._check_owners = bool(check_owners)

        self._targets_cache: list[dict[str, Any]] = []
        self._targets_refreshed_at: float = 0.0
        self._running: bool = False
        self._started_at: Optional[float] = None
        self._last_scan_at: Optional[float] = None
        self._scan_count: int = 0
        self._total_handled: int = 0
        self._total_accepted: int = 0
        self._blocked_reason: Optional[str] = None
        self._per_profile: dict[str, dict[str, Any]] = {}
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=50)

    def _capture_target(self, target: dict[str, Any]) -> Optional[np.ndarray]:
        if self._custom_capture_fn is not None:
            return self._custom_capture_fn(target)
        if target.get("provider") == "mumu" and target.get("vm_index") is not None:
            img = self._ipc_pool.capture_bgr(int(target["vm_index"]))
            if img is not None:
                return img
        adb_path = str(target.get("adb_path") or _adb_bin())
        adb_ser = target.get("adb_serial") or target.get("serial")
        if adb_ser:
            return _adb_capture_bgr(adb_path, str(adb_ser))
        return None

    def _tap_target(self, target: dict[str, Any], x: int, y: int) -> bool:
        if self._custom_tap_fn is not None:
            return bool(self._custom_tap_fn(target, int(x), int(y)))
        adb_path = str(target.get("adb_path") or _adb_bin())
        adb_ser = target.get("adb_serial")
        if not adb_ser:
            adb_ser = _ensure_adb_serial(adb_path, target, _adb_devices_map(adb_path))
            if adb_ser:
                target["adb_serial"] = adb_ser
        if not adb_ser:
            return False
        if _adb_tap(adb_path, str(adb_ser), int(x), int(y)):
            return True
        # Re-resolve once in case ADB serial changed
        adb_ser2 = _ensure_adb_serial(adb_path, target, _adb_devices_map(adb_path))
        if adb_ser2:
            target["adb_serial"] = adb_ser2
            return _adb_tap(adb_path, str(adb_ser2), int(x), int(y))
        return False

    def _has_external_cli_owner(self, profile: str) -> bool:
        if not self._check_owners:
            return False
        try:
            from .loop_control import device_owners
            return bool(device_owners(profile))
        except Exception:
            return False

    def _refresh_targets(self, *, force: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        if not force and self._targets_cache and (now - self._targets_refreshed_at) < 12.0:
            return list(self._targets_cache)
        try:
            found = list(self._discover_fn() or [])
        except Exception as exc:
            logger.debug("wanted watcher discover failed: %s", exc)
            found = list(self._targets_cache)
        self._targets_cache = found
        self._targets_refreshed_at = now
        return list(found)

    def scan_once(self, *, force_discover: bool = False) -> dict[str, Any]:
        """Run one non-intrusive scan across all online emulators and accept any visible wanted invites."""
        perms = get_permissions(self._perm_path)
        if not perms.get("screenshot_vision") or not perms.get("direct_game_op"):
            with self._lock:
                self._blocked_reason = "permission_denied"
                self._last_scan_at = time.time()
            return {"ok": False, "reason": "permission_denied", "handled": 0, "accepted": 0, "results": []}

        with self._lock:
            self._blocked_reason = None

        targets = self._refresh_targets(force=force_discover)
        results: list[dict[str, Any]] = []
        total_handled = 0
        total_accepted = 0

        for target in targets:
            prof = str(target.get("profile") or "tomoe1")
            serial = str(target.get("serial") or "")
            img = self._capture_target(target)
            if img is None:
                results.append({"profile": prof, "serial": serial, "ok": False, "reason": "capture_failed"})
                continue

            policy = get_wanted_invite_policy(prof, config_path=self._config_path)
            info = detect_wanted_invite(img, input_color="bgr", profile=prof, policy=policy)
            with self._lock:
                st = self._per_profile.setdefault(prof, {
                    "profile": prof,
                    "serial": serial,
                    "policy": policy,
                    "scans": 0,
                    "handled": 0,
                    "accepted": 0,
                    "last_seen_at": None,
                    "last_handled_at": None,
                })
                st["serial"] = serial
                st["policy"] = policy
                st["scans"] += 1
                st["last_seen_at"] = time.time()

            if not info.get("present"):
                results.append({"profile": prof, "serial": serial, "ok": True, "present": False})
                continue

            # Only acquire lease when an actual popup is confirmed present!
            def _handle_locked() -> dict[str, Any]:
                img_now = img
                # If an external CLI runner (without DeviceLease) owns this profile, debounce 0.35s
                # so the runner's own hook acts first; if still open, rescue immediately!
                if self._has_external_cli_owner(prof):
                    time.sleep(0.35)
                    recheck = self._capture_target(target)
                    if recheck is not None:
                        img_now = recheck
                        if not detect_wanted_invite(img_now, input_color="bgr", profile=prof, policy=policy).get("present"):
                            return {"handled": False, "count": 0, "accepted": 0, "actions": [], "debounced": True}
                return handle_wanted_invite(
                    screenshot_fn=lambda: self._capture_target(target),
                    tap_fn=lambda x, y: self._tap_target(target, x, y),
                    initial_image=img_now,
                    input_color="bgr",
                    profile=prof,
                    policy=policy,
                    max_invites=5,
                    verify_timeout_s=3.5,
                    poll_interval_s=0.25,
                    stable_frames=2,
                )

            if self._use_lease:
                try:
                    with DeviceLease(profile=prof, serial=serial or None):
                        res = _handle_locked()
                except DeviceBusy:
                    results.append({"profile": prof, "serial": serial, "ok": True, "present": True, "skipped": "device_busy"})
                    continue
            else:
                res = _handle_locked()

            cnt = int(res.get("count") or 0)
            acc = int(res.get("accepted") or 0)
            total_handled += cnt
            total_accepted += acc
            if cnt > 0:
                now_ts = time.time()
                with self._lock:
                    self._total_handled += cnt
                    self._total_accepted += acc
                    st = self._per_profile[prof]
                    st["handled"] += cnt
                    st["accepted"] += acc
                    st["last_handled_at"] = now_ts
                    for act in res.get("actions") or []:
                        ev = {
                            "ts": now_ts,
                            "profile": prof,
                            "serial": serial,
                            **act,
                        }
                        self._recent_events.append(ev)
                logger.info(
                    "GlobalWantedInviteWatcher handled %d invite(s) (accepted=%d) on %s (%s): %s",
                    cnt, acc, prof, serial, res.get("actions"),
                )
            results.append({
                "profile": prof,
                "serial": serial,
                "ok": True,
                "present": True,
                "handled": cnt,
                "accepted": acc,
                "debounced": bool(res.get("debounced")),
                "actions": res.get("actions") or [],
            })

        with self._lock:
            self._scan_count += 1
            self._last_scan_at = time.time()

        return {
            "ok": True,
            "targets": len(targets),
            "handled": total_handled,
            "accepted": total_accepted,
            "results": results,
        }

    def _run_loop(self) -> None:
        logger.info("GlobalWantedInviteWatcher thread started")
        while not self._stop_event.is_set():
            cfg = load_policy_config(self._config_path)
            interval = max(0.8, min(30.0, float(cfg.get("poll_interval_s", 1.5) or 1.5)))
            try:
                if cfg.get("auto_watch", True):
                    self.scan_once()
            except Exception as exc:
                logger.warning("GlobalWantedInviteWatcher tick error: %s", exc)
            self._stop_event.wait(interval)
        self._ipc_pool.close_all()
        logger.info("GlobalWantedInviteWatcher thread stopped")

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self.status()
            self._stop_event.clear()
            self._running = True
            self._started_at = time.time()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="tomoe-wanted-invite-watcher",
                daemon=True,
            )
            self._thread.start()
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            t = self._thread
            self._running = False
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        self._ipc_pool.close_all()
        return self.status()

    def status(self) -> dict[str, Any]:
        cfg = load_policy_config(self._config_path)
        with self._lock:
            alive = bool(self._thread is not None and self._thread.is_alive())
            return {
                "ok": True,
                "running": alive,
                "auto_watch": bool(cfg.get("auto_watch", True)),
                "poll_interval_s": float(cfg.get("poll_interval_s", 1.5) or 1.5),
                "default_policy": cfg.get("friend_invitation", "accept"),
                "profile_policies": dict(cfg.get("profiles") or {}),
                "started_at": self._started_at,
                "last_scan_at": self._last_scan_at,
                "scan_count": self._scan_count,
                "total_handled": self._total_handled,
                "total_accepted": self._total_accepted,
                "blocked_reason": self._blocked_reason,
                "monitored_targets": [
                    {
                        "profile": t.get("profile"),
                        "serial": t.get("serial"),
                        "provider": t.get("provider"),
                        "vm_index": t.get("vm_index"),
                        "adb_serial": t.get("adb_serial"),
                    }
                    for t in self._targets_cache
                ],
                "per_profile": {k: dict(v) for k, v in self._per_profile.items()},
                "recent_events": list(self._recent_events),
            }


global_watcher = GlobalWantedInviteWatcher()


def attach_routes(app) -> GlobalWantedInviteWatcher:
    """Attach global wanted-invite watcher lifecycle & HTTP routes to FastAPI app."""
    import asyncio
    from fastapi import Body

    @app.on_event("startup")
    def _wanted_watcher_startup():
        if should_auto_start():
            global_watcher.start()

    @app.on_event("shutdown")
    def _wanted_watcher_shutdown():
        global_watcher.stop()

    @app.get("/tomoe-ai/wanted-invite/status")
    def wanted_invite_status():
        return global_watcher.status()

    @app.post("/tomoe-ai/wanted-invite/watch")
    def wanted_invite_watch(body: dict = Body(default={})):
        body = body or {}
        enabled = body.get("enabled")
        poll_interval = body.get("poll_interval_s")
        policy = body.get("friend_invitation")
        profile = body.get("profile")
        if any(v is not None for v in (enabled, poll_interval, policy)):
            save_policy_config(
                friend_invitation=policy,
                profile=profile,
                auto_watch=enabled,
                poll_interval_s=poll_interval,
            )
        if enabled is False:
            return global_watcher.stop()
        return global_watcher.start()

    @app.post("/tomoe-ai/wanted-invite/scan-all")
    async def wanted_invite_scan_all():
        res = await asyncio.to_thread(global_watcher.scan_once, force_discover=True)
        return {**res, "status": global_watcher.status()}

    return global_watcher
