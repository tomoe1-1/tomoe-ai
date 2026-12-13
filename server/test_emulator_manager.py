"""Unit tests for multi-emulator discovery, auto-launch emulator/game, and chat routing."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from server import emulator_manager as em
from server.grounded_chat import GroundedChat
from server.llm_agent import list_agent_tools_metadata


def _cp(stdout: str = "", stderr: str = "", rc: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=[], returncode=rc, stdout=stdout.encode("utf-8"), stderr=stderr.encode("utf-8")
    )


class TestEmulatorManager(unittest.TestCase):
    def test_parse_mumu_info_multi_and_single(self) -> None:
        multi = json.dumps({
            "2": {"index": "2", "name": "tomoe2", "adb_port": 16448, "is_process_started": True, "is_android_started": True},
            "0": {"index": "0", "name": "tomoe1", "adb_port": 16384, "is_process_started": True, "is_android_started": True},
        })
        rows = em.parse_mumu_info_output(multi)
        self.assertEqual([r["index"] for r in rows], ["0", "2"])

        single = json.dumps({"index": "0", "name": "tomoe1", "is_process_started": False, "is_android_started": False})
        rows_single = em.parse_mumu_info_output(single)
        self.assertEqual(len(rows_single), 1)
        self.assertEqual(rows_single[0]["name"], "tomoe1")

    def test_ensure_ready_launches_stopped_emulator_and_game_across_multiple_instances(self) -> None:
        # Simulate 3 emulators:
        # - index 0 (tomoe1): emulator running + Onmyoji already in foreground
        # - index 2 (tomoe2): emulator running + Onmyoji NOT running (needs game launch)
        # - index 3 (tomoe3): emulator STOPPED (needs emulator launch + adb connect + game launch)
        state = {
            "emu_started": {"0": True, "2": True, "3": False},
            "game_alive": {"127.0.0.1:16384": True, "127.0.0.1:16448": False, "127.0.0.1:16480": False},
            "game_fg": {"127.0.0.1:16384": True, "127.0.0.1:16448": False, "127.0.0.1:16480": False},
            "adb_connected": {"127.0.0.1:16384", "127.0.0.1:16448"},
            "commands": [],
        }

        def fake_runner(cmd: list[str], *, timeout: float = 15.0) -> subprocess.CompletedProcess:
            state["commands"].append(cmd)
            exe = Path(cmd[0]).name.lower()
            if "mumumanager" in exe:
                if cmd[1] == "info":
                    target = cmd[3]
                    all_rows = {
                        "0": {
                            "index": "0", "name": "tomoe1", "adb_host_ip": "127.0.0.1", "adb_port": 16384,
                            "is_process_started": state["emu_started"]["0"], "is_android_started": state["emu_started"]["0"],
                            "player_state": "start_finished" if state["emu_started"]["0"] else "stopped",
                        },
                        "2": {
                            "index": "2", "name": "tomoe2", "adb_host_ip": "127.0.0.1", "adb_port": 16448,
                            "is_process_started": state["emu_started"]["2"], "is_android_started": state["emu_started"]["2"],
                            "player_state": "start_finished" if state["emu_started"]["2"] else "stopped",
                        },
                        "3": {
                            "index": "3", "name": "tomoe3",
                            **({"adb_host_ip": "127.0.0.1", "adb_port": 16480} if state["emu_started"]["3"] else {}),
                            "is_process_started": state["emu_started"]["3"], "is_android_started": state["emu_started"]["3"],
                            "player_state": "start_finished" if state["emu_started"]["3"] else "stopped",
                        },
                    }
                    if target == "all":
                        return _cp(json.dumps(all_rows))
                    return _cp(json.dumps(all_rows[target]))
                if cmd[1] == "control" and "launch" in cmd:
                    vm_idx = cmd[3]
                    state["emu_started"][vm_idx] = True
                    return _cp("ok")
            if "adb" in exe:
                if cmd[1] == "devices":
                    lines = ["List of devices attached"] + [f"{s}\tdevice" for s in sorted(state["adb_connected"])]
                    return _cp("\n".join(lines))
                if cmd[1] == "connect":
                    serial = cmd[2]
                    port_to_idx = {"127.0.0.1:16384": "0", "127.0.0.1:16448": "2", "127.0.0.1:16480": "3"}
                    if state["emu_started"].get(port_to_idx.get(serial, "")):
                        state["adb_connected"].add(serial)
                        return _cp(f"connected to {serial}")
                    return _cp(f"cannot connect to {serial}", rc=1)
                if cmd[1] == "-s":
                    serial = cmd[2]
                    shell_args = cmd[4:]
                    if shell_args[:2] == ["getprop", "sys.boot_completed"]:
                        return _cp("1")
                    if shell_args[:3] == ["pm", "list", "packages"]:
                        return _cp("package:com.netease.onmyoji.wyzymnqsd_cps")
                    if shell_args[:1] == ["pidof"]:
                        return _cp("4321") if state["game_alive"].get(serial) else _cp("", rc=1)
                    if shell_args[:2] == ["dumpsys", "window"]:
                        if state["game_fg"].get(serial):
                            return _cp("  mCurrentFocus=Window{abc u0 com.netease.onmyoji.wyzymnqsd_cps/com.netease.onmyoji.Client}")
                        return _cp("  mCurrentFocus=Window{abc u0 com.android.launcher3/Launcher}")
                    if shell_args[:2] == ["dumpsys", "activity"]:
                        return _cp("")
                    if shell_args[:2] == ["am", "start"]:
                        state["game_alive"][serial] = True
                        state["game_fg"][serial] = True
                        return _cp("Starting: Intent")
            return _cp("")

        with tempfile.TemporaryDirectory() as tmp:
            fake_mgr = Path(tmp) / "MuMuManager.exe"
            fake_mgr.write_text("", encoding="utf-8")
            fake_adb = Path(tmp) / "adb.exe"
            fake_adb.write_text("", encoding="utf-8")
            with patch.object(em, "OAS_CONFIG_DIR", Path(tmp) / "oas_cfg"):
                res = em.ensure_ready(
                    "all",
                    launch_emulator=True,
                    launch_game=True,
                    manager_path=fake_mgr,
                    adb_path=str(fake_adb),
                    runner=fake_runner,
                    sleep_fn=lambda _: None,
                )

        self.assertTrue(res["ok"])
        self.assertEqual(res["total_count"], 3)
        self.assertEqual(res["ready_count"], 3)
        self.assertEqual(res["emulator_launched_count"], 1)  # tomoe3
        self.assertEqual(res["game_launched_count"], 2)      # tomoe2 + tomoe3
        by_prof = {r["profile"]: r for r in res["results"]}
        self.assertTrue(by_prof["tomoe1"]["already_ready"])
        self.assertFalse(by_prof["tomoe1"]["game_launched"])
        self.assertFalse(by_prof["tomoe2"]["emulator_launched"])
        self.assertTrue(by_prof["tomoe2"]["game_launched"])
        self.assertTrue(by_prof["tomoe3"]["emulator_launched"])
        self.assertTrue(by_prof["tomoe3"]["game_launched"])
        self.assertEqual(by_prof["tomoe3"]["game_state"], "foreground")

    def test_agent_exposes_emulator_tools_and_grounded_chat_routes_launch(self) -> None:
        tool_names = [t["name"] for t in list_agent_tools_metadata()]
        self.assertIn("list_emulators", tool_names)
        self.assertIn("launch_emulator_and_game", tool_names)

        class _DummyMgr:
            def list(self):
                return []
            def get(self, _):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            gc = GroundedChat(
                _DummyMgr(),
                lambda: [{"task": "AreaBoss", "name": "地域鬼王", "verdict": "READY"}],
                tmp,
                Path(tmp) / "chat.json",
                relay=lambda _: {"reply": "ok"},
            )
            fake_ensure = {
                "ok": True,
                "summary": "共处理 2 个模拟器实例，就绪 2/2，新启动阴阳师 1 个",
                "results": [
                    {"ok": True, "profile": "tomoe1", "name": "tomoe1", "serial": "127.0.0.1:16384", "game_state": "foreground", "already_ready": True},
                    {"ok": True, "profile": "tomoe2", "name": "tomoe2", "serial": "127.0.0.1:16448", "game_state": "foreground", "game_launched": True},
                ],
            }
            with patch.object(em, "ensure_ready", return_value=fake_ensure) as mocked:
                reply = gc.reply("把所有模拟器里的阴阳师游戏都拉起来")
            self.assertEqual(reply["kind"], "emulator_launch")
            self.assertIn("tomoe2", reply["reply"])
            mocked.assert_called_once_with("all", launch_emulator=True, launch_game=True)

    def test_ensure_oas_config_syncs_package_and_mumu12_vm_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_dir = root / "oas_cfg"
            cfg_dir.mkdir()
            (cfg_dir / "tomoe1.json").write_text(
                json.dumps({
                    "config_name": "tomoe1",
                    "script": {
                        "device": {
                            "serial": "127.0.0.1:16384",
                            "handle": "",
                            "package_name": "auto",
                            "screenshot_method": "nemu_ipc",
                            "control_method": "minitouch",
                            "emulatorinfo_type": "MuMuPlayer12",
                            "emulatorinfo_name": "MuMuPlayer-15.0-0",
                            "emulatorinfo_path": "",
                        }
                    },
                }),
                encoding="utf-8",
            )
            # Simulate a MuMu 12 layout (shell/MuMuManager.exe + vms/MuMuPlayer-12.0-3)
            mumu_root = root / "MuMuPlayer-12.0"
            (mumu_root / "shell").mkdir(parents=True)
            (mumu_root / "vms" / "MuMuPlayer-12.0-3").mkdir(parents=True)
            mgr = mumu_root / "shell" / "MuMuManager.exe"
            exe = mumu_root / "shell" / "MuMuPlayer.exe"
            mgr.write_text("", encoding="utf-8")
            exe.write_text("", encoding="utf-8")

            with patch.object(em, "OAS_CONFIG_DIR", cfg_dir):
                out_path = em.ensure_oas_config(
                    "mumu-3",
                    "127.0.0.1:16480",
                    vm_index="3",
                    mumu_manager=mgr,
                    provider="mumu",
                    package_name="com.netease.onmyoji.wyzymnqsd_cps",
                )
            self.assertIsNotNone(out_path)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            dev = saved["script"]["device"]
            self.assertEqual(dev["serial"], "127.0.0.1:16480")
            self.assertEqual(dev["package_name"], "com.netease.onmyoji.wyzymnqsd_cps")
            self.assertEqual(dev["emulatorinfo_name"], "MuMuPlayer-12.0-3")
            self.assertTrue(dev["emulatorinfo_path"].endswith("MuMuPlayer.exe"))

    def test_oas_detect_package_ignores_assttyys_helper_apps(self) -> None:
        import os
        import sys
        import types

        oas_root = str(Path(__file__).resolve().parents[1] / "oas_embedded")
        if oas_root not in sys.path:
            sys.path.insert(0, oas_root)
        from module.device.connection import Connection

        class _FakeConn:
            serial = "127.0.0.1:16480"
            config = types.SimpleNamespace(Emulator_PackageName="auto")
            package = ""

            def list_app_packages(self, keywords=("onmyoji", "yys"), show_log=True):
                return [
                    "com.netease.onmyoji.wyzymnqsd_cps",
                    "cn.zzliux.assttyys.plugin",
                    "com.zzliux.assttyys936debugplayer",
                ]

            def adb_shell(self, cmd, **kw):
                return ""

        conn = _FakeConn()
        Connection.detect_package(conn)
        self.assertEqual(conn.package, "com.netease.onmyoji.wyzymnqsd_cps")

        # Also verify multi-channel Onmyoji prefers whichever package is in foreground
        class _MultiChannelConn(_FakeConn):
            def list_app_packages(self, keywords=("onmyoji", "yys"), show_log=True):
                return [
                    "com.netease.onmyoji.wyzymnqsd_cps",
                    "com.netease.onmyoji.bili",
                ]

            def adb_shell(self, cmd, **kw):
                if cmd[:2] == ["dumpsys", "window"]:
                    return "  mCurrentFocus=Window{123 u0 com.netease.onmyoji.bili/com.netease.onmyoji.Client}"
                return ""

        conn2 = _MultiChannelConn()
        Connection.detect_package(conn2)
        self.assertEqual(conn2.package, "com.netease.onmyoji.bili")

        # Verify Script.device raises real RequestHumanTakeover instead of exit(1) when env flag is set
        from module.exception import RequestHumanTakeover
        import script as oas_script

        s = object.__new__(oas_script.Script)
        s.config_name = "mumu-3"
        s.__dict__["config"] = types.SimpleNamespace()
        with patch.dict(os.environ, {"TOMOE_WORKER_RAISE_INIT_ERROR": "1"}):
            with patch("module.device.device.Device", side_effect=RequestHumanTakeover("boom_real_reason")):
                with self.assertRaises(RequestHumanTakeover) as ctx:
                    _ = s.device
        self.assertIn("boom_real_reason", str(ctx.exception))

    def test_fresh_pc_does_not_leak_hardcoded_tomoe1_or_tomoe2_profiles(self) -> None:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from standalone import profiles as prof_mod

        mumu_json = json.dumps({
            "0": {
                "index": "0", "name": "MuMu安卓设备", "adb_host_ip": "127.0.0.1", "adb_port": 16384,
                "is_process_started": False, "is_android_started": False, "player_state": "stopped",
            },
            "1": {
                "index": "1", "name": "MuMu安卓设备-1", "adb_host_ip": "127.0.0.1", "adb_port": 16416,
                "is_process_started": True, "is_android_started": True, "player_state": "start_finished",
            },
        })

        def fake_runner(cmd: list[str], *, timeout: float = 15.0) -> subprocess.CompletedProcess:
            exe = Path(cmd[0]).name.lower()
            if "mumumanager" in exe:
                return _cp(mumu_json)
            if "adb" in exe and cmd[1] == "devices":
                return _cp("List of devices attached\n127.0.0.1:16416\tdevice\n")
            return _cp("")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = root / "MuMuManager.exe"
            adb = root / "adb.exe"
            mgr.write_text("", encoding="utf-8")
            adb.write_text("", encoding="utf-8")
            oas_cfg = root / "oas_cfg"
            oas_cfg.mkdir()
            prof_cfg = root / "profiles.json"
            prof_cfg.write_text('{"_comment": "clean"}\n', encoding="utf-8")

            with patch.object(em, "OAS_CONFIG_DIR", oas_cfg), \
                 patch.object(prof_mod, "OAS_CONFIG_DIR", oas_cfg), \
                 patch.object(prof_mod, "PROFILES_CONFIG", prof_cfg), \
                 patch.object(em, "find_ld_console", return_value=None):
                rows = em.list_instances(
                    include_game=False,
                    manager_path=mgr,
                    adb_path=str(adb),
                    runner=fake_runner,
                )
            self.assertEqual([r["profile"] for r in rows], ["mumu-0", "mumu-1"])
            self.assertFalse(any(r["profile"] in ("tomoe1", "tomoe2") for r in rows))

            # Verify DELETE endpoint can also remove a legacy leftover oas_embedded/config/tomoe2.json
            legacy_cfg = oas_cfg / "tomoe2.json"
            legacy_cfg.write_text(
                json.dumps({"config_name": "tomoe2", "script": {"device": {"serial": "127.0.0.1:16448"}}}),
                encoding="utf-8",
            )
            app = FastAPI()
            em.attach_routes(app)
            client = TestClient(app)
            with patch.object(em, "OAS_CONFIG_DIR", oas_cfg), \
                 patch.object(prof_mod, "OAS_CONFIG_DIR", oas_cfg), \
                 patch.object(prof_mod, "PROFILES_CONFIG", prof_cfg), \
                 patch.object(em, "list_instances", return_value=[]):
                resp = client.delete("/tomoe-ai/emulators/profiles/tomoe2")
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.json()["deleted_oas_config"])
            self.assertFalse(legacy_cfg.exists())

    def test_mumu_5555_and_7555_port_aliases_deduplicated_by_boot_id_while_keeping_distinct_vm(self) -> None:
        from standalone import profiles as prof_mod

        mumu_json = json.dumps({
            "0": {
                "index": "0", "name": "MuMu安卓设备", "adb_host_ip": "127.0.0.1", "adb_port": 16384,
                "is_process_started": True, "is_android_started": True, "player_state": "start_finished",
            },
        })

        # Case 1: Single MuMu VM #0 exposed on 16384 + 5555 + 7555 (same boot_id),
        # even when stale oas_embedded/config/adb-127.0.0.1_5555.json & 7555.json exist on disk!
        boot_ids = {
            "127.0.0.1:16384": "4a07b493-89a8-4165-bb68-f44c5c52beeb",
            "127.0.0.1:5555": "4a07b493-89a8-4165-bb68-f44c5c52beeb",
            "127.0.0.1:7555": "4a07b493-89a8-4165-bb68-f44c5c52beeb",
        }

        def fake_runner(cmd: list[str], *, timeout: float = 15.0) -> subprocess.CompletedProcess:
            exe = Path(cmd[0]).name.lower()
            if "mumumanager" in exe:
                return _cp(mumu_json)
            if "adb" in exe:
                if cmd[1] == "devices":
                    return _cp(
                        "List of devices attached\n"
                        "127.0.0.1:16384\tdevice\n"
                        "127.0.0.1:5555\tdevice\n"
                        "127.0.0.1:7555\tdevice\n"
                    )
                if cmd[1] == "-s":
                    ser = cmd[2]
                    sh = cmd[4:]
                    if sh == ["cat", "/proc/sys/kernel/random/boot_id"]:
                        return _cp(boot_ids.get(ser, ""))
                    if sh[:3] == ["pm", "list", "packages"]:
                        return _cp("package:com.netease.onmyoji.mumumnqmacos_cps")
                    if sh[:1] == ["pidof"]:
                        return _cp("5001")
                    if sh[:2] == ["dumpsys", "window"]:
                        return _cp("mCurrentFocus=Window{a u0 com.netease.onmyoji.mumumnqmacos_cps/com.netease.onmyoji.Client}")
                    if sh[:2] == ["wm", "size"]:
                        return _cp("Physical size: 720x1280")
            return _cp("")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = root / "MuMuManager.exe"
            adb = root / "adb.exe"
            mgr.write_text("", encoding="utf-8")
            adb.write_text("", encoding="utf-8")
            oas_cfg = root / "oas_cfg"
            oas_cfg.mkdir()
            prof_cfg = root / "profiles.json"
            prof_cfg.write_text('{"_comment": "clean"}\n', encoding="utf-8")
            # Simulate leftover auto-created adb-*.json configs from earlier runs
            for port in ("5555", "7555"):
                (oas_cfg / f"adb-127.0.0.1_{port}.json").write_text(
                    json.dumps({"config_name": f"adb-127.0.0.1_{port}", "script": {"device": {"serial": f"127.0.0.1:{port}"}}}),
                    encoding="utf-8",
                )

            with patch.object(em, "OAS_CONFIG_DIR", oas_cfg), \
                 patch.object(prof_mod, "OAS_CONFIG_DIR", oas_cfg), \
                 patch.object(prof_mod, "PROFILES_CONFIG", prof_cfg), \
                 patch.object(em, "find_ld_console", return_value=None):
                rows = em.list_instances(include_game=True, manager_path=mgr, adb_path=str(adb), runner=fake_runner)
                self.assertEqual([r["profile"] for r in rows], ["mumu-0"])
                self.assertEqual(set(rows[0].get("alias_serials") or []), {"127.0.0.1:5555", "127.0.0.1:7555"})

                # Also verify include_game=False suppresses raw 5555/7555 aliases when no stale oas_cfg exists
                (oas_cfg / "adb-127.0.0.1_5555.json").unlink()
                (oas_cfg / "adb-127.0.0.1_7555.json").unlink()
                fast_rows = em.list_instances(include_game=False, manager_path=mgr, adb_path=str(adb), runner=fake_runner)
                self.assertEqual([r["profile"] for r in fast_rows], ["mumu-0"])

                # Case 2: If 127.0.0.1:5555 actually belongs to a DIFFERENT emulator (e.g. BlueStacks),
                # its boot_id differs from MuMu VM #0 -> MUST be kept!
                boot_ids["127.0.0.1:5555"] = "99124c82-b8cd-4f10-b46b-cb9029b5b8cc"
                mixed_rows = em.list_instances(include_game=True, manager_path=mgr, adb_path=str(adb), runner=fake_runner)
                self.assertEqual([r["profile"] for r in mixed_rows], ["mumu-0", "adb-127.0.0.1_5555"])

    def test_configure_emulator_probe_disconnects_duplicate_mumu_port_aliases(self) -> None:
        from tools import configure_emulator as ce

        connected: set[str] = set()
        disconnected: list[str] = []
        same_bid = "4a07b493-89a8-4165-bb68-f44c5c52beeb"

        def fake_adb(*args: str, timeout: float = 8.0) -> subprocess.CompletedProcess:
            if args[0] == "connect":
                if args[1] in ("127.0.0.1:16384", "127.0.0.1:5555", "127.0.0.1:7555"):
                    connected.add(args[1])
                    return subprocess.CompletedProcess(args=list(args), returncode=0, stdout=f"connected to {args[1]}", stderr="")
                return subprocess.CompletedProcess(args=list(args), returncode=1, stdout="cannot connect", stderr="")
            if args[0] == "disconnect":
                disconnected.append(args[1])
                connected.discard(args[1])
                return subprocess.CompletedProcess(args=list(args), returncode=0, stdout=f"disconnected {args[1]}", stderr="")
            if args[0] == "devices":
                lines = ["List of devices attached"] + [f"{s}\tdevice" for s in sorted(connected)]
                return subprocess.CompletedProcess(args=list(args), returncode=0, stdout="\n".join(lines), stderr="")
            if args[0] == "-s" and args[2:] == ("shell", "cat", "/proc/sys/kernel/random/boot_id"):
                return subprocess.CompletedProcess(args=list(args), returncode=0, stdout=same_bid + "\n", stderr="")
            return subprocess.CompletedProcess(args=list(args), returncode=0, stdout="", stderr="")

        with patch.object(ce, "_run_adb", side_effect=fake_adb):
            devs = ce.probe_common_ports()

        self.assertEqual(devs, [("127.0.0.1:16384", "device")])
        self.assertEqual(set(disconnected), {"127.0.0.1:5555", "127.0.0.1:7555"})

    def test_adb_offline_disconnects_before_reconnect_and_never_reports_not_installed(self) -> None:
        calls: list[list[str]] = []
        state = {"dev": "offline"}

        def fake_runner(cmd: list[str], *, timeout: float = 15.0) -> subprocess.CompletedProcess:
            calls.append(list(cmd))
            if cmd[1] == "devices":
                return _cp(f"List of devices attached\n127.0.0.1:16448\t{state['dev']}\n")
            if cmd[1] == "disconnect":
                state["dev"] = "gone"
                return _cp("disconnected 127.0.0.1:16448")
            if cmd[1] == "connect":
                if state["dev"] == "gone":
                    state["dev"] = "device"
                    return _cp("connected to 127.0.0.1:16448")
                return _cp("failed to connect", rc=1)
            if cmd[1] == "-s" and cmd[3] == "shell":
                return _cp("", stderr="adb.exe: device offline", rc=1)
            return _cp("")

        # 1) Offline serial triggers disconnect -> connect recovery
        ok = em.adb_connect("127.0.0.1:16448", adb_path="adb.exe", runner=fake_runner)
        self.assertTrue(ok)
        self.assertIn(["adb.exe", "disconnect", "127.0.0.1:16448"], calls)

        # 2) When pm list packages fails with device offline, inspect_game_state returns adb_offline (NOT not_installed!)
        g = em.inspect_game_state("127.0.0.1:16448", adb_path="adb.exe", runner=fake_runner)
        self.assertEqual(g["game_state"], "adb_offline")
        self.assertIn("device offline", g.get("adb_shell_error", ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
