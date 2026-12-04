"""Unit & concurrency tests for Tomoe multi-window parallel architecture (MuMu / LDPlayer / ADB)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from server import (
    cleanup_authority,
    cleanup_evidence,
    completion,
    device_guard,
    emulator_manager as em,
    loop_control,
    mission as mission_mod,
    ocr_vision_service,
)
from server.grounded_chat import GroundedChat
from server.llm_agent import TomoeAgentExecutor
from server.runs import RunManager, BusyError
from standalone import profiles as prof_mod


def _cp(stdout: str = "", stderr: str = "", rc: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=[], returncode=rc, stdout=stdout.encode("utf-8"), stderr=stderr.encode("utf-8")
    )


class _FakeRunManager:
    def __init__(self):
        self.runs: dict[str, dict] = {}
        self.started_calls: list[tuple[str, str]] = []
        self.stopped_ids: list[str] = []

    def start(self, task, mode, config, oas_repo, allow_experimental=False, max_actions=20, confirmed=False, **kw):
        assert confirmed is True
        rid = f"run-{config}-{len(self.runs) + 1}"
        now = time.time()
        rec = {
            "id": rid,
            "task": task,
            "name": task,
            "mode": mode,
            "config": config,
            "status": "running",
            "started": now,
            "finished": None,
            "worker_alive": True,
            "stats": {},
            "events": [{"type": "start", "run_id": rid, "task": task, "config": config, "mode": "model", "ts": now}],
        }
        self.runs[rid] = rec
        self.started_calls.append((config, task))
        return dict(rec)

    def finish(self, run_id: str, *, completed: bool = True, error: str | None = None):
        rec = self.runs[run_id]
        t_end = time.time()
        if error:
            rec["status"] = "error"
            rec["worker_alive"] = False
            rec["finished"] = t_end
            rec["stats"] = {"error": error, "worker_exit_code": 1}
        else:
            rec["status"] = "finished"
            rec["worker_alive"] = False
            rec["finished"] = t_end
            st = {
                "reason": "done",
                "task_completed": completed,
                "courtyard_verified": completed,
                "page": "page_main",
                "worker_exit_code": 0,
                "actions": 3,
                "cleanup": {"state": "courtyard_observed", "at_courtyard": True},
            }
            rec["stats"] = st
            rec["events"].append({"type": "action", "run_id": run_id, "task": rec["task"], "config": rec["config"], "page": "page_main", "ts": t_end})
            rec["events"].append({"type": "done", "run_id": run_id, "task": rec["task"], "config": rec["config"], "terminal": True, "reason": "done", "stats": st, "ts": t_end})

    def get(self, run_id):
        rec = self.runs.get(run_id)
        return dict(rec) if rec else None

    def list(self):
        return [dict(r) for r in self.runs.values()]

    def active_runs(self, config=None):
        return [dict(r) for r in self.runs.values() if r["status"] in ("running", "stopping") and (not config or r["config"] == config)]

    def stop(self, run_id):
        rec = self.runs.get(run_id)
        if not rec:
            return False
        self.stopped_ids.append(run_id)
        rec["status"] = "stopped"
        rec["worker_alive"] = False
        rec["finished"] = time.time()
        rec["stats"] = {"reason": "user_stop", "worker_exit_code": 0}
        return True


class TestMultiEmulatorProvidersAndLocks(unittest.TestCase):
    def test_parse_ld_list2_and_discover_mumu_ld_and_generic_adb(self) -> None:
        ld_out = (
            "0,雷电多开0,111,222,1,4100,4101,1280,720,240\n"
            "1,ld_alt,0,0,0,-1,-1,960,540,160\n"
        )
        parsed = em.parse_ld_list2_output(ld_out)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["index"], "0")
        self.assertTrue(parsed[0]["is_android_started"])
        self.assertEqual(parsed[0]["resolution"], "1280x720")
        self.assertTrue(parsed[0]["resolution_ok"])
        self.assertEqual(parsed[0]["serial"], "emulator-5554")
        self.assertFalse(parsed[1]["is_android_started"])
        self.assertFalse(parsed[1]["resolution_ok"])

        mumu_json = json.dumps({
            "0": {"index": "0", "name": "tomoe1", "adb_host_ip": "127.0.0.1", "adb_port": 16384,
                  "is_process_started": True, "is_android_started": True, "player_state": "start_finished"},
        })

        def fake_runner(cmd: list[str], *, timeout: float = 15.0):
            exe = Path(cmd[0]).name.lower()
            if "mumumanager" in exe:
                return _cp(mumu_json)
            if "ldconsole" in exe:
                return _cp(ld_out)
            if "adb" in exe:
                if cmd[1] == "devices":
                    return _cp(
                        "List of devices attached\n"
                        "127.0.0.1:16384\tdevice\n"
                        "emulator-5554\tdevice\n"
                        "127.0.0.1:5555\tdevice\n"
                        "127.0.0.1:62001\tdevice\n"
                    )
                if cmd[1] == "-s":
                    sh = cmd[4:]
                    if sh[:3] == ["pm", "list", "packages"]:
                        return _cp("package:com.netease.onmyoji")
                    if sh[:1] == ["pidof"]:
                        return _cp("8888")
                    if sh[:2] == ["dumpsys", "window"]:
                        return _cp("mCurrentFocus=Window{1 u0 com.netease.onmyoji/com.netease.onmyoji.Client}")
                    if sh[:2] == ["wm", "size"]:
                        return _cp("Physical size: 1280x720")
            return _cp("")

        with tempfile.TemporaryDirectory() as tmp:
            mgr = Path(tmp) / "MuMuManager.exe"
            ldc = Path(tmp) / "ldconsole.exe"
            adb = Path(tmp) / "adb.exe"
            for f in (mgr, ldc, adb):
                f.write_text("", encoding="utf-8")
            with patch.object(em, "OAS_CONFIG_DIR", Path(tmp) / "oas_cfg"):
                rows = em.list_instances(
                    include_game=True,
                    manager_path=mgr,
                    ld_console_path=ldc,
                    adb_path=str(adb),
                    runner=fake_runner,
                )
        by_provider = {}
        for r in rows:
            by_provider.setdefault(r["provider"], []).append(r)
        self.assertIn("mumu", by_provider)
        self.assertIn("ldplayer", by_provider)
        self.assertIn("adb", by_provider)
        # 127.0.0.1:5555 is deduplicated against ld-0 (emulator-5554), while 127.0.0.1:62001 appears as generic adb
        adb_only = [r for r in by_provider["adb"] if r["serial"] == "127.0.0.1:62001"]
        self.assertEqual(len(adb_only), 1)
        self.assertFalse(any(r["serial"] == "127.0.0.1:5555" for r in by_provider["adb"]))
        self.assertEqual(adb_only[0]["game_state"], "foreground")
        self.assertEqual(adb_only[0]["resolution"], "1280x720")
        self.assertTrue(adb_only[0]["resolution_ok"])

    def test_mumu_emulator_port_aliases_are_deduplicated_from_generic_adb(self) -> None:
        mumu_json = json.dumps({
            "0": {"index": "0", "name": "tomoe1", "adb_host_ip": "127.0.0.1", "adb_port": 16384,
                  "is_process_started": True, "is_android_started": True, "player_state": "start_finished"},
            "2": {"index": "2", "name": "tomoe2", "adb_host_ip": "127.0.0.1", "adb_port": 16448,
                  "is_process_started": True, "is_android_started": True, "player_state": "start_finished"},
        })

        def fake_runner(cmd: list[str], *, timeout: float = 15.0):
            exe = Path(cmd[0]).name.lower()
            if "mumumanager" in exe:
                return _cp(mumu_json)
            if "adb" in exe and cmd[1] == "devices":
                return _cp(
                    "List of devices attached\n"
                    "127.0.0.1:16384\tdevice\n"
                    "127.0.0.1:16448\tdevice\n"
                    "emulator-5554\tdevice\n"
                    "emulator-5558\tdevice\n"
                )
            return _cp("")

        with tempfile.TemporaryDirectory() as tmp:
            mgr = Path(tmp) / "MuMuManager.exe"
            adb = Path(tmp) / "adb.exe"
            mgr.write_text("", encoding="utf-8")
            adb.write_text("", encoding="utf-8")
            with patch.object(em, "OAS_CONFIG_DIR", Path(tmp) / "oas_cfg"), \
                 patch.object(em, "find_ld_console", return_value=None):
                rows = em.list_instances(include_game=False, manager_path=mgr, adb_path=str(adb), runner=fake_runner)
        self.assertEqual([r["profile"] for r in rows], ["tomoe1", "tomoe2"])

    def test_ensure_ready_launches_ldplayer_vm_and_game(self) -> None:
        state = {"ld_started": False, "game_fg": False}

        def fake_runner(cmd: list[str], *, timeout: float = 15.0):
            exe = Path(cmd[0]).name.lower()
            if "ldconsole" in exe:
                if cmd[1] == "list2":
                    flag = "1" if state["ld_started"] else "0"
                    pid = "5100" if state["ld_started"] else "-1"
                    return _cp(f"0,ld_main,0,0,{flag},{pid},{pid},1280,720,240\n")
                if cmd[1] == "launch":
                    state["ld_started"] = True
                    return _cp("")
            if "adb" in exe:
                if cmd[1] == "devices":
                    return _cp("List of devices attached\nemulator-5554\tdevice\n" if state["ld_started"] else "List of devices attached\n")
                if cmd[1] == "-s":
                    sh = cmd[4:]
                    if sh[:2] == ["getprop", "sys.boot_completed"]:
                        return _cp("1")
                    if sh[:3] == ["pm", "list", "packages"]:
                        return _cp("package:com.netease.onmyoji")
                    if sh[:1] == ["pidof"]:
                        return _cp("999") if state["game_fg"] else _cp("", rc=1)
                    if sh[:2] == ["dumpsys", "window"]:
                        return _cp("mCurrentFocus=Window{u0 com.netease.onmyoji/com.netease.onmyoji.Client}") if state["game_fg"] else _cp("")
                    if sh[:2] == ["am", "start"]:
                        state["game_fg"] = True
                        return _cp("Starting: Intent")
            return _cp("")

        with tempfile.TemporaryDirectory() as tmp:
            ldc = Path(tmp) / "ldconsole.exe"
            adb = Path(tmp) / "adb.exe"
            ldc.write_text("", encoding="utf-8")
            adb.write_text("", encoding="utf-8")
            with patch.object(em, "OAS_CONFIG_DIR", Path(tmp) / "oas_cfg"), \
                 patch.object(em, "find_mumu_manager", return_value=None):
                res = em.ensure_ready(
                    "ld_main",
                    launch_emulator=True,
                    launch_game=True,
                    ld_console_path=ldc,
                    adb_path=str(adb),
                    runner=fake_runner,
                    sleep_fn=lambda _: None,
                )
        self.assertTrue(res["ok"])
        self.assertEqual(res["emulator_launched_count"], 1)
        self.assertEqual(res["game_launched_count"], 1)
        self.assertEqual(res["results"][0]["provider"], "ldplayer")
        self.assertEqual(res["results"][0]["serial"], "emulator-5554")

    def test_dual_device_lease_blocks_serial_collision_across_different_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "alias_a.lock"
            p2 = Path(tmp) / "alias_b.lock"
            with device_guard.DeviceLease(p1, profile="alias_a", serial="127.0.0.1:16384"):
                # Different profile name pointing at the SAME serial must fail!
                with self.assertRaises(device_guard.DeviceBusy):
                    device_guard.DeviceLease(p2, profile="alias_b", serial="127.0.0.1:16384").acquire()
                # Different profile AND different serial succeeds concurrently!
                with device_guard.DeviceLease(p2, profile="alias_b", serial="127.0.0.1:16448"):
                    pass
            # After release, alias_b can acquire 16384 cleanly.
            with device_guard.DeviceLease(p2, profile="alias_b", serial="127.0.0.1:16384"):
                pass

    def test_profile_override_save_resolve_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "profiles.json"
            prof_mod.save_profile_override("ld-0", "emulator-5554", label="雷电0号", provider="ldplayer", vm_index="0", config_path=cfg_path)
            all_p = prof_mod.all_profiles(include_mumu_discovery=False, include_ld_discovery=False, include_oas_configs=False, config_path=cfg_path)
            self.assertIn("ld-0", all_p)
            self.assertEqual(all_p["ld-0"]["serial"], "emulator-5554")
            self.assertEqual(all_p["ld-0"]["provider"], "ldplayer")
            self.assertTrue(prof_mod.delete_profile_override("ld-0", config_path=cfg_path))
            self.assertFalse(prof_mod.delete_profile_override("ld-0", config_path=cfg_path))


class TestMultiWindowMissionsAndVerification(unittest.TestCase):
    def _rows(self):
        return [
            {"task": "DailyTrifles", "name": "每日琐事", "verdict": "READY"},
            {"task": "AreaBoss", "name": "地域鬼王", "verdict": "READY"},
            {"task": "WantedQuests", "name": "悬赏封印", "verdict": "READY"},
        ]

    def test_three_windows_run_independently_with_fault_isolation_and_batch_ops(self) -> None:
        mgr = _FakeRunManager()
        with tempfile.TemporaryDirectory() as tmp:
            goal_file = Path(tmp) / "agent-goal.json"
            m = mission_mod.Missions(mgr, self._rows, tmp, goal_file)

            # Batch prepare across 3 windows simultaneously
            bp = m.batch_prepare(["tomoe1", "tomoe2", "ld-0"], ["DailyTrifles", "AreaBoss"], budget=20, text="多开日常")
            self.assertTrue(bp["ok"])
            self.assertEqual(bp["prepared_count"], 3)
            self.assertEqual(set(m.snapshots().keys()), {"tomoe1", "tomoe2", "ld-0"})

            # Batch resume requires explicit confirmation
            with self.assertRaises(ValueError):
                m.batch_resume(False, "req-batch-001")

            # Start all 3 windows in parallel!
            br = m.batch_resume(True, "req-batch-001", profiles=["tomoe1", "tomoe2", "ld-0"], auto_continue=False)
            self.assertTrue(br["ok"])
            self.assertEqual(br["started_count"], 3)
            self.assertEqual({s["profile"] for s in br["started"]}, {"tomoe1", "tomoe2", "ld-0"})

            snaps = m.snapshots()
            rid1, rid2, rid3 = snaps["tomoe1"]["run_id"], snaps["tomoe2"]["run_id"], snaps["ld-0"]["run_id"]
            self.assertEqual(snaps["tomoe1"]["state"], "running")
            self.assertEqual(snaps["tomoe2"]["state"], "running")
            self.assertEqual(snaps["ld-0"]["state"], "running")

            # Fault isolation: tomoe2 errors out, ld-0 finishes cleanly, tomoe1 keeps running!
            mgr.finish(rid2, error="mock_adb_disconnect")
            mgr.finish(rid3, completed=True)
            m.tick()

            snaps2 = m.snapshots()
            self.assertEqual(snaps2["tomoe1"]["state"], "running")       # unaffected!
            self.assertEqual(snaps2["tomoe2"]["state"], "failed")        # isolated failure
            self.assertEqual(snaps2["ld-0"]["state"], "paused")          # step 1 done, advanced to step 2!
            self.assertEqual(snaps2["ld-0"]["index"], 1)

            # Batch pause stops remaining running window (tomoe1)
            bpause = m.batch_pause()
            self.assertTrue(bpause["ok"])
            self.assertIn(rid1, mgr.stopped_ids)

            # Reload from disk simulates server restart -> v2 persists cleanly
            m2 = mission_mod.Missions(mgr, self._rows, tmp, goal_file)
            self.assertEqual(set(m2.snapshots().keys()), {"tomoe1", "tomoe2", "ld-0"})

    def test_v1_goal_file_migrates_to_v2_and_marks_running_needs_verification(self) -> None:
        mgr = _FakeRunManager()
        with tempfile.TemporaryDirectory() as tmp:
            goal_file = Path(tmp) / "agent-goal.json"
            goal_file.write_text(json.dumps({
                "goal": {
                    "id": "old123456789",
                    "name": "旧单目标",
                    "config": "tomoe2",
                    "steps": ["DailyTrifles"],
                    "index": 0,
                    "budget": 20,
                    "state": "running",
                    "desired": "running",
                    "auto_continue": True,
                    "run_id": "deadrun",
                    "history": [],
                    "consumed_tokens": [],
                }
            }), encoding="utf-8")
            m = mission_mod.Missions(mgr, self._rows, tmp, goal_file)
            snaps = m.snapshots()
            self.assertIn("tomoe2", snaps)
            self.assertEqual(snaps["tomoe2"]["state"], "needs_verification")
            self.assertFalse(snaps["tomoe2"]["auto_continue"])

    def test_dynamic_cleanup_and_completion_for_third_window_and_fail_closed_on_unknown(self) -> None:
        now = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            # Configure a 3rd window profile ld-0 -> emulator-5554
            with patch.object(prof_mod, "PROFILES_CONFIG", Path(tmp) / "profiles.json"):
                prof_mod.save_profile_override("ld-0", "emulator-5554", provider="ldplayer")
                self.assertEqual(cleanup_authority.resolve_expected_serial("ld-0"), "emulator-5554")
                self.assertIsNone(cleanup_authority.resolve_expected_serial("totally_unknown_profile"))

                # Completion verification accepts ld-0 when identity matches end-to-end
                st = {"reason": "done", "task_completed": True, "courtyard_verified": True, "page": "page_main", "worker_exit_code": 0}
                rec = {
                    "id": "ldrun001",
                    "task": "DailyTrifles",
                    "config": "ld-0",
                    "serial": "emulator-5554",
                    "mode": "model",
                    "status": "finished",
                    "started": now - 5,
                    "finished": now - 1,
                    "worker_alive": False,
                    "stats": st,
                    "events": [
                        {"type": "start", "run_id": "ldrun001", "task": "DailyTrifles", "config": "ld-0", "mode": "model", "ts": now - 5},
                        {"type": "action", "run_id": "ldrun001", "task": "DailyTrifles", "config": "ld-0", "page": "page_main", "ts": now - 2},
                        {"type": "done", "run_id": "ldrun001", "task": "DailyTrifles", "config": "ld-0", "terminal": True, "reason": "done", "stats": st, "ts": now - 1},
                    ],
                }
                v = completion.verify_record(rec, expected_id="ldrun001", expected_task="DailyTrifles", expected_config="ld-0", now=now)
                self.assertEqual(v["state"], "completed")
                self.assertTrue(v["can_advance"])

                # Archive reader works for ld-0 when expected_config="ld-0", rejects when expected_config="tomoe1"
                run_dir = Path(tmp) / "ldrun001"
                run_dir.mkdir()
                (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in rec["events"]) + "\n", encoding="utf-8")
                arch = completion.read_archive(tmp, "ldrun001", expected_config="ld-0")
                self.assertEqual(arch["config"], "ld-0")
                with self.assertRaises(ValueError):
                    completion.read_archive(tmp, "ldrun001", expected_config="tomoe1")

    def test_grounded_chat_and_agent_route_multi_window_targets(self) -> None:
        mgr = _FakeRunManager()
        with tempfile.TemporaryDirectory() as tmp:
            m = mission_mod.Missions(mgr, self._rows, tmp, Path(tmp) / "goals.json")
            gc = GroundedChat(mgr, self._rows, tmp, Path(tmp) / "chat.json", relay=lambda _: {"reply": "ok"})
            gc.mission = m

            rep = gc.reply("开始地域鬼王", target_profiles=["tomoe1", "tomoe2"])
            self.assertEqual(rep["kind"], "goal_prepared")
            self.assertEqual(set(m.snapshots().keys()), {"tomoe1", "tomoe2"})

            ex = TomoeAgentExecutor(gc, target_profiles=["tomoe1", "tomoe2"])
            rt = ex.execute("get_runtime_status", {})
            self.assertTrue(rt["ok"])
            self.assertEqual(set(rt["goals"].keys()), {"tomoe1", "tomoe2"})

    def test_ocr_routes_offload_blocking_work_to_thread(self) -> None:
        app = FastAPI()
        ocr_vision_service.attach_routes(app)

        @app.get("/ping")
        async def ping():
            return {"ok": True}

        class _SlowOcr:
            engine_name = "mock"
            ocr_version = "mock"
            def warmup(self): pass
            def ocr_single_line(self, img, **kw):
                time.sleep(0.15)
                return ("测试", 0.99)

        import cv2
        import numpy as np
        ok, buf = cv2.imencode(".png", np.zeros((32, 64, 3), dtype=np.uint8))
        self.assertTrue(ok)
        png_bytes = buf.tobytes()

        with patch.object(ocr_vision_service, "get_ocr_engine", return_value=_SlowOcr()):
            client = TestClient(app)
            r = client.post("/tomoe-ai/ocr/single-line", content=png_bytes, headers={"Content-Type": "image/png"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["text"], "测试")


if __name__ == "__main__":
    unittest.main(verbosity=2)
