"""learned_tasks 离线回归测试（全局路径隔离，不污染真实文件）。

运行（F:/tomoe-ai 下）：
    & .stackvenv-313/Scripts/python.exe -m unittest server.test_learned_tasks -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    from server import learned_tasks as lt
except ModuleNotFoundError:
    import learned_tasks as lt


class LearnedTasksTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self._orig = (lt.NATIVE, lt.LEDGER, lt.GATE, lt.TRAJ, lt.LEARNED)
        lt.NATIVE = root / "native_tasks.json"
        lt.LEDGER = root / "learned_tasks.json"
        lt.GATE = root / "gate_report.json"
        lt.TRAJ = root / "trajectories.jsonl"
        lt.LEARNED = root / "learned"
        lt._write_json(lt.NATIVE, {"version": 1,
                                   "tasks": [{"id": "AreaBoss", "name": "地域鬼王"}]})

    def tearDown(self):
        (lt.NATIVE, lt.LEDGER, lt.GATE, lt.TRAJ, lt.LEARNED) = self._orig
        self._tmp.cleanup()

    def test_confirm_required(self):
        r = lt.register_task("NewEvent", "新活动", confirm=False)
        self.assertTrue(r["confirm_required"])
        self.assertNotIn("NewEvent", [t["id"] for t in lt._read_json(lt.NATIVE)["tasks"]])

    def test_register_creates_gate_placeholder_and_ledger(self):
        r = lt.register_task("NewEvent", "新活动", confirm=True)
        self.assertTrue(r["registered"])
        self.assertTrue(r["autotrain_auto_included"])
        gate = lt._read_json(lt.GATE)
        self.assertEqual(gate["tasks"]["NewEvent"]["verdict"], "NO_DATA")
        led = lt._read_json(lt.LEDGER)
        self.assertEqual(led["tasks"][0]["status"], "registered")

    def test_register_duplicate_is_noop(self):
        lt.register_task("NewEvent", "新活动", confirm=True)
        r = lt.register_task("NewEvent", "新活动", confirm=True)
        self.assertFalse(r["registered"])
        self.assertEqual(r["reason"], "already_exists")

    def test_bootstrap_requires_trajectory(self):
        r = lt.bootstrap("NewEvent")
        self.assertFalse(r["bootstrapped"])
        self.assertEqual(r["reason"], "no_trajectory")

    def test_bootstrap_prepares_snapshot(self):
        lt.register_task("NewEvent", "新活动", confirm=True)
        with lt.TRAJ.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": "t1", "task": "NewEvent",
                                "step_count": 3, "safe_step_count": 2,
                                "execution_dispatched": False, "steps": []}) + "\n")
        r = lt.bootstrap("NewEvent")
        self.assertTrue(r["bootstrapped"])
        snap = lt._read_json(Path(r["snapshot"]))
        self.assertEqual(snap["task"], "NewEvent")
        self.assertFalse(snap["execution_dispatched"])
        led = lt._read_json(lt.LEDGER)
        self.assertEqual(led["tasks"][0]["status"], "bootstrapped_pending_data")

    def test_http_routes(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        lt.attach_routes(app)
        c = TestClient(app)
        r = c.post("/tomoe-ai/learned/tasks/register",
                   json={"id": "NewEvent", "name": "新活动", "confirm": True})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["registered"])
        listed = c.get("/tomoe-ai/learned/tasks").json()
        self.assertEqual(listed["count"], 1)


if __name__ == "__main__":
    unittest.main()
