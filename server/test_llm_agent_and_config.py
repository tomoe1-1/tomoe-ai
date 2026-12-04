"""Offline unit tests for OpenAI-compatible API config, tool-calling Agent, LLM-guided self-heal, and Teacher->CfC distill jobs."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from server import bot_permissions as bp
from server import grounded_chat as gc
from server import llm_agent as agent
from server import llm_provider_chain as lpc
from server import mission as mission_mod
from server import teacher_distill_api as distill_api


ROWS = lambda: [
    {"task": "AreaBoss", "name": "地域鬼王", "verdict": "READY"},
    {"task": "FallenSun", "name": "日轮之陨", "verdict": "NO_DATA"},
    {"task": "EternitySea", "name": "永生之海", "verdict": "NO_DATA"},
    {"task": "SixRealms", "name": "六道之门", "verdict": "NO_DATA"},
]


class MockManager:
    def __init__(self):
        self.started = []
        self.rec = None

    def list(self):
        return [dict(self.rec)] if self.rec else []

    def get(self, rid):
        return dict(self.rec) if self.rec and self.rec["id"] == rid else None

    def start(self, task, mode, config, oas, **kwargs):
        assert kwargs.get("confirmed") is True
        self.started.append((task, mode, config, kwargs))
        self.rec = {
            "id": f"run-{len(self.started)}",
            "task": task,
            "name": task,
            "mode": mode,
            "config": config,
            "status": "running",
            "started": 100.0,
            "stats": {},
            "events": [],
        }
        return dict(self.rec)

    def stop(self, rid):
        if self.rec and self.rec["id"] == rid:
            self.rec["status"] = "stopping"
            return True
        return False


class TestLlmConfigAndAgent(unittest.TestCase):
    def test_save_and_load_openai_config_preserves_key_and_masks(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "llm_config.json"
            saved = lpc.save_llm_config(
                {
                    "provider": "openai",
                    "base_url": "https://api.example.test/v1/",
                    "api_key": "sk-priv-1234567890abcdef",
                    "model": "custom-chat-a",
                    "agent_model": "custom-chat-a",
                    "teacher_model": "custom-teacher-b",
                    "models": ["custom-chat-a", "custom-teacher-b", "custom-fast-c"],
                    "fallback_to_kilo": True,
                },
                config_path=cfg_path,
            )
            self.assertEqual(saved["provider"], "openai")
            self.assertEqual(saved["base_url"], "https://api.example.test/v1")
            pub = lpc.public_llm_config(saved, config_path=cfg_path)
            self.assertTrue(pub["has_api_key"])
            self.assertNotIn("1234567890", pub["api_key_masked"])

            # Blank api_key preserves existing secret
            saved2 = lpc.save_llm_config(
                {"model": "custom-teacher-b", "api_key": ""},
                config_path=cfg_path,
            )
            self.assertEqual(saved2["api_key"], "sk-priv-1234567890abcdef")

            chain_teacher = lpc.build_default_chain(config_path=cfg_path, role="teacher")
            self.assertEqual(chain_teacher.providers[0].name, "openai")
            self.assertEqual(chain_teacher.providers[0].models[0], "custom-teacher-b")
            self.assertEqual(chain_teacher.providers[1].name, "kilo")

            # Custom API profiles save / activate / delete
            lpc.save_llm_profile(
                {
                    "name": "自定义中转",
                    "provider": "openai",
                    "base_url": "https://proxy.example.test/v1",
                    "clear_api_key": True,
                    "model": "custom-chat-a",
                    "models": ["custom-chat-a", "custom-teacher-b"],
                },
                config_path=cfg_path,
            )
            act = lpc.activate_llm_profile("自定义中转", config_path=cfg_path)
            self.assertEqual(act["base_url"], "https://proxy.example.test/v1")
            self.assertEqual(act["api_key"], "")
            after_del = lpc.delete_llm_profile("自定义中转", config_path=cfg_path)
            self.assertEqual(after_del["profiles"], [])

    def test_agent_executes_multi_step_tools_and_respects_direct_op_permission(self):
        with tempfile.TemporaryDirectory() as td:
            old_perm = bp.PERM_PATH
            bp.PERM_PATH = Path(td) / "perms.json"
            try:
                mgr = MockManager()
                svc = gc.GroundedChat(mgr, ROWS, "fake", Path(td) / "chat.json")
                svc.mission = mission_mod.Missions(mgr, ROWS, "fake", Path(td) / "goal.json")

                round_idx = {"n": 0}

                def fake_send(provider, model, messages, max_tokens, temperature):
                    round_idx["n"] += 1
                    if round_idx["n"] == 1:
                        return {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "prepare_goal",
                                        "arguments": json.dumps({"tasks": ["日轮之陨"], "max_actions": 25}, ensure_ascii=False),
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "start_goal_execution",
                                        "arguments": "{}",
                                    },
                                },
                            ],
                        }
                    return {"content": "已为你保存日轮之陨目标；当前未授予直接操作游戏权限，请点击确认按钮启动。"}

                p = lpc.Provider("openai", "https://example.test/v1", ["custom-chat-a"], api_key="sk-test")
                fake_chain = lpc.ProviderChain([p], send=fake_send)
                res = agent.run_agent_turn(
                    svc,
                    "用新模型帮我带小模型玩日轮之陨",
                    chain=fake_chain,
                    aliases=gc._TASK_ALIASES,
                )
                self.assertEqual(res["kind"], "goal_prepared")
                self.assertEqual(len(res["tool_traces"]), 2)
                self.assertTrue(res["tool_traces"][0]["ok"])
                self.assertFalse(res["tool_traces"][1]["ok"])  # permission_required
                self.assertEqual(mgr.started, [])
                self.assertEqual(res["goal"]["steps"], ["FallenSun"])
                self.assertEqual(res["goal"]["state"], "paused")

                # Grant direct_game_op and verify start_goal_execution dispatches confirmed run
                bp.set_permissions(screenshot_vision=True, direct_game_op=True, auto_self_heal=True, path=bp.PERM_PATH)
                round_idx["n"] = 0

                def fake_send_exec(provider, model, messages, max_tokens, temperature):
                    round_idx["n"] += 1
                    if round_idx["n"] == 1:
                        return {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_go",
                                    "type": "function",
                                    "function": {"name": "start_goal_execution", "arguments": '{"auto_continue":true}'},
                                }
                            ],
                        }
                    return {"content": "已确认并启动日轮之陨实机带教执行。"}

                res2 = agent.run_agent_turn(
                    svc,
                    "立刻开始跑这个目标",
                    chain=lpc.ProviderChain([p], send=fake_send_exec),
                    aliases=gc._TASK_ALIASES,
                )
                self.assertEqual(res2["kind"], "agent_action")
                self.assertTrue(res2["tool_traces"][0]["ok"])
                self.assertEqual(len(mgr.started), 1)
                self.assertEqual(mgr.started[0][0], "FallenSun")
            finally:
                bp.PERM_PATH = old_perm

    def test_llm_guided_self_heal_selects_safe_button(self):
        import numpy as np

        class FakeDev:
            def __init__(self):
                self.taps = []
                self.n = 0

            def screenshot(self):
                self.n += 1
                img = np.zeros((720, 1280, 3), dtype=np.uint8)
                img[:, :, 1] = (self.n * 50) % 255
                return img

            def tap(self, x, y):
                self.taps.append((x, y))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "perms.json"
            bp.set_permissions(screenshot_vision=True, direct_game_op=True, auto_self_heal=True, path=p)
            dev = FakeDev()

            def matcher(img, aid):
                if aid == "I_UI_BACK_YELLOW":
                    return {"ok": True, "score": 0.9, "center": [48, 52]}
                if aid == "I_UI_CONFIRM":
                    return {"ok": True, "score": 0.92, "center": [760, 460]}
                return {"ok": False, "score": 0.1}

            fake_llm = lambda msgs: ('{"selected":"click:I_UI_CONFIRM"}', {"used_model": "openai/custom-chat-a"})
            heal = bp.self_heal_screen(
                "tomoe1",
                max_clicks=1,
                perm_path=p,
                device_factory=lambda prof, read_only=False: dev,
                matcher=matcher,
                use_lease=False,
                use_llm=True,
                llm=fake_llm,
            )
            self.assertTrue(heal["ok"])
            self.assertEqual(heal["actions_taken"][0]["target"], "click:I_UI_CONFIRM")
            self.assertEqual(heal["actions_taken"][0]["decision_source"], "llm_guided_self_heal")
            self.assertEqual(heal["actions_taken"][0]["used_model"], "openai/custom-chat-a")
            self.assertEqual(dev.taps, [(760, 460)])

    def test_distill_manager_runs_offline_job(self):
        ran = []

        def fake_runner(tasks, consult_llm, dataset_only, epochs):
            ran.append((tasks, consult_llm, dataset_only, epochs))
            return 0, ["Built dataset", "Completed Teacher->CfC distillation"]

        mgr = distill_api.TeacherDistillManager(runner_fn=fake_runner)
        job = mgr.start(tasks=["FallenSun"], consult_llm=True, dataset_only=True, epochs=8)
        self.assertIn("distill-", job["id"])
        self.assertEqual(job["tasks"], ["FallenSun"])
        import time
        for _ in range(40):
            cur = mgr.get_job(job["id"])
            if cur and cur["status"] != "running":
                break
            time.sleep(0.05)
        cur = mgr.get_job(job["id"])
        self.assertEqual(cur["status"], "done")
        self.assertEqual(ran[0], (["FallenSun"], True, True, 8))

    def test_http_endpoints_registered(self):
        from server.app import app

        client = TestClient(app)
        r1 = client.get("/tomoe-ai/llm/config")
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.json()["ok"])
        self.assertIn("provider", r1.json())
        self.assertNotIn("api_key", r1.json())

        r2 = client.get("/tomoe-ai/agent/tools")
        self.assertEqual(r2.status_code, 200)
        names = [t["name"] for t in r2.json()["tools"]]
        self.assertIn("start_teacher_distill", names)
        self.assertIn("hybrid_teach_decide", names)
        self.assertIn("prepare_goal", names)
        self.assertIn("diagnose_system", names)
        self.assertIn("test_and_switch_llm_api", names)
        self.assertIn("manage_stuck_goal", names)
        self.assertIn("inspect_workspace_file", names)
        self.assertIn("repair_environment_or_service", names)
        self.assertIn("patch_workspace_file", names)

        r3 = client.get("/tomoe-ai/teacher/distill/jobs")
        self.assertEqual(r3.status_code, 200)
        self.assertTrue(r3.json()["ok"])
        self.assertGreater(len(r3.json()["distillable_tasks"]), 5)

    def test_provider_chain_auth_short_circuit_and_no_cross_provider_model_leak(self):
        calls = []

        def fake_send(provider, model, messages, max_tokens, temperature):
            calls.append(f"{provider.name}/{model}")
            if provider.name == "openai":
                raise RuntimeError('HTTP 401: {"error":{"message":"This API key has been revoked.","code":"key_revoked"}}')
            return {"content": "Kilo 正常回答", "tool_calls": []}

        p_open = lpc.Provider("openai", "https://hub.example/v1", ["custom-chat-a", "custom-teacher-b", "custom-paid-c"])
        p_kilo = lpc.Provider("kilo", "https://api.kilo.ai/api/gateway", ["baidu/ernie-5.5-flash-preview:free", "kilo-auto/free"])
        chain = lpc.ProviderChain([p_open, p_kilo], send=fake_send)

        # Round 1: openai 401 key_revoked must immediately break to kilo AND must NOT try kilo/custom-paid-c
        msg1, meta1 = chain.call_with_tools([{"role": "user", "content": "hi"}], model="custom-paid-c")
        self.assertEqual(msg1["content"], "Kilo 正常回答")
        self.assertEqual(meta1["used_model"], "kilo/baidu/ernie-5.5-flash-preview:free")
        self.assertEqual(calls, ["openai/custom-paid-c", "kilo/baidu/ernie-5.5-flash-preview:free"])

        # Round 2 on same chain: auth-dead openai is moved behind healthy kilo, zero wasted 401 calls!
        calls.clear()
        msg2, meta2 = chain.call_with_tools([{"role": "user", "content": "hi2"}], model="custom-paid-c")
        self.assertEqual(msg2["content"], "Kilo 正常回答")
        self.assertEqual(calls, ["kilo/baidu/ernie-5.5-flash-preview:free"])

    def test_grounded_chat_routes_short_troubleshoot_and_releases_lock_during_agent(self):
        import threading
        import time as _time

        with tempfile.TemporaryDirectory() as td:
            mgr = MockManager()
            entered = threading.Event()
            release = threading.Event()
            seen_prompts = []

            def slow_agent(svc, text, **kwargs):
                seen_prompts.append(text)
                entered.set()
                release.wait(timeout=3.0)
                return {
                    "reply": "已通过工具排查完问题。",
                    "final": "已通过工具排查完问题。",
                    "source": "agent",
                    "kind": "agent_action",
                    "tool_traces": [{"tool": "diagnose_system", "label": "排查", "ok": True, "summary": "ok"}],
                    "performed_side_effect": False,
                    "context": svc.snapshot(),
                }

            svc = gc.GroundedChat(mgr, ROWS, "fake", Path(td) / "chat.json", agent_runner=slow_agent)
            svc.mission = mission_mod.Missions(mgr, ROWS, "fake", Path(td) / "goal.json")

            out_holder = {}
            t = threading.Thread(target=lambda: out_holder.setdefault("res", svc.reply("帮我排查一下为什么卡住了", use_tools=True)))
            t.start()
            self.assertTrue(entered.wait(timeout=2.0), "Short troubleshoot prompt should route to agent_runner")

            # While agent is blocked, snapshot() MUST NOT deadlock on GroundedChat.lock
            t0 = _time.monotonic()
            snap = svc.snapshot()
            self.assertLess(_time.monotonic() - t0, 1.0)
            self.assertIn("latest_run", snap)

            release.set()
            t.join(timeout=3.0)
            self.assertEqual(out_holder["res"]["kind"], "agent_action")
            self.assertEqual(seen_prompts, ["帮我排查一下为什么卡住了"])

    def test_manage_stuck_goal_and_patch_workspace_guardrails(self):
        with tempfile.TemporaryDirectory() as td:
            old_perm = bp.PERM_PATH
            bp.PERM_PATH = Path(td) / "perms.json"
            bp.set_permissions(screenshot_vision=True, direct_game_op=True, auto_self_heal=True, path=bp.PERM_PATH)
            try:
                mgr = MockManager()
                svc = gc.GroundedChat(mgr, ROWS, "fake", Path(td) / "chat.json")
                svc.mission = mission_mod.Missions(mgr, ROWS, "fake", Path(td) / "goal.json")
                g = svc.mission.prepare(["AreaBoss"], 20, "地鬼")
                ex = agent.TomoeAgentExecutor(svc, aliases=gc._TASK_ALIASES)
                r_ab = ex.execute("manage_stuck_goal", {"action": "abandon"})
                self.assertTrue(r_ab["ok"])
                self.assertEqual(r_ab["abandoned_goal_id"], g["id"])

                # Guardrail: must refuse editing action_policy.py
                r_deny = ex.execute("patch_workspace_file", {
                    "path": "server/action_policy.py",
                    "old_text": "deny",
                    "new_text": "allow",
                })
                self.assertFalse(r_deny["ok"])
                self.assertIn("安全护栏", r_deny["error"])

                # Read-only inspect_workspace_file redacts secrets
                r_ins = ex.execute("inspect_workspace_file", {"path": "webui/llm_config.json", "start_line": 1, "end_line": 20})
                self.assertTrue(r_ins["ok"])
                self.assertIn("provider", r_ins["content"])
            finally:
                bp.PERM_PATH = old_perm

    def test_provider_chain_temperature_1_normalization_and_400_retry(self):
        import io
        import urllib.error

        seen_bodies = []

        class _FakeResp:
            def __init__(self, payload):
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _FakeOpener:
            def open(self, req, timeout=20):
                body = json.loads(req.data.decode("utf-8"))
                seen_bodies.append(body)
                if body.get("temperature") not in (1, 1.0, None):
                    err_json = json.dumps({
                        "error": {
                            "message": "invalid temperature: only 1 is allowed for this model",
                            "type": "invalid_request_error",
                        }
                    }).encode("utf-8")
                    raise urllib.error.HTTPError(
                        req.full_url, 400, "Bad Request", {}, io.BytesIO(err_json)
                    )
                return _FakeResp({"choices": [{"message": {"content": '{"selected":"click:A"}'}}]})

        # 1. kimi-for-coding proactively normalizes temperature=0.0 -> 1.0 (zero wasted 400)
        p_kimi = lpc.Provider("openai", "https://api.kimi.example/v1", ["kimi-for-coding"], api_key="sk-test")
        chain_kimi = lpc.ProviderChain([p_kimi], opener=_FakeOpener())
        reply1, _ = chain_kimi.call([{"role": "user", "content": "hi"}], temperature=0.0)
        self.assertIn("click:A", reply1)
        self.assertEqual(len(seen_bodies), 1)
        self.assertEqual(seen_bodies[0]["temperature"], 1.0)

        # 2. Unknown custom model rejecting temperature=0.0 with HTTP 400 automatically retries with 1.0 and caches it
        seen_bodies.clear()
        p_custom = lpc.Provider("openai", "https://api.custom.example/v1", ["my-strict-model"], api_key="sk-test")
        chain_custom = lpc.ProviderChain([p_custom], opener=_FakeOpener())
        reply2, _ = chain_custom.call([{"role": "user", "content": "hi"}], temperature=0.0)
        self.assertIn("click:A", reply2)
        self.assertEqual([b["temperature"] for b in seen_bodies], [0.0, 1.0])
        # Second call uses cached temperature=1.0 directly
        seen_bodies.clear()
        reply3, _ = chain_custom.call([{"role": "user", "content": "hi2"}], temperature=0.0)
        self.assertIn("click:A", reply3)
        self.assertEqual([b["temperature"] for b in seen_bodies], [1.0])

    def test_distill_portable_without_torch_skips_training_cleanly(self):
        from unittest.mock import patch
        from tools import build_release_package as brp
        from tools import teacher_distill_oas as tdo

        self.assertIn("tools/teacher_distill_oas.py", brp.ENTRY_SCRIPT_SHIMS)
        self.assertIn("tools/liquid_experiment.py", brp.ENTRY_SCRIPT_SHIMS)
        with patch.object(tdo, "_resolve_liquid_python", return_value=None):
            res = tdo.train_teacher_cfc_models(Path("."), ["AreaBoss"], tag="test")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["status"], "dataset_only_no_torch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
