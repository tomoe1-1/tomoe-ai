"""多源资料查阅兜底（Reference Lookup & Fallback）单元测试。"""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from server.hybrid_router import TIER_LLM, TIER_STOP, route
from server.reference_lookup import (
    consult_with_references,
    lookup_expert_log_precedents,
    lookup_local_docs,
    lookup_oas_code_context,
    lookup_references,
    lookup_web_wiki_references,
    sanitize_reference_text,
)
from server.teacher_student import HybridTeacherPolicy


class TestReferenceFallback(unittest.TestCase):
    def test_sanitize_strips_coordinates(self):
        raw = "在 (640, 360) 或 1180, 620 位置点击挑战按钮"
        cleaned = sanitize_reference_text(raw)
        self.assertNotIn("640, 360", cleaned)
        self.assertNotIn("1180, 620", cleaned)
        self.assertIn("点击挑战按钮", cleaned)

    def test_oas_code_context_and_local_docs(self):
        ctx = lookup_oas_code_context(
            "HeroTest",
            page="page_hero_test",
            visible_candidates=["click:I_HT_GOTO_EXP", "click:I_UI_BACK_YELLOW"],
        )
        self.assertIsInstance(ctx["script_click_order"], list)
        self.assertTrue(len(ctx["snippets"]) >= 1)
        docs = lookup_local_docs("HeroTest")
        self.assertIsInstance(docs, list)

    def test_expert_log_precedents_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            sample = "\n".join([
                "2026-11-25 18:00:00.100 | INFO | Scheduler: Start task `FallenSun`",
                "2026-11-25 18:00:01.100 | INFO | [UI] page_soul_zones",
                "2026-11-25 18:00:02.100 | INFO | [0.15s] Click (  612,  340) @ I_SOUL_GOTO_FALLEN_SUN",
                "2026-11-25 18:00:03.100 | INFO | [UI] page_fallen_sun",
                "2026-11-25 18:00:04.100 | INFO | [0.15s] Click ( 1120,  610) @ I_FS_FIRE",
                "2026-11-25 18:00:05.100 | INFO | Scheduler: End task `FallenSun`",
            ])
            (log_dir / "2026-11-25_tomoe1.txt").write_text(sample, encoding="utf-8")
            notes = lookup_expert_log_precedents("FallenSun", page="page_soul_zones", expert_logs_dir=log_dir)
            joined = "\n".join(notes)
            self.assertIn("click:I_SOUL_GOTO_FALLEN_SUN", joined)
            self.assertNotIn("612", joined)

    def test_web_wiki_lookup_and_local_cache(self):
        calls = {"n": 0}

        def fake_fetcher(url: str, timeout: float) -> dict:
            calls["n"] += 1
            if "list=search" in url:
                return {
                    "query": {
                        "search": [
                            {"title": "日轮之陨", "pageid": 9527, "snippet": "从探索进入御魂副本选择日轮之陨挑战"}
                        ]
                    }
                }
            return {
                "parse": {
                    "title": "日轮之陨",
                    "wikitext": {"*": "== 玩法入口 ==\n在[[探索]]点击[[御魂]]后选择[[日轮之陨]]，组队或单人点击挑战（坐标 (640, 360) 应被脱敏）。"},
                }
            }

        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "ref_cache.json"
            res1 = lookup_web_wiki_references("FallenSun", cache_path=cpath, fetcher=fake_fetcher)
            self.assertTrue(res1["ok"])
            self.assertFalse(res1["cached"])
            self.assertEqual(res1["items"][0]["title"], "日轮之陨")
            self.assertNotIn("640, 360", res1["items"][0]["summary"])
            calls_after_first = calls["n"]

            # 第二次命中缓存，不再触发网络请求
            res2 = lookup_web_wiki_references("FallenSun", cache_path=cpath, fetcher=fake_fetcher)
            self.assertTrue(res2["ok"])
            self.assertTrue(res2["cached"])
            self.assertEqual(calls["n"], calls_after_first)

    def test_consult_with_references_recovers_after_first_pass_abstain(self):
        # 模拟首轮大模型不知道怎么选（返回 null），查阅资料看到补充说明后在第二轮选出正确离散按钮
        llm_calls = []

        def two_stage_llm(messages):
            user_content = messages[-1]["content"]
            llm_calls.append(user_content)
            if "补充查阅资料" in user_content:
                return '{"selected": "click:I_FS_FIRE"}', {"used_model": "kilo-teacher-v2"}
            return '{"selected": null}', {"used_model": "kilo-teacher-v1"}

        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "cache.json"
            log_path = Path(td) / "consult.jsonl"

            def fake_web(url: str, timeout: float) -> dict:
                return {"query": {"search": [{"title": "日轮之陨", "snippet": "进入日轮之陨界面后点击挑战开始战斗"}]}}

            d = route(
                {"task": "FallenSun", "page": "page_fallen_sun"},
                task="FallenSun",
                llm=two_stage_llm,
                legal_fn=lambda s, **k: ["click:I_FS_FIRE", "click:I_UI_BACK_YELLOW"],
                enable_reference_fallback=True,
                enable_web_reference=True,
                web_fetcher=fake_web,
            )
            self.assertEqual(d.tier, TIER_LLM)
            self.assertEqual(d.action, "click:I_FS_FIRE")
            self.assertEqual(d.source, "reference_llm_fallback")
            self.assertEqual(len(llm_calls), 2)

            # 验证未开启 fallback 时保持原行为（直接停下等人）
            d_off = route(
                {"task": "FallenSun", "page": "page_fallen_sun"},
                task="FallenSun",
                llm=lambda m: ('{"selected": null}', {}),
                legal_fn=lambda s, **k: ["click:I_FS_FIRE"],
                enable_reference_fallback=False,
            )
            self.assertEqual(d_off.tier, TIER_STOP)
            self.assertIsNone(d_off.action)

            # 验证充值/购买高危动作在查阅资料兜底中仍被严格剔除
            blocked = consult_with_references(
                ["click:I_S_BUY_BLACK", "click:I_JADE_SHOP"],
                task="FallenSun",
                page="page_mall",
                llm=lambda m: ('{"selected": "click:I_S_BUY_BLACK"}', {}),
                cache_path=cpath,
                consult_log_path=log_path,
                enable_web=False,
            )
            self.assertIsNone(blocked["selected"])
            self.assertEqual(blocked["source"], "no_candidate")

    def test_hybrid_teacher_policy_uses_reference_fallback_and_oas_code_match(self):
        class DummyRule:
            def __init__(self, name, roi):
                self.name = name
                self.roi_front = roi

            def match(self, img):
                return True

        class DummyRunner:
            def __init__(self):
                self.I_FS_FIRE = DummyRule("FS_FIRE", [1080, 580, 80, 60])
                self.I_UI_BACK_YELLOW = DummyRule("UI_UI_BACK_YELLOW", [40, 40, 50, 50])

            def appear(self, rule):
                return True

        class DummyLive:
            def __init__(self):
                self.runner = DummyRunner()
                self._click_cooldown = {}

            def _resolve_rule(self, target):
                return getattr(self.runner, target, None)

            def _label_likely_executable(self, label):
                return False

        class DummyBaseModel:
            def predict_one(self, p):
                return "click:I_FS_FIRE", 0.2

            def predict_topk(self, p, k=5):
                return [("click:I_FS_FIRE", 0.2)]

            def predict_with_backoff(self, s, threshold=0.7):
                return None, 0.2, "abstain"

        events = []

        # 场景 1：首轮大模型返回 null，查阅资料（含模拟在线 WIKI）后二次研判命中
        def two_pass_llm(messages):
            txt = messages[-1]["content"]
            if "补充查阅资料" in txt and "日轮之陨" in txt:
                return '{"selected": "click:I_FS_FIRE"}', {"used_model": "kilo-ref-model"}
            return '{"selected": null}', {"used_model": "kilo-first-pass"}

        def fake_wiki(url: str, timeout: float) -> dict:
            return {"query": {"search": [{"title": "日轮之陨", "snippet": "点击挑战按钮进入日轮之陨战斗"}]}}

        policy = HybridTeacherPolicy(
            "FallenSun",
            base_model=DummyBaseModel(),
            llm_callable=two_pass_llm,
            sink=events.append,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=True,
            enable_web_reference=True,
            web_fetcher=fake_wiki,
        )
        policy.verdict = "NO_DATA"
        policy.bind_live_runner(DummyLive())

        st = types.SimpleNamespace(page="page_fallen_sun", last_changed=None, steps_in_page=0)
        act, conf, src = policy.predict_with_backoff(st, 0.7)
        self.assertEqual(act, "click:I_FS_FIRE")
        self.assertEqual(src, "reference_llm_fallback")
        self.assertGreaterEqual(policy.reference_lookups, 1)
        self.assertEqual(policy.reference_hits, 1)
        self.assertTrue(any(e.get("type") == "reference_lookup" for e in events))

    def test_http_reference_endpoints_and_chat_lookup(self):
        from server.app import app

        client = TestClient(app)
        r1 = client.get("/tomoe-ai/reference/lookup", params={"task": "HeroTest", "web": "false"})
        self.assertEqual(r1.status_code, 200)
        body1 = r1.json()
        self.assertTrue(body1["ok"])
        self.assertFalse(body1["execution_dispatched"])
        self.assertIn("oas_source_code", body1["sources_used"])

        r2 = client.post(
            "/tomoe-ai/reference/consult",
            json={
                "task": "FallenSun",
                "page": "page_fallen_sun",
                "visible_candidates": ["click:I_FS_FIRE", "click:I_UI_BACK_YELLOW"],
                "use_llm": False,
                "enable_web": False,
            },
        )
        self.assertEqual(r2.status_code, 200)
        body2 = r2.json()
        self.assertFalse(body2["execution_dispatched"])
        # 即使 use_llm=False，OAS 源码匹配若命中任务脚本中的 I_FS_FIRE 也能给出安全参考建议
        self.assertIn(body2["source"], ("oas_code_reference_fallback", "abstain"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
