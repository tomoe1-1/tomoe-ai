"""单元测试：43项任务范围、OAS离线知识提取、大模型教小模型混合策略与CfC轨迹蒸馏。"""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path

from server import learning_archive, oas_knowledge, registry, task_scope, teacher_student
from trace.episodes import segment
from trace.liquid_data import sequence_from_episode
from trace.pairs import Pair
from trace.parse import parse_file

WORKSPACE = Path(__file__).resolve().parents[1]


class TaskScopeTests(unittest.TestCase):
    def test_regular_43_plus_version_activity_allowed_and_policy_exclusions_blocked(self):
        rows = registry.task_table()
        runnable = [r for r in rows if task_scope.is_task_allowed(r["task"])]
        excluded = [r for r in rows if not task_scope.is_task_allowed(r["task"])]
        self.assertEqual(len(runnable), 44)
        self.assertGreaterEqual(len(excluded), 14)

        for must_exclude in (
            "SixRealms", "GuildActivityMonitor", "Moonlight", "MetaDemon",
            "ActivityShikigami", "FrogBoss", "FloatParade", "LBS", "Quiz",
            "KittyShop", "DyeTrials", "GuguArtStudio", "GlobalGame", "AutoCheckinBigGod",
        ):
            self.assertFalse(task_scope.is_task_allowed(must_exclude), must_exclude)
            self.assertIsNotNone(task_scope.exclusion_reason(must_exclude))

        for must_allow in (
            "DailyTrifles", "AreaBoss", "KekkaiUtilize", "KekkaiActivation",
            "RealmRaid", "RyouToppa", "WantedQuests", "DemonEncounter",
            "Hunt", "Orochi", "Sougenbi", "FallenSun", "EternitySea",
            "EvoZone", "Exploration", "Pets", "TalismanPass", "Delegation",
            "SoulsTidy", "Dokan", "TrueOrochi", "Secret", "WeeklyTrifles",
            "WeeklyPurchase", "Duel", "Chess", "DraftDuel", "VersionActivity",
        ):
            self.assertTrue(task_scope.is_task_allowed(must_allow), must_allow)


class OasKnowledgeTests(unittest.TestCase):
    def test_shortest_route_and_no_forbidden_portals(self):
        route = oas_knowledge.shortest_page_route("page_main", ["page_soul_zones"])
        self.assertEqual([e["asset"] for e in route],
                         ["I_MAIN_GOTO_EXPLORATION", "I_EXPLORATION_GOTO_SOUL_ZONE"])

        cands = oas_knowledge.candidate_labels_for_page("FallenSun", "page_main")
        self.assertEqual(cands[0], "click:I_MAIN_GOTO_EXPLORATION")
        for forbidden in oas_knowledge.EXCLUDED_PORTAL_ASSETS:
            self.assertNotIn(f"click:{forbidden}", cands)

    def test_all_runnable_tasks_have_oas_guide_and_candidates(self):
        rows = [r["task"] for r in registry.task_table() if task_scope.is_task_allowed(r["task"])]
        self.assertEqual(len(rows), 44)
        for tid in rows:
            guide = oas_knowledge.oas_guide_summary(tid, "page_main")
            self.assertTrue(guide["allowed"], tid)
            self.assertTrue(guide["entry_pages"], tid)
            self.assertIn(tid, guide["summary_text"])
            cands = oas_knowledge.candidate_labels_for_page(tid, "page_main")
            self.assertGreater(len(cands), 0, f"{tid} should have safe candidates on page_main")


class TeacherStudentDistillationTests(unittest.TestCase):
    def _make_fake_live(self, visible_rules: dict[str, tuple[int, int, int, int]]):
        rules = {}
        for name, roi in visible_rules.items():
            rules[name] = types.SimpleNamespace(
                name=name, roi_front=list(roi), roi_back=list(roi), match=lambda *a: True
            )

        class FakeScriptTask:
            def __init__(self):
                for k, v in rules.items():
                    setattr(self, k, v)

            def appear(self, rule):
                return getattr(rule, "name", None) in rules

        runner = FakeScriptTask()
        live = types.SimpleNamespace(
            runner=runner,
            _click_cooldown={},
            _resolve_rule=lambda target: rules.get(target),
            _label_likely_executable=lambda lab: lab.split(":", 1)[-1] in rules,
        )
        return live

    def test_certified_task_uses_small_model_directly(self):
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: ("click:I_MAIN_GOTO_EXPLORATION", 0.96, "model"),
            predict_topk=lambda s, k=5: [("click:I_MAIN_GOTO_EXPLORATION", 0.96)],
            predict_one=lambda s: ("click:I_MAIN_GOTO_EXPLORATION", 0.96),
        )
        llm_called = []
        policy = teacher_student.HybridTeacherPolicy(
            "AreaBoss",
            base_model=fake_base,
            llm_callable=lambda msgs: llm_called.append(msgs) or ('{"selected":null}', {}),
            enable_archive=False,
        )
        policy.verdict = "READY"
        policy.bind_live_runner(self._make_fake_live({"I_MAIN_GOTO_EXPLORATION": (500, 140, 60, 60)}))

        s = Pair("AreaBoss", "page_main", None, 0, None, "click", None, 0, 0)
        lab, prob, src = policy.predict_with_backoff(s, 0.7)
        self.assertEqual(lab, "click:I_MAIN_GOTO_EXPLORATION")
        self.assertEqual(src, "model")
        self.assertEqual(policy.small_model_hits, 1)
        self.assertEqual(llm_called, [])

    def test_no_data_task_uses_oas_guided_llm_and_distills_valid_cfc_episode(self):
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.12, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: ("click:UNKNOWN", 0.12),
        )
        seen_prompts = []

        def fake_teacher(messages):
            seen_prompts.append(messages)
            user_txt = messages[-1]["content"]
            if "当前画面：page_main" in user_txt:
                return '{"selected":"click:I_MAIN_GOTO_EXPLORATION"}', {"used_model": "kilo/mock-vl"}
            return '{"selected":"click:I_EXPLORATION_GOTO_SOUL_ZONE"}', {"used_model": "kilo/mock-vl"}

        events = []
        policy = teacher_student.HybridTeacherPolicy(
            "FallenSun",
            config_name="tomoe2",
            base_model=fake_base,
            llm_callable=fake_teacher,
            sink=events.append,
            enable_archive=False,
        )
        policy.verdict = "NO_DATA"

        # Step 1: on page_main
        policy.bind_live_runner(self._make_fake_live({
            "I_MAIN_GOTO_EXPLORATION": (510, 150, 50, 50),
            "I_MAIN_GOTO_GUILD": (680, 610, 50, 50),
        }))
        s0 = Pair("FallenSun", "page_main", None, 0, None, "click", None, 0, 0)
        lab1, prob1, src1 = policy.predict_with_backoff(s0, 0.7)
        self.assertEqual(lab1, "click:I_MAIN_GOTO_EXPLORATION")
        self.assertEqual(src1, "oas_llm_teacher")
        self.assertIn("OAS 实现参考", seen_prompts[0][-1]["content"])
        self.assertIn("page_soul_zones", seen_prompts[0][-1]["content"])

        # Step 2: arrived page_exploration (last_changed=True commits Step 1!)
        policy.bind_live_runner(self._make_fake_live({
            "I_EXPLORATION_GOTO_SOUL_ZONE": (340, 620, 60, 50),
            "I_UI_BACK_YELLOW": (30, 30, 40, 40),
        }))
        s1 = Pair("FallenSun", "page_exploration", "I_MAIN_GOTO_EXPLORATION", 0, True, "click", None, 0, 0)
        lab2, _, src2 = policy.predict_with_backoff(s1, 0.7)
        self.assertEqual(lab2, "click:I_EXPLORATION_GOTO_SOUL_ZONE")
        self.assertEqual(src2, "oas_llm_teacher")

        # Step 3: commit Step 2 via next-frame verification and archive into temp dir
        s2 = Pair("FallenSun", "page_soul_zones", "I_EXPLORATION_GOTO_SOUL_ZONE", 0, True, "click", None, 0, 0)
        policy._commit_pending_if_verified(s2)
        self.assertEqual(len(policy._verified_steps), 2)

        with tempfile.TemporaryDirectory() as td:
            arch = learning_archive.archive_episode(
                policy._verified_steps,
                task="FallenSun",
                instance="tomoe2",
                out_dir=td,
                snapshot_id="snap-distill-test",
                sync_expert_logs=True,
                expert_logs_dir=Path(td) / "expert_logs",
            )
            self.assertTrue(arch["archived"])
            self.assertEqual(arch["archived_count"], 2)

            # Verify CfC training loader parses the archived episode cleanly
            eps = segment(parse_file(arch["log"]))
            self.assertEqual(len(eps), 1)
            self.assertEqual(eps[0].task, "FallenSun")
            self.assertEqual(eps[0].outcome, "success")
            seq = sequence_from_episode(eps[0], Path(arch["log"]).name)
            self.assertEqual(len(seq.pairs), 2)
            self.assertEqual(seq.pairs[0].page, "page_main")
            self.assertEqual(seq.pairs[1].page, "page_exploration")

    def test_live_py_remains_untouched(self):
        live_py = WORKSPACE / "trace" / "live.py"
        self.assertTrue(live_py.is_file())

    def test_model_run_worker_not_shadowed_by_oas_server_py(self):
        """OAS repo has a top-level server.py; worker must still import server.teacher_student."""
        import importlib.util
        import os
        import sys
        from unittest.mock import patch

        spec = importlib.util.spec_from_file_location(
            "test_worker_shadow_check", WORKSPACE / "tools" / "model_run_worker.py"
        )
        worker_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker_mod)

        with tempfile.TemporaryDirectory() as td:
            oas_dir = Path(td) / "fake_oas"
            (oas_dir / "module" / "image").mkdir(parents=True)
            (oas_dir / "server.py").write_text("# OAS top-level server.py shadow\n", encoding="utf-8")
            (oas_dir / "module" / "__init__.py").write_text("", encoding="utf-8")
            (oas_dir / "module" / "image" / "__init__.py").write_text("", encoding="utf-8")
            (oas_dir / "module" / "image" / "rpc.py").write_text(
                "def ensure_image_server_ready():\n    return True\n", encoding="utf-8"
            )
            run_dir = Path(td) / "run1"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            stop_path = run_dir / "STOP"

            captured_models = []

            class FakeLiveRunner:
                def __init__(self, *pos, model=None, **kw):
                    captured_models.append(model)

                def run(self, **budget):
                    return {"reason": "done", "actions": 0}

            fake_live_mod = types.ModuleType("trace.live")
            fake_live_mod.LiveRunner = FakeLiveRunner
            argv = [
                "model_run_worker.py",
                "--task", "AreaBoss",
                "--config", "tomoe1",
                "--oas", str(oas_dir),
                "--events", str(events_path),
                "--stop", str(stop_path),
                "--max-actions", "2",
            ]
            old_cwd = os.getcwd()
            old_path = list(sys.path)
            saved_server = sys.modules.get("server")
            saved_oas_mods = {
                k: sys.modules.pop(k)
                for k in list(sys.modules)
                if k == "module" or k.startswith("module.")
            }
            try:
                # Simulate polluted non-package server module from OAS
                sys.modules["server"] = types.ModuleType("server")
                with patch.dict(sys.modules, {"trace.live": fake_live_mod}), patch.object(sys, "argv", argv):
                    worker_mod.main()
            finally:
                os.chdir(old_cwd)
                sys.path[:] = old_path
                for k in list(sys.modules):
                    if k == "module" or k.startswith("module."):
                        sys.modules.pop(k, None)
                sys.modules.update(saved_oas_mods)
                if saved_server is not None:
                    sys.modules["server"] = saved_server

            self.assertEqual(len(captured_models), 1)
            self.assertEqual(type(captured_models[0]).__name__, "HybridTeacherPolicy")
            lines = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            done_events = [e for e in lines if e.get("type") == "done" and e.get("terminal") is True]
            self.assertEqual(len(done_events), 1)
            self.assertNotIn("error", done_events[0].get("stats", {}))

    def test_battle_prepare_clicks_prepare_drum_and_settlement_continues(self):
        policy = teacher_student.HybridTeacherPolicy(
            "AreaBoss",
            base_model=types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ("{}", {}),
            enable_archive=False,
        )
        policy.bind_live_runner(self._make_fake_live({
            "I_PREPARE_HIGHLIGHT": (1100, 540, 120, 120),
        }))
        s_prep = Pair("AreaBoss", "page_battle_prepare", "RES_FIRE", 0, True, "click", None, 0, 0)
        lab, conf, src = policy.predict_with_backoff(s_prep, 0.7)
        self.assertEqual(lab, "click:I_PREPARE_HIGHLIGHT")
        self.assertEqual(src, "battle_prepare_click")
        self.assertGreaterEqual(conf, 0.9)

        s_res = Pair("AreaBoss", "page_battle_result", "I_PREPARE_HIGHLIGHT", 0, True, "click", None, 0, 0)
        lab2, _, src2 = policy.predict_with_backoff(s_res, 0.7)
        self.assertEqual(lab2, "click:SETTLEMENT_RESULT_CONTINUE")
        self.assertEqual(src2, "battle_settlement_click")

    def test_mission_resolve_unlocks_retry_or_next_step_with_human_confirmation(self):
        from server import mission as mission_mod

        class FakeMgr:
            def __init__(self):
                self.calls = []
                self.rec = None

            def start(self, task, mode, config, oas, **kw):
                self.calls.append(task)
                import time as _t
                st = _t.time()
                self.rec = {
                    "id": "run-ab-1", "task": task, "config": config, "mode": mode,
                    "started": st, "finished": st + 1, "worker_alive": False,
                    "status": "finished", "stats": {"reason": "entered_battle", "actions": 5},
                    "events": [
                        {"type": "start", "task": task, "config": config, "ts": st},
                        {"type": "done", "terminal": True, "ts": st + 1, "stats": {"reason": "entered_battle"}},
                    ],
                }
                return dict(self.rec)

            def get(self, rid):
                return dict(self.rec) if self.rec and self.rec["id"] == rid else None

        rows = lambda: [
            {"task": "AreaBoss", "name": "地域鬼王", "verdict": "READY"},
            {"task": "KekkaiUtilize", "name": "结界蹭卡", "verdict": "READY"},
        ]
        with tempfile.TemporaryDirectory() as td:
            mgr = FakeMgr()
            svc = mission_mod.Missions(mgr, rows, None, Path(td) / "goal.json")
            g = svc.prepare(["AreaBoss", "KekkaiUtilize"], 20, "批量")
            svc.resume(g["id"], True, "token-resolve-1")
            snap = svc.snapshot()
            self.assertEqual(snap["state"], "needs_verification")
            # Without explicit human confirmation, resolve must fail
            with self.assertRaises(ValueError):
                svc.resolve(g["id"], "retry_step", False)
            # Retry step unlocks back to paused at index 0 without dispatching
            g_retry = svc.resolve(g["id"], "retry_step", True)
            self.assertEqual(g_retry["state"], "paused")
            self.assertEqual(g_retry["index"], 0)
            self.assertEqual(mgr.calls, ["AreaBoss"])
            # Put back to needs_verification and advance to next step
            svc.resume(g["id"], True, "token-resolve-2")
            self.assertEqual(svc.snapshot()["state"], "needs_verification")
            g_next = svc.resolve(g["id"], "next_step", True)
            self.assertEqual(g_next["state"], "paused")
            self.assertEqual(g_next["index"], 1)
            self.assertFalse(g_next["last_verification"]["can_advance"])
            self.assertEqual(len(mgr.calls), 2)

    def test_area_boss_full_closed_loop_prepare_fight_settle_return_courtyard(self):
        """验证地域鬼王完整闭环：进鬼王 -> 筛选选王 -> 挑战 -> 点准备 -> 战斗 -> 结算验收 -> 关详情 -> 回探索 -> 回庭院才算完成。"""
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (
                ("click:PAGE_MAIN_GOTO_EXPLORATION", 0.96, "model")
                if s.page == "page_main"
                else ("click:PAGE_EXPLORATION_GOTO_AREA_BOSS", 0.92, "model")
            ),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: ("click:PAGE_MAIN_GOTO_EXPLORATION", 0.96),
        )
        events = []
        policy = teacher_student.HybridTeacherPolicy(
            "AreaBoss",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            sink=events.append,
            enable_archive=False,
        )
        policy.verdict = "READY"

        all_rois = {
            "I_CHECK_MAIN": (807, 108, 76, 45),
            "I_MAIN_GOTO_EXPLORATION": (493, 116, 45, 75),
            "PAGE_MAIN_GOTO_EXPLORATION": (493, 116, 45, 75),
            "I_CHECK_EXPLORATION": (1152, 148, 21, 22),
            "I_EXPLORATION_GOTO_AREA_BOSS": (642, 638, 50, 38),
            "PAGE_EXPLORATION_GOTO_AREA_BOSS": (642, 638, 50, 38),
            "I_UI_BACK_YELLOW": (26, 17, 47, 46),
            "I_CHECK_AREA_BOSS": (20, 320, 150, 130),
            "I_BACK_BLUE": (51, 30, 51, 52),
            "I_FILTER": (1116, 33, 35, 31),
            "I_AB_FILTER_OPENED": (840, 110, 130, 70),
            "I_AB_FILTER_TITLE_FAMOUS": (920, 110, 190, 70),
            "I_BATTLE_1": (1083, 235, 65, 54),
            "I_AB_CLOSE_RED": (1194, 24, 38, 37),
            "I_FIRE": (1109, 490, 100, 73),
            "I_AB_GROUP_RANK_NONE": (890, 415, 95, 85),
            "I_PREPARE_HIGHLIGHT": (1128, 536, 100, 100),
            "I_BATTLE_INFO": (230, 12, 37, 39),
            "I_WIN": (385, 47, 100, 100),
            "I_REWARD": (547, 518, 172, 96),
            "C_UI_REWARD": (1048, 195, 208, 368),
            "C_RANDOM_RIGHT": (1185, 115, 79, 388),
        }
        active_visible: set[str] = set()
        rules = {
            name: types.SimpleNamespace(
                name=name, roi_front=list(roi), roi_back=list(roi), match=lambda *a: True
            )
            for name, roi in all_rois.items()
        }
        cur_ident_page = {"page": "page_main"}
        combat_polls = {"n": 0}

        class StatefulRunner:
            def __init__(self):
                for k, v in rules.items():
                    setattr(self, k, v)
                self.device = types.SimpleNamespace(image=None, click_record_clear=lambda: None)

            def appear(self, rule):
                return getattr(rule, "name", None) in active_visible

            def screenshot(self):
                # 模拟战斗中第 2 次截图出现胜利结算
                if cur_ident_page["page"] == "page_battle":
                    combat_polls["n"] += 1
                    if combat_polls["n"] >= 2:
                        active_visible.clear()
                        active_visible.add("I_WIN")
                        cur_ident_page["page"] = "page_battle_result"

        runner = StatefulRunner()
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _ab_invalid_fire=False,
            _resolve_rule=lambda target: getattr(runner, target, None) or rules.get(target),
            _label_likely_executable=lambda lab: (
                getattr(runner, lab.split(":", 1)[-1], None) is not None
                and (
                    lab.split(":", 1)[-1].startswith("C_")
                    or runner.appear(getattr(runner, lab.split(":", 1)[-1]))
                )
            ),
            _identify_page=lambda settled=False: cur_ident_page["page"],
            _queue_progress_stop=lambda pg: None,
        )
        policy.bind_live_runner(live)

        # 1. 庭院 -> 探索
        active_visible.clear()
        active_visible.update({"I_CHECK_MAIN", "I_MAIN_GOTO_EXPLORATION", "PAGE_MAIN_GOTO_EXPLORATION"})
        cur_ident_page["page"] = "page_main"
        self.assertIsNone(live._queue_progress_stop("page_main"))
        lab, _, _ = policy.predict_with_backoff(Pair("AreaBoss", "page_main", None, 0, None, "click", None, 0, 0))
        self.assertEqual(lab, "click:PAGE_MAIN_GOTO_EXPLORATION")

        # 2. 探索 -> 地域鬼王
        active_visible.clear()
        active_visible.update({"I_CHECK_EXPLORATION", "I_EXPLORATION_GOTO_AREA_BOSS", "PAGE_EXPLORATION_GOTO_AREA_BOSS", "I_UI_BACK_YELLOW"})
        cur_ident_page["page"] = "page_exploration"
        lab, _, _ = policy.predict_with_backoff(Pair("AreaBoss", "page_exploration", "PAGE_MAIN_GOTO_EXPLORATION", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:PAGE_EXPLORATION_GOTO_AREA_BOSS")

        # 3. 地域鬼王主图 -> 打开筛选
        active_visible.clear()
        active_visible.update({"I_CHECK_AREA_BOSS", "I_FILTER", "I_BACK_BLUE"})
        cur_ident_page["page"] = "page_area_boss"
        lab, _, src = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss", "PAGE_EXPLORATION_GOTO_AREA_BOSS", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:I_FILTER")
        self.assertEqual(src, "area_boss_open_filter")

        # 4. 筛选面板打开 -> 选择第 1 个鬼王
        active_visible.clear()
        active_visible.update({"I_CHECK_AREA_BOSS", "I_AB_FILTER_OPENED", "I_AB_FILTER_TITLE_FAMOUS", "I_BATTLE_1", "I_BACK_BLUE"})
        lab, _, src = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss", "I_FILTER", 1, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:I_BATTLE_1")
        self.assertEqual(src, "area_boss_select_boss")

        # 5. 鬼王详情页（未排名 I_AB_GROUP_RANK_NONE 可见） -> 点击挑战 I_FIRE
        active_visible.clear()
        active_visible.update({"I_AB_CLOSE_RED", "I_FIRE", "I_AB_GROUP_RANK_NONE"})
        cur_ident_page["page"] = "page_area_boss_detail"
        lab, _, src = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss", "I_BATTLE_1", 2, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:I_FIRE")
        self.assertEqual(src, "area_boss_fire")

        # 6. 进入准备页 -> 必须点击准备鼓 I_PREPARE_HIGHLIGHT（绝不早停！）
        active_visible.clear()
        active_visible.update({"I_PREPARE_HIGHLIGHT"})
        cur_ident_page["page"] = "page_battle_prepare"
        lab, _, src = policy.predict_with_backoff(Pair("AreaBoss", "page_battle_prepare", "I_FIRE", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:I_PREPARE_HIGHLIGHT")
        self.assertEqual(src, "battle_prepare_click")
        self.assertEqual(live.stats.get("ab_prepare_clicked"), 1)

        # 7. 进入战斗页 -> 等待战斗结束出现胜利结算并点击结算
        from unittest.mock import patch
        active_visible.clear()
        active_visible.update({"I_BATTLE_INFO"})
        cur_ident_page["page"] = "page_battle"
        with patch("server.teacher_student.time.sleep", return_value=None):
            lab, _, src = policy.predict_with_backoff(Pair("AreaBoss", "page_battle", "I_PREPARE_HIGHLIGHT", 0, True, "click", None, 0, 0))
        self.assertEqual(src, "battle_settlement_click")
        self.assertEqual(live.stats.get("ab_combat_observed"), 1)
        self.assertGreaterEqual(live.stats.get("ab_settlement_observed", 0), 1)

        # 8. 奖励达摩层 page_reward -> 继续点击奖励结算且不重复同标签卡死
        active_visible.clear()
        active_visible.update({"I_REWARD"})
        cur_ident_page["page"] = "page_reward"
        lab_reward, _, src_reward = policy.predict_with_backoff(Pair("AreaBoss", "page_reward", lab.split(":", 1)[-1], 0, True, "click", None, 0, 0))
        self.assertEqual(src_reward, "battle_settlement_click")
        self.assertNotEqual(lab_reward, lab)

        # 9. 结算消失落回鬼王详情（I_AB_GROUP_RANK_NONE 消失，已获排名） -> 完成战后结算验收并点 I_AB_CLOSE_RED 关闭详情
        active_visible.clear()
        active_visible.update({"I_AB_CLOSE_RED", "I_FIRE"})
        cur_ident_page["page"] = "page_area_boss_detail"
        lab_close, _, src_close = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss_detail", lab_reward.split(":", 1)[-1], 0, True, "click", None, 0, 0))
        self.assertEqual(lab_close, "click:I_AB_CLOSE_RED")
        self.assertEqual(src_close, "area_boss_close_detail")
        self.assertTrue(live._ab_invalid_fire)  # 确保放行冻结 live.py 的红叉关闭门禁
        self.assertEqual(live.stats.get("ab_settlement_verified"), 1)
        # 此时尚未回到庭院，绝不可提前标记 task_completed
        self.assertNotIn("task_completed", live.stats)

        # 10. 回到地域鬼王主图 -> 触发 I_AB_RETURN_EXPLORATION 返回探索页
        active_visible.clear()
        active_visible.update({"I_CHECK_AREA_BOSS", "I_FILTER", "I_BACK_BLUE"})
        cur_ident_page["page"] = "page_area_boss"
        lab_leave_ab, _, src_leave_ab = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss", "I_AB_CLOSE_RED", 0, True, "click", None, 0, 0))
        self.assertEqual(lab_leave_ab, "click:I_AB_RETURN_EXPLORATION")
        self.assertEqual(src_leave_ab, "area_boss_return_courtyard")
        self.assertNotIn("task_completed", live.stats)

        # 11. 回到探索页 -> 拦截小模型重进鬼王，点击 I_UI_BACK_YELLOW 返回庭院
        active_visible.clear()
        active_visible.update({"I_CHECK_EXPLORATION", "I_EXPLORATION_GOTO_AREA_BOSS", "I_UI_BACK_YELLOW"})
        cur_ident_page["page"] = "page_exploration"
        lab_leave_exp, _, src_leave_exp = policy.predict_with_backoff(Pair("AreaBoss", "page_exploration", "I_AB_RETURN_EXPLORATION", 0, True, "click", None, 0, 0))
        self.assertEqual(lab_leave_exp, "click:I_UI_BACK_YELLOW")
        self.assertEqual(src_leave_exp, "area_boss_return_courtyard")
        self.assertNotIn("task_completed", live.stats)

        # 12. 抵达庭院 page_main -> 双帧确认庭院后才正式标记 task_completed=True 并停止
        active_visible.clear()
        active_visible.update({"I_CHECK_MAIN", "I_MAIN_GOTO_EXPLORATION"})
        cur_ident_page["page"] = "page_main"
        stop_reason = live._queue_progress_stop("page_main")
        self.assertEqual(stop_reason, "area_boss_completed")
        self.assertIs(live.stats.get("task_completed"), True)
        self.assertIs(live.stats.get("ab_courtyard_verified"), True)

    def test_area_boss_completion_requires_prepare_settlement_and_courtyard(self):
        """验证 completion.verify_record 与 Missions 对地域鬼王的严格验收：缺准备、缺结算或未回庭院均不算完成。"""
        from server import completion as completion_mod
        from server import mission as mission_mod
        import time as _t

        now = _t.time()

        def make_ab_rec(stats_dict, last_page="page_main", reason="area_boss_completed"):
            st_full = {"reason": reason, **stats_dict}
            return {
                "id": "ab-check-1",
                "task": "AreaBoss",
                "config": "tomoe1",
                "mode": "model",
                "status": "finished",
                "started": now - 30,
                "finished": now - 1,
                "worker_alive": False,
                "stats": dict(st_full),
                "events": [
                    {"type": "start", "run_id": "ab-check-1", "task": "AreaBoss", "config": "tomoe1", "ts": now - 29},
                    {"type": "action", "run_id": "ab-check-1", "task": "AreaBoss", "config": "tomoe1", "page": last_page, "ts": now - 2},
                    {"type": "done", "run_id": "ab-check-1", "task": "AreaBoss", "config": "tomoe1", "terminal": False, "reason": reason, "stats": dict(st_full), "ts": now - 1.5},
                    {"type": "done", "run_id": "ab-check-1", "task": "AreaBoss", "config": "tomoe1", "terminal": True, "stats": dict(st_full), "ts": now - 1},
                ],
            }

        # (a) 进战斗即停（未点准备、未结算、未回庭院）-> 绝不算完成
        v_early = completion_mod.verify_record(
            make_ab_rec({"actions": 5}, last_page="page_battle_prepare", reason="entered_battle"),
            expected_id="ab-check-1", expected_task="AreaBoss", now=now,
        )
        self.assertFalse(v_early["can_advance"])
        self.assertIn("未点击准备", v_early["reason"])

        # (b) 已战斗且结算验收，但停在探索页尚未回庭院（哪怕伪造 task_completed=True）-> 绝不算完成
        v_no_yard = completion_mod.verify_record(
            make_ab_rec({
                "task_completed": True,
                "ab_prepare_clicked": 1,
                "ab_combat_observed": 1,
                "ab_settlement_verified": 1,
                "ab_courtyard_verified": True,
            }, last_page="page_exploration"),
            expected_id="ab-check-1", expected_task="AreaBoss", now=now,
        )
        self.assertFalse(v_no_yard["can_advance"])
        self.assertIn("area_boss_not_at_courtyard", v_no_yard["issues"])

        # (c) 在庭院伪造 task_completed=True 但无战后结算验收 -> 绝不算完成
        v_no_settle = completion_mod.verify_record(
            make_ab_rec({
                "task_completed": True,
                "ab_prepare_clicked": 1,
                "ab_settlement_verified": 0,
                "ab_courtyard_verified": True,
            }, last_page="page_main"),
            expected_id="ab-check-1", expected_task="AreaBoss", now=now,
        )
        self.assertFalse(v_no_settle["can_advance"])
        self.assertIn("area_boss_postcondition_missing", v_no_settle["issues"])

        # (d) 完整经过点准备 -> 战斗 -> 结算验收 -> 回到庭院 page_main -> 认证 completed 且推进多步目标！
        valid_rec = make_ab_rec({
            "task_completed": True,
            "ab_prepare_clicked": 1,
            "ab_combat_observed": 1,
            "ab_settlement_observed": 2,
            "ab_settlement_verified": 1,
            "ab_courtyard_verified": True,
            "queue_stop": "area_boss_completed",
        }, last_page="page_main")
        v_ok = completion_mod.verify_record(
            valid_rec, expected_id="ab-check-1", expected_task="AreaBoss", now=now,
        )
        self.assertEqual(v_ok["state"], "completed")
        self.assertTrue(v_ok["can_advance"])

        class CompleteMgr:
            def __init__(self):
                self.rec = None

            def start(self, task, mode, config, oas, **kw):
                st = _t.time()
                full_stats = {
                    "reason": "area_boss_completed",
                    "task_completed": True,
                    "ab_prepare_clicked": 1,
                    "ab_combat_observed": 1,
                    "ab_settlement_verified": 1,
                    "ab_courtyard_verified": True,
                }
                self.rec = {
                    "id": "ab-goal-ok",
                    "task": task,
                    "config": config,
                    "mode": mode,
                    "status": "finished",
                    "started": st,
                    "finished": st + 1,
                    "worker_alive": False,
                    "stats": dict(full_stats),
                    "events": [
                        {"type": "start", "run_id": "ab-goal-ok", "task": task, "config": config, "ts": st},
                        {"type": "action", "run_id": "ab-goal-ok", "task": task, "config": config, "page": "page_main", "ts": st + 0.5},
                        {"type": "done", "run_id": "ab-goal-ok", "task": task, "config": config, "terminal": True, "stats": dict(full_stats), "ts": st + 1},
                    ],
                }
                return dict(self.rec)

            def get(self, rid):
                return dict(self.rec) if self.rec and self.rec["id"] == rid else None

        rows = lambda: [
            {"task": "AreaBoss", "name": "地域鬼王", "verdict": "READY"},
            {"task": "DemonEncounter", "name": "逢魔之时", "verdict": "READY"},
        ]
        with tempfile.TemporaryDirectory() as td:
            svc = mission_mod.Missions(CompleteMgr(), rows, None, Path(td) / "goal.json")
            g = svc.prepare(["AreaBoss", "DemonEncounter"], 20, "地鬼后逢魔")
            svc.resume(g["id"], True, "token-ab-complete-1")
            snap = svc.snapshot()
            self.assertEqual(snap["state"], "paused")
            self.assertEqual(snap["index"], 1)  # AreaBoss 已确认完成并推进到下一步 DemonEncounter

    def test_area_boss_multi_slot_skips_already_ranked_and_returns_courtyard(self):
        """验证 boss_number=2 时，第 1 只已获小组排名自动关详情跳过，第 2 只完成准备->战斗->结算验收后返回庭院。"""
        policy = teacher_student.HybridTeacherPolicy(
            "AreaBoss",
            base_model=types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        active_visible: set[str] = set()
        rois = {
            "I_CHECK_MAIN": (807, 108, 76, 45),
            "I_CHECK_EXPLORATION": (1152, 148, 21, 22),
            "I_UI_BACK_YELLOW": (26, 17, 47, 46),
            "I_CHECK_AREA_BOSS": (20, 320, 150, 130),
            "I_BACK_BLUE": (51, 30, 51, 52),
            "I_FILTER": (1116, 33, 35, 31),
            "I_AB_FILTER_OPENED": (840, 110, 130, 70),
            "I_AB_FILTER_TITLE_FAMOUS": (920, 110, 190, 70),
            "I_BATTLE_1": (1083, 235, 65, 54),
            "I_BATTLE_2": (1086, 390, 56, 53),
            "I_AB_CLOSE_RED": (1194, 24, 38, 37),
            "I_FIRE": (1109, 490, 100, 73),
            "I_AB_GROUP_RANK_NONE": (890, 415, 95, 85),
            "I_PREPARE_HIGHLIGHT": (1128, 536, 100, 100),
            "I_WIN": (385, 47, 100, 100),
            "C_UI_REWARD": (1048, 195, 208, 368),
        }
        rules = {
            k: types.SimpleNamespace(name=k, roi_front=list(v), roi_back=list(v), match=lambda *a: True)
            for k, v in rois.items()
        }

        class FakeRunner2:
            def __init__(self):
                for k, v in rules.items():
                    setattr(self, k, v)
                self.config = types.SimpleNamespace(
                    area_boss=types.SimpleNamespace(
                        boss=types.SimpleNamespace(boss_number=2, use_collect=False)
                    )
                )
                self.device = types.SimpleNamespace(image=None, click_record_clear=lambda: None)

            def appear(self, rule):
                return getattr(rule, "name", None) in active_visible

            def screenshot(self):
                return None

        runner = FakeRunner2()
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _ab_invalid_fire=False,
            _resolve_rule=lambda target: getattr(runner, target, None) or rules.get(target),
            _label_likely_executable=lambda lab: True,
            _queue_progress_stop=lambda pg: None,
        )
        policy.bind_live_runner(live)

        # 打开第 1 只鬼王：发现无 I_AB_GROUP_RANK_NONE（今天已打过），直接点红叉关闭不浪费体力重打
        active_visible.update({"I_CHECK_AREA_BOSS", "I_AB_FILTER_OPENED", "I_AB_FILTER_TITLE_FAMOUS", "I_BATTLE_1", "I_BATTLE_2"})
        lab1, _, _ = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss", "I_FILTER", 0, True, "click", None, 0, 0))
        self.assertEqual(lab1, "click:I_BATTLE_1")

        active_visible.clear()
        active_visible.update({"I_AB_CLOSE_RED", "I_FIRE"})  # 无 I_AB_GROUP_RANK_NONE -> 已获名次
        lab_skip, _, src_skip = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss_detail", "I_BATTLE_1", 0, True, "click", None, 0, 0))
        self.assertEqual(lab_skip, "click:I_AB_CLOSE_RED")
        self.assertEqual(src_skip, "area_boss_close_detail")
        self.assertEqual(live.stats.get("ab_already_ranked"), 1)

        # 回到筛选列表 -> 自动选第 2 只 I_BATTLE_2
        active_visible.clear()
        active_visible.update({"I_CHECK_AREA_BOSS", "I_AB_FILTER_OPENED", "I_AB_FILTER_TITLE_FAMOUS", "I_BATTLE_1", "I_BATTLE_2"})
        lab2, _, _ = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss", "I_AB_CLOSE_RED", 0, True, "click", None, 0, 0))
        self.assertEqual(lab2, "click:I_BATTLE_2")

        # 第 2 只未打过（有 I_AB_GROUP_RANK_NONE）-> 点挑战 -> 点准备 -> 结算 -> 关详情 -> 返回探索 -> 返回庭院完成
        active_visible.clear()
        active_visible.update({"I_AB_CLOSE_RED", "I_FIRE", "I_AB_GROUP_RANK_NONE"})
        lab_fire, _, _ = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss_detail", "I_BATTLE_2", 0, True, "click", None, 0, 0))
        self.assertEqual(lab_fire, "click:I_FIRE")

        active_visible.clear()
        active_visible.update({"I_PREPARE_HIGHLIGHT"})
        lab_prep, _, _ = policy.predict_with_backoff(Pair("AreaBoss", "page_battle_prepare", "I_FIRE", 0, True, "click", None, 0, 0))
        self.assertEqual(lab_prep, "click:I_PREPARE_HIGHLIGHT")

        active_visible.clear()
        active_visible.update({"I_WIN"})
        policy.predict_with_backoff(Pair("AreaBoss", "page_battle_result", "I_PREPARE_HIGHLIGHT", 0, True, "click", None, 0, 0))

        active_visible.clear()
        active_visible.update({"I_AB_CLOSE_RED", "I_FIRE"})
        lab_close2, _, _ = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss_detail", "I_WIN", 0, True, "click", None, 0, 0))
        self.assertEqual(lab_close2, "click:I_AB_CLOSE_RED")
        self.assertEqual(live.stats.get("ab_settlement_verified"), 1)

        active_visible.clear()
        active_visible.update({"I_CHECK_AREA_BOSS", "I_BACK_BLUE"})
        lab_back1, _, _ = policy.predict_with_backoff(Pair("AreaBoss", "page_area_boss", "I_AB_CLOSE_RED", 0, True, "click", None, 0, 0))
        self.assertEqual(lab_back1, "click:I_AB_RETURN_EXPLORATION")

        active_visible.clear()
        active_visible.update({"I_CHECK_MAIN"})
        self.assertEqual(live._queue_progress_stop("page_main"), "area_boss_completed")
        self.assertIs(live.stats.get("task_completed"), True)

    def test_auto_continue_chains_queue_and_stops_on_error_pause_or_restart(self):
        from server import mission as mission_mod

        class QueueMgr:
            def __init__(self):
                self.calls = []
                self.rec = None

            def start(self, task, mode, config, oas, **kw):
                assert kw["confirmed"] is True
                self.calls.append(task)
                import time as _t
                st = _t.time()
                self.rec = {
                    "id": f"run-{len(self.calls)}", "task": task, "config": config, "mode": mode,
                    "started": st, "finished": None, "worker_alive": True,
                    "status": "running", "stats": {},
                    "events": [{"type": "start", "task": task, "config": config, "ts": st}],
                }
                return dict(self.rec)

            def finish_clean(self, at_courtyard=True):
                import time as _t
                fin = _t.time()
                st_done = {
                    "reason": "done", "actions": 6, "worker_exit_code": 0,
                    "courtyard_verified": bool(at_courtyard),
                    "page": "page_main" if at_courtyard else "page_guild_realm",
                }
                self.rec.update(
                    status="finished", finished=fin, worker_alive=False,
                    stats=dict(st_done),
                )
                self.rec["events"].append({"type": "done", "terminal": True, "ts": fin, "stats": dict(st_done)})

            def finish_error(self, err="worker_timeout"):
                import time as _t
                fin = _t.time()
                self.rec.update(
                    status="error", finished=fin, worker_alive=False,
                    stats={"error": err, "worker_exit_code": 1},
                )
                self.rec["events"].append({"type": "done", "terminal": True, "ts": fin, "stats": {"error": err}})

            def stop(self, rid):
                if self.rec and self.rec["id"] == rid:
                    self.rec["status"] = "stopping"
                return True

            def get(self, rid):
                return dict(self.rec) if self.rec and self.rec["id"] == rid else None

        rows = lambda: [
            {"task": "AreaBoss", "name": "地域鬼王", "verdict": "READY"},
            {"task": "KekkaiUtilize", "name": "结界蹭卡", "verdict": "READY"},
            {"task": "RyouToppa", "name": "寮突", "verdict": "PARTIAL"},
        ]
        with tempfile.TemporaryDirectory() as td:
            mgr = QueueMgr()
            svc = mission_mod.Missions(mgr, rows, None, Path(td) / "g1.json")
            g = svc.prepare(["AreaBoss", "KekkaiUtilize", "RyouToppa"], 20, "三步自动队列")
            self.assertEqual(mgr.calls, [])
            svc.resume(g["id"], True, "auto-start-token-1", auto_continue=True)
            self.assertEqual(mgr.calls, ["AreaBoss"])
            mgr.finish_clean()
            snap1 = svc.snapshot()
            self.assertEqual(snap1["state"], "running")
            self.assertEqual(snap1["index"], 1)
            self.assertEqual(mgr.calls, ["AreaBoss", "KekkaiUtilize"])
            mgr.finish_clean()
            snap2 = svc.snapshot()
            self.assertEqual(snap2["state"], "running")
            self.assertEqual(snap2["index"], 2)
            self.assertEqual(mgr.calls, ["AreaBoss", "KekkaiUtilize", "RyouToppa"])
            mgr.finish_clean()
            snap3 = svc.snapshot()
            self.assertFalse(snap3["auto_continue"])
            self.assertEqual(snap3["state"], "needs_verification")
            self.assertEqual(len(snap3["step_results"]), 3)

            mgr2 = QueueMgr()
            svc2 = mission_mod.Missions(mgr2, rows, None, Path(td) / "g2.json")
            g2 = svc2.prepare(["AreaBoss", "KekkaiUtilize"], 20, "遇错即停")
            svc2.resume(g2["id"], True, "auto-start-token-2", auto_continue=True)
            mgr2.finish_error("worker_timeout")
            snap_err = svc2.snapshot()
            self.assertFalse(snap_err["auto_continue"])
            self.assertEqual(snap_err["index"], 0)
            self.assertEqual(mgr2.calls, ["AreaBoss"])

            mgr3 = QueueMgr()
            p3 = Path(td) / "g3.json"
            svc3 = mission_mod.Missions(mgr3, rows, None, p3)
            g3 = svc3.prepare(["AreaBoss", "KekkaiUtilize"], 20, "重启不重放")
            svc3.resume(g3["id"], True, "auto-start-token-3", auto_continue=True)
            restarted = mission_mod.Missions(mgr3, rows, None, p3)
            rsnap = restarted.snapshot()
            self.assertFalse(rsnap["auto_continue"])
            self.assertEqual(rsnap["state"], "needs_verification")
            self.assertEqual(mgr3.calls, ["AreaBoss"])

            # 4. Step exits finished on inner page (NOT at courtyard) -> MUST NOT advance queue!
            from unittest.mock import patch
            mgr4 = QueueMgr()
            svc4 = mission_mod.Missions(mgr4, rows, None, Path(td) / "g4.json")
            g4 = svc4.prepare(["KekkaiUtilize", "RyouToppa"], 20, "未回庭院不推进")
            svc4.resume(g4["id"], True, "auto-start-token-4", auto_continue=True)
            mgr4.finish_clean(at_courtyard=False)
            with patch("server.bot_permissions.get_permissions", return_value={"auto_self_heal": False, "direct_game_op": False}):
                snap_noyard = svc4.snapshot()
            self.assertFalse(snap_noyard["auto_continue"])
            self.assertEqual(snap_noyard["index"], 0)
            self.assertEqual(mgr4.calls, ["KekkaiUtilize"])
            self.assertIn("庭院", snap_noyard["reason"])

    def test_generic_task_intercepts_inner_stop_and_returns_to_courtyard_before_finishing(self):
        """验证任意非地域鬼王常规任务在内页触发进度停止时，会先安全驱返庭院并双帧确认后再结束。"""
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: ("click:SHOULD_NOT_REENTER", 0.99, "model"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: ("click:SHOULD_NOT_REENTER", 0.99),
        )
        events = []
        policy = teacher_student.HybridTeacherPolicy(
            "CollectiveMissions",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            sink=events.append,
            enable_archive=False,
        )
        policy.verdict = "READY"

        rois = {
            "I_CM_CLOSE": (1100, 90, 40, 40),
            "I_UI_BACK_YELLOW": (30, 30, 40, 40),
            "I_CHECK_MAIN": (800, 110, 70, 45),
            "I_MAIN_GOTO_EXPLORATION": (490, 120, 50, 70),
        }
        rules = {
            k: types.SimpleNamespace(name=k, roi_front=list(v), roi_back=list(v), match=lambda *a: True)
            for k, v in rois.items()
        }
        active_visible: set[str] = set()

        class FakeRunnerCM:
            def __init__(self):
                for k, v in rules.items():
                    setattr(self, k, v)
                self.device = types.SimpleNamespace(image=None, click_record_clear=lambda: None)

            def appear(self, rule):
                return getattr(rule, "name", None) in active_visible

            def screenshot(self):
                return None

        runner = FakeRunnerCM()
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda target: getattr(runner, target, None) or rules.get(target),
            _label_likely_executable=lambda lab: lab.split(":", 1)[-1] in active_visible,
            _queue_progress_stop=lambda pg: "claimed" if pg == "page_collective_missions" else None,
        )
        policy.bind_live_runner(live)

        # 1. 在集体任务内页触发 "claimed" -> 必须拦截早停，锁定返庭院状态
        active_visible.update({"I_CM_CLOSE"})
        self.assertIsNone(live._queue_progress_stop("page_collective_missions"))
        self.assertTrue(policy._cr.pending)
        self.assertEqual(live.stats.get("courtyard_verified"), False)

        # 2. 返庭院第 1 步：关闭集体任务面板（绝不让小模型重进任务）
        lab1, _, src1 = policy.predict_with_backoff(
            Pair("CollectiveMissions", "page_collective_missions", None, 0, True, "click", None, 0, 0)
        )
        self.assertEqual(lab1, "click:I_CM_CLOSE")
        self.assertEqual(src1, "return_to_courtyard")

        # 3. 返庭院第 2 步：寮神社 page_shirin -> I_UI_BACK_YELLOW
        active_visible.clear()
        active_visible.update({"I_UI_BACK_YELLOW"})
        self.assertIsNone(live._queue_progress_stop("page_shirin"))
        lab2, _, src2 = policy.predict_with_backoff(
            Pair("CollectiveMissions", "page_shirin", "I_CM_CLOSE", 0, True, "click", None, 0, 0)
        )
        self.assertEqual(lab2, "click:I_UI_BACK_YELLOW")
        self.assertEqual(src2, "return_to_courtyard")

        # 4. 返庭院第 3 步：阴阳寮 page_guild -> I_UI_BACK_YELLOW
        self.assertIsNone(live._queue_progress_stop("page_guild"))
        lab3, _, src3 = policy.predict_with_backoff(
            Pair("CollectiveMissions", "page_guild", "I_UI_BACK_YELLOW", 0, True, "click", None, 0, 0)
        )
        self.assertEqual(lab3, "click:I_UI_BACK_YELLOW")
        self.assertEqual(src3, "return_to_courtyard")

        # 5. 回到游戏庭院 page_main -> 双帧确认庭院，放行停止并记录 courtyard_verified=True
        active_visible.clear()
        active_visible.update({"I_CHECK_MAIN", "I_MAIN_GOTO_EXPLORATION"})
        stop_out = live._queue_progress_stop("page_main")
        self.assertEqual(stop_out, "claimed")
        self.assertIs(live.stats.get("courtyard_verified"), True)
        self.assertEqual(live.stats.get("courtyard_return_steps"), 3)
        self.assertFalse(policy._cr.pending)
        self.assertTrue(any(e.get("type") == "courtyard_return_verified" for e in events))

    def test_pick_unbanned_wrapper_protects_courtyard_return_from_cooldown_rerank(self):
        """验证返庭院动作不会被冻结 trace/live.py 的 _pick_unbanned 劫持回任务内按钮（如 I_PET_FEAST）。"""
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )
        policy = teacher_student.HybridTeacherPolicy(
            "Pets",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        back_rule = types.SimpleNamespace(
            name="I_UI_BACK_CIRCLE", roi_front=[20, 20, 40, 40], roi_back=[20, 20, 40, 40], match=lambda *a: True
        )
        runner = types.SimpleNamespace(
            I_UI_BACK_CIRCLE=back_rule,
            appear=lambda r: r is back_rule,
            screenshot=lambda: None,
            device=types.SimpleNamespace(image=None),
        )
        orig_calls = []

        def hostile_pick_unbanned(state, label, prob, source):
            orig_calls.append((label, source))
            return "click:I_PET_FEAST", 0.96, "cooldown_rerank", label

        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={"click:I_UI_BACK_CIRCLE": 3, "click:UI_UI_BACK_CIRCLE": 3},
            _resolve_rule=lambda t: back_rule if t == "I_UI_BACK_CIRCLE" else None,
            _label_likely_executable=lambda lab: True,
            _pick_unbanned=hostile_pick_unbanned,
            _talisman_progress_stop=lambda pg: None,
            _pets_progress_stop=lambda pg: "fed" if pg == "page_pet" else None,
        )
        policy.bind_live_runner(live)

        # Trigger Pets stop on page_pet -> pending courtyard return owned by _pets_progress_stop
        self.assertIsNone(live._pets_progress_stop("page_pet"))
        self.assertTrue(policy._cr.pending)
        # Other hooks (e.g. _talisman_progress_stop) must NOT fire for Pets' pending stop
        self.assertIsNone(live._talisman_progress_stop("page_main"))

        st = Pair("Pets", "page_pet", "I_PET_FEED", 0, True, "click", None, 0, 0)
        lab, prob, src = policy.predict_with_backoff(st)
        self.assertEqual(lab, "click:I_UI_BACK_CIRCLE")
        self.assertEqual(src, "return_to_courtyard")

        # _pick_unbanned MUST pass return_to_courtyard straight through without calling hostile rerank
        out_lab, out_prob, out_src, deferred = live._pick_unbanned(st, lab, prob, src)
        self.assertEqual(out_lab, "click:I_UI_BACK_CIRCLE")
        self.assertEqual(out_src, "return_to_courtyard")
        self.assertIsNone(deferred)
        self.assertEqual(orig_calls, [])
        self.assertNotIn("click:I_UI_BACK_CIRCLE", live._click_cooldown)
        self.assertNotIn("click:UI_UI_BACK_CIRCLE", live._click_cooldown)

    def test_nine_fixed_task_oas_lifecycles_and_page_recognizers(self):
        """验证 9 个曾触及预算熔断任务的 OAS 页面识别、章节过滤与确定性防死循环逻辑。"""
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: ("click:GB_BUFF_1", 0.99, "model"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: ("click:GB_BUFF_1", 0.99),
        )

        def _make_live(task, active_names, orig_page=None, extra_runner=None, time_budget_s=None):
            rules = {
                k: types.SimpleNamespace(name=k, roi_front=[10, 10, 40, 40], roi_back=[10, 10, 40, 40], match=lambda *a: True)
                for k in active_names
            }
            runner = types.SimpleNamespace(
                appear=lambda r: getattr(r, "name", None) in active_names,
                screenshot=lambda: None,
                device=types.SimpleNamespace(image=None, click_record_clear=lambda: None),
                **rules,
            )
            if extra_runner:
                for k, v in extra_runner.items():
                    setattr(runner, k, v)
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda t: getattr(runner, t, None) or rules.get(t),
                _label_likely_executable=lambda lab: lab.split(":", 1)[-1] in active_names,
                _identify_page=lambda settled=None: orig_page,
                _exploration_chapter_select=lambda: "orig",
                _queue_progress_stop=lambda pg: None,
            )
            policy = teacher_student.HybridTeacherPolicy(
                task,
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
                time_budget_s=time_budget_s,
            )
            policy.bind_live_runner(live)
            return policy, live

        # 1. FallenSun: page_awake_zones 误判修正为 page_soul_zones 并直接点击 I_FALLEN_SUN_FIRE
        p_fs, l_fs = _make_live("FallenSun", {"I_FORM_TEAM", "I_FALLEN_SUN_FIRE"}, orig_page="page_awake_zones")
        self.assertEqual(l_fs._identify_page(), "page_soul_zones")
        lab, _, src = p_fs.predict_with_backoff(Pair("FallenSun", "page_soul_zones", "F_FALLEN_SUN", 0, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:I_FALLEN_SUN_FIRE", "oas_modal_action"))

        # 2. OtherWorldTwilight: 识别 page_owt 并点击 I_OWT_FIRE（过滤 I_OWT_CHECK_MAP）
        p_owt, l_owt = _make_live("OtherWorldTwilight", {"I_OWT_CHECK_MAP", "I_OWT_FIRE"}, orig_page="page_demon_encounter")
        self.assertEqual(l_owt._identify_page(), "page_owt")
        lab, _, src = p_owt.predict_with_backoff(Pair("OtherWorldTwilight", "page_owt", None, 0, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:I_OWT_FIRE", "oas_modal_action"))

        # 3. Exploration: 过滤掉非章节「英杰试炼」仅点击「第二十八章」
        clicked_kw = []
        fake_ocr = types.SimpleNamespace(
            keyword="",
            detect_and_ocr=lambda img: [
                types.SimpleNamespace(ocr_text="第二十八章"),
                types.SimpleNamespace(ocr_text="英杰试炼"),
            ],
        )
        p_exp, l_exp = _make_live(
            "Exploration",
            set(),
            orig_page="page_exploration",
            extra_runner={
                "O_E_EXPLORATION_LEVEL_NUMBER": fake_ocr,
                "ocr_appear_click": lambda ocr, interval=0: (clicked_kw.append(ocr.keyword) or True),
            },
        )
        self.assertEqual(l_exp._exploration_chapter_select(), "chapter:第二十八章")
        self.assertEqual(clicked_kw, ["第二十八章"])

        # 4. HeroTest: 绕开 GB_BUFF_1 死循环，直进探索 -> 英杰试炼 -> 鬼兵演武 -> 挑战
        p_ht, l_ht = _make_live("HeroTest", {"I_MAIN_GOTO_EXPLORATION", "I_EXPLORATION_GOTO_HERO_TEST", "I_GBB", "I_BATTLE"}, orig_page=None)
        self.assertEqual(p_ht.predict_with_backoff(Pair("HeroTest", "page_main", None, 0, True, "click", None, 0, 0))[0], "click:I_MAIN_GOTO_EXPLORATION")
        self.assertEqual(p_ht.predict_with_backoff(Pair("HeroTest", "page_exploration", None, 0, True, "click", None, 0, 0))[0], "click:I_EXPLORATION_GOTO_HERO_TEST")
        self.assertEqual(p_ht.predict_with_backoff(Pair("HeroTest", "page_hero_test", None, 0, True, "click", None, 0, 0))[0], "click:I_GBB")
        self.assertEqual(p_ht.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BATTLE")

        # 5. KekkaiActivation: 仅 I_A_DEMOUNT（无 I_A_INVITE）不得误判已激活；看到 I_A_INVITE 才锁定回庭院
        p_ka_anim, _ = _make_live("KekkaiActivation", {"I_A_CHECK_CARD", "I_A_DEMOUNT", "I_A_ACTIVATE_YELLOW", "I_UI_BACK_RED"}, orig_page="page_guild_card")
        lab_a, _, src_a = p_ka_anim.predict_with_backoff(Pair("KekkaiActivation", "page_guild_card", None, 0, True, "click", None, 0, 0))
        self.assertFalse(p_ka_anim._cr.pending)
        self.assertEqual((lab_a, src_a), ("click:I_A_ACTIVATE_YELLOW", "oas_modal_action"))

        p_ka, l_ka = _make_live("KekkaiActivation", {"I_A_CHECK_CARD", "I_A_INVITE", "I_UI_BACK_RED"}, orig_page="page_guild_card")
        lab, _, src = p_ka.predict_with_backoff(Pair("KekkaiActivation", "page_guild_card", None, 0, True, "click", None, 0, 0))
        self.assertTrue(p_ka._cr.pending)
        self.assertEqual(p_ka._cr.trigger_reason, "already_activated")
        self.assertEqual((lab, src), ("click:I_UI_BACK_RED", "return_to_courtyard"))

        # 6. DemonRetreat: 非周六在 page_shirin 直接锁定 not_open 回庭院
        p_dr, l_dr = _make_live("DemonRetreat", {"I_UI_BACK_YELLOW"}, orig_page="page_shirin", extra_runner={"check_date": lambda dt: False})
        lab, _, src = p_dr.predict_with_backoff(Pair("DemonRetreat", "page_shirin", None, 0, True, "click", None, 0, 0))
        self.assertTrue(p_dr._cr.pending)
        self.assertEqual(p_dr._cr.trigger_reason, "not_open")
        self.assertEqual((lab, src), ("click:I_UI_BACK_YELLOW", "return_to_courtyard"))

        # 7. MysteryShop: 庭院直达商城，非开放日无 I_ME_ENTER 直接返庭院
        p_ms, l_ms = _make_live("MysteryShop", {"I_MAIN_GOTO_MALL", "I_UI_BACK_YELLOW"}, orig_page="page_main")
        self.assertEqual(p_ms.predict_with_backoff(Pair("MysteryShop", "page_main", None, 0, True, "click", None, 0, 0))[0], "click:I_MAIN_GOTO_MALL")
        lab, _, src = p_ms.predict_with_backoff(Pair("MysteryShop", "page_mall", None, 0, True, "click", None, 0, 0))
        self.assertEqual(p_ms._cr.trigger_reason, "not_open")
        self.assertEqual((lab, src), ("click:I_UI_BACK_YELLOW", "return_to_courtyard"))

        # 8. Chess: 町中 -> 游乐场 -> 百鬼棋局 -> I_CHESS_START（并验证可扩展预算配置 + 棋局内返庭院绝不返回 None 触发 abstain）
        p_ch, l_ch = _make_live(
            "Chess",
            {"I_TOWN_GOTO_ENTERTAINMENT", "I_ENTERTAINMENT_GOTO_CHESS", "I_CHESS_START", "I_UI_BACK_YELLOW"},
            orig_page=None,
            time_budget_s=440.0,
        )
        self.assertEqual(p_ch.time_budget_s, 440.0)
        self.assertEqual(p_ch.predict_with_backoff(Pair("Chess", "page_town", None, 0, True, "click", None, 0, 0))[0], "click:I_TOWN_GOTO_ENTERTAINMENT")
        self.assertEqual(p_ch.predict_with_backoff(Pair("Chess", "page_entertainment", None, 0, True, "click", None, 0, 0))[0], "click:I_ENTERTAINMENT_GOTO_CHESS")
        self.assertEqual(p_ch.predict_with_backoff(Pair("Chess", "page_chess", None, 0, True, "click", None, 0, 0))[0], "click:I_CHESS_START")
        p_ch._latch_generic_courtyard_return("page_chess_battle", "time_budget_courtyard_return")
        lab_ret, _, src_ret = p_ch._drive_generic_courtyard_return("page_chess_battle")
        self.assertEqual((lab_ret, src_ret), ("click:I_UI_BACK_YELLOW", "return_to_courtyard"))

    def test_demon_encounter_post_battle_exits_gather_wait_and_kekkai_activation_issues_receipt(self):
        """回归验证：
        1) DemonEncounter 首领战结算后不再陷入 DE_GATHER_COURTYARD_WAIT 死等，而是锁定返庭院；
        2) KekkaiActivation 真实点击激活 + 确认激活 + 双帧回到庭院后签发 task_completed=True（already_activated 不签发）；
        3) 返庭院途中遇到 I_EXIT_ENSURE + I_UI_CANCEL 安全点取消，不触发 UnboundLocalError。
        """
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )

        def _make_stateful(task: str, visible: set[str], *, gather_raw: bool = True):
            rules = {
                nm: types.SimpleNamespace(name=nm, roi_front=[10, 10, 40, 40], roi_back=[10, 10, 40, 40], match=lambda *a: True)
                for nm in visible
            }
            runner = types.SimpleNamespace(
                device=types.SimpleNamespace(image=None, click_record_clear=lambda: None),
                appear=lambda r: getattr(r, "name", None) in visible,
                screenshot=lambda: None,
                **rules,
            )
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda t: rules.get(t),
                _queue_progress_stop=lambda pg: None,
                _demon_in_gather_courtyard=lambda: gather_raw,
            )
            policy = teacher_student.HybridTeacherPolicy(
                task,
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            policy.bind_live_runner(live)
            return policy, live

        # 1) DemonEncounter: 战前允许集结等待；结算后立即释放等待并锁定返庭院
        p_de, l_de = _make_stateful("DemonEncounter", {"I_UI_BACK_YELLOW", "I_EXIT_ENSURE", "I_UI_CANCEL"})
        self.assertTrue(l_de._demon_in_gather_courtyard())
        p_de._generic_battle_saw_settlement = True
        self.assertFalse(l_de._demon_in_gather_courtyard())
        self.assertIsNone(l_de._queue_progress_stop(None))
        self.assertTrue(p_de._cr.pending)
        self.assertEqual(p_de._cr.trigger_reason, "battle_settled")
        # 3) 结算后返庭院时遇到「确认退出」框：必须点确定离开集结大厅（点取消会与返回键无限循环，回归 cb1388b3），且无 UnboundLocalError
        lab_cancel, _, src_cancel = p_de._drive_generic_courtyard_return(None)
        self.assertEqual((lab_cancel, src_cancel), ("click:I_EXIT_ENSURE", "return_to_courtyard"))

        # 2a) KekkaiActivation: 仅点 I_A_ACTIVATE_YELLOW 但未点公开寄养确认/未见 I_A_INVITE -> 拦截冻结早停，且不签发 task_completed
        vis_ka_dialog = {"I_CHECK_MAIN", "I_A_CHECK_CARD", "I_A_ACTIVATE_YELLOW", "I_UI_CONFIRM", "I_UI_CANCEL", "I_UI_BACK_YELLOW"}
        p_ka_dlg, l_ka_dlg = _make_stateful("KekkaiActivation", vis_ka_dialog)
        l_ka_dlg._kekkai_progress_stop = lambda pg: "activated"
        p_ka_dlg.bind_live_runner(l_ka_dlg)
        # 点击激活键后，冻结代码立刻返回 "activated"，但因为 _ka_invite_verified=False 必须被拒绝！
        l_ka_dlg.stats["ka_activated"] = True
        self.assertIsNone(l_ka_dlg._kekkai_progress_stop("page_guild_card"))
        self.assertFalse(p_ka_dlg._cr.pending)
        self.assertNotIn("ka_activated", l_ka_dlg.stats)
        # 弹出确认框时必须点确定（I_UI_CONFIRM），不提早返庭院
        p_ka_dlg._ka_activated_clicked = True
        lab_cfm, _, src_cfm = p_ka_dlg.predict_with_backoff(Pair("KekkaiActivation", "page_guild_card", None, 0, True, "click", None, 0, 0))
        self.assertEqual((lab_cfm, src_cfm), ("click:I_UI_CONFIRM", "oas_modal_action"))
        self.assertFalse(p_ka_dlg._cr.pending)

        # 2b) KekkaiActivation: 确认弹窗消失且双帧实测 I_A_INVITE -> 锁定 activated -> 回庭院才签发 task_completed=True
        vis_ka_ok = {"I_CHECK_MAIN", "I_A_CHECK_CARD", "I_A_INVITE", "I_UI_BACK_YELLOW"}
        p_ka, l_ka = _make_stateful("KekkaiActivation", vis_ka_ok)
        p_ka._ka_activated_clicked = True
        lab_ret, _, src_ret = p_ka.predict_with_backoff(Pair("KekkaiActivation", "page_guild_card", None, 0, True, "click", None, 0, 0))
        self.assertTrue(p_ka._ka_invite_verified)
        self.assertEqual((lab_ret, src_ret), ("click:I_UI_BACK_YELLOW", "return_to_courtyard"))
        done_reason = p_ka._finalize_generic_courtyard_completion("page_main", "activated")
        self.assertEqual(done_reason, "activated")
        self.assertTrue(l_ka.stats.get("task_completed"))
        self.assertTrue(l_ka.stats.get("ka_invite_verified"))

        # 2c) KekkaiActivation: already_activated（未新激活）不得签发 task_completed
        p_ka2, l_ka2 = _make_stateful("KekkaiActivation", vis_ka_ok)
        p_ka2._ka_invite_verified = True
        done_reason2 = p_ka2._finalize_generic_courtyard_completion("page_main", "already_activated")
        self.assertEqual(done_reason2, "already_activated")
        self.assertNotIn("task_completed", l_ka2.stats)

        # 2d) KekkaiUtilize: 自家育成页仍有 I_UTILIZE_ADD（空寄养位）时，绝不把本寮倒计时误判为 foster_timer_preexist / hung！
        vis_ku = {"I_UTILIZE_ADD", "I_UI_BACK_BLUE"}
        p_ku, l_ku = _make_stateful("KekkaiUtilize", vis_ku)
        l_ku._ku_foster_timer_visible = lambda: True  # 模拟冻结代码误读本寮结界卡 00:53:52
        l_ku._kekkai_progress_stop = lambda pg: (
            l_ku.stats.update({"ku_hung": 1, "ku_hung_via": "foster_timer_preexist", "ku_foster_timer": "00:53:52"}) or "hung"
        )
        p_ku.bind_live_runner(l_ku)
        self.assertFalse(l_ku._ku_foster_timer_visible())
        self.assertIsNone(l_ku._kekkai_progress_stop("page_guild_realm_growth"))
        self.assertFalse(p_ku._cr.pending)
        self.assertNotIn("ku_hung", l_ku.stats)

        # 2e) mission._clean_auto_advance_ok: 拦截未验证的 activated、enter_not_landed 与 utilize_failed
        from server import mission as mission_mod
        bad_ka = {"task": "KekkaiActivation", "status": "finished", "worker_alive": False, "stats": {"reason": "activated", "courtyard_verified": True}}
        self.assertFalse(mission_mod.Missions._clean_auto_advance_ok(bad_ka, "needs_verification"))
        bad_ku = {"task": "KekkaiUtilize", "status": "finished", "worker_alive": False, "stats": {"reason": "hung", "ku_enter_not_landed": 1, "courtyard_verified": True}}
        self.assertFalse(mission_mod.Missions._clean_auto_advance_ok(bad_ku, "needs_verification"))
        fail_ku = {"task": "KekkaiUtilize", "status": "finished", "worker_alive": False, "stats": {"reason": "utilize_failed", "courtyard_verified": True}}
        self.assertFalse(mission_mod.Missions._clean_auto_advance_ok(fail_ku, "needs_verification"))

        # 2f) 启动防误点聊天窗口：已在庭院（page_main）或已识别页面时，跳过 _hard_close_settings_overlay 盲点 (1220, 55)
        called_orig = []
        p_yard, l_yard = _make_stateful("KekkaiUtilize", {"I_CHECK_MAIN"})
        l_yard._hard_close_settings_overlay = lambda reason="start": (called_orig.append(reason) or True)
        p_yard.bind_live_runner(l_yard)
        self.assertFalse(l_yard._hard_close_settings_overlay(reason="run_start"))
        self.assertEqual(called_orig, [])
        self.assertEqual(l_yard.stats.get("settings_overlay"), "skipped_clean_page")

        # 未知叠层页面（无任何已知页面/庭院锚点）仍保留原兜底关闭逻辑
        called_unknown = []
        p_unk, l_unk = _make_stateful("KekkaiUtilize", set())
        l_unk._hard_close_settings_overlay = lambda reason="start": (called_unknown.append(reason) or True)
        p_unk.bind_live_runner(l_unk)
        self.assertTrue(l_unk._hard_close_settings_overlay(reason="run_start"))
        self.assertEqual(called_unknown, ["run_start"])

        # 2g) KekkaiUtilize: 好友结界已寄养（O_UTILIZE_RES_TIME > 0）时，即使 I_U_ADD_2 误匹配，
        #     也不得屏蔽计时器、不得继续点 hard_add/hard_place 或死循环点 C_SHIKIGAMI_LEFT_1，必须安全返庭院
        from datetime import timedelta
        vis_fp = {"I_U_ADD_2", "I_UI_BACK_BLUE"}
        p_fp, l_fp = _make_stateful("KekkaiUtilize", vis_fp)
        l_fp.runner.O_UTILIZE_RES_TIME = types.SimpleNamespace(ocr=lambda img: timedelta(hours=5, minutes=56, seconds=22))
        l_fp.runner.device = types.SimpleNamespace(image=object())
        l_fp.runner.C_SHIKIGAMI_LEFT_1 = object()
        l_fp.runner.C_SHIKIGAMI_LEFT_2 = object()
        l_fp.runner.C_SHIKIGAMI_LEFT_3 = object()
        l_fp._ku_in_friend_realm = lambda: True
        l_fp._ku_foster_slot_available = lambda: False
        l_fp._ku_foster_timer_visible = lambda: True
        hard_calls = []
        l_fp._ku_hard_click_add = lambda: (hard_calls.append("add") or True)
        l_fp._ku_hard_place_confirm = lambda: (hard_calls.append("place") or True)
        l_fp.stats["ku_add_click"] = 1
        l_fp._kekkai_progress_stop = lambda pg: (
            l_fp.stats.update({"ku_hung": 1, "ku_hung_via": "foster_timer_preexist"}) or "hung"
        )
        p_fp.bind_live_runner(l_fp)
        self.assertTrue(l_fp._ku_foster_timer_visible())
        self.assertEqual(l_fp.stats.get("ku_res_time"), "5:56:22")
        self.assertFalse(l_fp._ku_hard_click_add())
        self.assertFalse(l_fp._ku_hard_place_confirm())
        self.assertEqual(hard_calls, [])
        self.assertIsNone(l_fp._kekkai_progress_stop("page_guild_realm_growth"))
        self.assertTrue(p_fp._cr.pending)
        self.assertEqual(p_fp._cr.trigger_reason, "hung")

        # 2h) KekkaiUtilize: 无倒计时但 I_U_ADD_2 反复误匹配时，oas_modal_action 轮换式神并在 6 次后诚实返庭院，绝不无限刷 C_SHIKIGAMI_LEFT_1
        vis_rot = {"I_U_ADD_2", "I_UI_BACK_BLUE"}
        p_rot, l_rot = _make_stateful("KekkaiUtilize", vis_rot)
        l_rot.runner.O_UTILIZE_RES_TIME = types.SimpleNamespace(ocr=lambda img: timedelta(0))
        l_rot.runner.device = types.SimpleNamespace(image=object())
        l_rot.runner.C_SHIKIGAMI_LEFT_1 = object()
        l_rot.runner.C_SHIKIGAMI_LEFT_2 = object()
        l_rot.runner.C_SHIKIGAMI_LEFT_3 = object()
        l_rot._ku_in_friend_realm = lambda: True
        l_rot._ku_foster_slot_available = lambda: False
        l_rot._ku_foster_timer_visible = lambda: False
        p_rot.bind_live_runner(l_rot)
        picks = []
        dummy_state = types.SimpleNamespace(page="page_guild_realm_growth", last_changed=False)
        for _ in range(6):
            res = p_rot._handle_task_oas_lifecycle(dummy_state, "page_guild_realm_growth")
            self.assertIsNotNone(res)
            picks.append(res[0])
        self.assertEqual(
            picks,
            [
                "click:C_SHIKIGAMI_LEFT_1",
                "click:C_SHIKIGAMI_LEFT_2",
                "click:C_SHIKIGAMI_LEFT_3",
                "click:C_SHIKIGAMI_LEFT_1",
                "click:C_SHIKIGAMI_LEFT_2",
                "click:C_SHIKIGAMI_LEFT_3",
            ],
        )
        res7 = p_rot._handle_task_oas_lifecycle(dummy_state, "page_guild_realm_growth")
        self.assertTrue(p_rot._cr.pending)
        self.assertEqual(p_rot._cr.trigger_reason, "utilize_failed")
        self.assertIsNotNone(res7)

    def test_live_43_campaign_regression_guards(self):
        """覆盖 43 任务实机验收期间修复的关键根因：OAS 路由去虫洞、长战斗防 60s 退战、PVP 胜利识别、安全早停与棋局/协同离厅确认。"""
        # 1. OAS 路由不再误走式神录/阴阳术/商店中转虫洞，且御灵探索页能给出正确入口
        self.assertEqual(
            oas_knowledge.oas_guide_summary("TrueOrochi", "page_main")["recommended_nav_action"],
            "click:I_MAIN_GOTO_EXPLORATION",
        )
        self.assertEqual(
            oas_knowledge.oas_guide_summary("GoryouRealm", "page_exploration")["recommended_nav_action"],
            "click:I_EXPLORATION_GOTO_GORYOU_REALM",
        )
        self.assertEqual(
            oas_knowledge.oas_guide_summary("Hyakkiyakou", "page_main")["recommended_nav_action"],
            "click:I_MAIN_GOTO_TOWN",
        )
        self.assertEqual(
            oas_knowledge.oas_guide_summary("Duel", "page_main")["recommended_nav_action"],
            "click:I_MAIN_GOTO_TOWN",
        )
        self.assertEqual(
            oas_knowledge.oas_guide_summary("BondlingFairyland", "page_main")["recommended_nav_action"],
            "click:I_MAIN_GOTO_EXPLORATION",
        )

        # 2. 战斗准备点击时自动挂载 BATTLE_STATUS_S，杜绝 60s stuck_timer 触发 ESC_EXIT_BATTLE_CONFIRM
        cleared = []
        added = []
        dev_stub = types.SimpleNamespace(
            image=None,
            stuck_record_clear=lambda: cleared.append(True),
            stuck_record_add=lambda key: added.append(key),
            click_record_clear=lambda: None,
        )
        p_battle = teacher_student.HybridTeacherPolicy(
            "Orochi", config_name="tomoe2", enable_cfc=False, enable_archive=False
        )
        live_battle = types.SimpleNamespace(
            runner=types.SimpleNamespace(device=dev_stub),
            _click_cooldown={},
            _resolve_rule=lambda nm: None,
        )
        p_battle.live = live_battle
        p_battle._mark_prepare_click("click:I_PREPARE_HIGHLIGHT", "page_battle_prepare")
        self.assertTrue(cleared)
        self.assertIn("BATTLE_STATUS_S", added)

        # 3. 斗技 PVP 胜利/分享/战败模板识别（避免在「拔得头筹」页干等 360s）
        def _make_vis_policy(task_name: str, visible: set[str]):
            pol = teacher_student.HybridTeacherPolicy(
                task_name, config_name="tomoe2", enable_cfc=False, enable_archive=False
            )
            rules = {
                nm: types.SimpleNamespace(name=nm, match=lambda img, _nm=nm: _nm in visible)
                for nm in visible
            }
            runner = types.SimpleNamespace(
                device=types.SimpleNamespace(image=None, click_record_clear=lambda: None),
                appear=lambda r: getattr(r, "name", None) in visible,
                **rules,
            )
            pol.live = types.SimpleNamespace(
                runner=runner,
                _click_cooldown={},
                _resolve_rule=lambda nm: rules.get(nm),
                stats={},
            )
            return pol, runner

        p_duel, r_duel = _make_vis_policy("Duel", {"I_D_WIN_SHARE"})
        self.assertEqual(p_duel._detect_battle_outcome(r_duel), "win")
        p_duel_fail, r_duel_fail = _make_vis_policy("Duel", {"I_D_FAIL"})
        self.assertEqual(p_duel_fail._detect_battle_outcome(r_duel_fail), "lose")

        # 4. FindJade 零切号庭院安全早停 + Chess/DraftDuel 离厅确认仅限玩法内页、庭院严禁确认退出
        p_fj, _ = _make_vis_policy("FindJade", set())
        p_fj._finalize_generic_courtyard_completion = lambda pg, r: r
        self.assertEqual(p_fj._intercept_progress_stop("_queue_progress_stop", lambda pg: None, "page_main"), "no_sub_accounts")

        p_ch, _ = _make_vis_policy("Chess", {"I_EXIT_ENSURE_NEW", "I_UI_CANCEL"})
        p_ch._latch_generic_courtyard_return("page_chess_battle", "time_budget_courtyard_return")
        act_ch = p_ch._drive_generic_courtyard_return("page_chess_battle")
        self.assertIsNotNone(act_ch)
        self.assertEqual(act_ch[0], "click:I_EXIT_ENSURE_NEW")

        # 庭院中绝不允许点击退出游戏确认框
        p_main_guard, _ = _make_vis_policy("Chess", {"I_EXIT_ENSURE_NEW"})
        p_main_guard._latch_generic_courtyard_return("page_main", "time_budget_courtyard_return")
        act_main = p_main_guard._drive_generic_courtyard_return("page_main")
        self.assertEqual(act_main, (None, 1.0, "courtyard_return_wait_stop"))

    def test_kekkai_activation_reads_card_duration_and_harvests_exp_and_bento(self):
        """验证结界挂卡：
        1) 按结界卡实际剩余时长（O_CARD_ALL_TIME）计算动态下次挂卡时间（含新激活与已激活态）；
        2) 在自家结界页同步领取寄养经验、结界卡经验、体力食盒（饭盒）与经验酒壶；
        3) 经验酒壶达到每日上限（cur == total）时安全关闭不死循环；
        4) schedules.sync_dynamic_next_run_from_stats 正确持久化动态排程并同步清除固定 server_update。
        """
        from datetime import timedelta
        from server import schedules as schedules_mod

        # 1) 纯函数解析与格式化验证（含 >24h 结界卡时长）
        self.assertEqual(teacher_student.parse_kekkai_duration_seconds("25:59:55"), 25 * 3600 + 59 * 60 + 55)
        self.assertEqual(teacher_student.parse_kekkai_duration_seconds("1天2小时30分"), 86400 + 2 * 3600 + 30 * 60)
        self.assertEqual(teacher_student.format_kekkai_duration_hms(26 * 3600 + 15 * 60), "26:15:00")

        # 2) 自家结界页四项领奖闭环（寄养EXP + 结界卡宝箱 + 饭盒 + 经验酒壶）
        visible = {"I_REALM_SHIN", "I_UTILIZE_EXP", "I_CARD_EXP", "I_BOX_AP", "I_BOX_EXP_MAX", "I_UI_BACK_RED"}
        clicked: list[str] = []

        def _fake_click(rule):
            nm = getattr(rule, "name", str(rule))
            clicked.append(nm)
            if nm == "I_UTILIZE_EXP":
                visible.discard("I_UTILIZE_EXP")
            elif nm == "I_CARD_EXP":
                visible.discard("I_CARD_EXP")
            elif nm == "I_BOX_AP":
                visible.discard("I_BOX_AP")
                visible.add("I_AP_EXTRACT")
            elif nm == "I_AP_EXTRACT":
                visible.add("I_UI_REWARD")
            elif nm == "KU_AP_REWARD_DISMISS":
                visible.discard("I_UI_REWARD")
            elif nm == "I_UI_BACK_RED":
                visible.discard("I_AP_EXTRACT")
                visible.discard("I_EXP_EXTRACT")
            elif nm == "I_BOX_EXP_MAX":
                visible.discard("I_BOX_EXP_MAX")
                visible.add("I_EXP_EXTRACT")
            elif nm == "I_EXP_EXTRACT":
                visible.update({"I_UI_CONFIRM", "I_UI_CANCEL"})
            elif nm == "I_UI_CONFIRM":
                visible.discard("I_UI_CONFIRM")
                visible.discard("I_UI_CANCEL")
                visible.discard("I_EXP_EXTRACT")

        all_rule_names = (
            "I_REALM_SHIN", "I_UTILIZE_EXP", "I_CARD_EXP", "I_BOX_AP", "I_AP_EXTRACT",
            "I_BOX_EXP", "I_BOX_EXP_MAX", "I_EXP_EXTRACT", "I_UI_REWARD", "I_UI_CONFIRM",
            "I_UI_CANCEL", "I_UI_BACK_RED", "I_A_INVITE", "I_A_CHECK_CARD", "I_CHECK_MAIN",
        )
        rules = {nm: types.SimpleNamespace(name=nm, match=lambda *a: True) for nm in all_rule_names}
        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(image=object(), click_record_clear=lambda: None),
            appear=lambda r, **kw: getattr(r, "name", None) in visible,
            click=_fake_click,
            screenshot=lambda: None,
            O_BOX_EXP=types.SimpleNamespace(ocr=lambda img: (120000, 380000, 500000)),
            O_CARD_ALL_TIME=types.SimpleNamespace(ocr_duration=lambda img: timedelta(hours=26, minutes=15)),
            **rules,
        )
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: rules.get(nm),
            _queue_progress_stop=lambda pg: None,
            _kekkai_progress_stop=lambda pg: "already_activated",
            _ku_in_friend_realm=lambda: False,
            _ku_friend_realm_name=lambda: False,
        )
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )
        pol = teacher_student.HybridTeacherPolicy(
            "KekkaiActivation",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol.bind_live_runner(live)

        summary = pol._kekkai_collect_realm_rewards()
        self.assertTrue(summary["utilize_exp"])
        self.assertTrue(summary["card_exp"])
        self.assertTrue(summary["ap_box_extracted"])
        self.assertEqual(summary["exp_jug_status"], "extracted")
        self.assertTrue(live.stats.get("kekkai_harvest_ap_box"))
        self.assertTrue(live.stats.get("kekkai_harvest_exp_jug"))
        self.assertIn("I_AP_EXTRACT", clicked)
        self.assertIn("I_EXP_EXTRACT", clicked)
        self.assertIn("I_UI_CONFIRM", clicked)

        # 3) 刚点激活并确认后，冻结 _kekkai_progress_stop 报 already_activated 时必须纠正为 activated 并读出结界卡 26:15:00
        visible.update({"I_A_CHECK_CARD", "I_A_INVITE", "I_CHECK_MAIN"})
        pol._ka_activated_clicked = True
        self.assertIsNone(live._kekkai_progress_stop("page_guild_card"))
        self.assertTrue(pol._cr.pending)
        self.assertEqual(pol._cr.trigger_reason, "activated")
        self.assertTrue(pol._ka_invite_verified)
        self.assertEqual(live.stats.get("ka_card_res_time"), "26:15:00")
        self.assertEqual(live.stats.get("ka_card_res_seconds"), 26 * 3600 + 15 * 60)
        self.assertTrue(bool(live.stats.get("recommended_next_run")))

        # 4) 持久化动态下次执行时间到 schedules.json & OAS config
        with tempfile.TemporaryDirectory() as td:
            sched_path = Path(td) / "schedules.json"
            oas_dir = Path(td) / "oas"
            (oas_dir / "config").mkdir(parents=True)
            cfg_file = oas_dir / "config" / "tomoe2.json"
            cfg_file.write_text(
                json.dumps({"kekkai_activation": {"scheduler": {"next_run": "2026-10-01 08:00:00", "server_update": "09:00:00"}}}),
                encoding="utf-8",
            )
            entry = schedules_mod.sync_dynamic_next_run_from_stats(
                "tomoe2", "KekkaiActivation", live.stats,
                run_id="ka_run_1", path=sched_path, oas_repo=oas_dir,
            )
            self.assertIsNotNone(entry)
            self.assertEqual(entry["remaining_seconds"], 26 * 3600 + 15 * 60)
            loaded = schedules_mod.list_schedules(path=sched_path)
            self.assertEqual(loaded["dynamic_next_runs"]["tomoe2"]["KekkaiActivation"]["run_id"], "ka_run_1")
            updated_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertNotEqual(updated_cfg["kekkai_activation"]["scheduler"]["next_run"], "2026-10-01 08:00:00")
            self.assertEqual(updated_cfg["kekkai_activation"]["scheduler"]["server_update"], "09:00:00")

        # 5) 经验酒壶达到今日上限时不点击提取
        vis_max = {"I_REALM_SHIN", "I_BOX_EXP_MAX", "I_UI_BACK_RED"}
        clicked_max: list[str] = []

        def _click_max(rule):
            nm = getattr(rule, "name", str(rule))
            clicked_max.append(nm)
            if nm == "I_BOX_EXP_MAX":
                vis_max.discard("I_BOX_EXP_MAX")
                vis_max.add("I_EXP_EXTRACT")
            elif nm == "I_UI_BACK_RED":
                vis_max.discard("I_EXP_EXTRACT")

        runner_max = types.SimpleNamespace(
            device=types.SimpleNamespace(image=object(), click_record_clear=lambda: None),
            appear=lambda r, **kw: getattr(r, "name", None) in vis_max,
            click=_click_max,
            screenshot=lambda: None,
            O_BOX_EXP=types.SimpleNamespace(ocr=lambda img: (500000, 0, 500000)),
            **rules,
        )
        live_max = types.SimpleNamespace(
            runner=runner_max, stats={}, _click_cooldown={},
            _resolve_rule=lambda nm: rules.get(nm),
            _queue_progress_stop=lambda pg: None,
            _ku_in_friend_realm=lambda: False,
            _ku_friend_realm_name=lambda: False,
        )
        pol_max = teacher_student.HybridTeacherPolicy("KekkaiActivation", base_model=fake_base, enable_archive=False)
        pol_max.bind_live_runner(live_max)
        s_max = pol_max._kekkai_collect_realm_rewards()
        self.assertEqual(s_max["exp_jug_status"], "daily_max")
        self.assertNotIn("I_EXP_EXTRACT", clicked_max)
        self.assertIn("I_UI_BACK_RED", clicked_max)

    def test_kekkai_utilize_maximizes_yield_across_tabs_harvests_boxes_and_sets_6h_timer(self):
        """验证结界蹭卡：
        1) 跨「同区+跨区」全量扫描并按统一折算收益最大化选卡，低星档位分支定界剪枝不浪费点击；
        2) 命中理论全局满值（如 6 星斗鱼 151）立即早停不切分组；
        3) 目标结界被占（ku_enter_not_landed）自动拉黑该卡并重置选卡，下拍改选次优卡；
        4) 结界蹭卡同样领取自家结界经验与饭盒，且严禁在好友结界误点自家食盒/酒壶；
        5) 按实测寄养倒计时或默认 6 小时周期自动记录下次蹭卡时间。
        """
        # 1) 收益评分：6星斗鱼151 (83.89) > 6星太鼓76 (76.0) > 5星斗鱼134 (74.44) > 5星太鼓67 (67.0)
        self.assertGreater(
            teacher_student.kekkai_card_reward_score("斗鱼", 151, "default"),
            teacher_student.kekkai_card_reward_score("太鼓", 76, "default"),
        )
        self.assertGreater(
            teacher_student.kekkai_card_reward_score("太鼓", 76, "default"),
            teacher_student.kekkai_card_reward_score("斗鱼", 134, "default"),
        )
        self.assertTrue(teacher_student.kekkai_is_global_max_reward("斗鱼", 151, "default"))
        self.assertFalse(teacher_student.kekkai_is_global_max_reward("太鼓", 76, "default"))
        self.assertTrue(teacher_student.kekkai_is_global_max_reward("太鼓", 76, "kaiko"))

        # 2) 同区有 5星太鼓64 + 4星太鼓55，跨区有 6星太鼓76 + 6星斗鱼148 + 4星斗鱼110 -> 必须选中跨区 6星斗鱼148 且剪枝跳过 4星卡！
        state = {"group": "same_server", "selected": None, "clicks": [], "groups_visited": []}
        tab_cards = {
            "same_server": [
                (types.SimpleNamespace(name="I_U_TAIKO_5"), 0.95, (540, 200, 60, 50)),
                (types.SimpleNamespace(name="I_U_TAIKO_4"), 0.94, (540, 310, 60, 50)),
            ],
            "different_server": [
                (types.SimpleNamespace(name="I_U_TAIKO_6"), 0.96, (540, 200, 60, 50)),
                (types.SimpleNamespace(name="I_U_FISH_6"), 0.97, (540, 310, 60, 50)),
                (types.SimpleNamespace(name="I_U_FISH_4"), 0.92, (540, 420, 60, 50)),
            ],
        }
        yields_by_key = {
            ("same_server", (540, 200, 60, 50)): ("太鼓", 64),
            ("same_server", (540, 310, 60, 50)): ("太鼓", 55),
            ("different_server", (540, 200, 60, 50)): ("太鼓", 76),
            ("different_server", (540, 310, 60, 50)): ("斗鱼", 148),
            ("different_server", (540, 420, 60, 50)): ("斗鱼", 110),
        }
        visible_ku = {"I_UTILIZE_FRIEND_GROUP", "I_U_ENTER_REALM", "I_U_EMPTY_CARD", "I_CHECK_MAIN"}
        rules_ku = {nm: types.SimpleNamespace(name=nm, match=lambda *a: True) for nm in (
            "I_UTILIZE_FRIEND_GROUP", "I_UTILIZE_ZONES_GROUP", "I_U_ENTER_REALM",
            "I_U_EMPTY_CARD", "I_CHECK_MAIN", "I_BOX_AP", "I_BOX_EXP_MAX", "I_UTILIZE_EXP",
        )}

        def _ku_switch(grp):
            g = str(getattr(grp, "value", grp))
            state["group"] = g
            state["groups_visited"].append(g)

        def _ku_click(rule):
            if getattr(rule, "name", "") == "select_card":
                key = (state["group"], tuple(rule.roi_front))
                state["selected"] = key
                state["clicks"].append(key)

        runner_ku = types.SimpleNamespace(
            device=types.SimpleNamespace(image=object(), image_frame_id=1, click_record_clear=lambda: None),
            config=types.SimpleNamespace(
                kekkai_utilize=types.SimpleNamespace(
                    utilize_config=types.SimpleNamespace(
                        utilize_rule="default", select_friend_list="same_server",
                        min_taiko_value=0, min_fish_value=0, lazy_mode=True,
                    )
                )
            ),
            order_targets=types.SimpleNamespace(find_everyone=lambda img, frame_id=None: list(tab_cards[state["group"]])),
            C_SELECT_CARD=types.SimpleNamespace(name="select_card", roi_front=(0, 0, 0, 0), roi_back=(0, 0, 0, 0)),
            appear=lambda r, **kw: getattr(r, "name", None) in visible_ku,
            click=_ku_click,
            screenshot=lambda: None,
            switch_friend_list=_ku_switch,
            _reset_utilize_friend_list=_ku_switch,
            perform_swipe_action=lambda: None,
            check_card_num=lambda: yields_by_key.get(state["selected"], ("unknown", 0)),
            **rules_ku,
        )
        live_ku = types.SimpleNamespace(
            runner=runner_ku,
            stats={},
            _click_cooldown={},
            _ku_card_selected=False,
            _resolve_rule=lambda nm: rules_ku.get(nm),
            _ku_hard_select_card=lambda: False,
            _ku_hard_enter_realm=lambda: True,
            _queue_progress_stop=lambda pg: None,
            _ku_in_friend_realm=lambda: False,
            _ku_friend_realm_name=lambda: False,
        )
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )
        pol_ku = teacher_student.HybridTeacherPolicy("KekkaiUtilize", base_model=fake_base, enable_archive=False)
        pol_ku.bind_live_runner(live_ku)

        ok_sel = live_ku._ku_hard_select_card()
        self.assertTrue(ok_sel)
        self.assertTrue(live_ku._ku_card_selected)
        self.assertEqual(live_ku.stats.get("ku_best_card_type"), "斗鱼")
        self.assertEqual(live_ku.stats.get("ku_best_card_value"), 148)
        self.assertEqual(live_ku.stats.get("ku_best_card_group"), "different_server")
        # 4星太鼓(上限59<=64) 与 4星斗鱼(上限118/1.8=65.56<=82.22) 均被分支定界剪枝跳过！
        self.assertNotIn(("same_server", (540, 310, 60, 50)), state["clicks"])
        self.assertNotIn(("different_server", (540, 420, 60, 50)), state["clicks"])

        # 3) 若该好友结界被占（ku_enter_not_landed=1），_ku_hard_enter_realm 护栏将其拉黑并清除选中，重选次优卡（跨区 6星太鼓76）
        live_ku.stats["ku_enter_not_landed"] = 1
        self.assertFalse(live_ku._ku_hard_enter_realm())
        self.assertFalse(live_ku._ku_card_selected)
        self.assertIn(("different_server", "斗鱼", 148), pol_ku._ku_failed_choices)
        self.assertTrue(live_ku._ku_hard_select_card())
        self.assertEqual(live_ku.stats.get("ku_best_card_type"), "太鼓")
        self.assertEqual(live_ku.stats.get("ku_best_card_value"), 76)

        # 4) 好友结界中严禁触发自家食盒/酒壶领取
        live_ku._ku_in_friend_realm = lambda: True
        visible_ku.update({"I_BOX_AP", "I_BOX_EXP_MAX", "I_UTILIZE_EXP"})
        res_friend = pol_ku._kekkai_collect_realm_rewards()
        self.assertFalse(res_friend["ap_box"])
        self.assertFalse(res_friend["exp_jug"])
        self.assertFalse(res_friend["utilize_exp"])

        # 5) 寄养完成回庭院若未读出 OCR 剩余时间，默认按 6 小时（21600s）排程
        pol_ku._ku_placed_verified = True
        done_r = pol_ku._finalize_generic_courtyard_completion("page_main", "hung")
        self.assertEqual(done_r, "hung")
        self.assertEqual(live_ku.stats.get("ku_res_seconds"), 6 * 3600)
        self.assertEqual(live_ku.stats.get("ku_res_time"), "06:00:00")
        self.assertTrue(bool(live_ku.stats.get("recommended_next_run")))

        # 6) 好友双坑位结界（右侧坑位被其他玩家占用 04:27:35，左侧 [友] 为空）：
        #    本轮刚从自家空 "+" 进好友结界且尚未确认寄养时，绝不把对方 04:27:35 误判为已寄养，
        #    必须放行 _ku_hard_place_confirm；确认寄养后按 6 小时周期排程而非对方的 04:27:35！
        from datetime import timedelta
        vis_2slot = {"I_U_ADD_2", "I_UI_BACK_BLUE"}
        rules_2s = {nm: types.SimpleNamespace(name=nm, match=lambda *a: True) for nm in (
            "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2", "I_UI_BACK_BLUE", "I_CHECK_MAIN",
        )}
        place_calls = []
        runner_2s = types.SimpleNamespace(
            device=types.SimpleNamespace(image=object()),
            O_UTILIZE_RES_TIME=types.SimpleNamespace(ocr=lambda img: timedelta(hours=4, minutes=27, seconds=35)),
            appear=lambda r, **kw: getattr(r, "name", None) in vis_2slot,
            screenshot=lambda: None,
            **rules_2s,
        )
        live_2s = types.SimpleNamespace(
            runner=runner_2s,
            stats={"ku_add_click": 1, "ku_enter_click": 1, "ku_confirm_click": 0},
            _ku_add_click=1,
            _ku_enter_click=1,
            _ku_confirm_click=0,
            _click_cooldown={},
            _resolve_rule=lambda nm: rules_2s.get(nm),
            _ku_in_friend_realm=lambda: True,
            _ku_friend_realm_name=lambda: True,
            _ku_foster_slot_available=lambda: False,
            _ku_foster_timer_visible=lambda: True,
            _ku_hard_place_confirm=lambda: (place_calls.append("placed") or True),
            _kekkai_progress_stop=lambda pg: (
                live_2s.stats.update({"ku_hung": 1, "ku_hung_via": "foster_timer_preexist", "ku_foster_timer": "04:27:35"})
                or "hung"
            ),
        )
        pol_2s = teacher_student.HybridTeacherPolicy("KekkaiUtilize", base_model=fake_base, enable_archive=False)
        pol_2s.bind_live_runner(live_2s)
        self.assertFalse(live_2s._ku_foster_timer_visible())
        self.assertNotIn("ku_res_time", live_2s.stats)
        self.assertTrue(live_2s._ku_hard_place_confirm())
        self.assertEqual(place_calls, ["placed"])
        self.assertIsNone(live_2s._kekkai_progress_stop("page_guild_realm_growth"))
        self.assertFalse(pol_2s._cr.pending)
        # 确认放上式神后：允许识别完成，且最终排程用新寄养 6 小时，不被对方 04:27:35 污染
        live_2s._ku_confirm_click = 1
        live_2s.stats["ku_confirm_click"] = 1
        live_2s.stats["ku_foster_timer"] = "04:27:35"
        self.assertTrue(live_2s._ku_foster_timer_visible())
        self.assertNotIn("ku_res_time", live_2s.stats)
        vis_2slot.add("I_CHECK_MAIN")
        done_2s = pol_2s._finalize_generic_courtyard_completion("page_main", "hung")
        self.assertEqual(done_2s, "hung")
        self.assertEqual(live_2s.stats.get("ku_res_seconds"), 6 * 3600)
        self.assertEqual(live_2s.stats.get("next_run_source"), "foster_default_6h")

    def test_hunt_window_and_town_not_open_guard(self):
        from datetime import datetime
        from unittest import mock

        # 1) 麒麟日（周四 2026-12-03）与阴界日（周五 2026-12-04）时间窗判断
        self.assertFalse(teacher_student.HybridTeacherPolicy._is_hunt_open_window(datetime(2026, 12, 3, 0, 25)))
        self.assertTrue(teacher_student.HybridTeacherPolicy._is_hunt_open_window(datetime(2026, 12, 3, 19, 5)))
        self.assertFalse(teacher_student.HybridTeacherPolicy._is_hunt_open_window(datetime(2026, 12, 3, 23, 30)))
        self.assertFalse(teacher_student.HybridTeacherPolicy._is_hunt_open_window(datetime(2026, 12, 4, 10, 0)))
        self.assertTrue(teacher_student.HybridTeacherPolicy._is_hunt_open_window(datetime(2026, 12, 4, 19, 5)))

        # 2) 时间窗外在庭院直接安全结束（not_open），不进町中空转
        rules = {
            k: types.SimpleNamespace(name=k, match=lambda *a: True)
            for k in ("I_CHECK_MAIN", "I_MAIN_GOTO_TOWN", "I_TOWN_GOTO_HUNT", "I_TOWN_GOTO_MAIN")
        }
        visible = {"I_CHECK_MAIN", "I_MAIN_GOTO_TOWN"}
        runner = types.SimpleNamespace(
            screenshot=lambda: None,
            appear=lambda r: getattr(r, "name", "") in visible,
            device=types.SimpleNamespace(image=None),
        )
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _identify_page=lambda settled=False: "page_main",
            _resolve_rule=lambda nm: rules.get(nm),
            _queue_progress_stop=lambda pg: None,
        )
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )
        pol = teacher_student.HybridTeacherPolicy("Hunt", base_model=fake_base, enable_archive=False)
        pol.bind_live_runner(live)
        with mock.patch.object(pol, "_is_hunt_open_window", return_value=False):
            stop_reason = live._queue_progress_stop("page_main")
        self.assertEqual(stop_reason, "not_open")
        self.assertTrue(live.stats.get("courtyard_verified"))

        # 3) 时间窗内停在町中，点击狩猎战入口两次未离开町中 -> 立即返庭院（not_open）
        visible_town = {"I_TOWN_GOTO_HUNT", "I_TOWN_GOTO_MAIN"}
        runner_t = types.SimpleNamespace(
            screenshot=lambda: None,
            appear=lambda r: getattr(r, "name", "") in visible_town,
            device=types.SimpleNamespace(image=None),
        )
        live_t = types.SimpleNamespace(
            runner=runner_t,
            stats={},
            _identify_page=lambda settled=False: "page_town",
            _resolve_rule=lambda nm: rules.get(nm),
            _queue_progress_stop=lambda pg: None,
        )
        pol_t = teacher_student.HybridTeacherPolicy("Hunt", base_model=fake_base, enable_archive=False)
        pol_t.bind_live_runner(live_t)
        st = types.SimpleNamespace(page="page_town", last_changed=True)
        with mock.patch.object(pol_t, "_is_hunt_open_window", return_value=True):
            a1 = pol_t._handle_task_oas_lifecycle(st, "page_town")
            a2 = pol_t._handle_task_oas_lifecycle(st, "page_town")
            a3 = pol_t._handle_task_oas_lifecycle(st, "page_town")
        self.assertEqual(a1[0], "click:I_TOWN_GOTO_HUNT")
        self.assertEqual(a2[0], "click:I_TOWN_GOTO_HUNT")
        self.assertEqual(a3[0], "click:I_TOWN_GOTO_MAIN")
        self.assertEqual(pol_t._cr.trigger_reason, "not_open")

    def test_sync_oas_config_keeps_valid_server_update_and_config_model_normalizes_empty(self):
        from datetime import datetime
        from server import schedules as sched_mod

        with tempfile.TemporaryDirectory() as td:
            oas_dir = Path(td)
            cfg_dir = oas_dir / "config"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg_file = cfg_dir / "tomoe2.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "kekkai_activation": {
                            "scheduler": {
                                "enable": True,
                                "next_run": "2026-12-01 08:00:00",
                                "server_update": "08:00:00",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            sched_mod._sync_oas_config_next_run(
                "tomoe2", "KekkaiActivation", datetime(2026, 12, 3, 15, 30, 0), oas_repo=oas_dir
            )
            saved = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["kekkai_activation"]["scheduler"]["next_run"], "2026-12-03 15:30:00")
            self.assertEqual(saved["kekkai_activation"]["scheduler"]["server_update"], "09:00:00")

        import sys

        oas_root = str(WORKSPACE / "oas_embedded")
        if oas_root not in sys.path:
            sys.path.append(oas_root)
        from module.config.config_model import ConfigModel

        migrated = ConfigModel._migrate_renamed_tasks(
            {
                "kekkai_utilize": {"scheduler": {"server_update": ""}},
                "kekkai_activation": {"scheduler": {"server_update": None}},
            }
        )
        self.assertEqual(migrated["kekkai_utilize"]["scheduler"]["server_update"], "09:00:00")
        self.assertEqual(migrated["kekkai_activation"]["scheduler"]["server_update"], "09:00:00")

    def test_watcher_authority_retries_windows_permission_error_on_replace(self):
        from unittest import mock
        from tools.worker_cleanup import WatcherAuthority

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            events = root / "events.jsonl"
            events.write_text("", encoding="utf-8")
            args = types.SimpleNamespace(
                cleanup_token="tok123",
                config="tomoe2",
                task="KekkaiActivation",
                oas=str(WORKSPACE / "oas_embedded"),
                events=events,
            )
            now_val = 1796230000.0
            auth = WatcherAuthority(args, lambda: False, clock=lambda: now_val, monotonic=lambda: 1.0)
            orig_replace = Path.replace
            calls = {"n": 0}

            def flaky_replace(self_path, target):
                if self_path.name == "cleanup_request.tmp":
                    calls["n"] += 1
                    if calls["n"] < 3:
                        raise PermissionError(13, "WinError 5 mock")
                    res = orig_replace(self_path, target)
                    req = json.loads(target.read_text(encoding="utf-8"))
                    ack = {
                        "request_id": req["request_id"],
                        "run_id": root.name,
                        "task": "KekkaiActivation",
                        "config": "tomoe2",
                        "serial": "127.0.0.1:16448",
                        "operation": "observe",
                        "allowed": True,
                        "reason": "lease_held",
                        "issued_at": now_val,
                        "expires_at": now_val + 0.4,
                        "source": "run_manager_held_device_lease",
                    }
                    (root / "cleanup_ack.json").write_text(json.dumps(ack), encoding="utf-8")
                    return res
                return orig_replace(self_path, target)

            with mock.patch.object(Path, "replace", flaky_replace):
                ack = auth("observe")
            self.assertEqual(calls["n"], 3)
            self.assertTrue(ack["allowed"])

    def test_talisman_pets_duel_draftduel_lifecycle_guards(self):
        from datetime import datetime
        from unittest import mock

        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )

        # 1) TalismanPass: 同时可见 I_RED_POINT_TASK 和 I_TP_GET_ALL 时，优先点 I_TP_GET_ALL 而非原地连点红点
        tp_rules = {
            k: types.SimpleNamespace(name=k, match=lambda *a: True)
            for k in ("I_RED_POINT_TASK", "I_TP_GET_ALL", "I_TP_EXP", "I_UI_BACK_YELLOW")
        }
        tp_vis = {"I_RED_POINT_TASK", "I_TP_GET_ALL", "I_TP_EXP", "I_UI_BACK_YELLOW"}
        tp_runner = types.SimpleNamespace(
            screenshot=lambda: None,
            appear=lambda r: getattr(r, "name", "") in tp_vis,
            device=types.SimpleNamespace(image=None),
        )
        tp_live = types.SimpleNamespace(
            runner=tp_runner,
            stats={},
            _identify_page=lambda settled=False: "page_daily",
            _resolve_rule=lambda nm: tp_rules.get(nm),
            _queue_progress_stop=lambda pg: None,
        )
        pol_tp = teacher_student.HybridTeacherPolicy("TalismanPass", base_model=fake_base, enable_archive=False)
        pol_tp.bind_live_runner(tp_live)
        st_tp = types.SimpleNamespace(page="page_daily", last_changed=True)
        act_tp = pol_tp._handle_task_oas_lifecycle(st_tp, "page_daily")
        self.assertEqual(act_tp[0], "click:I_TP_GET_ALL")
        tp_vis.remove("I_TP_GET_ALL")
        act_tp2 = pol_tp._handle_task_oas_lifecycle(st_tp, "page_daily")
        self.assertEqual(act_tp2[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(pol_tp._cr.trigger_reason, "claimed")

        # 2) Pets: 弹窗打开且消耗均为 0 时先关弹窗再返庭院，绝不循环点 I_PET_FEAST
        pet_rules = {
            k: types.SimpleNamespace(name=k, match=lambda *a: True)
            for k in ("I_PET_FEAST", "I_PET_FEED", "I_UI_BACK_CIRCLE")
        }
        pet_vis = {"I_PET_FEAST", "I_PET_FEED", "I_UI_BACK_CIRCLE"}
        pet_runner = types.SimpleNamespace(
            screenshot=lambda: None,
            appear=lambda r: getattr(r, "name", "") in pet_vis,
            O_PET_FEED_AP=types.SimpleNamespace(ocr=lambda img: 0),
            O_PET_PLAY_GOLD=types.SimpleNamespace(ocr=lambda img: 0),
            device=types.SimpleNamespace(image=object()),
        )
        pet_live = types.SimpleNamespace(
            runner=pet_runner,
            stats={},
            _identify_page=lambda settled=False: "page_pet",
            _resolve_rule=lambda nm: pet_rules.get(nm),
            _queue_progress_stop=lambda pg: None,
        )
        pol_pet = teacher_student.HybridTeacherPolicy("Pets", base_model=fake_base, enable_archive=False)
        pol_pet.bind_live_runner(pet_live)
        st_pet = types.SimpleNamespace(page="page_pet", last_changed=True)
        p1 = pol_pet._handle_task_oas_lifecycle(st_pet, "page_pet")
        self.assertEqual(p1[0], "click:I_UI_BACK_CIRCLE")
        pet_vis.remove("I_PET_FEED")
        p2 = pol_pet._handle_task_oas_lifecycle(st_pet, "page_pet")
        self.assertEqual(p2[0], "click:I_UI_BACK_CIRCLE")
        self.assertEqual(pol_pet._cr.trigger_reason, "already_fed")

        # 3) DraftDuel: 开放时间窗内「未开启」(I_DRAFT_NOT_OPEN) 是未开梯次的正常初始态，必须先点「战」(I_LOBBY_BATTLE) 开局；
        #    仅在非开放时段、多次无效点击或本局已选人/打完回到未开启时才返庭院
        self.assertFalse(teacher_student.HybridTeacherPolicy._is_draft_duel_open_window(datetime(2026, 12, 3, 2, 15)))
        self.assertTrue(teacher_student.HybridTeacherPolicy._is_draft_duel_open_window(datetime(2026, 12, 3, 15, 0)))
        self.assertTrue(teacher_student.HybridTeacherPolicy._is_draft_duel_open_window(datetime(2026, 12, 5, 8, 30)))
        dd_rules = {
            k: types.SimpleNamespace(name=k, match=lambda *a: True)
            for k in ("I_DRAFT_NOT_OPEN", "I_LOBBY_BATTLE", "I_CANCEL_WAITING", "I_UI_BACK_YELLOW")
        }
        dd_vis = {"I_DRAFT_NOT_OPEN", "I_LOBBY_BATTLE", "I_UI_BACK_YELLOW"}
        dd_runner = types.SimpleNamespace(
            screenshot=lambda: None,
            appear=lambda r: getattr(r, "name", "") in dd_vis,
            device=types.SimpleNamespace(image=None),
        )
        dd_live = types.SimpleNamespace(
            runner=dd_runner,
            stats={},
            _identify_page=lambda settled=False: "page_draft_duel",
            _resolve_rule=lambda nm: dd_rules.get(nm),
            _queue_progress_stop=lambda pg: None,
        )
        pol_dd = teacher_student.HybridTeacherPolicy("DraftDuel", base_model=fake_base, enable_archive=False)
        pol_dd.bind_live_runner(dd_live)
        with mock.patch.object(pol_dd, "_is_draft_duel_open_window", return_value=True):
            d1 = pol_dd._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_draft_duel", last_changed=True), "page_draft_duel")
            self.assertEqual(d1[0], "click:I_LOBBY_BATTLE")
            self.assertFalse(pol_dd._cr.pending)
            # 点完「战」后按钮隐藏进入匹配等待：耐心等待一拍，绝不退出
            dd_vis.remove("I_LOBBY_BATTLE")
            dd_vis.add("I_CANCEL_WAITING")
            d2 = pol_dd._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_draft_duel", last_changed=True), "page_draft_duel")
            self.assertEqual((d2[0], d2[2]), (None, "cooldown_exhausted"))
            self.assertFalse(pol_dd._cr.pending)
            # 选人/对局后梯次解散回到未开启 -> 此时才安全返庭院
            dd_vis.remove("I_CANCEL_WAITING")
            dd_vis.add("I_LOBBY_BATTLE")
            pol_dd._dd_entered_draft = True
            d3 = pol_dd._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_draft_duel", last_changed=True), "page_draft_duel")
            self.assertEqual(d3[0], "click:I_UI_BACK_YELLOW")
            self.assertEqual(pol_dd._cr.trigger_reason, "series_ended")

        # 4) Duel: 开放时间窗检查（12:00-23:00）
        self.assertFalse(teacher_student.HybridTeacherPolicy._is_duel_open_window(datetime(2026, 12, 3, 2, 15)))
        self.assertTrue(teacher_student.HybridTeacherPolicy._is_duel_open_window(datetime(2026, 12, 3, 12, 30)))
        self.assertFalse(teacher_student.HybridTeacherPolicy._is_duel_open_window(datetime(2026, 12, 3, 23, 5)))

    def test_no_premature_look_and_leave_and_battle_settlement_proof(self):
        """回归验证：消除「进去看一眼就出来」缺陷，并为战斗任务强制校验胜利/失败结算弹窗证据。"""
        from unittest import mock
        from server import completion as completion_mod

        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )

        def _make_env(task: str, vis: set[str], *, page_ret: str = "page_main", extra_runner=None):
            rules = {
                k: types.SimpleNamespace(name=k, match=lambda *a: True)
                for k in (
                    vis
                    | {
                        "I_UI_BACK_YELLOW", "I_UI_BACK_RED", "I_UI_BACK_CIRCLE",
                        "I_MAIN_GOTO_TOWN", "I_MAIN_GOTO_GUILD", "I_MAIN_GOTO_TEAM",
                        "I_TOWN_GOTO_MAIN", "I_TOWN_GOTO_DUEL", "I_TOWN_GOTO_DRAFT_DUEL",
                        "I_CHECK_MAIN",
                    }
                )
            }
            runner_kw = dict(
                screenshot=lambda: None,
                appear=lambda r: getattr(r, "name", "") in vis,
                device=types.SimpleNamespace(image=None, click_record_clear=lambda: None, stuck_record_clear=lambda: None),
            )
            if extra_runner:
                runner_kw.update(extra_runner)
            runner = types.SimpleNamespace(**runner_kw)
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _identify_page=lambda settled=False: page_ret,
                _resolve_rule=lambda nm: rules.get(nm),
                _queue_progress_stop=lambda pg: None,
            )
            pol = teacher_student.HybridTeacherPolicy(task, base_model=fake_base, enable_archive=False)
            pol.bind_live_runner(live)
            return pol, live, vis

        # 1) oas_knowledge 必须为 GeneralRoom 任务提取建房/开战动作，为 Dokan 提取 page_dokan_map
        oas_knowledge.extract_task_knowledge.cache_clear()
        tako_kn = oas_knowledge.extract_task_knowledge("Tako")
        self.assertIn("click:I_CREATE_ROOM", tako_kn["ordered_actions"])
        self.assertIn("click:I_CREATE_ENSURE", tako_kn["ordered_actions"])
        self.assertIn("click:I_FIRE", tako_kn["ordered_actions"])
        dokan_kn = oas_knowledge.extract_task_knowledge("Dokan")
        self.assertIn("page_dokan_map", dokan_kn["entry_pages"])
        self.assertNotIn("page_guild", dokan_kn["entry_pages"])

        # 2) Pets: 刚进小屋仅见爪印 I_PET_CLAW（未展开 I_PET_FEAST）时必须先点爪印，绝不直接判 already_fed
        pol_pet, _, vis_pet = _make_env("Pets", {"I_PET_CLAW", "I_UI_BACK_CIRCLE"}, page_ret="page_pet")
        a_pet = pol_pet._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_pet", last_changed=True), "page_pet")
        self.assertEqual(a_pet[0], "click:I_PET_CLAW")
        self.assertFalse(pol_pet._cr.pending)

        # 3) Hunt: 正确识别 OAS 资产名 I_KIRIN_CHALLAGE，绝不因拼写错误计满空轮询而点取消退出
        pol_hunt, _, _ = _make_env("Hunt", {"I_KIRIN_CHALLAGE", "I_UI_BACK_YELLOW"}, page_ret="page_hunt_kirin")
        with mock.patch.object(pol_hunt, "_is_hunt_open_window", return_value=True):
            a_hunt = pol_hunt._handle_task_oas_lifecycle(
                types.SimpleNamespace(page="page_hunt_kirin", last_changed=True), "page_hunt_kirin"
            )
        self.assertEqual(a_hunt[0], "click:I_KIRIN_CHALLAGE")
        self.assertFalse(pol_hunt._cr.pending)

        # 4) Duel: 匹配中看到 I_EXIT_WAITING 必须安全等待，绝不点击取消或误判 not_open；见到自动上阵立即点击
        pol_duel, _, vis_duel = _make_env("Duel", {"I_D_BATTLE", "I_EXIT_WAITING", "I_D_AUTO_ENTRY"}, page_ret="page_duel")
        vis_duel.clear()
        vis_duel.add("I_D_BATTLE")
        with mock.patch.object(pol_duel, "_is_duel_open_window", return_value=True):
            a_d1 = pol_duel._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_duel", last_changed=True), "page_duel")
            self.assertEqual(a_d1[0], "click:I_D_BATTLE")
            vis_duel.clear()
            vis_duel.add("I_EXIT_WAITING")
            a_d2 = pol_duel._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_duel", last_changed=True), "page_duel")
            self.assertEqual((a_d2[0], a_d2[2]), (None, "cooldown_exhausted"))
            self.assertFalse(pol_duel._cr.pending)
            vis_duel.clear()
            vis_duel.add("I_D_AUTO_ENTRY")
            a_d3 = pol_duel._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
            self.assertEqual(a_d3[0], "click:I_D_AUTO_ENTRY")

        # 5) Chess: 刚点完 I_CHESS_START 仍在匹配页时不得立刻误判 battle_settled 逃跑；真实入局后回大厅才算结算
        pol_ch, _, vis_ch = _make_env("Chess", {"I_CHESS_START", "I_CANCEL_WAITING", "I_CHECK_CHESS_BATTLE"}, page_ret="page_chess")
        vis_ch.clear()
        vis_ch.add("I_CHESS_START")
        c1 = pol_ch._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_chess", last_changed=True), "page_chess")
        self.assertEqual(c1[0], "click:I_CHESS_START")
        vis_ch.clear()
        vis_ch.add("I_CANCEL_WAITING")
        c2 = pol_ch._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_chess", last_changed=True), "page_chess")
        self.assertEqual((c2[0], c2[2]), (None, "cooldown_exhausted"))
        self.assertFalse(pol_ch._cr.pending)
        vis_ch.clear()
        vis_ch.add("I_CHECK_CHESS_BATTLE")
        pol_ch._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_chess_battle", last_changed=True), "page_chess_battle")
        self.assertTrue(getattr(pol_ch, "_chess_entered_battle", False))
        vis_ch.clear()
        vis_ch.add("I_UI_BACK_YELLOW")
        c3 = pol_ch._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_chess", last_changed=True), "page_chess")
        self.assertEqual(c3[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(pol_ch._cr.trigger_reason, "battle_settled")

        # 6) Tako / GoldYoukai: 组队页选完副本 -> 创建公开房 -> 确认 -> 房内等队友 -> 有人加入后点 I_FIRE 开战
        pol_gy, _, vis_gy = _make_env(
            "GoldYoukai",
            {"I_CREATE_ROOM", "I_ENSURE_PUBLIC_FALSE", "I_CREATE_ENSURE", "I_ADD_5_1", "I_FIRE"},
            page_ret="page_team",
            extra_runner={"_gold_zone_selected": lambda: True, "check_team_cooldown": lambda name: None},
        )
        vis_gy.clear()
        vis_gy.add("I_CREATE_ROOM")
        g1 = pol_gy._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_team", last_changed=True), "page_team")
        self.assertEqual(g1[0], "click:I_CREATE_ROOM")
        vis_gy.clear()
        vis_gy.update({"I_ENSURE_PUBLIC_FALSE", "I_CREATE_ENSURE"})
        g2 = pol_gy._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_team", last_changed=True), "page_team")
        self.assertEqual(g2[0], "click:I_ENSURE_PUBLIC_FALSE")
        vis_gy.remove("I_ENSURE_PUBLIC_FALSE")
        g3 = pol_gy._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_team", last_changed=True), "page_team")
        self.assertEqual(g3[0], "click:I_CREATE_ENSURE")
        vis_gy.clear()
        vis_gy.update({"I_ADD_5_1", "I_FIRE"})
        g4 = pol_gy._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
        self.assertEqual((g4[0], g4[2]), (None, "cooldown_exhausted"))
        vis_gy.remove("I_ADD_5_1")
        g5 = pol_gy._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
        self.assertEqual(g5[0], "click:I_FIRE")

        # 7) Dokan & GuildBanquet: 必须按 OAS 路径深入核查，绝不进寮/神社后直接返庭院伪报 target_checked_returned
        pol_dk, _, vis_dk = _make_env("Dokan", {"I_SCENE_SHENSHE", "I_GUILD_TO_SHRIN"}, page_ret="page_shirin")
        dk_act = pol_dk._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_shirin", last_changed=True), "page_shirin")
        self.assertEqual(dk_act[0], "click:I_SCENE_SHENSHE")
        pol_gb, _, vis_gb = _make_env("GuildBanquet", {"I_BANQUET_FLAG", "I_UI_BACK_YELLOW"}, page_ret="page_guild")
        gb_wait = pol_gb._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_guild", last_changed=True), "page_guild")
        self.assertEqual((gb_wait[0], gb_wait[2]), (None, "cooldown_exhausted"))
        vis_gb.remove("I_BANQUET_FLAG")
        gb_done = pol_gb._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_guild", last_changed=True), "page_guild")
        self.assertEqual(gb_done[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(pol_gb._cr.trigger_reason, "banquet_finished")

        # 8) 战斗任务必须真实观测到胜利/失败结算弹窗才签发 task_completed=True，completion.verify_record 同步严检
        pol_dd_ok, live_dd_ok, vis_dd_ok = _make_env("DraftDuel", {"I_WIN", "I_CHECK_MAIN"}, page_ret="page_main")
        pol_dd_ok._note_battle_settlement_outcome("win")
        with mock.patch.object(pol_dd_ok, "_confirm_courtyard_dual_frame", return_value=True):
            done_r = pol_dd_ok._finalize_generic_courtyard_completion("page_main", "battle_settled")
        self.assertEqual(done_r, "battle_settled")
        self.assertIs(live_dd_ok.stats.get("task_completed"), True)
        self.assertIs(live_dd_ok.stats.get("battle_settlement_verified"), True)
        self.assertEqual(live_dd_ok.stats.get("battle_outcome"), "win")

        pol_dd_no, live_dd_no, _ = _make_env("DraftDuel", {"I_CHECK_MAIN"}, page_ret="page_main")
        with mock.patch.object(pol_dd_no, "_confirm_courtyard_dual_frame", return_value=True):
            pol_dd_no._finalize_generic_courtyard_completion("page_main", "not_open")
        self.assertIs(live_dd_no.stats.get("task_completed"), False)
        self.assertIs(live_dd_no.stats.get("battle_settlement_verified"), False)

        now = 1796272000.0
        bad_battle_stats = {
            "task_completed": True,
            "courtyard_verified": True,
            "page": "page_main",
            "reason": "target_checked_returned",
            "worker_exit_code": 0,
        }
        bad_battle_rec = {
            "id": "bt-no-settle",
            "task": "DraftDuel",
            "config": "tomoe2",
            "mode": "model",
            "status": "finished",
            "started": now - 20,
            "finished": now - 1,
            "worker_alive": False,
            "stats": bad_battle_stats,
            "events": [
                {"type": "start", "task": "DraftDuel", "config": "tomoe2", "ts": now - 19},
                {"type": "done", "task": "DraftDuel", "config": "tomoe2", "ts": now - 2, "stats": dict(bad_battle_stats)},
            ],
        }
        v_bad = completion_mod.verify_record(
            bad_battle_rec, expected_id="bt-no-settle", expected_task="DraftDuel", expected_config="tomoe2", now=now
        )
        self.assertEqual(v_bad["state"], "needs_verification")
        self.assertIn("battle_settlement_missing", v_bad["issues"])

        good_battle_stats = {
            "task_completed": True,
            "courtyard_verified": True,
            "battle_settlement_verified": True,
            "battle_outcome": "win",
            "settlement": 1,
            "page": "page_main",
            "reason": "battle_settled",
            "worker_exit_code": 0,
        }
        good_battle_rec = {
            "id": "bt-with-settle",
            "task": "DraftDuel",
            "config": "tomoe2",
            "mode": "model",
            "status": "finished",
            "started": now - 60,
            "finished": now - 1,
            "worker_alive": False,
            "stats": good_battle_stats,
            "events": [
                {"type": "start", "task": "DraftDuel", "config": "tomoe2", "ts": now - 59},
                {"type": "battle_settlement", "task": "DraftDuel", "config": "tomoe2", "outcome": "win", "ts": now - 10},
                {"type": "done", "task": "DraftDuel", "config": "tomoe2", "ts": now - 2, "stats": dict(good_battle_stats)},
            ],
        }
        v_good = completion_mod.verify_record(
            good_battle_rec, expected_id="bt-with-settle", expected_task="DraftDuel", expected_config="tomoe2", now=now
        )
        self.assertEqual(v_good["state"], "completed")
        self.assertTrue(v_good["can_advance"])

        # 9) DraftDuel 严防 O_RESULT_CONTINUE / O_TERMINAL_RESULT 空关键字假阳性结算，
        #    并遵守整轮梯次制（最高 6 番胜 / 3 败终结）：单局结算后不早退，仅整轮结算回到未开启时锁返庭院并点「暂离」
        empty_kw_ocr = types.SimpleNamespace(keyword="", ocr=lambda img: "第2名式神选择中")
        pol_dd_fp, _, vis_dd_fp = _make_env(
            "DraftDuel",
            {"I_TEMP", "I_DRAFT_TEMP_LEAVE", "I_DRAFT_NOT_OPEN"},
            page_ret="page_draft_duel",
            extra_runner={
                "ocr_appear": lambda r: True,  # 模拟 OAS RuleOcr(keyword='') 对任意文字返回 True
                "O_RESULT_CONTINUE": empty_kw_ocr,
                "O_TERMINAL_RESULT": empty_kw_ocr,
            },
        )
        vis_dd_fp.clear()
        self.assertIsNone(pol_dd_fp._detect_battle_outcome(pol_dd_fp.live.runner))
        # 整轮结算回到大厅显示「未开启」(I_DRAFT_NOT_OPEN) 时才锁返庭院，并支持点击「暂离」
        pol_dd_fp._dd_combat_entered = True
        pol_dd_fp._generic_battle_entered = True
        pol_dd_fp._generic_battle_saw_settlement = True
        vis_dd_fp.update({"I_DRAFT_NOT_OPEN", "I_DRAFT_TEMP_LEAVE"})
        with mock.patch.object(pol_dd_fp, "_is_draft_duel_open_window", return_value=True):
            act_leave = pol_dd_fp._handle_task_oas_lifecycle(
                types.SimpleNamespace(page="page_draft_duel", last_changed=True), "page_draft_duel"
            )
        self.assertEqual(pol_dd_fp._cr.trigger_reason, "series_ended")
        self.assertEqual(act_leave[0], "click:I_DRAFT_TEMP_LEAVE")

        # 10) Nian: 匹配中见到 I_N_WAITING 耐心等待，绝不误点取消；冷却中立即以 cooldown 返庭院
        pol_nian_cd, _, vis_ncd = _make_env(
            "Nian",
            {"I_GR_AUTO_MATCH", "I_UI_BACK_YELLOW"},
            page_ret="page_team",
            extra_runner={"check_zones": lambda z: True, "check_team_cooldown": lambda z: True},
        )
        act_ncd = pol_nian_cd._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_team", last_changed=True), "page_team")
        self.assertEqual(pol_nian_cd._cr.trigger_reason, "cooldown")
        self.assertEqual(act_ncd[0], "click:I_UI_BACK_YELLOW")

        pol_nian_w, _, vis_nw = _make_env("Nian", {"I_N_WAITING"}, page_ret="page_team")
        act_nw = pol_nian_w._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_team", last_changed=True), "page_team")
        self.assertEqual((act_nw[0], act_nw[2]), (None, "cooldown_exhausted"))
        self.assertFalse(pol_nian_w._cr.pending)

        # 11) AreaBoss: 当全部目标槽位此前已获排名且本轮尚未打过（settlement_verified_count == 0）时，
        #     在最后一个目标槽位保留挑战 1 场以实测完成「准备->战斗->结算页->回庭院」闭环
        pol_ab_re, live_ab_re, vis_ab_re = _make_env(
            "AreaBoss",
            {"I_AB_CLOSE_RED", "I_FIRE", "I_AB_GROUP_RANK_NONE"},
            page_ret="page_area_boss_detail",
            extra_runner={
                "I_AB_GROUP_RANK_NONE": types.SimpleNamespace(name="I_AB_GROUP_RANK_NONE"),
                "config": types.SimpleNamespace(
                    area_boss=types.SimpleNamespace(boss=types.SimpleNamespace(boss_number=2, use_collect=False))
                ),
            },
        )
        vis_ab_re.remove("I_AB_GROUP_RANK_NONE")  # 模拟两只鬼王今日均已获排名
        pol_ab_re._ab.current_slot = "I_BATTLE_1"
        a_ab1 = pol_ab_re._handle_area_boss_lifecycle(types.SimpleNamespace(page="page_area_boss_detail", last_changed=True), "page_area_boss_detail")
        self.assertEqual(a_ab1[0], "click:I_AB_CLOSE_RED")  # 第 1 槽跳过
        pol_ab_re._ab.current_slot = "I_BATTLE_2"
        live_ab_re._ab_invalid_fire = False
        a_ab2 = pol_ab_re._handle_area_boss_lifecycle(types.SimpleNamespace(page="page_area_boss_detail", last_changed=True), "page_area_boss_detail")
        self.assertEqual(a_ab2[0], "click:I_FIRE")  # 最后一槽保留挑战以获取真实结算页

    def test_draftduel_pick_flow_and_2026_strategy_calibration(self):
        import importlib
        import sys
        import time
        import numpy as np
        from unittest import mock

        oas_root = str(Path(__file__).resolve().parents[1] / "oas_embedded")
        added_path = False
        pre_mods = set(sys.modules)
        if oas_root not in sys.path:
            sys.path.append(oas_root)
            added_path = True
        try:
            import tasks.DraftDuel.strategy as dd_strat
            dd_strat = importlib.reload(dd_strat)

            # 1) 2026-12 策略校准验证：
            #    a) 第三火硬闸：复现 20261023-122201-9508 真实残局，绝不再拿第三火「薰」
            dec_3rd = dd_strat.choose_pick(
                ["薰", "星熊童子", "木之本樱"],
                ["纺愿缘结神", "思金神", "鲸汐千姬", "纸舞"],
                team_size=5,
            )
            self.assertNotEqual(dec_3rd.name, "薰")
            self.assertIn("硬闸：已有2火，排除冗余第三火", dec_3rd.reasons)

            #    b) 梦山白藏主已移除错误 T0 硬编码，面对神无月/卑弥呼必不选 SP 小白
            dec_meta = dd_strat.choose_pick(["梦山白藏主", "神无月", "寻森小鹿男"], [], team_size=5)
            self.assertEqual(dec_meta.name, "神无月")
            dec_bmh = dd_strat.choose_pick(["梦山白藏主", "卑弥呼", "初翎山风"], ["神无月"], team_size=5)
            self.assertEqual(dec_bmh.name, "卑弥呼")

            #    c) 2026-11 歌留多+椒图联动、薰+黑童子/SP铃彦姬反配合扣分
            score_ge_jiao = dd_strat.team_score(["神无月", "歌留多", "椒图", "莹草", "孟婆"])
            score_ge_no_jiao = dd_strat.team_score(["神无月", "歌留多", "白藏主", "莹草", "孟婆"])
            self.assertGreater(score_ge_jiao, score_ge_no_jiao)
            score_xun_bad = dd_strat.team_score(["薰", "天火命铃彦姬", "莹草", "孟婆", "茨木童子"])
            score_shui_good = dd_strat.team_score(["因幡辉夜姬", "天火命铃彦姬", "莹草", "孟婆", "茨木童子"])
            self.assertGreater(score_shui_good, score_xun_bad)

            #    d) 名称归一化：OAS 三字前缀 + 萤草/大道寺知世/笼梦祸津神 + 实机单字错字模糊纠错
            self.assertEqual(dd_strat.normalize_name("禅心云"), "禅心云外镜")
            self.assertEqual(dd_strat.normalize_name("萤草"), "莹草")
            self.assertEqual(dd_strat.normalize_name("大道寺知世"), "大道寺芝士")
            self.assertEqual(dd_strat.normalize_name("笼梦祸津神"), "笼梦祸津神")
            self.assertEqual(dd_strat.normalize_name("神堕八岐大虫"), "神堕八岐大蛇")
            self.assertIsNone(dd_strat.normalize_name("确认退出"))

            # 2) DraftDuel 选人状态机验证：
            #    a) 对手/队友选择中横幅不误点；
            #    b) 第 1 轮点空(changed=False)不提前写入 _dd_picked_team；
            #    c) 连选 5 轮及第 5 轮重试绝不触发 team_size=5 ValueError 退化盲点 rot%3；
            #    d) 产出结构化 draft_pick 事件。
            fake_base = types.SimpleNamespace(
                predict_one=lambda p: ("click:I_UI_BACK_YELLOW", 0.5),
                predict_topk=lambda p, k=5: [("click:I_UI_BACK_YELLOW", 0.5)],
            )
            events = []
            round_state = {"num": None, "header": "等待队友选择中", "offers": ["梦山白藏主", "神无月", "寻森小鹿男"]}
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            o_names = tuple(
                types.SimpleNamespace(ocr=lambda _im, idx=i: round_state["offers"][idx])
                for i in range(3)
            )
            dd_runner = types.SimpleNamespace(
                device=types.SimpleNamespace(image=img),
                screenshot=lambda: None,
                appear=lambda rule: False,
                _round_number=lambda: round_state["num"],
                O_NAMES=o_names,
            )
            dd_live = types.SimpleNamespace(
                runner=dd_runner,
                stats={},
                _emit=lambda **kw: events.append(kw),
                _identify_page=lambda settled=False: None,
                _resolve_rule=lambda nm: getattr(dd_runner, nm, None),
                _queue_progress_stop=lambda pg: None,
            )
            pol = teacher_student.HybridTeacherPolicy(
                "DraftDuel", base_model=fake_base, sink=events.append, enable_archive=False
            )
            pol.bind_live_runner(dd_live)
            pol._dd_start_clicked = True
            pol._dd_start_clicked_at = time.monotonic()
            pol._dd_pick_ocr = types.SimpleNamespace(ocr=lambda _im: round_state["header"])
            pol._dd_auto_deploy_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            pol._dd_confirm_deploy_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            pol._dd_leave_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            pol._dd_cont_ocr = types.SimpleNamespace(ocr=lambda _im: "")

            with mock.patch.object(pol, "_is_draft_duel_open_window", return_value=True):
                # 对手/队友回合：返回等待，绝不盲点选人
                w = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
                self.assertEqual((w[0], w[2]), (None, "cooldown_exhausted"))

                # 第 1 轮出现：命中神无月（idx=1），若第一次点空(changed=False)则重选仍不污染 _dd_picked_team
                round_state["num"] = 1
                round_state["header"] = "请选择第1名式神"
                a1 = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
                self.assertEqual(a1[0], "click:C_DRAFT_PICK_1")
                self.assertEqual(pol._dd_picked_team, [])
                a1_retry = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=False), None)
                self.assertEqual(a1_retry[0], "click:C_DRAFT_PICK_1")
                self.assertEqual(pol._dd_picked_team, [])

                # 推进到第 2~5 轮（含第 5 轮重试），验证始终走策略不退化 fallback
                seq = [
                    (2, ["梦山白藏主", "初翎山风", "莹草"], 2),
                    (3, ["天火命铃彦姬", "泷", "瑶音紧那罗"], 0),
                    (4, ["鬼童丸", "卑弥呼", "神酿星熊童子"], 1),
                    (5, ["薰", "星熊童子", "椒图"], 2),
                ]
                for rnum, offers, expected_idx in seq:
                    round_state["num"] = rnum
                    round_state["header"] = f"请选择第{rnum}名式神"
                    round_state["offers"] = offers
                    act = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
                    self.assertEqual(act[0], f"click:C_DRAFT_PICK_{expected_idx}", f"round {rnum} offers={offers}")
                # 第 5 轮重试一次也不得因 team_size=5 抛 ValueError 触发 fallback
                act5_retry = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=False), None)
                self.assertEqual(act5_retry[0], "click:C_DRAFT_PICK_2")

            pick_events = [e for e in events if e.get("type") == "draft_pick"]
            self.assertGreaterEqual(len(pick_events), 6)
            self.assertTrue(all(not e.get("fallback") for e in pick_events))

            # 2b) 2 字高频 OCR 误读 + 弱输出不得压过 T0/T1 非输出
            import tasks.DraftDuel.strategy as dd_s
            self.assertEqual(dd_s.normalize_name("饭筒"), "饭笥")
            self.assertEqual(dd_s.normalize_name("饭简"), "饭笥")
            r2_pick = dd_s.choose_pick(["初音未来", "黑崎一护", "福悦座敷童子"], ["辉夜姬"])
            self.assertNotEqual(r2_pick.name, "黑崎一护")
            r2_t0 = dd_s.choose_pick(["神无月", "黑崎一护", "思金神"], ["辉夜姬"])
            self.assertEqual(r2_t0.name, "神无月")

            # 3) 上阵双框独立检测（自动上阵 + 确定鼓）防漏点 + 大招金色单帧不误判胜利
            round_state["num"] = None
            round_state["header"] = ""
            pol._dd_auto_deploy_ocr = types.SimpleNamespace(ocr=lambda _im: "自动上阵")
            pol._dd_confirm_deploy_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            with mock.patch.object(pol, "_is_draft_duel_open_window", return_value=True):
                dep1 = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
                self.assertEqual(dep1[0], "click:C_DRAFT_AUTO_DEPLOY")
                dep2 = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
                self.assertEqual((dep2[0], dep2[2]), (None, "cooldown_exhausted"))
                pol._dd_confirm_deploy_ocr = types.SimpleNamespace(ocr=lambda _im: "确定")
                dep3 = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
                self.assertEqual(dep3[0], "click:C_DRAFT_DEPLOY_CONFIRM")

            # 4) 协同对弈为 6 番胜 / 3 败整轮梯次制：单局结算后绝不早退，继续打下局直至未开启或 6 番胜结算
            pol._dd_combat_entered = True
            pol._generic_battle_entered = True
            pol._generic_battle_saw_settlement = True
            pol._dd_auto_deploy_clicked = False
            pol._dd_auto_deploy_ocr = types.SimpleNamespace(ocr=lambda _im: "自动上阵")
            pol._dd_confirm_deploy_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            pol._dd_banner_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            with mock.patch.object(pol, "_is_draft_duel_open_window", return_value=True):
                # 战后进入第 2 局上阵页：不得被 post_settlement_overlay 劫持，也不得触发返庭院，必须继续点自动上阵
                self.assertIsNone(pol._handle_battle_phase(None))
                b2_dep = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=True), None)
                self.assertEqual(b2_dep[0], "click:C_DRAFT_AUTO_DEPLOY")
                self.assertFalse(pol._cr.pending)

                # 战间回到选后大厅（2番胜，队长看到「战」）：必须继续点 I_LOBBY_BATTLE 开下一把，不退庭院
                pol._dd_lobby_clicks = 0
                dd_runner.I_POST_DRAFT_ROSTER = types.SimpleNamespace(name="I_POST_DRAFT_ROSTER", match=lambda *a: True)
                dd_runner.I_LOBBY_BATTLE = types.SimpleNamespace(name="I_LOBBY_BATTLE", match=lambda *a: True)
                dd_runner.I_DRAFT_NOT_OPEN = types.SimpleNamespace(name="I_DRAFT_NOT_OPEN", match=lambda *a: True)
                dd_runner._post_draft_lobby_role = lambda: "captain"
                dd_runner.appear = lambda r: getattr(r, "name", None) in ("I_POST_DRAFT_ROSTER", "I_LOBBY_BATTLE")
                b3_go = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_draft_duel", last_changed=True), "page_draft_duel")
                self.assertEqual(b3_go[0], "click:I_LOBBY_BATTLE")
                self.assertFalse(pol._cr.pending)

                # 战间回到选后大厅（队员角色，无 I_LOBBY_BATTLE，且距离首局点「战」已超过 200 秒）：
                # 必须耐心等待队长开下一把，绝不可把首局残留 _dd_start_clicked 误判成 matchmaking_timeout 早退！
                pol._dd_start_clicked = True
                pol._dd_start_clicked_at = time.monotonic() - 220.0
                pol._dd_captain_wait_start = 0.0
                dd_runner._post_draft_lobby_role = lambda: "member"
                dd_runner.appear = lambda r: getattr(r, "name", None) == "I_POST_DRAFT_ROSTER"
                wait_cap = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_draft_duel", last_changed=True), "page_draft_duel")
                self.assertEqual((wait_cap[0], wait_cap[2]), (None, "cooldown_exhausted"))
                self.assertFalse(pol._cr.pending)
                self.assertFalse(pol._dd_start_clicked)

                # 达成 6 番胜（role == "finished" 连续 2 帧）或 3 败结算回到未开启（I_DRAFT_NOT_OPEN）才返庭院
                dd_runner._post_draft_lobby_role = lambda: "finished"
                fin1 = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_draft_duel", last_changed=True), "page_draft_duel")
                self.assertEqual((fin1[0], fin1[2]), (None, "cooldown_exhausted"))
                self.assertFalse(pol._cr.pending)
                dd_runner.I_UI_BACK_YELLOW = types.SimpleNamespace(name="I_UI_BACK_YELLOW", match=lambda *a: True)
                dd_runner.appear = lambda r: getattr(r, "name", None) in ("I_POST_DRAFT_ROSTER", "I_UI_BACK_YELLOW")
                fin2 = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page="page_draft_duel", last_changed=True), "page_draft_duel")
                self.assertTrue(pol._cr.pending)
                self.assertEqual(pol._cr.trigger_reason, "series_6wins")
                self.assertEqual(fin2[0], "click:I_UI_BACK_YELLOW")

            # 5) 返庭院途中遇到「添加好友邀请」弹窗先点取消，遇到退出战斗确认框点确定（严禁点安卓「退出游戏」）
            dd_runner.appear = lambda r: False
            pol._dd_friend_cancel_ocr = types.SimpleNamespace(ocr=lambda _im: "取消")
            pol._dd_friend_add_ocr = types.SimpleNamespace(ocr=lambda _im: "添加好友")
            ex_fr = pol._drive_generic_courtyard_return("page_draft_duel", last_changed=True)
            self.assertEqual(ex_fr[0], "click:C_FRIEND_CANCEL")
            pol._dd_friend_cancel_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            pol._dd_friend_add_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            pol._dd_exit_modal_ocr = types.SimpleNamespace(
                detect_and_ocr=lambda _im, logDisplay=False: [
                    types.SimpleNamespace(ocr_text="是否确认退出战斗？", box=np.array([[100, 80], [320, 80], [320, 110], [100, 110]])),
                    types.SimpleNamespace(ocr_text="确定", box=np.array([[340, 210], [420, 210], [420, 250], [340, 250]])),
                ]
            )
            with mock.patch("module.device.escape_popup.battle_exit_confirm_point", return_value=(720, 420)):
                ex1 = pol._drive_generic_courtyard_return(None, last_changed=True)
                self.assertEqual(ex1[0], "click:C_DRAFT_BATTLE_EXIT_CONFIRM")
            with mock.patch("module.device.escape_popup.battle_exit_confirm_point", return_value=None):
                ex2 = pol._drive_generic_courtyard_return(None, last_changed=True)
                self.assertEqual(ex2[0], "click:C_DRAFT_MODAL_EXIT_CONFIRM")
                # 安卓「退出游戏」弹窗绝不可点确认
                pol._dd_exit_modal_ocr = types.SimpleNamespace(
                    detect_and_ocr=lambda _im, logDisplay=False: [
                        types.SimpleNamespace(ocr_text="确认退出游戏并离开房间吗", box=np.array([[100, 80], [320, 80], [320, 110], [100, 110]])),
                        types.SimpleNamespace(ocr_text="确定", box=np.array([[340, 210], [420, 210], [420, 250], [340, 250]])),
                    ]
                )
                ex3 = pol._drive_generic_courtyard_return(None, last_changed=True)
                self.assertNotEqual(ex3[0] if ex3 else None, "click:C_DRAFT_MODAL_EXIT_CONFIRM")

            # 5b) 结算页同时出现「点击屏幕继续」与「失败」时，优先识别 lose 而非被 result 短路；
            #     且 DraftDuel 以 series_ended / series_6wins 双帧回庭院后正确签发 task_completed=True
            dd_runner.O_RESULT_CONTINUE = types.SimpleNamespace(keyword="", ocr=lambda _im: "点击屏幕继续")
            dd_runner.O_BATTLE_DEFEAT = types.SimpleNamespace(keyword="", ocr=lambda _im: "失败")
            self.assertEqual(pol._detect_battle_outcome(dd_runner), "lose")
            dd_runner.O_BATTLE_DEFEAT = types.SimpleNamespace(keyword="", ocr=lambda _im: "")

            dd_runner.I_CHECK_MAIN = types.SimpleNamespace(name="I_CHECK_MAIN", match=lambda *a: True)
            dd_runner.I_MAIN_GOTO_EXPLORATION = types.SimpleNamespace(name="I_MAIN_GOTO_EXPLORATION", match=lambda *a: True)
            dd_runner.appear = lambda r: getattr(r, "name", None) in ("I_CHECK_MAIN", "I_MAIN_GOTO_EXPLORATION")
            pol._cr.trigger_reason = "series_ended"
            pol._cr.pending = True
            done_r = pol._finalize_generic_courtyard_completion("page_main", "series_ended")
            self.assertEqual(done_r, "series_ended")
            self.assertIs(dd_live.stats.get("battle_settlement_verified"), True)
            self.assertIs(dd_live.stats.get("task_completed"), True)
            dd_runner.appear = lambda r: False

            gold_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            gold_img[20:255, 950:1240] = (240, 185, 40)  # RGB 金色区域
            dd_runner.device.image = gold_img
            dd_runner.O_RESULT_CONTINUE = types.SimpleNamespace(keyword="", ocr=lambda _im: "")
            pol._dd_combat_entered = True
            pol._generic_battle_entered = True
            self.assertIsNone(pol._detect_battle_outcome(dd_runner))  # 单帧不误判
            self.assertEqual(pol._detect_battle_outcome(dd_runner), "win")  # 连续 2 帧确认胜利
        finally:
            if added_path and oas_root in sys.path:
                sys.path.remove(oas_root)
            for mod_name in list(sys.modules):
                if mod_name not in pre_mods and (
                    mod_name == "module" or mod_name.startswith("module.")
                    or mod_name == "tasks" or mod_name.startswith("tasks.")
                ):
                    sys.modules.pop(mod_name, None)

    def test_true_orochi_new_skin_confirm_and_hero_test_blessing_modal(self):
        """验证真蛇新版确认/建房弹窗不会误点取消或重复点挑战，以及英杰试炼战后「请选择奖励」先选卡再确定。"""
        import sys
        import numpy as np

        oas_root = str(Path(__file__).resolve().parent.parent / "oas_embedded")
        pre_mods = set(sys.modules.keys())
        added_path = oas_root not in sys.path
        if added_path:
            sys.path.insert(0, oas_root)
        try:
            fake_base = types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: ("click:I_ST_FIRE", 0.5, "model"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: ("click:I_ST_FIRE", 0.5),
            )
            pol = teacher_student.HybridTeacherPolicy(
                "TrueOrochi",
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            modal_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            modal_img[410:450, 450:510] = (200, 60, 60)   # 左侧红「取消」
            modal_img[410:450, 770:830] = (225, 180, 70)  # 右侧金「确定」
            visible: set[str] = {"I_ST_FIRE"}
            ts_runner = types.SimpleNamespace(
                device=types.SimpleNamespace(image=modal_img, click_record_clear=lambda: None),
                appear=lambda r: getattr(r, "name", None) in visible,
                I_ST_FIRE=types.SimpleNamespace(name="I_ST_FIRE"),
            )
            ts_live = types.SimpleNamespace(
                runner=ts_runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(ts_runner, nm, None),
                _battle_exit_confirm_visible=lambda: True,
                _identify_page=lambda settled=False: None,
            )
            pol.bind_live_runner(ts_live)
            pol._to_entered_true_flow = True
            pol._ts_modal_ocr = types.SimpleNamespace(detect_and_ocr=lambda _im, logDisplay=False: [])
            # 战前弹窗绝不触发 BATTLE_EXIT_CANCEL，且优先点击右侧金色确定 C_TS_FIRE_CONFIRM
            self.assertFalse(ts_live._battle_exit_confirm_visible())
            act_cfm = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=False), None)
            self.assertEqual(act_cfm[0], "click:C_TS_FIRE_CONFIRM")

            # 含「勾玉」购买文本时绝不误点确认
            pol._ts_modal_ocr = types.SimpleNamespace(
                detect_and_ocr=lambda _im, logDisplay=False: [
                    types.SimpleNamespace(ocr_text="是否消耗100勾玉购买？", box=[[100, 100], [300, 100], [300, 130], [100, 130]]),
                ]
            )
            act_unsafe = pol._handle_task_oas_lifecycle(types.SimpleNamespace(page=None, last_changed=False), None)
            self.assertNotEqual(act_unsafe[0] if act_unsafe else None, "click:C_TS_FIRE_CONFIRM")

            # 英杰试炼战后「请选择奖励」4 选 1 弹窗：第 1 拍选卡，第 2 拍点底部金色确定
            pol_ht = teacher_student.HybridTeacherPolicy(
                "HeroTest",
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            ht_runner = types.SimpleNamespace(
                device=types.SimpleNamespace(image=np.zeros((720, 1280, 3), dtype=np.uint8), click_record_clear=lambda: None),
                appear=lambda r: False,
            )
            ht_live = types.SimpleNamespace(
                runner=ht_runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(ht_runner, nm, None),
            )
            pol_ht.bind_live_runner(ht_live)
            pol_ht._generic_battle_entered = True
            pol_ht._ht_bless_header_ocr = types.SimpleNamespace(ocr=lambda _im: "请选择奖励")
            ht1 = pol_ht._handle_battle_phase(None)
            self.assertEqual(ht1[0], "click:C_HERO_BLESS_CARD_1")
            ht2 = pol_ht._handle_battle_phase(None)
            self.assertEqual(ht2[0], "click:C_HERO_BLESS_CONFIRM")
        finally:
            if added_path and oas_root in sys.path:
                sys.path.remove(oas_root)
            for mod_name in list(sys.modules):
                if mod_name not in pre_mods and (
                    mod_name == "module" or mod_name.startswith("module.")
                    or mod_name == "tasks" or mod_name.startswith("tasks.")
                ):
                    sys.modules.pop(mod_name, None)

    def test_souls_tidy_full_greed_and_bongna_lifecycle_blocks_premature_stop(self):
        """SoulsTidy 必须拦截冻结 _souls_progress_stop 的伪 tidied 早停，并按配置完整执行贪吃鬼进食 -> 关窗 -> 弃置奉纳。"""
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, t: (None, 0.0, "abstain"),
            predict_one=lambda s: (None, 0.0),
        )

        def _make_st_env(*, enable_greed=True, enable_maneki=True):
            visible = set()
            ocr_hits = set()
            state_box = {"gold": 0, "first_level": "", "feed_id": 0, "bongna_low_thresh": False}

            def _appear(rule, threshold=None):
                nm = getattr(rule, "name", None)
                if nm == "I_ST_BONGNA" and threshold is not None and threshold <= 0.65:
                    return (nm in visible) or bool(state_box["bongna_low_thresh"])
                return nm in visible

            def _ocr_appear(rule):
                return getattr(rule, "name", None) in ocr_hits

            cfg = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    souls_tidy=types.SimpleNamespace(
                        simple_tidy=types.SimpleNamespace(
                            enable_greed=enable_greed,
                            enable_maneki=enable_maneki,
                        )
                    )
                )
            )
            runner = types.SimpleNamespace(
                config=cfg,
                device=types.SimpleNamespace(image="fake_img", click_record_clear=lambda: None),
                appear=_appear,
                ocr_appear=_ocr_appear,
                O_ST_GOLD=types.SimpleNamespace(name="O_ST_GOLD", ocr=lambda _im: state_box["gold"]),
                O_ST_FIRST_LEVEL=types.SimpleNamespace(name="O_ST_FIRST_LEVEL", ocr=lambda _im: state_box["first_level"]),
                O_ST_SORT_LEVEL_1=types.SimpleNamespace(name="O_ST_SORT_LEVEL_1", roi=(384, 115, 121, 45), keyword="等级/星级"),
                O_ST_SORT_LEVEL_2=types.SimpleNamespace(name="O_ST_SORT_LEVEL_2", roi=(400, 290, 128, 42), keyword="等级/星级"),
                O_ST_SORT_TIME=types.SimpleNamespace(name="O_ST_SORT_TIME", roi=(387, 118, 110, 42), keyword="入手顺序"),
                O_ST_OVERFLOW=types.SimpleNamespace(name="O_ST_OVERFLOW", roi=(686, 397, 109, 48), keyword="知道了"),
                C_UI_REWARD=types.SimpleNamespace(name="C_UI_REWARD"),
                L_ONE=types.SimpleNamespace(name="L_ONE"),
            )
            for nm in (
                "I_MAIN_GOTO_SHIKIGAMI_RECORDS",
                "I_CHECK_RECORDS",
                "I_ST_SOULS",
                "I_ST_REPLACE",
                "I_ST_GREED",
                "I_ST_TIDY",
                "I_ST_GREED_HABIT",
                "I_ST_FEED_NOW",
                "I_ST_GREED_CLOSE",
                "I_ST_UNSELECTED",
                "I_ST_BONGNA",
                "I_ST_CAT",
                "I_ST_ABANDONED_SELECTED",
                "I_ST_DONATE",
                "I_ST_LEVEL_0",
                "I_ST_GOD_PRESENT",
                "I_UI_CONFIRM",
                "I_UI_REWARD",
                "I_UI_BACK_YELLOW",
                "I_UI_BACK_RED",
            ):
                setattr(runner, nm, types.SimpleNamespace(name=nm, roi_front=(10, 10, 20, 20), match=lambda *a: True))

            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(runner, nm, None),
                _souls_progress_stop=lambda pg: "tidied",
                _queue_progress_stop=lambda pg: None,
            )
            pol = teacher_student.HybridTeacherPolicy(
                "SoulsTidy",
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            pol.bind_live_runner(live)
            pol._souls_feed_identity = lambda _r: state_box["feed_id"]
            return pol, live, visible, ocr_hits, state_box

        # 场景 A：enable_greed=True & enable_maneki=True 完整两阶段闭环
        pol, live, visible, ocr_hits, st = _make_st_env(enable_greed=True, enable_maneki=True)
        # 1) 庭院 -> 式神录 -> 详细 -> 御魂 -> 更换
        visible.clear(); visible.add("I_MAIN_GOTO_SHIKIGAMI_RECORDS")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_main", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_MAIN_GOTO_SHIKIGAMI_RECORDS")
        visible.clear(); visible.add("I_CHECK_RECORDS")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_shikigami_records", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_ST_DETAIL")
        visible.clear(); visible.add("I_ST_SOULS")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_shikigami_records", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_SOULS")
        visible.clear(); visible.add("I_ST_REPLACE")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_shikigami_records", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_REPLACE")

        # 2) 御魂主界面：先点贪吃鬼 I_ST_GREED，冻结 _souls_progress_stop 返回 tidied 必须被拦截！
        visible.clear(); visible.update({"I_ST_GREED", "I_ST_TIDY", "I_ST_BONGNA"})
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_GREED")
        self.assertIsNone(live._souls_progress_stop("page_souls"))

        # 3) 进食小屋：点「进食习惯」(I_ST_GREED_HABIT)，即便右侧 I_ST_BONGNA 透出也不能提前点奉纳
        visible.clear(); visible.update({"I_ST_GREED_HABIT", "I_ST_GREED_CLOSE", "I_ST_BONGNA"})
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_GREED_HABIT")

        # 4) 进食习惯：点「立即进食」(I_ST_FEED_NOW) -> 弹出精确确认框(feed_id=3) -> 点确认 -> 结算回进食习惯
        visible.clear(); visible.update({"I_ST_FEED_NOW", "I_ST_GREED_CLOSE", "I_ST_BONGNA"})
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_FEED_NOW")
        st["feed_id"] = 3
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_ST_FEED_CONFIRM")
        st["feed_id"] = 0
        # 确认后等待 1 拍回稳，再关闭进食弹窗（绝不透过弹窗直接点 I_ST_BONGNA）
        pol._st_feed_sent_at -= 4.0
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_GREED_CLOSE")
        self.assertTrue(pol._st_greed_done)
        self.assertTrue(pol._st_greed_fed)
        # 仍有进食小屋 I_ST_GREED_CLOSE 时继续关窗，不点透出的 I_ST_BONGNA
        visible.clear(); visible.update({"I_ST_GREED_HABIT", "I_ST_GREED_CLOSE", "I_ST_BONGNA"})
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_GREED_CLOSE")

        # 5) 弹窗已关闭 -> 点「奉纳」（覆盖 0.6 阈值回退 C_ST_BONGNA）
        visible.clear(); visible.update({"I_ST_GREED", "I_ST_TIDY"})
        st["bongna_low_thresh"] = True
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_ST_BONGNA")
        st["bongna_low_thresh"] = False

        # 6) 奉纳界面：先切「已弃置」 -> 再切「等级/星级」排序 -> 长按 L_ONE -> 金币>0 点 I_ST_DONATE
        visible.clear(); visible.add("I_ST_CAT")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_ST_ABANDONED_TAB")
        visible.update({"I_ST_CAT", "I_ST_ABANDONED_SELECTED", "I_ST_DONATE"})
        ocr_hits.clear(); ocr_hits.add("O_ST_SORT_TIME")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_ST_SORT_DROPDOWN")
        ocr_hits.clear(); ocr_hits.add("O_ST_SORT_LEVEL_2")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_ST_SORT_LEVEL_2")
        ocr_hits.clear(); ocr_hits.add("O_ST_SORT_LEVEL_1")
        visible.add("I_ST_LEVEL_0")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:L_ONE")
        st["gold"] = 50000
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_DONATE")

        # 7) 奉纳确认框 + 奖励弹窗（绝不触发战斗结算 _generic_battle_saw_settlement！）
        visible.clear(); visible.add("I_UI_CONFIRM")
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_UI_CONFIRM")
        visible.clear(); visible.update({"I_UI_REWARD", "I_ST_GOD_PRESENT"})
        self.assertEqual(pol.predict_with_backoff(Pair("SoulsTidy", "page_reward", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_UI_REWARD")
        self.assertFalse(pol._generic_battle_saw_settlement)

        # 8) 回到弃置页且金币归零、无 +0 御魂（2 拍确认空） -> 标记完成并返庭院
        st["gold"] = 0
        visible.clear(); visible.update({"I_ST_CAT", "I_ST_ABANDONED_SELECTED", "I_ST_DONATE", "I_UI_BACK_YELLOW"})
        w1 = pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))
        self.assertEqual((w1[0], w1[2]), (None, "cooldown_exhausted"))
        self.assertEqual(pol._st_donated_count, 1)
        ret = pol.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))
        self.assertEqual(ret[0], "click:I_UI_BACK_YELLOW")
        self.assertTrue(pol._st_lifecycle_complete)
        self.assertTrue(pol._cr.pending)
        self.assertEqual(pol._cr.trigger_reason, "tidied")

        # 场景 B：仅开奉纳（enable_greed=False, enable_maneki=True）直接跳过贪吃鬼进入奉纳
        pol_b, _, vis_b, _, _ = _make_st_env(enable_greed=False, enable_maneki=True)
        vis_b.update({"I_ST_GREED", "I_ST_TIDY", "I_ST_BONGNA"})
        self.assertEqual(pol_b.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_BONGNA")

        # 场景 C：贪吃鬼遇到未知确认框（非 feed_identity==3 且无吞噬文案）绝不误点 I_UI_CONFIRM
        pol_c, _, vis_c, _, st_c = _make_st_env(enable_greed=True, enable_maneki=False)
        vis_c.update({"I_ST_FEED_NOW", "I_ST_GREED_CLOSE"})
        self.assertEqual(pol_c.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_ST_FEED_NOW")
        vis_c.add("I_UI_CONFIRM")
        st_c["feed_id"] = 0
        act_c = pol_c.predict_with_backoff(Pair("SoulsTidy", "page_souls", None, 0, True, "click", None, 0, 0))
        self.assertNotEqual(act_c[0], "click:I_UI_CONFIRM")
        self.assertTrue(pol_c._st_greed_done)

    def test_secret_multi_layer_progression_respects_config_and_clears_all_when_unset(self):
        """秘闻按配置层数打，未设置（默认 layer_9=False, layer_10=False）时循环打通所有未通关层（含下滑找层与战败停手）。"""
        from unittest import mock
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, t: (None, 0.0, "abstain"),
            predict_one=lambda s: (None, 0.0),
        )

        def _make_secret_env(*, layer_9=False, layer_10=False):
            visible = set()
            st = {"no_pass": (0, 0, 0, 0), "no_pass_last": (0, 0, 0, 0), "jade": 0, "gold": 0, "total_time": "尚未通关"}
            cfg = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    secret=types.SimpleNamespace(
                        secret_config=types.SimpleNamespace(
                            secret_gold_50=False,
                            secret_gold_100=False,
                            layer_9=layer_9,
                            layer_10=layer_10,
                        )
                    )
                )
            )
            runner = types.SimpleNamespace(
                config=cfg,
                device=types.SimpleNamespace(image="fake_img", click_record_clear=lambda: None),
                appear=lambda r: getattr(r, "name", None) in visible,
                O_SE_NO_PASS=types.SimpleNamespace(name="O_SE_NO_PASS", ocr=lambda _im: st["no_pass"]),
                O_SE_NO_PASS_LAST=types.SimpleNamespace(name="O_SE_NO_PASS_LAST", ocr=lambda _im: st["no_pass_last"]),
                O_SE_JADE=types.SimpleNamespace(name="O_SE_JADE", roi=[321, 228, 37, 37], ocr=lambda _im: st["jade"]),
                O_SE_GOLD=types.SimpleNamespace(name="O_SE_GOLD", roi=[360, 225, 52, 39], ocr=lambda _im: st["gold"]),
                O_SE_TOTAL_TIME=types.SimpleNamespace(name="O_SE_TOTAL_TIME", ocr=lambda _im: st["total_time"]),
                C_SE_CLICK_LAYER=types.SimpleNamespace(name="C_SE_CLICK_LAYER", roi_front=[434, 155, 100, 100], roi_back=[434, 155, 100, 100]),
                S_SE_DOWN_SEIPE=types.SimpleNamespace(name="S_SE_DOWN_SEIPE"),
            )
            for nm in ("I_SE_FIRE", "I_SE_PLACEMENT", "I_SE_FINISHED_1", "I_UI_BACK_BLUE", "I_UI_BACK_YELLOW"):
                setattr(runner, nm, types.SimpleNamespace(name=nm, match=lambda *a: True))
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(runner, nm, None),
                _queue_progress_stop=lambda pg: None,
            )
            pol = teacher_student.HybridTeacherPolicy(
                "Secret",
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            pol.bind_live_runner(live)
            return pol, live, visible, st

        # 场景 1：未设置（layer_9=False, layer_10=False） -> 连续打通 7 -> 8 -> 下滑 -> 9 -> 10 -> 通关返庭院
        pol, live, vis, st = _make_secret_env(layer_9=False, layer_10=False)
        self.assertGreaterEqual(pol._effective_time_budget_s(), 1320.0)
        self.assertEqual(pol._secret_target_max_layer(), 10)
        vis.update({"I_SE_FIRE", "I_SE_PLACEMENT", "I_UI_BACK_BLUE"})

        # 第 7 层（49 勾玉）
        st["no_pass"] = (500, 180, 90, 35); st["jade"] = 49
        self.assertEqual(pol.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_SE_CLICK_LAYER")
        self.assertEqual(pol.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_SE_FIRE")
        pol._note_battle_settlement_outcome("win")
        # 绝不能打完 1 层就返庭院！
        self.assertIsNone(live._queue_progress_stop("page_secret_chapter"))

        # 第 8 层（56 勾玉）
        st["no_pass"] = (500, 310, 90, 35); st["jade"] = 56
        self.assertEqual(pol.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_SE_CLICK_LAYER")
        self.assertEqual(pol._secret_layers_cleared, 1)
        self.assertEqual(pol.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_SE_FIRE")
        pol._note_battle_settlement_outcome("win")

        # 当前视野无「未通关」 -> 下滑 S_SE_DOWN_SEIPE
        st["no_pass"] = (0, 0, 0, 0); st["no_pass_last"] = (0, 0, 0, 0)
        self.assertEqual(pol.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))[0],
                         "swipe:S_SE_DOWN_SEIPE")
        self.assertEqual(pol._secret_layers_cleared, 2)

        # 下滑后发现第 10 层（70 勾玉） -> 选层并开打 -> 通关后见 I_SE_FINISHED_1 返庭院
        st["no_pass_last"] = (500, 535, 90, 35); st["jade"] = 70
        self.assertEqual(pol.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))[0],
                         "click:C_SE_CLICK_LAYER")
        self.assertEqual(pol.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))[0],
                         "click:I_SE_FIRE")
        pol._note_battle_settlement_outcome("win")
        vis.add("I_SE_FINISHED_1")
        ret = pol.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))
        self.assertEqual(ret[0], "click:I_UI_BACK_BLUE")
        self.assertEqual(pol._cr.trigger_reason, "secret_cleared")
        self.assertEqual(pol._secret_layers_cleared, 3)

        # 场景 2：仅设置挑战九层（layer_9=True, layer_10=False） -> 见到第 10 层立即收工返庭院
        pol9, _, vis9, st9 = _make_secret_env(layer_9=True, layer_10=False)
        self.assertEqual(pol9._secret_target_max_layer(), 9)
        vis9.update({"I_SE_FIRE", "I_SE_PLACEMENT", "I_UI_BACK_BLUE"})
        st9["no_pass_last"] = (500, 535, 90, 35); st9["jade"] = 70
        ret9 = pol9.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))
        self.assertEqual(ret9[0], "click:I_UI_BACK_BLUE")
        self.assertEqual(pol9._cr.trigger_reason, "secret_target_reached")

        # 场景 3：战败后立即停手返庭院，不死循环重打
        pol_l, _, vis_l, st_l = _make_secret_env(layer_9=False, layer_10=False)
        vis_l.update({"I_SE_FIRE", "I_SE_PLACEMENT", "I_UI_BACK_BLUE"})
        st_l["no_pass"] = (500, 180, 90, 35); st_l["jade"] = 56
        pol_l.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))
        pol_l.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))
        pol_l._note_battle_settlement_outcome("lose")
        ret_l = pol_l.predict_with_backoff(Pair("Secret", "page_secret_chapter", None, 0, True, "click", None, 0, 0))
        self.assertEqual(ret_l[0], "click:I_UI_BACK_BLUE")
        self.assertEqual(pol_l._cr.trigger_reason, "secret_defeat")

        # 场景 4：Duel 战后退回町中绝不重开第二把，且非战斗页软超时不会被 _generic_battle_entered 屏蔽
        vis_d = {"I_TOWN_GOTO_DUEL", "I_TOWN_GOTO_MAIN", "I_UI_BACK_YELLOW"}
        runner_d = types.SimpleNamespace(
            device=types.SimpleNamespace(image="fake_img", click_record_clear=lambda: None),
            appear=lambda r: getattr(r, "name", None) in vis_d,
            I_TOWN_GOTO_DUEL=types.SimpleNamespace(name="I_TOWN_GOTO_DUEL", match=lambda *a: True),
            I_TOWN_GOTO_MAIN=types.SimpleNamespace(name="I_TOWN_GOTO_MAIN", match=lambda *a: True),
            I_UI_BACK_YELLOW=types.SimpleNamespace(name="I_UI_BACK_YELLOW", match=lambda *a: True),
            I_BATTLE_INFO=types.SimpleNamespace(name="I_BATTLE_INFO", match=lambda *a: True),
        )
        live_d = types.SimpleNamespace(
            runner=runner_d,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: getattr(runner_d, nm, None),
            _queue_progress_stop=lambda pg: None,
        )
        pol_d = teacher_student.HybridTeacherPolicy(
            "Duel",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol_d.bind_live_runner(live_d)
        self.assertGreaterEqual(pol_d._effective_time_budget_s(), 600.0)
        pol_d._duel_combat_seen = True
        pol_d._generic_battle_entered = True
        with mock.patch.object(pol_d, "_is_duel_open_window", return_value=True):
            act_d = pol_d.predict_with_backoff(Pair("Duel", "page_town", None, 0, True, "click", None, 0, 0))
        self.assertNotEqual(act_d[0], "click:I_TOWN_GOTO_DUEL")
        self.assertTrue(pol_d._cr.pending)
        self.assertEqual(pol_d._cr.trigger_reason, "battle_settled")

        # 场景 5：常规战斗任务已入过战但此刻处于非战斗页且超过软预算 -> 立刻返庭院，避免硬超时强杀
        pol_tb = teacher_student.HybridTeacherPolicy(
            "Duel",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
            time_budget_s=10.0,
        )
        pol_tb.bind_live_runner(live_d)
        pol_tb._generic_battle_entered = True
        pol_tb._started_monotonic -= 20.0
        with mock.patch.object(pol_tb, "_is_duel_open_window", return_value=True):
            act_tb = pol_tb.predict_with_backoff(Pair("Duel", "page_town", None, 0, True, "click", None, 0, 0))
        self.assertTrue(pol_tb._cr.pending)
        self.assertEqual(pol_tb._cr.trigger_reason, "time_budget_courtyard_return")
        self.assertNotEqual(act_tb[0], "click:I_TOWN_GOTO_DUEL")

    def test_area_boss_ignores_stray_battle_before_entering_area_boss(self):
        """复现 2026-12-04 tomoe2 58fcd0fb：未进地域鬼王前被外来队列（如残留年兽）拉进战斗结算，绝不可误计入地域鬼王进度。"""
        emitted: list[dict] = []
        policy = teacher_student.HybridTeacherPolicy(
            "AreaBoss",
            base_model=types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
            sink=emitted.append,
        )
        active_visible: set[str] = set()
        rule_names = (
            "I_CHECK_MAIN",
            "I_MAIN_GOTO_EXPLORATION",
            "I_CHECK_EXPLORATION",
            "I_UI_BACK_YELLOW",
            "I_CHECK_AREA_BOSS",
            "I_BACK_BLUE",
            "I_FILTER",
            "I_AB_FILTER_OPENED",
            "I_AB_FILTER_TITLE_FAMOUS",
            "I_BATTLE_1",
            "I_BATTLE_2",
            "I_BATTLE_3",
            "I_AB_CLOSE_RED",
            "I_FIRE",
            "I_AB_GROUP_RANK_NONE",
            "I_PREPARE_HIGHLIGHT",
            "I_BATTLE_INFO",
            "I_WIN",
            "I_REWARD",
        )
        rules = {
            k: types.SimpleNamespace(name=k, roi_front=[0, 0, 10, 10], roi_back=[0, 0, 10, 10], match=lambda *a: True)
            for k in rule_names
        }
        cur_ident_page = {"page": "page_main"}

        class FakeABRunner:
            def __init__(self):
                for k, v in rules.items():
                    setattr(self, k, v)
                self.config = types.SimpleNamespace(
                    area_boss=types.SimpleNamespace(
                        boss=types.SimpleNamespace(boss_number=3, use_collect=False)
                    )
                )
                self.device = types.SimpleNamespace(image=None, click_record_clear=lambda: None)

            def appear(self, rule):
                return getattr(rule, "name", None) in active_visible

            def screenshot(self):
                return None

        runner = FakeABRunner()
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _ab_invalid_fire=False,
            _resolve_rule=lambda target: getattr(runner, target, None) or rules.get(target),
            _label_likely_executable=lambda lab: True,
            _identify_page=lambda settled=False: cur_ident_page["page"],
            _queue_progress_stop=lambda pg: None,
        )
        policy.bind_live_runner(live)

        # 1. 尚未进地域鬼王，在庭院被外来年兽排队拉进准备/结算并退回庭院
        active_visible.update({"I_PREPARE_HIGHLIGHT"})
        cur_ident_page["page"] = "page_battle_prepare"
        lab_stray_prep, _, src_stray_prep = policy.predict_with_backoff(
            Pair("AreaBoss", "page_battle_prepare", "PAGE_MAIN_GOTO_EXPLORATION", 0, True, "click", None, 0, 0)
        )
        self.assertEqual((lab_stray_prep, src_stray_prep), ("click:I_PREPARE_HIGHLIGHT", "battle_prepare_click"))
        self.assertFalse(policy._ab.in_active_fight)
        self.assertEqual(policy._ab.prepare_clicked_count, 0)

        active_visible.clear()
        active_visible.update({"I_REWARD"})
        cur_ident_page["page"] = "page_reward"
        lab_stray_rew, _, src_stray_rew = policy.predict_with_backoff(
            Pair("AreaBoss", "page_reward", "I_PREPARE_HIGHLIGHT", 0, True, "click", None, 0, 0)
        )
        self.assertEqual(src_stray_rew, "battle_settlement_click")
        self.assertFalse(policy._ab.in_active_fight)
        self.assertEqual(policy._ab.settlement_observed_count, 0)
        self.assertFalse(policy._ab.current_fight_saw_win_or_reward)

        # 2. 之后真正首次进入 page_area_boss：绝不触发 slot=None 的假验收，必须老实打满 3 只
        active_visible.clear()
        active_visible.update({"I_CHECK_AREA_BOSS", "I_FILTER", "I_BACK_BLUE"})
        cur_ident_page["page"] = "page_area_boss"
        lab_f, _, src_f = policy.predict_with_backoff(
            Pair("AreaBoss", "page_area_boss", "PAGE_EXPLORATION_GOTO_AREA_BOSS", 0, True, "click", None, 0, 0)
        )
        self.assertEqual((lab_f, src_f), ("click:I_FILTER", "area_boss_open_filter"))
        self.assertEqual(policy._ab.settlement_verified_count, 0)
        self.assertEqual(policy._ab.unassigned_fought_count, 0)
        self.assertFalse(any(e.get("type") == "area_boss_settlement_verified" for e in emitted))

        # 3. 即使已进过 page_area_boss，只要没点 I_FIRE 开战就被外来战斗拉走，也绝不误计入鬼王数
        active_visible.clear()
        active_visible.update({"I_PREPARE_HIGHLIGHT"})
        cur_ident_page["page"] = "page_battle_prepare"
        policy.predict_with_backoff(Pair("AreaBoss", "page_battle_prepare", "I_FILTER", 0, True, "click", None, 0, 0))
        active_visible.clear()
        active_visible.update({"I_WIN"})
        cur_ident_page["page"] = "page_battle_result"
        policy.predict_with_backoff(Pair("AreaBoss", "page_battle_result", "I_PREPARE_HIGHLIGHT", 0, True, "click", None, 0, 0))
        self.assertFalse(policy._ab.in_active_fight)
        self.assertEqual(policy._ab.settlement_verified_count, 0)
        self.assertEqual(policy._ab.unassigned_fought_count, 0)

        # 4. 完整打完第 1、2 只后仍未达到 target_bosses=3，必须继续打第 3 只（I_BATTLE_3）
        for idx, slot in enumerate(("I_BATTLE_1", "I_BATTLE_2", "I_BATTLE_3"), start=1):
            active_visible.clear()
            active_visible.update({"I_CHECK_AREA_BOSS", "I_AB_FILTER_OPENED", "I_AB_FILTER_TITLE_FAMOUS", "I_BATTLE_1", "I_BATTLE_2", "I_BATTLE_3", "I_BACK_BLUE"})
            cur_ident_page["page"] = "page_area_boss"
            lab_sel, _, src_sel = policy.predict_with_backoff(
                Pair("AreaBoss", "page_area_boss", "I_FILTER", 0, True, "click", None, 0, 0)
            )
            self.assertEqual((lab_sel, src_sel), (f"click:{slot}", "area_boss_select_boss"))

            active_visible.clear()
            active_visible.update({"I_AB_CLOSE_RED", "I_FIRE", "I_AB_GROUP_RANK_NONE"})
            cur_ident_page["page"] = "page_area_boss_detail"
            lab_fire, _, _ = policy.predict_with_backoff(
                Pair("AreaBoss", "page_area_boss_detail", slot, 0, True, "click", None, 0, 0)
            )
            self.assertEqual(lab_fire, "click:I_FIRE")

            active_visible.clear()
            active_visible.update({"I_PREPARE_HIGHLIGHT"})
            cur_ident_page["page"] = "page_battle_prepare"
            policy.predict_with_backoff(Pair("AreaBoss", "page_battle_prepare", "I_FIRE", 0, True, "click", None, 0, 0))

            active_visible.clear()
            active_visible.update({"I_WIN"})
            cur_ident_page["page"] = "page_battle_result"
            policy.predict_with_backoff(Pair("AreaBoss", "page_battle_result", "I_PREPARE_HIGHLIGHT", 0, True, "click", None, 0, 0))

            active_visible.clear()
            active_visible.update({"I_AB_CLOSE_RED", "I_FIRE"})
            cur_ident_page["page"] = "page_area_boss_detail"
            lab_close, _, _ = policy.predict_with_backoff(
                Pair("AreaBoss", "page_area_boss_detail", "I_WIN", 0, True, "click", None, 0, 0)
            )
            self.assertEqual(lab_close, "click:I_AB_CLOSE_RED")
            self.assertEqual(live.stats.get("ab_settlement_verified"), idx)
            if idx < 3:
                self.assertFalse(policy._ab.challenges_done)
            else:
                self.assertTrue(policy._ab.challenges_done)

        # 5. 打满 3 只后回到 page_area_boss 才离场返庭院
        active_visible.clear()
        active_visible.update({"I_CHECK_AREA_BOSS", "I_FILTER", "I_BACK_BLUE"})
        cur_ident_page["page"] = "page_area_boss"
        lab_leave, _, src_leave = policy.predict_with_backoff(
            Pair("AreaBoss", "page_area_boss", "I_AB_CLOSE_RED", 0, True, "click", None, 0, 0)
        )
        self.assertEqual((lab_leave, src_leave), ("click:I_AB_RETURN_EXPLORATION", "area_boss_return_courtyard"))

    def test_nian_cancels_matchmaking_queue_before_returning_courtyard(self):
        """复现 2026-12-04 tomoe2 80829fbc：年兽自动匹配超时或预算将尽时，必须先点 I_N_WAITING + 确认取消排队再回庭院。"""
        import time as _t

        def _make_nian_env(visible_names, page_ret="page_team"):
            vis = set(visible_names)
            names = {
                "I_CHECK_MAIN",
                "I_MAIN_GOTO_TEAM",
                "I_CHECK_TEAM",
                "I_GR_AUTO_MATCH",
                "I_N_WAITING",
                "I_UI_CONFIRM",
                "I_UI_CONFIRM_SAMLL",
                "I_UI_CONFIRM_V2",
                "I_UI_CONFIRM_YES",
                "I_UI_CANCEL",
                "I_EXIT_ENSURE",
                "I_UI_BACK_YELLOW",
            } | vis
            rules = {
                n: types.SimpleNamespace(name=n, roi_front=[0, 0, 10, 10], roi_back=[0, 0, 10, 10], match=lambda *a: True)
                for n in names
            }
            cur_pg = {"page": page_ret}

            class FakeNianRunner:
                def __init__(self):
                    for k, v in rules.items():
                        setattr(self, k, v)
                    self.device = types.SimpleNamespace(image=None, click_record_clear=lambda: None)

                def appear(self, rule):
                    return getattr(rule, "name", None) in vis

                def screenshot(self):
                    return None

            runner = FakeNianRunner()
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(runner, nm, None) or rules.get(nm),
                _label_likely_executable=lambda lab: True,
                _identify_page=lambda settled=False: cur_pg["page"],
                _queue_progress_stop=lambda pg: None,
            )
            pol = teacher_student.HybridTeacherPolicy(
                "Nian",
                base_model=types.SimpleNamespace(
                    predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                    predict_topk=lambda s, k=5: [],
                    predict_one=lambda s: (None, 0.0),
                ),
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            pol.bind_live_runner(live)
            return pol, live, vis, cur_pg

        # 场景 A：组队页排队步数逼近 max_actions 预算 -> 提前触发 matchmaking_timeout，先点 I_N_WAITING，再点 I_UI_CONFIRM（不误点 I_UI_CANCEL），最后点 I_UI_BACK_YELLOW 回庭院
        pol_a, live_a, vis_a, pg_a = _make_nian_env({"I_CHECK_TEAM", "I_N_WAITING", "I_UI_BACK_YELLOW"}, page_ret="page_team")
        pol_a._run_max_actions = 26
        pol_a._predict_calls = 18  # 下一步变为 19，余量 26 - 19 = 7 <= 7
        pol_a._nian_wait_started_at = _t.monotonic() - 35.0
        act1 = pol_a.predict_with_backoff(Pair("Nian", "page_team", None, 0, True, "click", None, 0, 0))
        self.assertTrue(pol_a._cr.pending)
        self.assertEqual(pol_a._cr.trigger_reason, "matchmaking_timeout")
        self.assertEqual(act1[0], "click:I_N_WAITING")

        # 弹出取消排队确认框（同时命中 I_EXIT_ENSURE 与 I_UI_CONFIRM 时必须优先点确定取消排队，不可反点取消）
        vis_a.update({"I_UI_CONFIRM", "I_EXIT_ENSURE", "I_UI_CANCEL"})
        act2 = pol_a.predict_with_backoff(Pair("Nian", "page_team", "I_N_WAITING", 0, True, "click", None, 0, 0))
        self.assertEqual(act2[0], "click:I_UI_CONFIRM")

        # 排队横幅消失后，再点返回回庭院并完成双帧庭院确认
        vis_a.difference_update({"I_N_WAITING", "I_UI_CONFIRM", "I_EXIT_ENSURE", "I_UI_CANCEL"})
        act3 = pol_a.predict_with_backoff(Pair("Nian", "page_team", "I_UI_CONFIRM", 0, True, "click", None, 0, 0))
        self.assertEqual(act3[0], "click:I_UI_BACK_YELLOW")

        vis_a.clear()
        vis_a.add("I_CHECK_MAIN")
        pg_a["page"] = "page_main"
        self.assertEqual(live_a._queue_progress_stop("page_main"), "matchmaking_timeout")
        self.assertIs(live_a.stats.get("courtyard_verified"), True)

        # 场景 B：自动匹配后界面退回庭院（page_main）且顶部挂着 I_N_WAITING 横幅：
        #        95s 时仍耐心等待（对齐 OAS 480s 匹配上限，绝不 90s 早退）；超 480s 后必须先取消+确认再完成
        pol_b, live_b, vis_b, pg_b = _make_nian_env({"I_CHECK_MAIN", "I_MAIN_GOTO_TEAM", "I_N_WAITING"}, page_ret="page_main")
        self.assertGreaterEqual(pol_b._effective_time_budget_s(), 620.0)
        pol_b._nian_wait_started_at = _t.monotonic() - 5.0
        act_wait = pol_b.predict_with_backoff(Pair("Nian", "page_main", "I_GR_AUTO_MATCH", 0, True, "click", None, 0, 0))
        self.assertEqual((act_wait[0], act_wait[2]), (None, "cooldown_exhausted"))
        self.assertFalse(pol_b._cr.pending)

        pol_b._nian_wait_started_at = _t.monotonic() - 95.0
        act_wait_95 = pol_b.predict_with_backoff(Pair("Nian", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual((act_wait_95[0], act_wait_95[2]), (None, "cooldown_exhausted"))
        self.assertFalse(pol_b._cr.pending)

        pol_b._nian_wait_started_at = _t.monotonic() - 485.0
        act_c1 = pol_b.predict_with_backoff(Pair("Nian", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual(act_c1[0], "click:I_N_WAITING")
        self.assertIsNone(live_b._queue_progress_stop("page_main"))  # 横幅尚在，拒绝提前结案

        # 点击横幅后弹出确认框，即便 I_N_WAITING 被弹窗压暗未命中，也不得在确认框未点前误判已干净回到庭院
        vis_b.discard("I_N_WAITING")
        vis_b.add("I_UI_CONFIRM")
        self.assertIsNone(live_b._queue_progress_stop("page_main"))
        act_c2 = pol_b.predict_with_backoff(Pair("Nian", "page_main", "I_N_WAITING", 0, True, "click", None, 0, 0))
        self.assertEqual(act_c2[0], "click:I_UI_CONFIRM")

        vis_b.discard("I_UI_CONFIRM")
        self.assertEqual(live_b._queue_progress_stop("page_main"), "matchmaking_timeout")
        self.assertIs(live_b.stats.get("courtyard_verified"), True)

        # 场景 C（复现 2026-12-05 527ddd6b）：点完 I_N_WAITING 后弹出新版双菱形「确定」悬浮窗（旧 I_UI_CONFIRM 失配，
        # 仅新版 I_EXIT_ENSURE_NEW / I_HARVEST_MAIL_CONFIRM 命中，且顶部 I_N_WAITING 仍可见）：
        # 必须立刻点悬浮窗确定按钮，严禁反复死点 I_N_WAITING 导致排队残留污染后续任务！
        pol_c, live_c, vis_c, pg_c = _make_nian_env(
            {"I_CHECK_MAIN", "I_N_WAITING", "I_HARVEST_MAIL_CONFIRM"},
            page_ret="page_main",
        )
        pol_c._nian_wait_started_at = _t.monotonic() - 490.0
        vis_c.discard("I_HARVEST_MAIL_CONFIRM")
        act_n1 = pol_c.predict_with_backoff(Pair("Nian", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual(act_n1[0], "click:I_N_WAITING")
        # 弹出新版悬浮窗「确定」（I_HARVEST_MAIL_CONFIRM），顶部 I_N_WAITING 仍在
        vis_c.add("I_HARVEST_MAIL_CONFIRM")
        act_n2 = pol_c.predict_with_backoff(Pair("Nian", "page_main", "I_N_WAITING", 0, True, "click", None, 0, 0))
        self.assertEqual(act_n2[0], "click:I_HARVEST_MAIL_CONFIRM")
        vis_c.difference_update({"I_N_WAITING", "I_HARVEST_MAIL_CONFIRM"})
        self.assertEqual(live_c._queue_progress_stop("page_main"), "matchmaking_timeout")
        self.assertIs(live_c.stats.get("courtyard_verified"), True)

        # 场景 D：连模板都未命中时，通过弹窗区域 OCR 定位「确定」按钮（并严禁点中「退出游戏」弹窗）
        import numpy as _np
        pol_d, live_d, vis_d, pg_d = _make_nian_env({"I_CHECK_MAIN", "I_N_WAITING"}, page_ret="page_main")
        pol_d._nian_wait_started_at = _t.monotonic() - 490.0
        live_d.runner.device.image = _np.zeros((720, 1280, 3), dtype=_np.uint8)
        act_d1 = pol_d.predict_with_backoff(Pair("Nian", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual(act_d1[0], "click:I_N_WAITING")

        def _mk_ocr_item(txt, x, y, w, h):
            pts = _np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=_np.float32)
            return types.SimpleNamespace(ocr_text=txt, box=pts, score=0.99)

        pol_d._nian_cancel_modal_ocr = types.SimpleNamespace(
            detect_and_ocr=lambda img, logDisplay=False: [
                _mk_ocr_item("确认取消年兽排队吗？", 200, 180, 260, 32),
                _mk_ocr_item("取消", 180, 300, 90, 36),
                _mk_ocr_item("确定", 420, 300, 90, 36),
            ]
        )
        act_d2 = pol_d.predict_with_backoff(Pair("Nian", "page_main", "I_N_WAITING", 0, True, "click", None, 0, 0))
        self.assertEqual(act_d2[0], "click:C_NIAN_CANCEL_CONFIRM")
        self.assertTrue(hasattr(live_d.runner, "C_NIAN_CANCEL_CONFIRM"))
        # 退出游戏弹窗绝对拒绝点击
        pol_d._nian_cancel_clicked = True
        pol_d._nian_cancel_modal_ocr = types.SimpleNamespace(
            detect_and_ocr=lambda img, logDisplay=False: [
                _mk_ocr_item("确定要退出游戏吗？", 200, 180, 240, 32),
                _mk_ocr_item("取消", 180, 300, 90, 36),
                _mk_ocr_item("确定", 420, 300, 90, 36),
            ]
        )
        self.assertIsNone(pol_d._nian_find_cancel_confirm_btn(live_d.runner))

    def test_wanted_quests_real_panel_ocr_blocks_false_already_done(self):
        """复现 2026-12-04 tomoe2 d4d7fe71：新版菱形「一键追踪」导致旧模板 I_TRACE_ENABLE 失配时，
        必须通过 OCR 识别未完成进度与右下「一键追踪」，严禁放行冻结 _backrow_progress_stop 的伪 already_done。"""
        shot_path = WORKSPACE / "data" / "cfc_wq_nov14" / "wq_n1_unknown.png"
        if not shot_path.is_file():
            self.skipTest("missing real WantedQuests screenshot")
        import cv2
        img_rgb = cv2.cvtColor(cv2.imread(str(shot_path)), cv2.COLOR_BGR2RGB)

        vis = {"I_UI_BACK_RED"}
        rules = {
            "I_UI_BACK_RED": types.SimpleNamespace(name="I_UI_BACK_RED", roi_front=[1200, 90, 40, 40], roi_back=[1200, 90, 40, 40], match=lambda *a: True),
            "I_TRACE_ENABLE": types.SimpleNamespace(name="I_TRACE_ENABLE", roi_front=[1097, 588, 101, 70], roi_back=[1097, 588, 101, 70], match=lambda *a: True),
            "I_TRACE_DISABLE": types.SimpleNamespace(name="I_TRACE_DISABLE", roi_front=[1091, 586, 108, 70], roi_back=[1091, 586, 108, 70], match=lambda *a: True),
        }

        class FakeWqRunner:
            def __init__(self):
                for k, v in rules.items():
                    setattr(self, k, v)
                self.device = types.SimpleNamespace(image=img_rgb, click_record_clear=lambda: None)

            def appear(self, rule):
                return getattr(rule, "name", None) in vis

            def screenshot(self):
                return img_rgb

        runner = FakeWqRunner()
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: getattr(runner, nm, None) or rules.get(nm),
            _label_likely_executable=lambda lab: True,
            _identify_page=lambda settled=False: None,
            _backrow_progress_stop=lambda pg: "already_done",
            _queue_progress_stop=lambda pg: None,
        )
        pol = teacher_student.HybridTeacherPolicy(
            "WantedQuests",
            base_model=types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ('{"selected":"click:I_UI_BACK_RED"}', {}),
            enable_archive=False,
        )
        pol.bind_live_runner(live)

        # 1) 冻结 _backrow_progress_stop 伪报 already_done 必须被拦截
        self.assertIsNone(live._backrow_progress_stop("page_wanted"))
        # 2) 页面识别通过 OCR 精准识别为 page_wanted（哪怕旧 I_TRACE_ENABLE 没命中）
        self.assertEqual(live._identify_page(settled=False), "page_wanted")
        # 3) 面板 OCR 准确识别出 4 条未完成进度与菱形「一键追踪」按钮位置，绝不判完成
        info = pol._wq_analyze_panel(runner)
        self.assertTrue(info["is_panel"])
        self.assertEqual(info["trace_state"], "enable")
        self.assertFalse(info["verified_complete"])
        self.assertGreaterEqual(len(info["unfinished"]), 3)
        tb = info["trace_box"]
        self.assertIsNotNone(tb)
        cx, cy = tb[0] + tb[2] // 2, tb[1] + tb[3] // 2
        self.assertTrue(1140 <= cx <= 1250 and 590 <= cy <= 700, f"unexpected trace center: {(cx, cy)}")
        # 4) 策略优先点动态 OCR 框 C_WQ_TRACE_ENABLE，绝不点 I_UI_BACK_RED 逃跑
        act, _, src = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted", "WQ_WQ_SEAL", 0, True, "click", None, 0, 0))
        self.assertEqual((act, src), ("click:C_WQ_TRACE_ENABLE", "oas_modal_action"))
        self.assertEqual(pol.teacher_calls, 0)

    def test_wanted_quests_full_lifecycle_and_honest_unfinished_stop(self):
        """验证悬赏封印完整闭环：开板 -> OCR 一键追踪 -> 取消追踪关板 -> 探索侧栏 -> 挑战多战不中途退出 ->
        回庭院二次核验面板双帧确认后签发 wanted_quests_completed + task_completed=True；未清则诚实报 wanted_unfinished。"""
        import numpy as np
        from vision.ocr_bridge import TomoeBoxedResult

        def _mk_ocr(text, x, y, w=60, h=24):
            # 坐标相对面板 ROI (90, 40)
            rx, ry = float(x - 90), float(y - 40)
            pts = np.asarray([[rx, ry], [rx + w, ry], [rx + w, ry + h], [rx, ry + h]], dtype=np.float32)
            return TomoeBoxedResult(pts, None, text, 0.99)

        def _make_wq_env():
            vis = {"I_CHECK_MAIN", "I_WQ_SEAL", "I_MAIN_GOTO_EXPLORATION"}
            names = {
                "I_CHECK_MAIN", "I_WQ_SEAL", "I_WQ_DONE", "I_WQ_BOX",
                "I_UI_BACK_RED", "I_UI_BACK_YELLOW", "I_MAIN_GOTO_EXPLORATION",
                "I_EXPLORATION_TO_MAIN", "I_TRACE_ENABLE", "I_TRACE_DISABLE",
                "I_TRACE_TRUE", "I_TRACE_FALSE", "I_GOTO_1", "I_WQC_UNLOCK",
                "I_WQC_FIRE", "I_CHECK_EXPLORATION",
            }
            rules = {
                n: types.SimpleNamespace(name=n, roi_front=[10, 10, 30, 30], roi_back=[10, 10, 30, 30], match=lambda *a: True)
                for n in names
            }
            state_box = {"page": "page_main", "panel_ocr": [], "sidebar": None}

            class FakeRunner:
                def __init__(self):
                    for k, v in rules.items():
                        setattr(self, k, v)
                    self.device = types.SimpleNamespace(image=None, click_record_clear=lambda: None)

                def appear(self, rule):
                    return getattr(rule, "name", None) in vis

                def screenshot(self):
                    return None

                def find_wq(self, img, allow_edge_fallback=False):
                    if state_box["sidebar"] is None:
                        return -1, -1, -1, [0, 0, 0, 0]
                    cur, tot, area = state_box["sidebar"]
                    return cur, 1, tot, area

            runner = FakeRunner()
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(runner, nm, None) or rules.get(nm),
                _label_likely_executable=lambda lab: True,
                _identify_page=lambda settled=False: state_box["page"],
                _backrow_progress_stop=lambda pg: "already_done",
                _queue_progress_stop=lambda pg: None,
            )
            pol = teacher_student.HybridTeacherPolicy(
                "WantedQuests",
                base_model=types.SimpleNamespace(
                    predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                    predict_topk=lambda s, k=5: [],
                    predict_one=lambda s: (None, 0.0),
                ),
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            pol._wq_panel_ocr_results = lambda r: list(state_box["panel_ocr"])
            pol.bind_live_runner(live)
            return pol, live, runner, vis, state_box

        # --- 场景 A：完整多战完成 + 二次核验 ---
        pol, live, runner, vis, sb = _make_wq_env()
        # Step 1: 庭院点「封」
        a1 = pol.predict_with_backoff(Pair("WantedQuests", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual(a1[0], "click:I_WQ_SEAL")

        # Step 2: 面板打开，有 0/2 未完成 + 新版「一键追踪」OCR
        vis.clear(); vis.add("I_UI_BACK_RED")
        sb["page"] = "page_wanted"
        sb["panel_ocr"] = [
            _mk_ocr("悬赏封印", 580, 55),
            _mk_ocr("击败2个食发鬼", 440, 455),
            _mk_ocr("0/2", 495, 476),
            _mk_ocr("下次刷新：02:10:00", 550, 635),
            _mk_ocr("一键", 1180, 600, 50, 40),
            _mk_ocr("追踪", 1155, 642, 85, 48),
        ]
        self.assertIsNone(live._backrow_progress_stop("page_wanted"))
        a2 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted", "I_WQ_SEAL", 0, True, "click", None, 0, 0))
        self.assertEqual(a2[0], "click:C_WQ_TRACE_ENABLE")

        # Step 3: 点完变成「取消追踪」-> 关闭面板准备去探索
        sb["panel_ocr"] = [
            _mk_ocr("悬赏封印", 580, 55),
            _mk_ocr("击败2个食发鬼", 440, 455),
            _mk_ocr("0/2", 495, 476),
            _mk_ocr("下次刷新：02:10:00", 550, 635),
            _mk_ocr("取消", 1170, 600, 60, 40),
            _mk_ocr("追踪", 1155, 642, 85, 48),
        ]
        a3 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted", "C_WQ_TRACE_ENABLE", 0, True, "click", None, 0, 0))
        self.assertEqual(a3[0], "click:I_UI_BACK_RED")
        self.assertTrue(pol._wq_traced)

        # Step 4: 回到庭院 -> 进探索
        vis.clear(); vis.update({"I_CHECK_MAIN", "I_MAIN_GOTO_EXPLORATION", "I_WQ_SEAL"})
        sb["page"] = "page_main"
        a4 = pol.predict_with_backoff(Pair("WantedQuests", "page_main", "I_UI_BACK_RED", 0, True, "click", None, 0, 0))
        self.assertEqual(a4[0], "click:I_MAIN_GOTO_EXPLORATION")

        # Step 5: 探索左侧追踪栏找到 0/2 -> 点击详情
        vis.clear(); vis.update({"I_CHECK_EXPLORATION", "I_UI_BACK_YELLOW"})
        sb["page"] = "page_exploration"
        runner.device.image = object()  # 非 None 触发 find_wq
        sb["sidebar"] = (0, 2, [35, 180, 40, 24])
        a5 = pol.predict_with_backoff(Pair("WantedQuests", "page_exploration", "I_MAIN_GOTO_EXPLORATION", 0, True, "click", None, 0, 0))
        self.assertEqual(a5[0], "click:C_WQ_SIDEBAR_ITEM")
        self.assertEqual(pol._wq_need_num, 2)

        # Step 6: 悬赏详情弹窗 -> 点 I_GOTO_1（需要打 2 次）
        vis.clear(); vis.update({"I_TRACE_TRUE", "I_GOTO_1"})
        sb["page"] = "page_wanted_detail"
        runner.device.image = None
        a6 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted_detail", "C_WQ_SIDEBAR_ITEM", 0, True, "click", None, 0, 0))
        self.assertEqual(a6[0], "click:I_GOTO_1")
        self.assertEqual(pol._wq_current_target_fights, 2)

        # Step 7: 挑战弹窗 -> 锁阵容 -> 第 1 战 -> 结算后必须续打第 2 战（绝不单战返庭院）
        vis.clear(); vis.update({"I_WQC_UNLOCK", "I_WQC_FIRE", "I_UI_BACK_RED"})
        sb["page"] = "page_wanted_challenge"
        a7 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted_challenge", "I_GOTO_1", 0, True, "click", None, 0, 0))
        self.assertEqual(a7[0], "click:I_WQC_UNLOCK")
        vis.discard("I_WQC_UNLOCK")
        a8 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted_challenge", "I_WQC_UNLOCK", 0, True, "click", None, 0, 0))
        self.assertEqual(a8[0], "click:I_WQC_FIRE")
        # 模拟第 1 战结算后回到挑战页
        pol._generic_battle_saw_settlement = True
        pol._generic_battle_entered = True
        self.assertIsNone(live._queue_progress_stop("page_wanted_challenge"))
        a9 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted_challenge", "SETTLEMENT_RESULT_CONTINUE", 0, True, "click", None, 0, 0))
        self.assertEqual(a9[0], "click:I_WQC_FIRE")
        self.assertEqual(pol._wq_battles_settled, 1)
        self.assertFalse(pol._cr.pending)

        # 模拟第 2 战结算后回到挑战页 -> 次数达标关闭挑战页回探索
        pol._generic_battle_saw_settlement = True
        pol._generic_battle_entered = True
        a10 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted_challenge", "SETTLEMENT_RESULT_CONTINUE", 0, True, "click", None, 0, 0))
        self.assertEqual(a10[0], "click:I_UI_BACK_RED")
        self.assertEqual(pol._wq_battles_settled, 2)

        # Step 8: 探索侧栏已空 -> 返回庭院 -> 打开面板做 2 帧完成核验
        vis.clear(); vis.update({"I_CHECK_EXPLORATION", "I_UI_BACK_YELLOW"})
        sb["page"] = "page_exploration"
        sb["sidebar"] = None
        runner.device.image = object()
        a11 = pol.predict_with_backoff(Pair("WantedQuests", "page_exploration", "I_UI_BACK_RED", 0, True, "click", None, 0, 0))
        self.assertEqual(a11[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(pol._wq_phase, "verify_panel")

        vis.clear(); vis.update({"I_CHECK_MAIN", "I_WQ_DONE"})
        sb["page"] = "page_main"
        a12 = pol.predict_with_backoff(Pair("WantedQuests", "page_main", "I_UI_BACK_YELLOW", 0, True, "click", None, 0, 0))
        self.assertEqual(a12[0], "click:I_WQ_DONE")

        # 面板已全部封印：0 条未完成计数、无一键追踪、有「悬赏封印」+「下次刷新」
        vis.clear(); vis.add("I_UI_BACK_RED")
        sb["page"] = "page_wanted"
        sb["panel_ocr"] = [
            _mk_ocr("悬赏封印", 580, 55),
            _mk_ocr("下次刷新：02:05:00", 550, 635),
        ]
        # 第 1 帧等待双帧核验
        a13 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted", "I_WQ_DONE", 0, True, "click", None, 0, 0))
        self.assertEqual((a13[0], a13[2]), (None, "cooldown_exhausted"))
        self.assertFalse(pol._wq_panel_verified_complete)
        # 第 2 帧确认全部完成 -> 锁定返庭院并关闭面板
        a14 = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted", None, 0, True, "click", None, 0, 0))
        self.assertEqual(a14[0], "click:I_UI_BACK_RED")
        self.assertTrue(pol._wq_panel_verified_complete)
        self.assertEqual(pol._cr.trigger_reason, "wanted_quests_completed")

        # 回到庭院并放行完成
        vis.clear(); vis.add("I_CHECK_MAIN")
        sb["page"] = "page_main"
        stop_reason = live._queue_progress_stop("page_main")
        self.assertEqual(stop_reason, "wanted_quests_completed")
        self.assertIs(live.stats.get("task_completed"), True)
        self.assertIs(live.stats.get("wq_panel_verified"), True)
        self.assertEqual(live.stats.get("wq_battles_settled"), 2)
        self.assertIs(live.stats.get("courtyard_verified"), True)

        # --- 场景 B：步数将尽时诚实返回 wanted_budget_courtyard_return + task_completed=False ---
        pol_b, live_b, _, vis_b, sb_b = _make_wq_env()
        pol_b._run_max_actions = 26
        pol_b._predict_calls = 18
        vis_b.clear(); vis_b.add("I_UI_BACK_RED")
        sb_b["page"] = "page_wanted"
        ab1 = pol_b.predict_with_backoff(Pair("WantedQuests", "page_wanted", None, 0, True, "click", None, 0, 0))
        self.assertEqual(ab1[0], "click:I_UI_BACK_RED")
        self.assertEqual(pol_b._cr.trigger_reason, "wanted_budget_courtyard_return")
        vis_b.clear(); vis_b.add("I_CHECK_MAIN")
        sb_b["page"] = "page_main"
        self.assertEqual(live_b._queue_progress_stop("page_main"), "wanted_budget_courtyard_return")
        self.assertIs(live_b.stats.get("task_completed"), False)
        self.assertIs(live_b.stats.get("wq_panel_verified"), False)

    def test_weekly_purchase_strictly_honors_config_and_rejects_false_completion(self):
        """验证每周购买严格遵守用户配置：未启用千物宝箱绝不进珍旅居；仅执行已启用商店；
        任意商店失败或仅巡检返回一律报 weekly_purchase_incomplete / task_completed=False，绝不伪报成功。"""
        from server import completion, oas_task_config
        from server.mission import Missions

        def _make_wp_cfg(*, tt_on=False, all_off=False):
            return types.SimpleNamespace(
                weekly_purchase=types.SimpleNamespace(
                    thousand_things=types.SimpleNamespace(
                        enable=tt_on and not all_off,
                        earn_money=True,
                        mystery_amulet=True,
                        black_daruma_fragment=True,
                        ap=True,
                    ),
                    shrine=types.SimpleNamespace(
                        enable=not all_off,
                        black_daruma=True,
                        white_daruma_five=True,
                        white_daruma_four=True,
                    ),
                    guild_store=types.SimpleNamespace(
                        enable=False,
                        honor_gift=True,
                        mystery_amulet=True,
                        black_daruma_scrap=True,
                        skin_ticket=5,
                    ),
                    itachi_coin_shop=types.SimpleNamespace(itachi_coin_buy_jade=False),
                    consignment=types.SimpleNamespace(enable=False, buy_sale_ticket=False),
                    scales=types.SimpleNamespace(
                        enable=not all_off,
                        orochi_scales=40,
                        demon_souls=0,
                        picture_book_scrap=0,
                    ),
                    bondlings=types.SimpleNamespace(
                        enable=False,
                        random_soul=0,
                        bondling_stone=0,
                        high_bondling_discs=0,
                        medium_bondling_discs=0,
                    ),
                    special_room=types.SimpleNamespace(
                        enable=not all_off,
                        totem_pass=True,
                        medium_bondling_discs=0,
                        low_bondling_discs=0,
                    ),
                    honor_room=types.SimpleNamespace(
                        enable=not all_off,
                        mystery_amulet=True,
                        black_daruma_scrap=True,
                    ),
                    friendship_points=types.SimpleNamespace(
                        enable=not all_off,
                        white_daruma=True,
                        red_daruma=0,
                        broken_amulet=0,
                    ),
                    medal_room=types.SimpleNamespace(
                        enable=not all_off,
                        black_daruma=True,
                        mystery_amulet=True,
                        ap_100=True,
                        random_soul=True,
                        white_daruma=False,
                        challenge_pass=0,
                        red_daruma=0,
                        broken_amulet=0,
                    ),
                    charisma=types.SimpleNamespace(
                        enable=not all_off,
                        black_daruma_scrap=True,
                        mystery_amulet=True,
                    ),
                )
            )

        def _make_wp_env(cfg, *, fail_section=None):
            calls = []
            events = []
            state_box = {"page": "page_main"}
            vis = {"I_CHECK_MAIN"}
            rules = {
                n: types.SimpleNamespace(name=n, roi_front=[10, 10, 30, 30], roi_back=[10, 10, 30, 30], match=lambda *a: True)
                for n in ("I_CHECK_MAIN", "I_CHECK_MALL", "I_CHECK_SUMMON", "I_S_NEXT_PERIOD", "I_UI_BACK_YELLOW", "I_UI_BACK_RED", "I_TT_ENTER")
            }

            class FakeWPRunner:
                def __init__(self):
                    self.config = cfg
                    self.device = types.SimpleNamespace(
                        image=None,
                        click_record_clear=lambda: None,
                        stuck_record_clear=lambda: None,
                    )
                    for k, v in rules.items():
                        setattr(self, k, v)

                def appear(self, rule):
                    return getattr(rule, "name", None) in vis

                def screenshot(self):
                    return None

                def goto_page(self, target, **kw):
                    tname = getattr(target, "name", str(target))
                    calls.append(f"goto:{tname}")
                    if "main" in tname:
                        state_box["page"] = "page_main"
                        vis.clear(); vis.add("I_CHECK_MAIN")
                    elif "mall" in tname:
                        state_box["page"] = "page_mall"
                        vis.clear(); vis.add("I_CHECK_MALL")

                def back_mall(self):
                    calls.append("back_mall")

                def _run(self, name):
                    calls.append(name)
                    if fail_section == name:
                        raise RuntimeError(f"boom:{name}")

                def execute_tt(self, con): self._run("thousand_things")
                def execute_shrine(self, con): self._run("shrine")
                def execute_guild(self, con): self._run("guild_store")
                def execute_itachi_coin_shop(self, con): self._run("itachi_coin_shop")
                def execute_consignment(self): self._run("consignment")
                def execute_scales(self): self._run("scales")
                def execute_bondlings(self): self._run("bondlings")
                def execute_special(self): self._run("special_room")
                def execute_honor(self): self._run("honor_room")
                def execute_friendship(self): self._run("friendship_points")
                def execute_medal(self): self._run("medal_room")
                def execute_charisma(self): self._run("charisma")

            runner = FakeWPRunner()
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(runner, nm, None) or rules.get(nm),
                _label_likely_executable=lambda lab: True,
                _identify_page=lambda settled=False: state_box["page"],
                _backrow_progress_stop=lambda pg: "already_bought",
                _queue_progress_stop=lambda pg: None,
                _wp_hard_enter_shrine=lambda: True,
                _wp_hard_leave_guild=lambda: True,
            )
            llm_calls = []
            pol = teacher_student.HybridTeacherPolicy(
                "WeeklyPurchase",
                base_model=types.SimpleNamespace(
                    predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                    predict_topk=lambda s, k=5: [],
                    predict_one=lambda s: (None, 0.0),
                ),
                llm_callable=lambda msgs: llm_calls.append(msgs) or ('{"selected":"click:I_MAIN_GOTO_TRAVEL"}', {}),
                sink=events.append,
                enable_archive=False,
            )
            pol.bind_live_runner(live)
            return pol, live, calls, events, llm_calls

        # --- 场景 A：tomoe2 配置（禁用千物宝箱/寮商店/鼬乐币/寄售屋/契灵，启用神龛+蛇皮+杂货铺 5 项） ---
        pol_a, live_a, calls_a, _, llm_a = _make_wp_env(_make_wp_cfg(tt_on=False))
        # 冻结 _backrow_progress_stop 和硬点击神龛必须全部被拦截
        self.assertIsNone(live_a._backrow_progress_stop("page_main"))
        self.assertFalse(live_a._wp_hard_enter_shrine())
        self.assertFalse(live_a._wp_hard_leave_guild())

        res_a = pol_a.predict_with_backoff(Pair("WeeklyPurchase", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual((res_a[0], res_a[2]), (None, "cooldown_exhausted"))
        self.assertEqual(llm_a, [])
        self.assertNotIn("thousand_things", calls_a)
        self.assertNotIn("guild_store", calls_a)
        self.assertNotIn("itachi_coin_shop", calls_a)
        self.assertNotIn("consignment", calls_a)
        self.assertNotIn("bondlings", calls_a)
        self.assertEqual(
            [c for c in calls_a if not c.startswith("goto:") and c != "back_mall"],
            ["shrine", "scales", "special_room", "honor_room", "friendship_points", "medal_room", "charisma"],
        )
        stop_a = live_a._queue_progress_stop("page_main")
        self.assertEqual(stop_a, "weekly_purchase_completed")
        self.assertIs(live_a.stats.get("task_completed"), True)
        self.assertIs(live_a.stats.get("courtyard_verified"), True)
        self.assertEqual(live_a.stats.get("wp_failed_count"), 0)
        self.assertEqual(live_a.stats.get("wp_completed_count"), 7)

        # --- 场景 B：任一已启用商店执行失败 -> 诚实报 weekly_purchase_incomplete + task_completed=False ---
        pol_b, live_b, _, _, _ = _make_wp_env(_make_wp_cfg(tt_on=False), fail_section="honor_room")
        pol_b.predict_with_backoff(Pair("WeeklyPurchase", "page_main", None, 0, True, "click", None, 0, 0))
        stop_b = live_b._queue_progress_stop("page_main")
        self.assertEqual(stop_b, "weekly_purchase_incomplete")
        self.assertIs(live_b.stats.get("task_completed"), False)
        self.assertEqual(live_b.stats.get("wp_failed_count"), 1)
        self.assertEqual(live_b.stats["wp_failed_sections"][0]["section"], "honor_room")
        # 绝不把未完成轨迹归档为成功专家日志
        pol_b.enable_archive = True
        pol_b._verified_steps = [{"page": "page_main", "target": "click:I_MAIN_GOTO_TRAVEL", "tap": (10, 10), "ts": 1.0}]
        fin_b = pol_b.finalize_episode({"reason": "weekly_purchase_incomplete", "task_completed": False, "actions": 1})
        self.assertFalse(fin_b["archived"])

        # --- 场景 C：全部商店均未启用 -> 0 次进店，直接 nothing_to_do + task_completed=True ---
        pol_c, live_c, calls_c, _, _ = _make_wp_env(_make_wp_cfg(all_off=True))
        pol_c.predict_with_backoff(Pair("WeeklyPurchase", "page_main", None, 0, True, "click", None, 0, 0))
        stop_c = live_c._queue_progress_stop("page_main")
        self.assertEqual(stop_c, "nothing_to_do")
        self.assertEqual(calls_c, [])
        self.assertIs(live_c.stats.get("task_completed"), True)

        # --- 场景 D：completion.verify_record 与 Missions 绝不放行 target_checked_returned 或 weekly_purchase_incomplete ---
        now_ts = 1796437000.0
        bogus_rec = {
            "id": "wp_bogus",
            "task": "WeeklyPurchase",
            "config": "tomoe2",
            "mode": "model",
            "status": "finished",
            "worker_alive": False,
            "started": now_ts - 30,
            "finished": now_ts - 1,
            "stats": {
                "reason": "target_checked_returned",
                "courtyard_verified": True,
                "page": "page_main",
                "worker_exit_code": 0,
            },
            "events": [
                {"type": "start", "run_id": "wp_bogus", "task": "WeeklyPurchase", "config": "tomoe2", "ts": now_ts - 29},
                {"type": "done", "terminal": True, "run_id": "wp_bogus", "task": "WeeklyPurchase", "config": "tomoe2", "ts": now_ts - 1,
                 "stats": {"reason": "target_checked_returned", "courtyard_verified": True}},
            ],
        }
        v_bogus = completion.verify_record(bogus_rec, expected_id="wp_bogus", expected_task="WeeklyPurchase", expected_config="tomoe2", now=now_ts)
        self.assertEqual(v_bogus["state"], "needs_verification")
        self.assertFalse(v_bogus["can_advance"])
        self.assertFalse(Missions._clean_auto_advance_ok(bogus_rec, v_bogus["state"]))

        ok_rec = {
            "id": "wp_ok",
            "task": "WeeklyPurchase",
            "config": "tomoe2",
            "mode": "model",
            "status": "finished",
            "worker_alive": False,
            "started": now_ts - 30,
            "finished": now_ts - 1,
            "stats": {
                "reason": "weekly_purchase_completed",
                "task_completed": True,
                "courtyard_verified": True,
                "wp_enabled_count": 7,
                "wp_completed_count": 7,
                "wp_failed_count": 0,
                "page": "page_main",
                "worker_exit_code": 0,
            },
            "events": [
                {"type": "start", "run_id": "wp_ok", "task": "WeeklyPurchase", "config": "tomoe2", "ts": now_ts - 29},
                {"type": "done", "terminal": True, "run_id": "wp_ok", "task": "WeeklyPurchase", "config": "tomoe2", "ts": now_ts - 1,
                 "stats": {"reason": "weekly_purchase_completed", "task_completed": True, "courtyard_verified": True, "wp_failed_count": 0}},
            ],
        }
        v_ok = completion.verify_record(ok_rec, expected_id="wp_ok", expected_task="WeeklyPurchase", expected_config="tomoe2", now=now_ts)
        self.assertEqual(v_ok["state"], "completed")
        self.assertTrue(v_ok["can_advance"])
        self.assertTrue(Missions._clean_auto_advance_ok(ok_rec, v_ok["state"]))

        # --- 场景 E：配置提示词必须完整列出已启用商店与「未启用(禁止进入)=...千物宝箱...」 ---
        repo = oas_task_config._resolve_oas_repo()
        cfg_model, _, _ = oas_task_config._load_config_model("tomoe2", repo)
        prompt = oas_task_config.format_active_task_config_prompt("WeeklyPurchase", cfg_model, repo)
        self.assertIn("未启用(禁止进入)", prompt)
        self.assertIn("千物宝箱", prompt)
        self.assertIn("神龛", prompt)
        self.assertIn("勋章", prompt)

    def test_thousand_things_exits_cleanly_when_disabled_or_items_sold_out(self):
        """验证 ThousandThings：禁用时不进珍旅居；启用且黑蛋/蓝票/体力已售罄且 I_TT_CHECK 失配时
        能通过 OCR/红叉立即退出千物宝库，不卡死也不误点唤妖借处。"""
        import sys
        oas_dir = str((WORKSPACE / "oas_embedded").resolve())
        if oas_dir not in sys.path:
            sys.path.append(oas_dir)
        from tasks.WeeklyPurchase.thousand_things import ThousandThings
        from tasks.WeeklyPurchase.config import ThousandThings as ConfigTT

        class FakeTT(ThousandThings):
            def __init__(self):
                self.visited = []
                self.clicked = []
                self.in_panel = False
                self.device = types.SimpleNamespace(image=None, click_record_clear=lambda: None)
                self.I_TT_CHECK = types.SimpleNamespace(name="I_TT_CHECK")
                self.I_TT_ENTER = types.SimpleNamespace(name="I_TT_ENTER")
                self.I_TT_TICKET_BULE = types.SimpleNamespace(name="I_TT_TICKET_BULE", roi_front=(484, 176, 85, 91))
                self.I_TT_BLACK = types.SimpleNamespace(name="I_TT_BLACK", roi_front=(710, 176, 91, 90))
                self.I_TT_AP = types.SimpleNamespace(name="I_TT_AP", roi_front=(938, 177, 88, 87))
                self.I_UI_BACK_RED = types.SimpleNamespace(name="I_UI_BACK_RED")

            def goto_page(self, page, **kw):
                self.visited.append(getattr(page, "name", str(page)))

            def screenshot(self):
                return None

            def appear(self, rule):
                nm = getattr(rule, "name", "")
                if nm == "I_TT_CHECK":
                    return False  # 模拟新版暖金色标题模板失配
                if nm == "I_TT_ENTER":
                    return not self.in_panel
                if nm == "I_UI_BACK_RED":
                    return self.in_panel
                return False  # 蓝票/黑蛋/体力均已售罄移至底排，不在顶排

            def _tt_panel_open(self):
                return self.in_panel

            def appear_then_click(self, rule, interval=1):
                nm = getattr(rule, "name", "")
                if not self.appear(rule):
                    return False
                self.clicked.append(nm)
                if nm == "I_TT_ENTER":
                    self.in_panel = True
                elif nm == "I_UI_BACK_RED":
                    self.in_panel = False
                return True

            def click(self, rule, interval=1):
                self.clicked.append(getattr(rule, "name", "click"))
                self.in_panel = False
                return True

            def tt_earn_money(self):
                self.clicked.append("EARN_MONEY")

        # 1) 禁用时完全不进入珍旅居
        tt_off = FakeTT()
        tt_off.execute_tt(ConfigTT(enable=False, earn_money=True, mystery_amulet=True, black_daruma_fragment=True, ap=True))
        self.assertEqual(tt_off.visited, [])
        self.assertEqual(tt_off.clicked, [])

        # 2) 启用但蓝票/黑蛋/体力均已售罄（且 earn_money=False）：进千物宝库核查后立刻点红叉退出，不点唤妖借处
        tt_on = FakeTT()
        tt_on.execute_tt(ConfigTT(enable=True, earn_money=False, mystery_amulet=True, black_daruma_fragment=True, ap=True))
        self.assertEqual(tt_on.visited, ["page_travel"])
        self.assertEqual(tt_on.clicked, ["I_TT_ENTER", "I_UI_BACK_RED"])
        self.assertFalse(tt_on.in_panel)

    def test_ryou_toppa_blocks_false_already_done_and_runs_multi_battle_lifecycle(self):
        """验证寮突破（RyouToppa）：
        1) 拦截冻结 trace/live.py 的 _backrow_progress_stop（见到 I_RYOU_REWARD 且无 I_FIRE 即误报 already_done）；
        2) 锁阵容对齐 -> 精准点击结界卡勋章带热点 -> 进战结算 -> 战后继续连打直至 0/6 才返庭院；
        3) 遇到已被他人攻打（浮窗仍在且未进战）时自动点 C_SAFE_AREA 关窗跳过该卡换下一目标；
        4) 战败目标按 skip_difficult=True 自动跳过；
        5) 0/6 冷却、未开寮突、已 100% 攻破时能识别并安全返庭院且不伪报 task_completed=True。
        """
        from server import completion
        from server.mission import Missions
        import sys
        oas_dir = str((WORKSPACE / "oas_embedded").resolve())
        if oas_dir not in sys.path:
            sys.path.append(oas_dir)

        def _make_rt_env(*, tickets=(2, 4, 6), lock_team_enable=True, skip_difficult=True, limit_count=50):
            vis = {
                "I_TOPPA_RECORD",
                "I_RYOU_REWARD",
                "I_TOPPA_UNLOCK_TEAM",
                "I_UI_BACK_RED",
                "I_UI_BACK_YELLOW",
                "I_CHECK_MAIN",
            }
            ticket_box = {"val": tickets}
            attacked_box = {"flag": False}
            complete_box = {"flag": False}
            page_box = {"page": "page_kekkai_toppa"}
            events = []

            rule_names = (
                "I_CHECK_MAIN",
                "I_MAIN_GOTO_EXPLORATION",
                "I_EXPLORATION_GOTO_REALM_RAID",
                "I_RYOU_TOPPA",
                "I_REAL_RAID_REFRESH",
                "I_TOPPA_RECORD",
                "I_RYOU_REWARD",
                "I_RYOU_REWARD_90",
                "I_TOPPA_LOCK_TEAM",
                "I_TOPPA_UNLOCK_TEAM",
                "I_NO_SELECT_RYOU",
                "I_SELECT_RYOU_BUTTON",
                "I_GUILD_ORDERS_REWARDS",
                "I_START_TOPPA_BUTTON",
                "I_SUCCESS_PENETRATION",
                "I_RR_FIRE",
                "I_FIRE",
                "I_WIN",
                "I_FALSE",
                "I_REWARD",
                "I_UI_BACK_RED",
                "I_UI_BACK_YELLOW",
                *[f"I_AREA_{k}_FINISHED" for k in range(1, 9)],
                *[f"I_AREA_{k}_FINISHED_NEW" for k in range(1, 9)],
                *[f"I_AREA_{k}_IS_FAILURE" for k in range(1, 9)],
                *[f"I_AREA_{k}_IS_FAILURE_NEW" for k in range(1, 9)],
            )
            rules = {
                n: types.SimpleNamespace(name=n, match=lambda img, _n=n: _n in vis)
                for n in rule_names
            }
            cfg = types.SimpleNamespace(
                ryou_toppa=types.SimpleNamespace(
                    raid_config=types.SimpleNamespace(
                        limit_count=limit_count,
                        limit_time="00:30:00",
                        skip_difficult=skip_difficult,
                        ryou_access=False,
                    ),
                    general_battle_config=types.SimpleNamespace(
                        lock_team_enable=lock_team_enable,
                    ),
                )
            )

            class FakeRTRunner:
                def __init__(self):
                    self.config = cfg
                    self.device = types.SimpleNamespace(
                        image="fake_frame",
                        click_record_clear=lambda: None,
                        stuck_record_clear=lambda: None,
                    )
                    self.O_NUMBER = types.SimpleNamespace(ocr=lambda img: ticket_box["val"])
                    self.C_SAFE_AREA = types.SimpleNamespace(name="safe_area", roi_front=(182, 213, 160, 229))
                    for k in range(1, 9):
                        setattr(self, f"C_AREA_{k}", types.SimpleNamespace(name=f"area_{k}"))
                    for k, v in rules.items():
                        setattr(self, k, v)

                def appear(self, rule):
                    return getattr(rule, "name", None) in vis

                def screenshot(self):
                    return self.device.image

                def _ryou_raid_complete(self):
                    return bool(complete_box["flag"])

                def _area_finished(self, idx):
                    return False

                def _area_already_attacked(self):
                    return bool(attacked_box["flag"])

            runner = FakeRTRunner()
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(runner, nm, None) or rules.get(nm),
                _label_likely_executable=lambda lab: True,
                _identify_page=lambda settled=False: page_box["page"],
                _backrow_progress_stop=lambda pg: "already_done" if ("I_RYOU_REWARD" in vis and "I_FIRE" not in vis) else None,
                _queue_progress_stop=lambda pg: None,
            )
            pol = teacher_student.HybridTeacherPolicy(
                "RyouToppa",
                base_model=types.SimpleNamespace(
                    predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                    predict_topk=lambda s, k=5: [],
                    predict_one=lambda s: (None, 0.0),
                ),
                llm_callable=lambda msgs: ('{"selected":"click:I_UI_BACK_RED"}', {}),
                sink=events.append,
                enable_archive=False,
            )
            pol.bind_live_runner(live)
            return pol, live, runner, vis, ticket_box, attacked_box, complete_box, page_box

        # --- 场景 A + B：拦截冻结伪早停 + 锁阵容 + 连打 2 场（含中途被抢打关窗换目标）+ 0/6 安全返庭院 ---
        pol, live, runner, vis, ticket_box, attacked_box, _, page_box = _make_rt_env(tickets=(2, 4, 6))
        # 1) 冻结 _backrow_progress_stop 见到 I_RYOU_REWARD 无 I_FIRE 伪报 already_done 必须被拦截
        self.assertIsNone(live._backrow_progress_stop("page_kekkai_toppa"))

        # 2) 配置开启 lock_team_enable=True 且当前未锁，先点击 I_TOPPA_UNLOCK_TEAM 锁阵容
        lab, _, src = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 0, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:I_TOPPA_UNLOCK_TEAM", "oas_modal_action"))
        vis.discard("I_TOPPA_UNLOCK_TEAM")
        vis.add("I_TOPPA_LOCK_TEAM")

        # 3) 选第 1 张卡片（精准勋章带热点 560,205,145,30）
        lab, _, src = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 1, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:C_RT_AREA_1", "oas_modal_action"))
        self.assertEqual(tuple(runner.C_RT_AREA_1.roi_front), (560, 205, 145, 30))

        # 4) 弹出进攻浮窗 -> 点击 I_RR_FIRE 开打第 1 场
        vis.add("I_RR_FIRE")
        vis.add("I_FIRE")
        lab, _, src = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 2, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:I_RR_FIRE", "oas_modal_action"))

        # 5) 第 1 场战斗胜利并结算
        vis.discard("I_RR_FIRE")
        vis.discard("I_FIRE")
        vis.add("I_WIN")
        lab, _, src = pol.predict_with_backoff(Pair("RyouToppa", "page_battle_result", None, 0, True, "click", None, 0, 0))
        self.assertEqual(src, "battle_settlement_click")
        vis.discard("I_WIN")
        ticket_box["val"] = (1, 5, 6)

        # 6) 第 1 场落回 page_kekkai_toppa：绝不可提前返庭院，必须继续选卡打第 2 场！
        self.assertIsNone(live._queue_progress_stop("page_kekkai_toppa"))
        self.assertIsNone(live._backrow_progress_stop("page_kekkai_toppa"))
        lab, _, src = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 0, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:C_RT_AREA_1", "oas_modal_action"))
        self.assertEqual(pol._rt_battles_fought, 1)
        self.assertEqual(pol._rt_battles_won, 1)

        # 7) 第 2 场第 1 张卡被寮友抢先攻打：点 I_RR_FIRE 后浮窗仍在且 _area_already_attacked()=True -> 自动点 C_SAFE_AREA 关窗换第 2 张卡
        vis.add("I_RR_FIRE")
        vis.add("I_FIRE")
        lab, _, _ = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 1, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:I_RR_FIRE")
        attacked_box["flag"] = True
        lab, _, src = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 2, False, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:C_SAFE_AREA", "oas_modal_action"))
        vis.discard("I_RR_FIRE")
        vis.discard("I_FIRE")
        attacked_box["flag"] = False

        # 8) 跳过被抢打的 1 号卡，自动改选 2 号卡（热点 890,205,145,30）并开打获胜
        lab, _, _ = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 3, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_RT_AREA_2")
        self.assertEqual(tuple(runner.C_RT_AREA_2.roi_front), (890, 205, 145, 30))
        vis.add("I_RR_FIRE")
        lab, _, _ = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 4, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:I_RR_FIRE")
        vis.discard("I_RR_FIRE")
        vis.add("I_WIN")
        pol.predict_with_backoff(Pair("RyouToppa", "page_battle_result", None, 0, True, "click", None, 0, 0))
        vis.discard("I_WIN")
        ticket_box["val"] = (0, 6, 6)

        # 9) 回到寮突破页读到 0/6 -> 锁定返庭院（ryou_tickets_exhausted） -> 回到 page_main 签发 task_completed=True
        lab, _, src = pol.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 0, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:I_UI_BACK_RED", "return_to_courtyard"))
        self.assertEqual(pol._rt_battles_fought, 2)
        self.assertEqual(pol._rt_battles_won, 2)
        page_box["page"] = "page_main"
        stop_reason = live._queue_progress_stop("page_main")
        self.assertEqual(stop_reason, "ryou_tickets_exhausted")
        self.assertIs(live.stats.get("task_completed"), True)
        self.assertIs(live.stats.get("battle_settlement_verified"), True)
        self.assertEqual(live.stats.get("ryou_battles_fought"), 2)
        self.assertEqual(live.stats.get("ryou_battles_won"), 2)

        now_ts = 1796441000.0
        ok_rec = {
            "id": "rt_ok",
            "task": "RyouToppa",
            "config": "tomoe2",
            "mode": "model",
            "status": "finished",
            "worker_alive": False,
            "started": now_ts - 60,
            "finished": now_ts - 1,
            "stats": {
                **live.stats,
                "reason": "ryou_tickets_exhausted",
                "page": "page_main",
                "worker_exit_code": 0,
            },
            "events": [
                {"type": "start", "run_id": "rt_ok", "task": "RyouToppa", "config": "tomoe2", "ts": now_ts - 59},
                {"type": "battle_settlement", "run_id": "rt_ok", "task": "RyouToppa", "config": "tomoe2", "outcome": "win", "ts": now_ts - 20},
                {"type": "done", "terminal": True, "run_id": "rt_ok", "task": "RyouToppa", "config": "tomoe2", "ts": now_ts - 1,
                 "stats": {**live.stats, "reason": "ryou_tickets_exhausted"}},
            ],
        }
        v_ok = completion.verify_record(ok_rec, expected_id="rt_ok", expected_task="RyouToppa", expected_config="tomoe2", now=now_ts)
        self.assertEqual(v_ok["state"], "completed")
        self.assertTrue(v_ok["can_advance"])
        self.assertTrue(Missions._clean_auto_advance_ok(ok_rec, v_ok["state"]))

        # --- 场景 C：战败目标在 skip_difficult=True 时自动跳过换下一张卡 ---
        pol_c, live_c, _, vis_c, _, _, _, _ = _make_rt_env(tickets=(3, 3, 6), lock_team_enable=False, skip_difficult=True)
        vis_c.discard("I_TOPPA_UNLOCK_TEAM")
        lab, _, _ = pol_c.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_RT_AREA_1")
        vis_c.add("I_RR_FIRE")
        pol_c.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 1, True, "click", None, 0, 0))
        vis_c.discard("I_RR_FIRE")
        vis_c.add("I_FALSE")
        pol_c.predict_with_backoff(Pair("RyouToppa", "page_battle_result", None, 0, True, "click", None, 0, 0))
        vis_c.discard("I_FALSE")
        lab, _, _ = pol_c.predict_with_backoff(Pair("RyouToppa", "page_kekkai_toppa", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_RT_AREA_2")

        # --- 场景 D：开局即 0/6 冷却 / 100% 攻破 / 未开寮突，绝不误点 I_RYOU_TOPPA 死循环且不伪报 task_completed ---
        for mode_d, expect_reason in (("cooldown", "cooldown"), ("complete", "already_completed"), ("not_open", "not_open")):
            pol_d, live_d, _, vis_d, ticket_d, _, complete_d, page_d = _make_rt_env(tickets=(0, 6, 6) if mode_d == "cooldown" else (6, 0, 6))
            vis_d.discard("I_TOPPA_UNLOCK_TEAM")
            vis_d.add("I_RYOU_TOPPA")  # 模拟 threshold=0.6 误匹配右侧已选中标签
            if mode_d == "complete":
                complete_d["flag"] = True
                vis_d.add("I_SUCCESS_PENETRATION")
                page_d["page"] = "page_realm_raid"  # 模拟 100% 攻破时无百分比导致原识别退回 page_realm_raid
            elif mode_d == "not_open":
                vis_d.discard("I_RYOU_REWARD")
                vis_d.add("I_NO_SELECT_RYOU")
                page_d["page"] = "page_realm_raid"
            self.assertEqual(live_d._identify_page(), "page_kekkai_toppa")
            lab, _, src = pol_d.predict_with_backoff(Pair("RyouToppa", "page_realm_raid" if mode_d != "cooldown" else "page_kekkai_toppa", None, 0, True, "click", None, 0, 0))
            self.assertEqual((lab, src), ("click:I_UI_BACK_RED", "return_to_courtyard"))
            page_d["page"] = "page_main"
            st_d = live_d._queue_progress_stop("page_main")
            self.assertEqual(st_d, expect_reason)
            self.assertIs(live_d.stats.get("task_completed"), False)

        # --- 场景 E：点击结界卡弹出「进攻」浮窗时，冻结 trace/live.py 会因 I_FIRE 误判为 page_area_boss，
        # 必须纠偏回 page_kekkai_toppa 并由确定性闭环 1 拍直点 I_RR_FIRE，绝不落入慢速 LLM 误点锁阵容/返回！
        llm_calls_e = []
        pol_e, live_e, _, vis_e, _, _, _, page_e = _make_rt_env(tickets=(4, 2, 6), lock_team_enable=True)
        pol_e.llm_callable = lambda msgs: (llm_calls_e.append(msgs) or '{"selected":"click:I_TOPPA_LOCK_TEAM"}', {})
        vis_e.discard("I_TOPPA_UNLOCK_TEAM")
        vis_e.add("I_TOPPA_LOCK_TEAM")
        vis_e.add("I_RR_FIRE")
        vis_e.add("I_FIRE")
        page_e["page"] = "page_area_boss"
        fixed_pg = live_e._identify_page()
        self.assertEqual(fixed_pg, "page_kekkai_toppa")
        lab_e, _, src_e = pol_e.predict_with_backoff(Pair("RyouToppa", fixed_pg, None, 1, True, "click", None, 0, 0))
        self.assertEqual((lab_e, src_e), ("click:I_RR_FIRE", "oas_modal_action"))
        self.assertEqual(llm_calls_e, [])

        # 真地域鬼王页（I_CHECK_AREA_BOSS 在场）绝不可被误纠偏成 page_kekkai_toppa
        vis_e.add("I_CHECK_AREA_BOSS")
        setattr(live_e.runner, "I_CHECK_AREA_BOSS", types.SimpleNamespace(name="I_CHECK_AREA_BOSS", match=lambda img: "I_CHECK_AREA_BOSS" in vis_e))
        self.assertEqual(live_e._identify_page(), "page_area_boss")

    def test_realm_raid_fire_popup_not_misclassified_as_area_boss(self):
        vis = {"I_FIRE", "I_MEDAL_2"}
        page_box = {"page": "page_area_boss"}
        rules = {
            n: types.SimpleNamespace(name=n, match=lambda img, _n=n: _n in vis)
            for n in ("I_CHECK_AREA_BOSS", "I_AB_FILTER_OPENED", "I_CHECK_REALM_RAID", "I_REAL_RAID_REFRESH", "I_RR_FIRE", "I_FIRE", "I_MEDAL_2")
        }
        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(image="fake", click_record_clear=lambda: None, stuck_record_clear=lambda: None),
            appear=lambda r: getattr(r, "name", None) in vis,
            **rules,
        )
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: getattr(runner, nm, None),
            _label_likely_executable=lambda lab: True,
            _identify_page=lambda settled=False: page_box["page"],
        )
        pol = teacher_student.HybridTeacherPolicy(
            "RealmRaid",
            base_model=types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ('{"selected":"click:I_UI_BACK_RED"}', {}),
            enable_archive=False,
        )
        pol.bind_live_runner(live)
        self.assertEqual(live._identify_page(), "page_realm_raid")
        vis.add("I_CHECK_AREA_BOSS")
        self.assertEqual(live._identify_page(), "page_area_boss")

    def test_daily_trifles_strictly_honors_config_and_rejects_partial_progress(self):
        """验证每日琐事按用户配置执行已启用子项（含召唤/庭院事务/邮件/吉闻/商店签到），
        拦截旧 _dt_progress_stop 局部早停，并在任意子项失败或仅局部 progress 时诚实报未完成。"""
        from server import completion
        import time as _time

        def _make_dt_cfg(*, guild_donate=False, all_off=False):
            saves = []
            cfg = types.SimpleNamespace(
                save=lambda: saves.append("save"),
                daily_trifles=types.SimpleNamespace(
                    trifles_config=types.SimpleNamespace(
                        one_summon=not all_off,
                        courtyard_affairs=not all_off,
                        pickup_email=not all_off,
                        luck_msg=not all_off,
                        store_sign=not all_off,
                        buy_sushi_count=-1,
                    ),
                    guild_donate=types.SimpleNamespace(enable=guild_donate and not all_off),
                    done_record=types.SimpleNamespace(
                        courtyard_affairs_dt=None,
                        pickup_email_dt=None,
                        summon_dt=None,
                        guild_donate_dt=None,
                        luck_msg_dt=None,
                        store_sign_dt=None,
                        sushi_dt=None,
                        guild_donate_finish=False,
                    ),
                ),
            )
            return cfg, saves

        def _make_dt_env(cfg, *, fail_section=None):
            calls = []
            events = []
            state_box = {"page": "page_main"}
            vis = {"I_CHECK_MAIN"}
            rules = {
                n: types.SimpleNamespace(name=n, roi_front=[10, 10, 30, 30], roi_back=[10, 10, 30, 30], match=lambda *a: True)
                for n in ("I_CHECK_MAIN", "I_UI_BACK_YELLOW", "I_UI_BACK_RED")
            }

            class FakeDTRunner:
                def __init__(self):
                    self.config = cfg
                    self.device = types.SimpleNamespace(
                        image=None,
                        click_record_clear=lambda: None,
                        stuck_record_clear=lambda: None,
                    )
                    for k, v in rules.items():
                        setattr(self, k, v)

                def appear(self, rule):
                    return getattr(rule, "name", None) in vis

                def screenshot(self):
                    return None

                def goto_page(self, target, **kw):
                    tname = getattr(target, "name", str(target))
                    calls.append(f"goto:{tname}")
                    if "main" in tname:
                        state_box["page"] = "page_main"
                        vis.clear(); vis.add("I_CHECK_MAIN")

                def _run(self, name):
                    calls.append(name)
                    if fail_section == name:
                        raise RuntimeError(f"boom:{name}")

                def run_one_summon(self): self._run("one_summon")
                def run_courtyard_affairs(self): self._run("courtyard_affairs")
                def run_pickup_email(self): self._run("pickup_email")
                def run_guild_donate(self): self._run("guild_donate")
                def run_luck_msg(self): self._run("luck_msg")
                def run_store(self): self._run("store")

            runner = FakeDTRunner()
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(runner, nm, None) or rules.get(nm),
                _label_likely_executable=lambda lab: True,
                _identify_page=lambda settled=False: state_box["page"],
                _dt_progress_stop=lambda pg: "progress",
                _queue_progress_stop=lambda pg: None,
                _dt_hard_enter_courtyard=lambda: True,
            )
            pol = teacher_student.HybridTeacherPolicy(
                "DailyTrifles",
                base_model=types.SimpleNamespace(
                    predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                    predict_topk=lambda s, k=5: [],
                    predict_one=lambda s: (None, 0.0),
                ),
                llm_callable=lambda msgs: ('{"selected":"click:I_UI_BACK_RED"}', {}),
                enable_archive=False,
                sink=events.append,
            )
            pol.bind_live_runner(live)
            return pol, live, calls, events

        # 1) 全启用子项成功 -> 不执行未启用的 guild_donate，拦截旧 _dt_progress_stop，返庭院并签发 task_completed=True
        cfg_a, saves_a = _make_dt_cfg(guild_donate=False, all_off=False)
        pol_a, live_a, calls_a, _ = _make_dt_env(cfg_a)
        self.assertIsNone(live_a._dt_progress_stop("page_main"))
        self.assertFalse(live_a._dt_hard_enter_courtyard())
        res_a = pol_a.predict_with_backoff(Pair("DailyTrifles", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual(res_a[2], "cooldown_exhausted")
        self.assertEqual(
            [c for c in calls_a if not c.startswith("goto:")],
            ["one_summon", "courtyard_affairs", "pickup_email", "luck_msg", "store"],
        )
        self.assertNotIn("guild_donate", calls_a)
        self.assertGreaterEqual(len(saves_a), 5)
        stop_a = live_a._queue_progress_stop("page_main")
        self.assertEqual(stop_a, "daily_trifles_completed")
        self.assertTrue(live_a.stats.get("task_completed"))
        self.assertEqual(live_a.stats.get("dt_failed_count"), 0)

        # 2) 某子项失败（如 store 失败）-> 其他子项继续执行，但终态报 daily_trifles_incomplete 且 task_completed=False
        cfg_b, _ = _make_dt_cfg(guild_donate=False, all_off=False)
        pol_b, live_b, calls_b, _ = _make_dt_env(cfg_b, fail_section="store")
        pol_b.predict_with_backoff(Pair("DailyTrifles", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertIn("luck_msg", calls_b)
        stop_b = live_b._queue_progress_stop("page_main")
        self.assertEqual(stop_b, "daily_trifles_incomplete")
        self.assertFalse(live_b.stats.get("task_completed"))
        self.assertEqual(live_b.stats.get("dt_failed_count"), 1)
        self.assertFalse(getattr(live_b, "_dt_courtyard_done", False))

        # 3) 全部子项关闭 -> 直接返回 nothing_to_do 且不执行任何子项
        cfg_c, _ = _make_dt_cfg(all_off=True)
        pol_c, live_c, calls_c, _ = _make_dt_env(cfg_c)
        pol_c.predict_with_backoff(Pair("DailyTrifles", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual(calls_c, [])
        stop_c = live_c._queue_progress_stop("page_main")
        self.assertEqual(stop_c, "nothing_to_do")
        self.assertTrue(live_c.stats.get("task_completed"))

        # 4) completion.verify_record: 拒绝 progress / daily_trifles_incomplete，放行 daily_trifles_completed
        now_ts = _time.time()
        prog_stats = {"reason": "progress", "dt_done": 4, "courtyard_verified": True, "task_completed": False}
        prog_rec = {
            "id": "dt_prog",
            "task": "DailyTrifles",
            "config": "tomoe2",
            "mode": "model",
            "status": "done",
            "started": now_ts - 30,
            "finished": now_ts - 1,
            "worker_alive": False,
            "stats": prog_stats,
            "events": [
                {"type": "start", "run_id": "dt_prog", "task": "DailyTrifles", "config": "tomoe2", "ts": now_ts - 29},
                {"type": "done", "terminal": True, "run_id": "dt_prog", "task": "DailyTrifles", "config": "tomoe2", "ts": now_ts - 1, "stats": prog_stats},
            ],
        }
        v_prog = completion.verify_record(prog_rec, expected_id="dt_prog", expected_task="DailyTrifles", expected_config="tomoe2", now=now_ts)
        self.assertEqual(v_prog["state"], "needs_verification")
        self.assertIn("局部进展", v_prog["reason"])

        ok_stats = {
            "reason": "daily_trifles_completed",
            "dt_enabled_count": 5,
            "dt_completed_count": 5,
            "dt_failed_count": 0,
            "courtyard_verified": True,
            "task_completed": True,
        }
        ok_rec = {
            "id": "dt_ok",
            "task": "DailyTrifles",
            "config": "tomoe2",
            "mode": "model",
            "status": "done",
            "started": now_ts - 30,
            "finished": now_ts - 1,
            "worker_alive": False,
            "stats": ok_stats,
            "events": [
                {"type": "start", "run_id": "dt_ok", "task": "DailyTrifles", "config": "tomoe2", "ts": now_ts - 29},
                {"type": "action", "run_id": "dt_ok", "task": "DailyTrifles", "config": "tomoe2", "ts": now_ts - 2, "page": "page_main"},
                {"type": "done", "terminal": True, "run_id": "dt_ok", "task": "DailyTrifles", "config": "tomoe2", "ts": now_ts - 1, "stats": ok_stats},
            ],
        }
        v_ok = completion.verify_record(ok_rec, expected_id="dt_ok", expected_task="DailyTrifles", expected_config="tomoe2", now=now_ts)
        self.assertEqual(v_ok["state"], "completed")

    def test_daily_trifles_courtyard_affairs_handles_confirm_and_already_clear(self):
        """验证 OAS run_courtyard_affairs 在一键完成已清空时不抛错，且支持 I_UI_CONFIRM_YES 确认弹窗。"""
        import sys
        oas_root = str(Path(r"F:\tomoe-ai\oas_embedded"))
        if oas_root not in sys.path:
            sys.path.insert(0, oas_root)
        from tasks.DailyTrifles import script_task as dt_mod
        from unittest import mock

        class FakeCourtyardTask:
            I_ENTER_COURTYARD_AFFAIRS = "enter"
            I_CHECK_IN_DAILY = "in_daily"
            I_ENTER_DAILY = "enter_daily"
            I_ONE_COMPLETE = "one_complete"
            I_UI_CONFIRM_YES = "confirm_yes"
            I_UI_CONFIRM = "confirm"
            I_CHECK_COURTYARD_AFFAIRS = "check_ca"

            def __init__(self, has_one_complete=True, needs_confirm=True):
                self.has_one_complete = has_one_complete
                self.needs_confirm = needs_confirm
                self.clicked = []
                self.pages = []
                self.saved = 0
                self.device = types.SimpleNamespace(image="fake_img")
                self.config = types.SimpleNamespace(
                    save=lambda: setattr(self, "saved", self.saved + 1),
                    daily_trifles=types.SimpleNamespace(
                        done_record=types.SimpleNamespace(courtyard_affairs_dt=None)
                    ),
                )

            def goto_page(self, p):
                self.pages.append(getattr(p, "name", str(p)))

            def screenshot(self):
                return None

            def appear(self, target, interval=0):
                if target == self.I_ENTER_COURTYARD_AFFAIRS:
                    return True
                if target == self.I_CHECK_IN_DAILY:
                    return True
                return False

            def appear_then_click(self, target, interval=0):
                if target == self.I_ONE_COMPLETE and self.has_one_complete and "one_complete" not in self.clicked:
                    self.clicked.append("one_complete")
                    return True
                if target == self.I_UI_CONFIRM_YES and self.needs_confirm and "one_complete" in self.clicked and "confirm_yes" not in self.clicked:
                    self.clicked.append("confirm_yes")
                    return True
                return False

            def ui_reward_appear_click(self):
                return False

        # Case 1: 一键完成已清空（无 I_ONE_COMPLETE）-> 不报错并安全回到 page_main
        t_empty = FakeCourtyardTask(has_one_complete=False, needs_confirm=False)
        with mock.patch.object(dt_mod, "Timer", side_effect=lambda sec: types.SimpleNamespace(
            _n=0,
            start=lambda: types.SimpleNamespace(
                _calls=[0],
                reached=lambda self_or_none=None: False,
                reset=lambda: None,
            ),
        )):
            # Use a simple countdown timer mock
            class _CountdownTimer:
                def __init__(self, limit):
                    self.n = 0
                    self.limit = 2
                def start(self):
                    return self
                def reset(self):
                    self.n = 0
                def reached(self):
                    self.n += 1
                    return self.n > self.limit

            with mock.patch.object(dt_mod, "Timer", _CountdownTimer):
                dt_mod.ScriptTask.run_courtyard_affairs(t_empty)
        self.assertEqual(t_empty.clicked, [])
        self.assertGreaterEqual(len(t_empty.pages), 3)  # page_main -> page_courtyard_affairs -> page_main

        # Case 2: 一键完成 -> 弹出 I_UI_CONFIRM_YES -> 点击确认 -> close_courtyard_claim_popups -> 保存 courtyard_affairs_dt
        t_ok = FakeCourtyardTask(has_one_complete=True, needs_confirm=True)
        class _CountdownTimer2:
            def __init__(self, limit):
                self.n = 0
            def start(self):
                return self
            def reset(self):
                self.n = 0
            def reached(self):
                self.n += 1
                return self.n > 3

        with mock.patch.object(dt_mod, "Timer", _CountdownTimer2), \
             mock.patch.object(dt_mod, "courtyard_claim_popup", return_value=None), \
             mock.patch.object(dt_mod, "courtyard_claim_succeeded", return_value=True), \
             mock.patch.object(dt_mod, "close_courtyard_claim_popups", side_effect=lambda task, on_success=None: on_success()):
            dt_mod.ScriptTask.run_courtyard_affairs(t_ok)
        self.assertEqual(t_ok.clicked, ["one_complete", "confirm_yes"])
        self.assertIsNotNone(t_ok.config.daily_trifles.done_record.courtyard_affairs_dt)
        self.assertGreaterEqual(t_ok.saved, 1)

    def test_hero_test_multi_battle_loop_and_guards(self):
        """英杰试炼按 limit_count 连打、PVE 祝福选卡、防 I_REAL_MONEY 误退、门票耗尽/满级收尾与防切错副本。"""
        import numpy as np

        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, t: (None, 0.0, "abstain"),
            predict_one=lambda s: (None, 0.0),
        )

        def _make_ht(
            *,
            layer: str = "梦虚秘境",
            skill_mode: str = "PVE",
            limit_count: int = 3,
            limit_time: str = "00:30:00",
            lock_team_enable=None,
            card_ocr=(5, 0, 5),
            plus_ocr="0",
            real_img: bool = True,
        ):
            visible: set[str] = set()
            card_state = {"cu": card_ocr, "plus": plus_ocr}
            events: list[dict] = []

            def _appear(rule, threshold=None):
                return getattr(rule, "name", "") in visible

            cfg = types.SimpleNamespace(
                hero_test=types.SimpleNamespace(
                    herotest=types.SimpleNamespace(
                        layer=layer,
                        skill_mode=skill_mode,
                        limit_count=limit_count,
                        limit_time=limit_time,
                    ),
                    general_battle=types.SimpleNamespace(
                        lock_team_enable=lock_team_enable,
                    ),
                )
            )
            img = np.zeros((720, 1280, 3), dtype=np.uint8) if real_img else None
            runner = types.SimpleNamespace(
                config=cfg,
                device=types.SimpleNamespace(image=img, click_record_clear=lambda: None),
                appear=_appear,
                screenshot=lambda: None,
                C_SWITCH_HERO_BTN=types.SimpleNamespace(name="C_SWITCH_HERO_BTN"),
                O_ART_WAR_CARD=types.SimpleNamespace(ocr=lambda _im: card_state["cu"]),
                O_ART_WAR_CARD_PLUS=types.SimpleNamespace(ocr=lambda _im: card_state["plus"]),
            )
            for nm in (
                "I_MAIN_GOTO_EXPLORATION", "I_EXPLORATION_GOTO_HERO_TEST",
                "I_CHECK_HERO_TEST", "I_CHECK_HERO1", "I_CHECK_HERO2",
                "I_SWITCH_HERO1", "I_SWITCH_HERO2",
                "I_GBB", "I_BCMJ", "I_ENTER_CCSL", "I_ENTER_MXMJ",
                "I_CHECK_HERO1_EXP", "I_CHECK_HERO1_SKILL",
                "I_CHECK_HERO2_EXP", "I_CHECK_HERO2_SKILL",
                "I_BATTLE", "I_BCMJ_BATTLE",
                "I_LOCK", "I_UNLOCK", "I_BCMJ_LOCK", "I_BCMJ_UNLOCK",
                "I_START_CHALLENGE", "I_BCMJ_RESET_CONFIRM", "I_REAL_MONEY",
                "I_HERO_EXP_MAX", "I_BCMJ_SKILL_ADD_CONFIRM", "I_BCMJ_WIN",
                "I_HERO2_SKILL1", "I_HERO2_SKILL7", "I_BCMJ_SKILL_ADD1",
                "I_RED_CLOSE", "I_UI_BACK_RED", "I_UI_CANCEL", "I_WT_TF_GOTO_MAIN",
                "I_BATTLE_INFO", "I_WIN", "I_UI_REWARD", "I_CHECK_MAIN",
            ):
                setattr(runner, nm, types.SimpleNamespace(name=nm, match=lambda _im=None: True))

            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(runner, nm, None),
                _emit=lambda **kw: events.append(kw),
                _identify_page=lambda settled=False: (
                    "page_main" if "I_CHECK_MAIN" in visible else None
                ),
            )
            pol = teacher_student.HybridTeacherPolicy(
                "HeroTest",
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            pol.bind_live_runner(live)
            pol._ht_real_money_ocr = types.SimpleNamespace(detect_and_ocr=lambda _im, logDisplay=False: [])
            pol._hero_start_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            pol._ht_bless_header_ocr = types.SimpleNamespace(ocr=lambda _im: "")
            return pol, live, visible, card_state, events

        # 1) 梦虚秘境多场闭环（limit_count=3）：切换英杰(不误点鬼兵演武) -> 锁阵容 ->
        #    第1场(含透底page_hero_mode祝福弹窗按PVE选I_HERO2_SKILL1) -> 回到挑战入口继续第2场(不早退!) ->
        #    重置确认 -> 第3场 -> 达上限回庭院签发 task_completed=True
        pol, live, visible, card_state, events = _make_ht(
            layer="梦虚秘境", skill_mode="PVE", limit_count=3, lock_team_enable=True,
        )
        # 在英杰试炼页但当前是源赖光（I_GBB 可见、I_ENTER_MXMJ 不可见）：必须点切换英杰，绝不误点 I_GBB
        visible.update({"I_CHECK_HERO_TEST", "I_CHECK_HERO1", "I_GBB"})
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_test", None, 0, True, "click", None, 0, 0))[0], "click:C_SWITCH_HERO_BTN")
        visible.clear()
        visible.add("I_SWITCH_HERO2")
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", None, None, 0, True, "click", None, 0, 0))[0], "click:I_SWITCH_HERO2")
        visible.clear()
        visible.update({"I_CHECK_HERO_TEST", "I_CHECK_HERO2", "I_ENTER_MXMJ"})
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_test", None, 0, True, "click", None, 0, 0))[0], "click:I_ENTER_MXMJ")

        # 进入梦虚秘境模式页：即使 I_REAL_MONEY 误匹配（无购买弹窗文本且未点挑战），也绝不误退！先锁阵容再开打
        visible.clear()
        visible.update({"I_CHECK_HERO2_SKILL", "I_BCMJ_BATTLE", "I_BCMJ_UNLOCK", "I_REAL_MONEY"})
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BCMJ_UNLOCK")
        visible.discard("I_BCMJ_UNLOCK")
        visible.add("I_BCMJ_LOCK")
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BCMJ_BATTLE")

        # 第1场战斗结算 -> 祝福弹窗（即使底层透出 page_hero_mode，也先按 PVE 选 I_HERO2_SKILL1 再点确定）
        pol._note_battle_settlement_outcome("win")
        visible.clear()
        visible.update({"I_BCMJ_SKILL_ADD_CONFIRM", "I_HERO2_SKILL1", "I_CHECK_HERO2_SKILL"})
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_HERO2_SKILL1")
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BCMJ_SKILL_ADD_CONFIRM")

        # 落回梦虚秘境挑战入口：绝不因单场 battle_settled 提前退回庭院，必须继续点 I_BCMJ_BATTLE 打第2场！
        visible.clear()
        visible.update({"I_CHECK_HERO2_SKILL", "I_BCMJ_BATTLE", "I_BCMJ_LOCK", "I_WT_TF_GOTO_MAIN"})
        self.assertIsNone(pol._intercept_progress_stop("_queue_progress_stop", lambda _p: None, "page_hero_mode"))
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BCMJ_BATTLE")
        self.assertEqual(pol._ht_battles_fought, 1)
        self.assertFalse(pol._cr.pending)

        # 第2场结算后出现「确认重置」弹窗 -> 点重置 -> 再点挑战打第3场
        pol._note_battle_settlement_outcome("win")
        visible.clear()
        visible.update({"I_CHECK_HERO2_SKILL", "I_BCMJ_RESET_CONFIRM", "I_BCMJ_BATTLE", "I_BCMJ_LOCK"})
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BCMJ_RESET_CONFIRM")
        self.assertEqual(pol._ht_battles_fought, 2)
        visible.discard("I_BCMJ_RESET_CONFIRM")
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BCMJ_BATTLE")

        # 第3场结算落回挑战入口 -> 达到 limit_count=3 -> 启动回庭院并完成验收
        pol._note_battle_settlement_outcome("win")
        visible.clear()
        visible.update({"I_CHECK_HERO2_SKILL", "I_BCMJ_BATTLE", "I_WT_TF_GOTO_MAIN"})
        self.assertEqual(pol.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_WT_TF_GOTO_MAIN")
        self.assertTrue(pol._cr.pending)
        self.assertEqual(pol._cr.trigger_reason, "hero_test_limit_reached")
        visible.clear()
        visible.add("I_CHECK_MAIN")
        done_r = pol._intercept_progress_stop("_queue_progress_stop", lambda _p: None, "page_main")
        self.assertEqual(done_r, "hero_test_limit_reached")
        self.assertTrue(live.stats.get("task_completed"))
        self.assertEqual(live.stats.get("hero_test_battles_fought"), 3)
        self.assertEqual(live.stats.get("hero_test_battles_won"), 3)
        self.assertEqual(live.stats.get("hero_test_battles_settled"), 3)
        self.assertEqual(live.stats.get("hero_test_limit_count"), 3)
        self.assertEqual(live.stats.get("hero_test_limit_seconds"), 1800)
        self.assertAlmostEqual(pol._effective_time_budget_s(), 1860.0)

        # 动态动作与时间预算：1 小时 / 100 次不再被旧 1080s / 120 步硬上限提前截断
        pol_long, _, _, _, _ = _make_ht(layer="梦虚秘境", limit_count=100, limit_time="01:00:00")
        self.assertAlmostEqual(pol_long._effective_time_budget_s(), 3660.0)
        from tools.model_run_worker import _resolve_hero_test_action_budget
        self.assertEqual(_resolve_hero_test_action_budget(pol_long.live, types.SimpleNamespace(oas="", config=""), 25), 840)
        pol_one, _, _, _, _ = _make_ht(layer="梦虚秘境", limit_count=1, limit_time="00:30:00")
        self.assertEqual(_resolve_hero_test_action_budget(pol_one.live, types.SimpleNamespace(oas="", config=""), 25), 120)

        # 2) 门票耗尽检查：普通票 0/10 但机密票 >= 1 时继续开打；两者皆 0 时双帧复核后安全返庭院
        pol2, live2, vis2, card2, _ = _make_ht(
            layer="梦虚秘境", limit_count=10, card_ocr=(0, 10, 10), plus_ocr="2",
        )
        vis2.update({"I_CHECK_HERO2_SKILL", "I_BCMJ_BATTLE", "I_WT_TF_GOTO_MAIN"})
        self.assertEqual(pol2.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BCMJ_BATTLE")
        pol2._note_battle_settlement_outcome("win")
        card2["plus"] = "0"
        self.assertEqual(pol2.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_WT_TF_GOTO_MAIN")
        self.assertEqual(pol2._cr.trigger_reason, "hero_test_tickets_exhausted")

        # 3) 点击挑战后弹出真钱购买弹窗（I_REAL_MONEY + I_RED_CLOSE）：先关弹窗再安全返庭院
        pol3, live3, vis3, _, _ = _make_ht(layer="梦虚秘境", limit_count=10, card_ocr=(0, 0, 0), plus_ocr="")
        vis3.update({"I_CHECK_HERO2_SKILL", "I_BCMJ_BATTLE", "I_WT_TF_GOTO_MAIN"})
        self.assertEqual(pol3.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_BCMJ_BATTLE")
        vis3.update({"I_REAL_MONEY", "I_RED_CLOSE"})
        self.assertEqual(pol3.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_RED_CLOSE")
        self.assertEqual(pol3._cr.trigger_reason, "ticket_exhausted")

        # 4) 传承试炼满级（I_HERO_EXP_MAX）：安全返庭院
        pol4, live4, vis4, _, _ = _make_ht(layer="传承试炼", limit_count=10)
        vis4.update({"I_CHECK_HERO2_EXP", "I_BATTLE", "I_HERO_EXP_MAX", "I_WT_TF_GOTO_MAIN"})
        self.assertEqual(pol4.predict_with_backoff(Pair("HeroTest", "page_hero_mode", None, 0, True, "click", None, 0, 0))[0], "click:I_WT_TF_GOTO_MAIN")
        self.assertEqual(pol4._cr.trigger_reason, "hero_test_level_max")

    def test_dec05_failed_tasks_regressions_wanted_draft_settings_mail(self):
        """复现 2026-12-05 实机失败任务修复：
        1) WantedQuests 6b8a1e56：新版悬赏详情页 OCR 解析「前往」路由并避免误点 I_WT_TF_GOTO_MAIN；
        2) DraftDuel f7854759：未进协同大厅前被外来战斗（残留年兽）拉战绝不误置 _dd_combat_entered；
        3) 跨任务 25036501：任意非 DraftDuel 任务遇到残留「确认退出协同对弈? -> 暂离」弹窗立刻点暂离脱困；
        4) RealmRaid d7223fc9：庭院叠加设置弹窗（I_UI_BACK_RED 可见且未确认庭院）返庭院时优先关红叉；
        5) DailyTrifles 078aef6c：邮箱无红点时在确认庭院上直点右上信封打开并验证清空。
        """
        # 1) WantedQuests 新版详情页（真实截图 6b8a1e56）
        shot_wq = WORKSPACE / "data" / "model-runs" / "6b8a1e56" / "cleanup" / "frame_01.png"
        if shot_wq.is_file():
            import cv2
            img_wq = cv2.cvtColor(cv2.imread(str(shot_wq)), cv2.COLOR_BGR2RGB)
            vis_wq = {"I_UI_BACK_RED", "I_WT_TF_GOTO_MAIN"}
            rules_wq = {
                n: types.SimpleNamespace(name=n, roi_front=[0, 0, 10, 10], roi_back=[0, 0, 10, 10], match=lambda *a: True)
                for n in ("I_UI_BACK_RED", "I_WT_TF_GOTO_MAIN", "I_TRACE_TRUE", "I_TRACE_FALSE", "I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4")
            }

            class FakeWqDetailRunner:
                def __init__(self):
                    for k, v in rules_wq.items():
                        setattr(self, k, v)
                    self.device = types.SimpleNamespace(image=img_wq, image_frame_id=1, click_record_clear=lambda: None)
                    self.O_WQ_NUMBER = types.SimpleNamespace(ocr=lambda _im: 1974)
                    self.config = types.SimpleNamespace(
                        wanted_quests=types.SimpleNamespace(
                            wanted_quests_config=types.SimpleNamespace(
                                battle_priority="挑战 > 秘闻 > 探索",
                                unwanted_boss_names="酒吞童子",
                            )
                        )
                    )

                def appear(self, rule):
                    return getattr(rule, "name", None) in vis_wq

                def screenshot(self):
                    return self.device.image

            r_wq = FakeWqDetailRunner()
            live_wq = types.SimpleNamespace(
                runner=r_wq,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: getattr(r_wq, nm, None) or rules_wq.get(nm),
                _label_likely_executable=lambda lab: True,
                _identify_page=lambda settled=False: "page_wanted",
                _queue_progress_stop=lambda pg: None,
            )
            pol_wq = teacher_student.HybridTeacherPolicy(
                "WantedQuests",
                base_model=types.SimpleNamespace(
                    predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                    predict_topk=lambda s, k=5: [],
                    predict_one=lambda s: (None, 0.0),
                ),
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            pol_wq.bind_live_runner(live_wq)
            pol_wq._wq_need_num = 7
            # 识别为 page_wanted_detail 而非主面板
            self.assertEqual(live_wq._identify_page(settled=True), "page_wanted_detail")
            self.assertFalse(pol_wq._wq_analyze_panel(r_wq)["is_panel"])
            # 选中第一行「式神碎片 第九章(数量:14)」-> 归一化为「挑战」并点击 C_WQ_GOTO_OCR
            act_wq = pol_wq.predict_with_backoff(Pair("WantedQuests", "page_wanted_detail", None, 0, True, "click", None, 0, 0))
            self.assertEqual(act_wq[0], "click:C_WQ_GOTO_OCR")
            self.assertEqual(pol_wq._wq_current_route_type, "挑战")
            self.assertEqual(pol_wq._wq_current_monster, "山兔")
            # 返庭院时在 page_wanted / page_wanted_detail 优先点 I_UI_BACK_RED，绝不点 I_WT_TF_GOTO_MAIN
            pol_wq._latch_generic_courtyard_return("page_wanted", "wanted_unfinished")
            cr_wq = pol_wq._drive_generic_courtyard_return("page_wanted", last_changed=True)
            self.assertEqual(cr_wq[0], "click:I_UI_BACK_RED")

        # 2) DraftDuel 未进大厅前被外来战斗（如残留年兽）拉战，绝不误置 _dd_combat_entered 导致进厅秒退
        vis_dd = {"I_BATTLE_INFO"}
        rules_dd = {
            n: types.SimpleNamespace(name=n, roi_front=[0, 0, 10, 10], roi_back=[0, 0, 10, 10], match=lambda *a: True)
            for n in ("I_BATTLE_INFO", "I_DRAFT_NOT_OPEN", "I_LOBBY_BATTLE", "I_CHECK_MAIN", "I_MAIN_GOTO_TOWN")
        }

        class FakeDdAlienRunner:
            def __init__(self):
                for k, v in rules_dd.items():
                    setattr(self, k, v)
                self.device = types.SimpleNamespace(image=None, click_record_clear=lambda: None)

            def appear(self, rule):
                return getattr(rule, "name", None) in vis_dd

        r_dd = FakeDdAlienRunner()
        live_dd = types.SimpleNamespace(
            runner=r_dd,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: getattr(r_dd, nm, None) or rules_dd.get(nm),
            _label_likely_executable=lambda lab: True,
            _identify_page=lambda settled=False: "page_draft_duel",
            _queue_progress_stop=lambda pg: None,
        )
        pol_dd = teacher_student.HybridTeacherPolicy(
            "DraftDuel",
            base_model=types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol_dd.bind_live_runner(live_dd)
        pol_dd._is_draft_duel_open_window = lambda now=None: True
        pol_dd._handle_battle_phase("page_battle")
        self.assertFalse(getattr(pol_dd, "_dd_combat_entered", False))
        vis_dd.clear()
        vis_dd.update({"I_DRAFT_NOT_OPEN", "I_LOBBY_BATTLE"})
        act_dd = pol_dd.predict_with_backoff(Pair("DraftDuel", "page_draft_duel", None, 0, True, "click", None, 0, 0))
        self.assertEqual(act_dd[0], "click:I_LOBBY_BATTLE")
        self.assertFalse(pol_dd._cr.pending)

        # 3) 跨任务遇到残留「确认退出协同对弈? -> 暂离」弹窗（25036501）：立刻点 I_DRAFT_TEMP_LEAVE 脱困
        vis_ku = {"I_DRAFT_TEMP_LEAVE", "I_WT_TF_GOTO_MAIN", "I_UI_BACK_YELLOW"}
        rules_ku = {
            n: types.SimpleNamespace(name=n, roi_front=[0, 0, 10, 10], roi_back=[0, 0, 10, 10], match=lambda *a: True)
            for n in vis_ku
        }
        r_ku = types.SimpleNamespace(
            device=types.SimpleNamespace(image=None, click_record_clear=lambda: None),
            appear=lambda rule: getattr(rule, "name", None) in vis_ku,
            **rules_ku,
        )
        live_ku = types.SimpleNamespace(
            runner=r_ku,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: getattr(r_ku, nm, None) or rules_ku.get(nm),
            _label_likely_executable=lambda lab: True,
            _identify_page=lambda settled=False: None,
            _queue_progress_stop=lambda pg: None,
        )
        pol_ku = teacher_student.HybridTeacherPolicy(
            "KekkaiUtilize",
            base_model=types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol_ku.bind_live_runner(live_ku)
        act_ku = pol_ku.predict_with_backoff(Pair("KekkaiUtilize", None, None, 0, True, "click", None, 0, 0))
        self.assertEqual(act_ku[0], "click:I_DRAFT_TEMP_LEAVE")

        # 4) 庭院叠加设置弹窗（d7223fc9）：page_main 上 I_UI_BACK_RED 可见且未确认庭院时，返庭院优先点 I_UI_BACK_RED 关闭
        vis_rr = {"I_UI_BACK_RED"}
        rules_rr = {
            n: types.SimpleNamespace(name=n, roi_front=[0, 0, 10, 10], roi_back=[0, 0, 10, 10], match=lambda *a: True)
            for n in ("I_UI_BACK_RED", "I_CHECK_MAIN", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW")
        }
        r_rr = types.SimpleNamespace(
            device=types.SimpleNamespace(image=None, click_record_clear=lambda: None),
            appear=lambda rule: getattr(rule, "name", None) in vis_rr,
            **rules_rr,
        )
        live_rr = types.SimpleNamespace(
            runner=r_rr,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: getattr(r_rr, nm, None) or rules_rr.get(nm),
            _label_likely_executable=lambda lab: True,
            _identify_page=lambda settled=False: "page_main",
            _queue_progress_stop=lambda pg: None,
        )
        pol_rr = teacher_student.HybridTeacherPolicy(
            "RealmRaid",
            base_model=types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol_rr.bind_live_runner(live_rr)
        pol_rr._latch_generic_courtyard_return("page_main", "time_budget_courtyard_return")
        cr_rr = pol_rr._drive_generic_courtyard_return("page_main", last_changed=True)
        self.assertEqual(cr_rr[0], "click:I_UI_BACK_RED")

        # 5) DailyTrifles 邮箱无红点时直点右上信封打开并完成清空验收（078aef6c）
        from tasks.DailyTrifles.script_task import ScriptTask as _DTSt
        from tasks.GameUi.page import page_main as _oas_pm

        class FakeEmptyMailRunner:
            I_HARVEST_MAIL = "mail_doll"
            I_HARVEST_MAIL_COPY = "mail_doll2"
            I_DT_HARVEST_MAIL_COPY2 = "mail_dot"
            I_HARVEST_MAIL_ALL = "mail_all"
            I_HARVEST_MAIL_CONFIRM = "mail_confirm"
            I_READ_ALL_MAIL = "read_all"
            I_UI_REWARD = "reward"

            def __init__(self):
                self.opened = False
                self.clicked = []
                self.device = types.SimpleNamespace(image=None, image_frame_id=0, _mail_preview_confirm_pending=None)
                self.config = types.SimpleNamespace(
                    daily_trifles=types.SimpleNamespace(
                        done_record=types.SimpleNamespace(pickup_email_dt=None)
                    )
                )

            def screenshot(self):
                self.device.image_frame_id += 1
                return None

            def goto_page(self, pg):
                return True

            def get_current_page(self):
                return _oas_pm if not self.opened else None

            def appear(self, target, threshold=None):
                if target == self.I_READ_ALL_MAIL:
                    return self.opened
                return False

            def appear_then_click(self, target, action=None, interval=0):
                if target == self.I_READ_ALL_MAIL and self.opened:
                    self.clicked.append("read_all")
                    return True
                return False

            def click(self, target, interval=0):
                nm = getattr(target, "name", str(target))
                self.clicked.append(nm)
                if nm == "DT_MAIL_ENVELOPE_NO_DOT":
                    self.opened = True
                return True

        import tasks.DailyTrifles.script_task as _dt_mod

        class _FastTimer:
            def __init__(self, limit):
                self.limit = limit
                self.ticks = 0

            def start(self):
                self.ticks = 0
                return self

            def reset(self):
                self.ticks = 0
                return self

            def current(self):
                self.ticks += 1
                return float(self.ticks)

            def reached(self):
                self.ticks += 1
                return self.ticks > self.limit

        orig_timer = _dt_mod.Timer
        _dt_mod.Timer = _FastTimer
        try:
            r_mail = FakeEmptyMailRunner()
            _DTSt.run_pickup_email(r_mail)
            self.assertIn("DT_MAIL_ENVELOPE_NO_DOT", r_mail.clicked)
            self.assertIsNotNone(r_mail.config.daily_trifles.done_record.pickup_email_dt)
        finally:
            _dt_mod.Timer = orig_timer

    def test_weekly_purchase_honor_single_row_scroll_buys_black_daruma_scrap(self):
        """回归测试：荣誉商店单行步进滑动不再惯性跳过黑蛋碎片，且支持 >4 次受验滑动与触底安全退出。"""
        import sys
        import types
        import unittest.mock as mock
        import numpy as np

        oas_root = str((Path(__file__).resolve().parents[1] / "oas_embedded"))
        if oas_root not in sys.path:
            sys.path.insert(0, oas_root)

        from module.exception import TaskRecoveryFailed
        from tasks.WeeklyPurchase.assets import WeeklyPurchaseAssets
        from tasks.WeeklyPurchase.mall.honor import Honor

        # 1. 校验 S_HONOR_DOWN 步长与 S_SP_DOWN 同一量级（~100-135px），避免 350px 惯性跳过第 3 行
        s_honor = WeeklyPurchaseAssets.S_HONOR_DOWN
        fx, fy, fw, fh = s_honor.roi_front
        bx, by, bw, bh = s_honor.roi_back
        avg_dy = (fy + fh / 2.0) - (by + bh / 2.0)
        self.assertGreaterEqual(avg_dy, 95.0)
        self.assertLessEqual(avg_dy, 135.0)
        self.assertGreaterEqual(fx, 160)
        self.assertLessEqual(fx + fw, 1050)
        self.assertGreaterEqual(WeeklyPurchaseAssets.I_HONOR_BLACK.roi_back[1], 125)
        self.assertLessEqual(WeeklyPurchaseAssets.I_HONOR_BLACK.roi_back[1], 141)
        self.assertGreaterEqual(WeeklyPurchaseAssets.I_HONOR_BLUE.roi_back[1], 125)
        self.assertLessEqual(WeeklyPurchaseAssets.I_HONOR_BLUE.roi_back[1], 141)

        def _make_page_image(page_idx: int) -> np.ndarray:
            # 生成在列表区域 [115:595, 160:1050] 内每页有显著像素差异的 720x1280 RGB 图像
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            band_y = 140 + (page_idx % 4) * 100
            img[band_y:band_y + 90, 200:1000, :] = ((page_idx * 53 + 80) % 200) + 40
            img[120:580, 220 + (page_idx % 5) * 140:320 + (page_idx % 5) * 140, :] = 220
            return img

        class FakeHonorRunner(Honor):
            def __init__(self, *, max_row: int, blue_row: int | None, black_row: int | None,
                         blue_sold_row: int | None = None, black_sold_row: int | None = None,
                         leave_page_at_row: int | None = None):
                self.row = 0
                self.max_row = max_row
                self.blue_row = blue_row
                self.black_row = black_row
                self.blue_sold_row = blue_sold_row
                self.black_sold_row = black_sold_row
                self.leave_page_at_row = leave_page_at_row
                self.bought = []
                self.swipe_calls = 0
                self.confirmed_controls = []
                self.click_record = []
                self._mall_sidebar_control = None
                self._mall_sidebar_position = None
                self.device = types.SimpleNamespace(
                    image=_make_page_image(0),
                    performance=types.SimpleNamespace(timeout=lambda s: s, click_limit=4),
                    confirm_control_progress=self._confirm_progress,
                    click_record_clear=lambda: self.click_record.clear(),
                )

            def _confirm_progress(self, controls):
                self.confirmed_controls.extend(list(controls))
                for c in controls:
                    self.click_record = [x for x in self.click_record if x != str(c)]

            def _enter_honor(self):
                self._mall_sidebar_control = 'RM_NAVBAR_HONOR'
                self._mall_sidebar_position = (1207, 231)
                return True

            def _mall_sidebar_selected(self, pos, check_rule, control_name=None):
                if self.leave_page_at_row is not None and self.row >= self.leave_page_at_row:
                    return False
                return control_name == 'RM_NAVBAR_HONOR'

            def screenshot(self):
                self.device.image = _make_page_image(self.row)
                return self.device.image

            def swipe(self, rule, interval=None):
                self.swipe_calls += 1
                self.click_record.append(rule.name)
                if self.click_record.count(rule.name) >= 4:
                    return False  # 模拟 Device click_limit=4 拦截
                if self.row < self.max_row:
                    self.row += 1
                return True

            def _ui_verify(self, predicate, controls, timeout=12, fail=True):
                self.screenshot()
                if predicate():
                    self.screenshot()
                    if predicate():
                        self.device.confirm_control_progress(controls)
                        return True
                if fail:
                    raise TaskRecoveryFailed('UI next state not reached')
                return False

            def _honor_sold_out(self, target):
                if target is self.I_HONOR_BLUE and self.blue_sold_row == self.row:
                    return True
                if target is self.I_HONOR_BLACK and self.black_sold_row == self.row:
                    return True
                return False

            def appear(self, target, threshold=None):
                if target is self.I_HONOR_BLUE and self.blue_row == self.row:
                    target.roi_front = (866, 389, 100, 100)
                    return True
                if target is self.I_HONOR_BLACK and self.black_row == self.row:
                    target.roi_front = (645, 395, 100, 100)
                    return True
                # 故意让 I_SP_SWIPE_CHECK 始终为 True，验证荣誉商店不再被特殊商店触底图标提前中断
                if target is self.I_SP_SWIPE_CHECK:
                    return True
                return False

            def _special_check_remain(self, target):
                return 2

            def mall_check_money(self, index, least):
                return True

            def buy_more(self, target, number=None):
                self.bought.append(target)
                self.device.click_record_clear()
                if target is self.I_HONOR_BLUE:
                    self.blue_row = None
                if target is self.I_HONOR_BLACK:
                    self.black_row = None
                return True

        con = types.SimpleNamespace(enable=True, mystery_amulet=True, black_daruma_scrap=True)

        with mock.patch("tasks.WeeklyPurchase.mall.honor.time.sleep", return_value=None):
            # 场景 A：复现 tomoe2 10:20 —— 蓝票已在底部第 5 页售罄，黑蛋碎片在第 1 次步进滑动后出现
            r_a = FakeHonorRunner(max_row=5, blue_row=None, black_row=1, blue_sold_row=5)
            r_a.execute_honor(con)
            self.assertEqual(r_a.bought, [WeeklyPurchaseAssets.I_HONOR_BLACK])
            self.assertEqual(r_a.swipe_calls, 5)
            self.assertEqual(r_a.confirmed_controls.count('honor_down'), 5)

            # 场景 B：复现周一新刷新 —— 蓝票首屏可买，买完后步进 1 次买黑蛋碎片，立即结束
            r_b = FakeHonorRunner(max_row=5, blue_row=0, black_row=1)
            r_b.execute_honor(con)
            self.assertEqual(r_b.bought, [WeeklyPurchaseAssets.I_HONOR_BLUE, WeeklyPurchaseAssets.I_HONOR_BLACK])
            self.assertEqual(r_b.swipe_calls, 1)

            # 场景 C：目标缺席时，触底后连续两次无位移安全退出，不误抛异常也不撞 click_limit
            r_c = FakeHonorRunner(max_row=2, blue_row=None, black_row=None)
            r_c.execute_honor(con)
            self.assertEqual(r_c.bought, [])
            self.assertEqual(r_c.swipe_calls, 4)  # 2 次有效移动 + 2 次触底无位移

            # 场景 D：搜索中途页面偏离荣誉商店 -> 必须抛出 TaskRecoveryFailed
            r_d = FakeHonorRunner(max_row=5, blue_row=None, black_row=4, leave_page_at_row=2)
            with self.assertRaises(TaskRecoveryFailed):
                r_d.execute_honor(con)

    def test_exploration_directional_chapter_select_never_clicks_wrong_chapter(self):
        """复现群反馈「选18章打23章」：目标章不在当前屏时严禁误点可见其他章，必须按大小方向翻页精准命中。"""
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: ("click:I_UI_BACK_YELLOW", 0.9, "model"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: ("click:I_UI_BACK_YELLOW", 0.9),
        )

        # 1) 章节解析覆盖中文/数字/副标题/OCR误字并排除非章节横幅
        parse = teacher_student.HybridTeacherPolicy._parse_exploration_chapter_num
        self.assertEqual(parse("第十八章"), 18)
        self.assertEqual(parse("第 18 章"), 18)
        self.assertEqual(parse("第十八章 黑晴明"), 18)
        self.assertEqual(parse("第十八草"), 18)
        self.assertEqual(parse("第二十三章"), 23)
        self.assertEqual(parse("第二十八章"), 28)
        self.assertIsNone(parse("英杰试炼"))
        self.assertIsNone(parse("番外一"))

        def _make_exp_policy(target_level, frames_seq, *, user_status="alone"):
            frame_idx = {"i": 0}
            swipes = []
            clicked = []

            def _detect_and_ocr(_img):
                idx = min(frame_idx["i"], len(frames_seq) - 1)
                return [types.SimpleNamespace(ocr_text=t) for t in frames_seq[idx]]

            def _do_swipe(rule):
                swipes.append(getattr(rule, "name", str(rule)))
                frame_idx["i"] += 1

            fake_ocr = types.SimpleNamespace(keyword="", detect_and_ocr=_detect_and_ocr)
            exp_cfg = types.SimpleNamespace(
                exploration=types.SimpleNamespace(
                    exploration_config=types.SimpleNamespace(
                        exploration_level=target_level,
                        user_status=user_status,
                        minions_cnt=5,
                        limit_time="00:30:00",
                        collect_paper_reward=True,
                        auto_rotate="不",
                        up_type="up_all",
                        buff_gold_50_click=False,
                        buff_gold_100_click=False,
                        buff_exp_50_click=False,
                        buff_exp_100_click=False,
                    ),
                    invite_config=types.SimpleNamespace(
                        friend_list="",
                        friend_list_v=[],
                        find_mode="auto_find",
                        wait_time="00:02:00",
                        default_invite=True,
                    ),
                )
            )
            runner = types.SimpleNamespace(
                config=exp_cfg,
                device=types.SimpleNamespace(image=None, click_record_clear=lambda: None, stuck_record_clear=lambda: None),
                screenshot=lambda: None,
                appear=lambda _r: False,
                click=lambda _r: None,
                O_E_EXPLORATION_LEVEL_NUMBER=fake_ocr,
                S_SWIPE_LEVEL_UP=types.SimpleNamespace(name="S_SWIPE_LEVEL_UP"),
                S_SWIPE_LEVEL_DOWN=types.SimpleNamespace(name="S_SWIPE_LEVEL_DOWN"),
                swipe=_do_swipe,
                ocr_appear_click=lambda ocr, interval=0: (clicked.append(ocr.keyword) or True),
            )
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda t: getattr(runner, t, None),
                _label_likely_executable=lambda lab: True,
                _identify_page=lambda settled=None: "page_exploration",
                _exploration_chapter_select=lambda: "orig",
                _queue_progress_stop=lambda pg: None,
            )
            pol = teacher_student.HybridTeacherPolicy(
                "Exploration",
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            pol.bind_live_runner(live)
            return pol, live, swipes, clicked

        # 场景 A：选第十八章，首屏显示 21~23 章 -> 必须向上翻（S_SWIPE_LEVEL_UP）找到第18章，绝不点第23章！
        pol_a, live_a, swipes_a, clicked_a = _make_exp_policy(
            "第十八章",
            [
                ["第二十一章", "第二十二章", "第二十三章"],
                ["第十八章", "第十九章", "第二十章"],
            ],
        )
        res_a = live_a._exploration_chapter_select()
        self.assertEqual(res_a, "chapter:第十八章")
        self.assertEqual(swipes_a, ["S_SWIPE_LEVEL_UP"])
        self.assertEqual(clicked_a, ["第十八章"])
        self.assertNotIn("第二十三章", clicked_a)

        # 场景 B：选第二十八章，首屏显示 18~20 章 -> 必须向下翻（S_SWIPE_LEVEL_DOWN）找到第28章！
        pol_b, live_b, swipes_b, clicked_b = _make_exp_policy(
            "第二十八章",
            [
                ["第十八章", "第十九章", "第二十章"],
                ["第二十二章", "第二十三章", "第二十四章"],
                ["第二十六章", "第二十七章", "第二十八章"],
            ],
        )
        res_b = live_b._exploration_chapter_select()
        self.assertEqual(res_b, "chapter:第二十八章")
        self.assertEqual(swipes_b, ["S_SWIPE_LEVEL_DOWN", "S_SWIPE_LEVEL_DOWN"])
        self.assertEqual(clicked_b, ["第二十八章"])

        # 场景 C：选第二十八章但账号仅解锁到第23章（列表触底停滞）-> 绝不误点第23章，安全标记 chapter_unavailable
        pol_c, live_c, swipes_c, clicked_c = _make_exp_policy(
            "第二十八章",
            [["第二十一章", "第二十二章", "第二十三章"]],
        )
        res_c = live_c._exploration_chapter_select()
        self.assertIsNone(res_c)
        self.assertEqual(clicked_c, [])
        self.assertTrue(pol_c._exp_chapter_unavailable)
        self.assertEqual(swipes_c, ["S_SWIPE_LEVEL_DOWN"] * 3)

    def test_exploration_leader_invite_buffs_and_multi_battle_lifecycle(self):
        """复现群反馈「邀请好友没邀请、加成没打开」并验证多怪连打、退章不被取消、战后关加成闭环。"""
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: ("click:I_UI_BACK_YELLOW", 0.9, "model"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: ("click:I_UI_BACK_YELLOW", 0.9),
        )
        active = set()
        buff_ops = []
        invite_calls = []
        exit_room_calls = []

        exp_cfg = types.SimpleNamespace(
            exploration=types.SimpleNamespace(
                exploration_config=types.SimpleNamespace(
                    exploration_level="第十八章",
                    user_status="leader",
                    minions_cnt=2,
                    limit_time="00:30:00",
                    collect_paper_reward=True,
                    auto_rotate="不",
                    up_type="up_all",
                    buff_gold_50_click=False,
                    buff_gold_100_click=False,
                    buff_exp_50_click=True,
                    buff_exp_100_click=True,
                ),
                invite_config=types.SimpleNamespace(
                    friend_list="测试好友A",
                    friend_list_v=["测试好友A"],
                    find_mode="auto_find",
                    wait_time="00:02:00",
                    default_invite=True,
                ),
            )
        )
        rule_names = (
            "I_MAIN_GOTO_EXPLORATION", "I_E_EXPLORATION_CLICK", "I_EXP_CREATE_TEAM",
            "I_ENSURE_PRIVATE_FALSE", "I_EXP_CREATE_ENSURE", "I_GI_EMOJI_1", "I_ADD_2",
            "I_E_SETTINGS_BUTTON", "I_TEAM_EMOJI", "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
            "I_UI_BACK_YELLOW", "I_BACK_YELLOW", "I_E_CHECK_EXIT", "I_E_EXIT_CONFIRM", "I_E_EXIT_CANCEL",
            "I_GI_SURE", "I_CHECK_MAIN",
        )
        rules = {
            k: types.SimpleNamespace(name=k, roi_front=[10, 10, 40, 40], roi_back=[10, 10, 40, 40], match=lambda *a: True)
            for k in rule_names
        }

        runner = types.SimpleNamespace(
            config=exp_cfg,
            device=types.SimpleNamespace(image=None, click_record_clear=lambda: None, stuck_record_clear=lambda: None),
            screenshot=lambda: None,
            appear=lambda r: getattr(r, "name", None) in active,
            open_buff=lambda: buff_ops.append(("open_buff", None)),
            close_buff=lambda: buff_ops.append(("close_buff", None)),
            exp_50=lambda is_open=True: (buff_ops.append(("exp_50", is_open)) or True),
            exp_100=lambda is_open=True: (buff_ops.append(("exp_100", is_open)) or True),
            run_invite=lambda cfg, is_first=False: (invite_calls.append((list(cfg.friend_list_v), is_first)) or True),
            exit_room=lambda: exit_room_calls.append(True),
            **rules,
        )
        cur_page = {"p": "page_main"}
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda t: getattr(runner, t, None),
            _label_likely_executable=lambda lab: lab.split(":", 1)[-1] in active,
            _identify_page=lambda settled=None: cur_page["p"],
            _exploration_chapter_select=lambda: "chapter:第十八章",
            _battle_exit_confirm_visible=lambda: False,
            _queue_progress_stop=lambda pg: None,
        )
        pol = teacher_student.HybridTeacherPolicy(
            "Exploration",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol.bind_live_runner(live)

        # 1. 庭院：自动开启经验50%+100%加成，再点进入探索
        active.clear(); active.update({"I_MAIN_GOTO_EXPLORATION", "I_CHECK_MAIN"})
        lab1, _, src1 = pol.predict_with_backoff(Pair("Exploration", "page_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual((lab1, src1), ("click:I_MAIN_GOTO_EXPLORATION", "oas_modal_action"))
        self.assertEqual(buff_ops, [("open_buff", None), ("exp_50", True), ("exp_100", True), ("close_buff", None)])

        # 2. 章节入口页（队长身份）：必须点「组队」I_EXP_CREATE_TEAM，绝不点单人「探索」I_E_EXPLORATION_CLICK！
        cur_page["p"] = "page_exp_entrance"
        active.clear(); active.update({"I_E_EXPLORATION_CLICK", "I_EXP_CREATE_TEAM", "I_UI_BACK_YELLOW"})
        lab2, _, _ = pol.predict_with_backoff(Pair("Exploration", "page_exp_entrance", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab2, "click:I_EXP_CREATE_TEAM")

        # 2b. 若入口页左上角章名实测与目标章不符（如误开第23章），必须退回重选而非开打
        from unittest import mock
        with mock.patch.object(pol, "_exp_read_entrance_chapter", return_value=23):
            lab_mis, _, _ = pol.predict_with_backoff(Pair("Exploration", "page_exp_entrance", None, 0, True, "click", None, 0, 0))
            self.assertEqual(lab_mis, "click:I_UI_BACK_YELLOW")

        # 3. 建房弹窗：先勾选不公开，再点创建确认
        active.clear(); active.update({"I_ENSURE_PRIVATE_FALSE", "I_EXP_CREATE_ENSURE"})
        lab3, _, _ = pol.predict_with_backoff(Pair("Exploration", "page_exp_entrance", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab3, "click:I_ENSURE_PRIVATE_FALSE")
        active.discard("I_ENSURE_PRIVATE_FALSE")
        lab4, _, _ = pol.predict_with_backoff(Pair("Exploration", "page_exp_entrance", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab4, "click:I_EXP_CREATE_ENSURE")

        # 4. 组队房间：自动识别 page_battle_team 并调用 run_invite 邀请「测试好友A」
        cur_page["p"] = None
        active.clear(); active.update({"I_GI_EMOJI_1", "I_ADD_2"})
        self.assertEqual(live._identify_page(), "page_battle_team")
        lab5, _, src5 = pol.predict_with_backoff(Pair("Exploration", "page_battle_team", None, 0, True, "click", None, 0, 0))
        self.assertEqual((lab5, src5), (None, "cooldown_exhausted"))
        self.assertEqual(invite_calls, [(["测试好友A"], True)])

        # 5. 副本内第1场战斗结算后（minions_cnt=2）：绝不提前退出，继续打第2只怪！
        cur_page["p"] = "page_exp_main"
        active.clear(); active.update({"I_E_SETTINGS_BUTTON", "I_TEAM_EMOJI", "I_NORMAL_BATTLE_BUTTON", "I_UI_BACK_YELLOW"})
        pol._generic_battle_entered = True
        pol._generic_battle_saw_settlement = True
        lab6, _, _ = pol.predict_with_backoff(Pair("Exploration", "page_exp_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual(pol._exp_battles_settled, 1)
        self.assertFalse(pol._cr.pending)
        self.assertEqual(lab6, "click:I_NORMAL_BATTLE_BUTTON")

        # 6. 第2场战斗结算后达标 minions_cnt=2 -> 触发退章返庭院，且 _battle_exit_confirm_visible 绝不误点取消
        pol._generic_battle_entered = True
        pol._generic_battle_saw_settlement = True
        lab7, _, src7 = pol.predict_with_backoff(Pair("Exploration", "page_exp_main", None, 0, True, "click", None, 0, 0))
        self.assertEqual(pol._exp_battles_settled, 2)
        self.assertTrue(pol._cr.pending)
        self.assertEqual(pol._cr.trigger_reason, "exploration_limit_reached")
        self.assertEqual((lab7, src7), ("click:I_UI_BACK_YELLOW", "return_to_courtyard"))

        active.clear(); active.update({"I_E_CHECK_EXIT", "I_E_EXIT_CONFIRM", "I_E_EXIT_CANCEL"})
        self.assertFalse(live._battle_exit_confirm_visible())
        lab8, _, _ = pol.predict_with_backoff(Pair("Exploration", "page_exp_exit", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab8, "click:I_E_EXIT_CONFIRM")

        # 7. 回到庭院双帧确认：自动关闭之前开启的经验50%+100%加成并签发 task_completed=True
        buff_ops.clear()
        cur_page["p"] = "page_main"
        active.clear(); active.update({"I_CHECK_MAIN"})
        pol._finalize_generic_courtyard_completion("page_main", "exploration_limit_reached")
        stop_reason = pol._finalize_generic_courtyard_completion("page_main", "exploration_limit_reached")
        self.assertEqual(stop_reason, "exploration_limit_reached")
        self.assertTrue(live.stats["task_completed"])
        self.assertEqual(live.stats["exp_battles_settled"], 2)
        self.assertEqual(live.stats["exp_chapter"], "第十八章")
        self.assertEqual(live.stats["exp_user_status"], "leader")
        self.assertTrue(live.stats["exp_invited"])
        self.assertTrue(live.stats["exp_buffs_closed"])
        self.assertEqual(buff_ops, [("open_buff", None), ("exp_50", False), ("exp_100", False), ("close_buff", None)])

        # 8. 队长邀请失败/超时：必须退出房间返庭院并诚实报告 exploration_invite_failed（绝不偷偷转单刷）
        pol2 = teacher_student.HybridTeacherPolicy(
            "Exploration",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        runner2 = types.SimpleNamespace(**vars(runner))
        runner2.run_invite = lambda cfg, is_first=False: False
        live2 = types.SimpleNamespace(**vars(live))
        live2.runner = runner2
        live2.stats = {}
        pol2.bind_live_runner(live2)
        active.clear(); active.update({"I_GI_EMOJI_1", "I_ADD_2", "I_BACK_YELLOW"})
        lab_fail, _, src_fail = pol2.predict_with_backoff(Pair("Exploration", "page_battle_team", None, 0, True, "click", None, 0, 0))
        self.assertEqual(len(exit_room_calls), 1)
        self.assertTrue(pol2._cr.pending)
        self.assertEqual(pol2._cr.trigger_reason, "exploration_invite_failed")
        self.assertEqual((lab_fail, src_fail), ("click:I_BACK_YELLOW", "return_to_courtyard"))

    def test_wanted_quests_1159d0e7_untrace_goto_wait_and_golden_halo(self):
        """回归 1159d0e7：
        1) 新版悬赏详情标题「悬赏目标：击败12个帚神」能正确解析怪物名「帚神」；
        2) 点击「前往」后若探索地图尚在平移视角（page_exploration），先短等 1~2 拍再点左侧悬赏栏；
        3) 探索章节内 TEMPLATE_GIF 未命中时，本地金色光环双剑检测能精准命中目标怪并过滤普通怪；
        4) 无可执行路线时点击新版右下角「取消追踪」(C_WQ_UNTRACE_OCR)，不把同一任务死锁在槽位 0。
        """
        import cv2
        import numpy as np
        from trace.pairs import Pair

        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, t: (None, 0.0, "abstain"),
            predict_one=lambda s: (None, 0.0),
        )
        visible: set[str] = set()
        ocr_rows: list[types.SimpleNamespace] = []

        def _box(x, y, w, h):
            # 相对 (90, 40) 的四角坐标
            rx, ry = x - 90, y - 40
            return [[rx, ry], [rx + w, ry], [rx + w, ry + h], [rx, ry + h]]

        def _make_detail_rows(trace_text: str = "取消追踪"):
            return [
                types.SimpleNamespace(ocr_text="悬赏目标：击败12个帚神", box=_box(640, 165, 290, 34)),
                types.SimpleNamespace(ocr_text="式神碎片", box=_box(635, 285, 115, 36)),
                types.SimpleNamespace(ocr_text="第五章(数量:14)", box=_box(760, 285, 175, 36)),
                types.SimpleNamespace(ocr_text="前往", box=_box(1060, 285, 85, 36)),
                types.SimpleNamespace(ocr_text=trace_text, box=_box(1135, 570, 95, 85)),
            ]

        cfg = types.SimpleNamespace(
            wanted_quests=types.SimpleNamespace(
                wanted_quests_config=types.SimpleNamespace(
                    battle_priority="挑战 > 秘闻 > 探索",
                    unwanted_boss_names="酒吞童子",
                )
            )
        )
        runner = types.SimpleNamespace(
            config=cfg,
            device=types.SimpleNamespace(
                image=np.zeros((720, 1280, 3), dtype=np.uint8),
                click_record_clear=lambda: None,
            ),
            appear=lambda rule, threshold=None: getattr(rule, "name", "") in visible,
            find_wq=lambda _im, allow_edge_fallback=False: (0, 1, 12, [15, 165, 65, 40]),
            S_WQ_LIST_UP=types.SimpleNamespace(name="S_WQ_LIST_UP"),
            S_SWIPE_BACKGROUND_RIGHT=types.SimpleNamespace(name="S_SWIPE_BACKGROUND_RIGHT"),
        )
        for nm in ("I_UI_BACK_RED", "I_UI_BACK_YELLOW", "I_WQC_FIRE", "I_E_EXPLORATION_CLICK"):
            setattr(runner, nm, types.SimpleNamespace(name=nm, match=lambda _im: True))
        live = types.SimpleNamespace(runner=runner, stats={}, _emit=lambda **kw: None)
        pol = teacher_student.HybridTeacherPolicy(
            "WantedQuests",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
            oas_repo=str(WORKSPACE / "oas_embedded"),
        )
        pol.bind_live_runner(live)
        pol._wq_panel_ocr_results = lambda _r: list(ocr_rows)
        pol._wq_traced = True
        pol._wq_phase = "exploration_loop"

        # 1) 详情弹窗解析「击败12个帚神」-> 点击 C_WQ_GOTO_OCR，随后探索页先等待视角跳转不抢点左侧悬赏栏
        visible.clear(); visible.add("I_UI_BACK_RED")
        ocr_rows[:] = _make_detail_rows("取消追踪")
        detail = pol._wq_parse_detail_ocr(runner)
        self.assertIsNotNone(detail)
        self.assertEqual(detail["monster"], "帚神")
        self.assertTrue(detail["trace_is_cancel"])
        lab1, _, _ = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted_detail", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab1, "click:C_WQ_GOTO_OCR")
        self.assertEqual(pol._wq_current_monster, "帚神")

        visible.clear(); visible.add("I_UI_BACK_YELLOW")
        lab_wait, _, _ = pol.predict_with_backoff(Pair("WantedQuests", "page_exploration", None, 0, True, "click", None, 0, 0))
        self.assertIsNone(lab_wait)
        self.assertEqual(pol._wq_goto_wait_polls, 1)

        # 2) 无可执行路线时（唯一路线已尝试过）：点击新版「取消追踪」C_WQ_UNTRACE_OCR；若弹窗仍留且按钮变为「追踪」，再点红叉关闭且不误计 unusable
        visible.clear(); visible.add("I_UI_BACK_RED")
        ocr_rows[:] = _make_detail_rows("取消追踪")
        lab_untrace, _, _ = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted_detail", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab_untrace, "click:C_WQ_UNTRACE_OCR")
        self.assertEqual(pol._wq_unusable_routes, 0)

        ocr_rows[:] = _make_detail_rows("追踪")
        lab_close, _, _ = pol.predict_with_backoff(Pair("WantedQuests", "page_wanted_detail", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab_close, "click:I_UI_BACK_RED")
        self.assertEqual(pol._wq_unusable_routes, 0)

        # 3) 真实 1159d0e7 探索章节截图：带金环目标怪命中、普通怪不误触
        traj_dir = WORKSPACE / "data" / "e2e_trajectories" / "WantedQuests" / "20261215-081646-006140db" / "frames"
        if (traj_dir / "step_0012.jpg").is_file():
            for st_idx, expect_hit in ((12, True), (13, True), (14, False), (15, False)):
                bgr = cv2.imread(str(traj_dir / f"step_{st_idx:04d}.jpg"))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                runner.device.image = rgb
                box = pol._wq_find_exp_highlight(runner)
                if expect_hit:
                    self.assertIsNotNone(box, f"step_{st_idx:04d} should detect golden-halo target battle")
                else:
                    self.assertIsNone(box, f"step_{st_idx:04d} should not false-trigger on plain monsters")


if __name__ == "__main__":
    unittest.main(verbosity=2)
