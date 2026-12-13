from __future__ import annotations

import datetime
import types
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.teacher_student import HybridTeacherPolicy


class _DummyRunner:
    def __init__(self, scrolls=(25, 5, 30), scrolls_enable=True, scrolls_cd="00 00:30:00", scrolls_threshold=25):
        self._scrolls = scrolls
        self.device = types.SimpleNamespace(image=None)
        self.config = types.SimpleNamespace(
            exploration=types.SimpleNamespace(
                exploration_config=types.SimpleNamespace(
                    minions_cnt=60,
                    limit_time="00:30:00",
                    exploration_level="第二十八章",
                    user_status="alone",
                    auto_rotate="是",
                    choose_rarity="N卡",
                    up_type="up_all",
                    collect_paper_reward=True,
                ),
                scrolls=types.SimpleNamespace(
                    scrolls_enable=scrolls_enable,
                    scrolls_cd=scrolls_cd,
                    scrolls_threshold=scrolls_threshold,
                ),
            )
        )

    def _read_realm_raid_scrolls(self, _pg_obj):
        return self._scrolls


class _DummyLive:
    def __init__(self, runner):
        self.runner = runner
        self.stats = {}
        self.events = []

    def _emit(self, **kwargs):
        self.events.append(kwargs)


class ExplorationScrollsYieldTests(unittest.TestCase):
    def _make_agent(self, runner):
        agent = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        agent.task = "Exploration"
        agent.live = _DummyLive(runner)
        agent._cr = types.SimpleNamespace(
            pending=True,
            steps=1,
            trigger_reason="exploration_scrolls_threshold",
            verified=False,
            completed_emitted=False,
        )
        agent._confirm_courtyard_dual_frame = lambda pg: pg == "page_main"
        agent._exp_battles_fought = 0
        agent._exp_battles_settled = 0
        agent._exp_buffs_opened = []
        agent._post_task_buffs_closed = False
        agent._exp_invited_once = False
        agent._exp_scrolls_yield = None
        agent._generic_battle_entered = False
        agent._generic_battle_saw_settlement = False
        agent._battle_victory_or_defeat_seen = False
        agent._last_battle_outcome = None
        agent._emit = lambda **kw: agent.live.events.append(kw)
        agent._exp_ensure_buffs_closed = lambda _r: None
        agent._exp_target_chapter = lambda _r: (28, "第二十八章")
        agent._exp_user_status = lambda _r: "alone"
        return agent

    def test_scrolls_threshold_zero_battles_emits_incomplete_and_realm_raid_trigger(self):
        runner = _DummyRunner(scrolls=(25, 5, 30), scrolls_cd="00 00:30:00", scrolls_threshold=25)
        agent = self._make_agent(runner)
        agent._exp_scrolls_yield = {
            "current": 25,
            "total": 30,
            "threshold": 25,
            "cd_seconds": 1800,
            "trigger_task": "RealmRaid",
        }
        reason = agent._finalize_generic_courtyard_completion("page_main", "exploration_scrolls_threshold")
        st = agent.live.stats
        self.assertEqual(reason, "exploration_scrolls_threshold")
        self.assertIs(st["task_completed"], False)
        self.assertIs(st["battle_settlement_verified"], False)
        self.assertEqual(st["trigger_task"], "RealmRaid")
        self.assertEqual(st["trigger_task_reason"], "exploration_scrolls_threshold")
        self.assertEqual(st["next_run_source"], "exploration_scrolls_yield")
        self.assertEqual(st["next_run_seconds"], 1800)
        self.assertEqual(st["exp_scrolls_current"], 25)
        self.assertEqual(st["exp_scrolls_total"], 30)
        self.assertTrue(st.get("recommended_next_run"))

    def test_scrolls_threshold_mid_run_with_battles_still_not_completed(self):
        runner = _DummyRunner(scrolls=(26, 4, 30), scrolls_cd=datetime.timedelta(minutes=45), scrolls_threshold=25)
        agent = self._make_agent(runner)
        agent._exp_battles_fought = 12
        agent._exp_battles_settled = 12
        agent._generic_battle_entered = True
        agent._generic_battle_saw_settlement = True
        agent._exp_scrolls_yield = {
            "current": 26,
            "total": 30,
            "threshold": 25,
            "cd_seconds": 2700,
            "trigger_task": "RealmRaid",
        }
        agent._finalize_generic_courtyard_completion("page_main", "exploration_scrolls_threshold")
        st = agent.live.stats
        self.assertIs(st["task_completed"], False)
        self.assertEqual(st["trigger_task"], "RealmRaid")
        self.assertEqual(st["next_run_seconds"], 2700)

    def test_limit_reached_with_battles_marks_completed_without_trigger(self):
        runner = _DummyRunner(scrolls=(10, 20, 30))
        agent = self._make_agent(runner)
        agent._exp_battles_fought = 60
        agent._exp_battles_settled = 60
        agent._generic_battle_entered = True
        agent._generic_battle_saw_settlement = True
        agent._finalize_generic_courtyard_completion("page_main", "exploration_limit_reached")
        st = agent.live.stats
        self.assertIs(st["task_completed"], True)
        self.assertIs(st["battle_settlement_verified"], True)
        self.assertEqual(st["exp_minions_target"], 60)
        self.assertNotIn("trigger_task", st)

    def test_budget_done_and_partial_limit_reached_never_mark_completed(self):
        runner = _DummyRunner(scrolls=(10, 20, 30))
        # 1. 复现 9a8f3fc2：打到 47/60 只怪触发 exploration_budget_done 绝不可标记完成
        agent = self._make_agent(runner)
        agent._exp_battles_fought = 47
        agent._exp_battles_settled = 47
        agent._generic_battle_entered = True
        agent._generic_battle_saw_settlement = True
        agent._finalize_generic_courtyard_completion("page_main", "exploration_budget_done")
        st = agent.live.stats
        self.assertIs(st["task_completed"], False)
        self.assertIs(st["battle_settlement_verified"], False)
        self.assertEqual(st["exp_battles_settled"], 47)
        self.assertEqual(st["exp_minions_target"], 60)

        # 2. 即使上游误传 exploration_limit_reached 或 battle_settled，只要未打满 60 只也不可标记完成
        for bad_reason in ("exploration_limit_reached", "battle_settled", "exploration_chapter_not_found", "exploration_exit_chapter_failed"):
            agent2 = self._make_agent(runner)
            agent2._exp_battles_fought = 18
            agent2._exp_battles_settled = 18
            agent2._generic_battle_entered = True
            agent2._generic_battle_saw_settlement = True
            agent2._finalize_generic_courtyard_completion("page_main", bad_reason)
            self.assertIs(agent2.live.stats["task_completed"], False, msg=bad_reason)
            self.assertIs(agent2.live.stats["battle_settlement_verified"], False, msg=bad_reason)

    def test_worker_exploration_action_budget_scales_with_minions_cnt(self):
        from tools.model_run_worker import _resolve_exploration_action_budget

        runner60 = _DummyRunner()
        inst60 = types.SimpleNamespace(runner=runner60)
        args = types.SimpleNamespace(oas=str(ROOT / "oas_embedded"), config="tomoe2")
        budget60 = _resolve_exploration_action_budget(inst60, args, 20)
        self.assertGreaterEqual(budget60, 520)

        runner100 = _DummyRunner()
        runner100.config.exploration.exploration_config.minions_cnt = 100
        inst100 = types.SimpleNamespace(runner=runner100)
        budget100 = _resolve_exploration_action_budget(inst100, args, 20)
        self.assertGreaterEqual(budget100, 840)

    def test_completion_verifier_rejects_partial_exploration_even_with_stale_flag(self):
        from server import completion

        now = 1796795000.0
        def _make_rec(reason: str, settled: int, target: int, completed_flag: bool):
            stats = {
                "actions": 175,
                "settlement": settled,
                "battle_entered": True,
                "battle_settlement_observed": True,
                "battle_settlement_verified": completed_flag,
                "courtyard_verified": True,
                "exp_battles_fought": settled,
                "exp_battles_settled": settled,
                "exp_minions_target": target,
                "task_completed": completed_flag,
                "reason": reason,
                "page": "page_main",
                "cleanup": {"state": "courtyard_observed", "at_courtyard": True, "attempted": True},
            }
            events = [
                {"type": "start", "run_id": "r_exp", "task": "Exploration", "config": "tomoe2", "mode": "model", "ts": now - 600},
                {"type": "exploration_battle_done", "run_id": "r_exp", "task": "Exploration", "config": "tomoe2", "battles_settled": settled, "minions_cnt": target, "ts": now - 20},
                {"type": "action", "run_id": "r_exp", "task": "Exploration", "config": "tomoe2", "page": "page_main", "ts": now - 10},
                {"type": "done", "terminal": True, "run_id": "r_exp", "task": "Exploration", "config": "tomoe2", "reason": reason, "stats": stats, "ts": now - 5},
            ]
            return {
                "id": "r_exp",
                "task": "Exploration",
                "config": "tomoe2",
                "mode": "model",
                "status": "finished",
                "started": now - 605,
                "finished": now - 2,
                "worker_alive": False,
                "stats": stats,
                "events": events,
            }

        # 47/60 + exploration_budget_done（即便旧数据带 task_completed=True）必须拒绝认证为完成
        v_budget = completion.verify_record(
            _make_rec("exploration_budget_done", 47, 60, True),
            expected_id="r_exp", expected_task="Exploration", expected_config="tomoe2", now=now,
        )
        self.assertEqual(v_budget["state"], "needs_verification")
        self.assertIn("exploration_incomplete", v_budget["issues"])

        # 47/60 + exploration_limit_reached（未达目标只数）必须拒绝认证为完成
        v_short = completion.verify_record(
            _make_rec("exploration_limit_reached", 47, 60, True),
            expected_id="r_exp", expected_task="Exploration", expected_config="tomoe2", now=now,
        )
        self.assertEqual(v_short["state"], "needs_verification")
        self.assertIn("exploration_target_not_reached", v_short["issues"])

        # 60/60 + exploration_limit_reached + 回庭院 -> 正常通过完成验收
        v_ok = completion.verify_record(
            _make_rec("exploration_limit_reached", 60, 60, True),
            expected_id="r_exp", expected_task="Exploration", expected_config="tomoe2", now=now,
        )
        self.assertEqual(v_ok["state"], "completed")

    def test_early_exit_paths_with_partial_battles_do_not_fake_limit_reached(self):
        import time
        from trace.pairs import Pair

        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: ("click:I_UI_BACK_YELLOW", 0.9, "model"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: ("click:I_UI_BACK_YELLOW", 0.9),
        )
        runner = _DummyRunner(scrolls=(10, 20, 30), scrolls_enable=False)
        runner.appear = lambda _r: False
        runner.screenshot = lambda: None
        runner.device = types.SimpleNamespace(
            image=None, click_record_clear=lambda: None, stuck_record_clear=lambda: None
        )
        runner.I_UI_BACK_YELLOW = types.SimpleNamespace(name="I_UI_BACK_YELLOW", roi_front=[0, 0, 10, 10])
        runner.I_CHECK_MAIN = types.SimpleNamespace(name="I_CHECK_MAIN", roi_front=[0, 0, 10, 10])
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda t: getattr(runner, t, None),
            _label_likely_executable=lambda lab: True,
            _identify_page=lambda settled=None: "page_exploration",
            _exploration_chapter_select=lambda: None,
            _battle_exit_confirm_visible=lambda: False,
            _queue_progress_stop=lambda pg: None,
            _emit=lambda **kw: None,
        )

        # 1. 打了 10/60 只怪后章节不可用 -> 必须报 exploration_chapter_not_found，绝不伪造 exploration_limit_reached
        pol = HybridTeacherPolicy(
            "Exploration",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol.bind_live_runner(live)
        pol._exp_battles_settled = 10
        pol._exp_chapter_unavailable = True
        pol.predict_with_backoff(Pair("Exploration", "page_exploration", None, 0, True, "click", None, 0, 0))
        self.assertEqual(pol._cr.trigger_reason, "exploration_chapter_not_found")

        # 2. 打了 10/60 只怪但内部 time_budget 先于用户 limit_time(1800s) 到期 -> 必须报 time_budget_courtyard_return
        pol2 = HybridTeacherPolicy(
            "Exploration",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol2.bind_live_runner(live)
        pol2._exp_battles_settled = 10
        pol2._effective_time_budget_s = lambda: 600.0
        pol2._started_monotonic = time.monotonic() - 580.0
        pol2.predict_with_backoff(Pair("Exploration", "page_exploration", None, 0, True, "click", None, 0, 0))
        self.assertEqual(pol2._cr.trigger_reason, "time_budget_courtyard_return")
        self.assertFalse(pol2._exp_hit_configured_time_limit)


if __name__ == "__main__":
    unittest.main()
