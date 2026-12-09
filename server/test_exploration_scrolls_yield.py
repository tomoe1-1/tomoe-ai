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
        self.assertNotIn("trigger_task", st)


if __name__ == "__main__":
    unittest.main()
