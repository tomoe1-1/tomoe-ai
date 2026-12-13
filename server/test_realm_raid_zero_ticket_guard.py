import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.teacher_student import HybridTeacherPolicy


class _DummyState:
    def __init__(self, page="page_realm_raid", prev_target=None, last_changed=None):
        self.page = page
        self.prev_target = prev_target
        self.last_changed = last_changed
        self.steps_in_page = 1


class _FakeOcr:
    def __init__(self, readings):
        self._readings = list(readings)
        self.calls = 0

    def ocr(self, _img):
        idx = min(self.calls, len(self._readings) - 1)
        self.calls += 1
        return self._readings[idx]


class _FakeDevice:
    def __init__(self, image=object()):
        self.image = image
        self.click_record = ["x"]


class _FakeRunner:
    def __init__(self, o_number=None, image=object()):
        self.device = _FakeDevice(image=image)
        if o_number is not None:
            self.O_NUMBER = o_number
        self.screenshot_calls = 0

    def screenshot(self):
        self.screenshot_calls += 1
        return self.device.image


class _FakeLive:
    def __init__(self, runner):
        self.runner = runner
        self.stats = {}
        self._rr_no_target = False


def _make_adapter(visible_rules, o_number=None, image=object()):
    runner = _FakeRunner(o_number=o_number, image=image)
    live = _FakeLive(runner)
    adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
    adapter.task = "RealmRaid"
    adapter.oas_repo = ROOT / "oas_embedded"
    adapter.live = live
    adapter._cr = types.SimpleNamespace(
        pending=False,
        trigger_reason="",
        trigger_hook="",
        steps=0,
        max_steps=8,
        completed_emitted=False,
    )
    adapter._predict_calls = 0
    adapter._started_monotonic = 1e18
    adapter._inner_non_main_steps = 0
    adapter._visited_target_page = False
    adapter._target_page_steps = 0
    adapter._generic_battle_saw_settlement = False
    adapter._rr_zero_ticket_polls = 0
    adapter._rr_fire_unchanged = 0
    adapter._recent_actions = []
    adapter._page_action_counts = {}
    adapter._emitted = []

    visible_set = set(visible_rules)
    adapter._commit_pending_if_verified = lambda _s: None
    adapter._handle_wanted_invite_if_open = lambda: False
    adapter._confirm_oas_page_progress = lambda *a, **kw: None
    adapter._handle_battle_phase = lambda _p: None
    adapter._handle_task_oas_lifecycle = lambda _s, _p: None
    adapter._any_battle_or_settlement_visible = lambda: False
    adapter._get_target_pages = lambda: ("page_realm_raid",)
    adapter._effective_time_budget_s = lambda: 9999.0
    adapter._rule_appears = lambda *names: any(n in visible_set for n in names)
    adapter._unban_labels = lambda *a, **kw: None
    adapter._clear_device_click_history = lambda: runner.device.click_record.clear()
    adapter._emit = lambda **kw: adapter._emitted.append(kw)
    adapter._drive_generic_courtyard_return = (
        lambda page, last_changed=None: ("click:I_UI_BACK_RED", 0.96, "return_to_courtyard")
        if adapter._cr.pending
        else None
    )
    return adapter, runner, live


class TestRealmRaidZeroTicketGuard(unittest.TestCase):
    def test_zero_tickets_immediately_returns_to_courtyard(self):
        ocr = _FakeOcr([(0, 30, 30)])
        adapter, _runner, live = _make_adapter(
            visible_rules={"I_MEDAL_0", "I_UI_BACK_RED"},
            o_number=ocr,
        )
        lab, conf, src = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab, "click:I_UI_BACK_RED")
        self.assertEqual(src, "return_to_courtyard")
        self.assertTrue(adapter._cr.pending)
        self.assertEqual(adapter._cr.trigger_reason, "ticket_insufficient")
        self.assertTrue(live._rr_no_target)
        self.assertEqual(live.stats.get("ticket_insufficient"), 1)

    def test_positive_tickets_proceeds_with_medal_and_fire(self):
        ocr = _FakeOcr([(5, 25, 30), (5, 25, 30)])
        adapter, runner, live = _make_adapter(
            visible_rules={"I_MEDAL_0"},
            o_number=ocr,
        )
        lab1, _c1, src1 = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab1, "click:I_MEDAL_0")
        self.assertEqual(src1, "oas_modal_action")
        self.assertFalse(adapter._cr.pending)
        self.assertFalse(live._rr_no_target)

        # Popup opens with I_FIRE
        adapter._rule_appears = lambda *names: any(n in {"I_FIRE", "I_MEDAL_0"} for n in names)
        runner.device.click_record = ["keep_me"]
        lab2, _c2, src2 = adapter.predict_with_backoff(
            _DummyState(page="page_realm_raid", prev_target="I_MEDAL_0", last_changed=True)
        )
        self.assertEqual(lab2, "click:I_FIRE")
        self.assertEqual(src2, "oas_modal_action")
        # Clicking I_FIRE must NOT wipe device.click_record so ClickResponseUnchanged stays intact
        self.assertEqual(runner.device.click_record, ["keep_me"])

    def test_transient_zero_ocr_reverified_before_stopping(self):
        class _FakeArray:
            ndim = 3

        ocr = _FakeOcr([(0, 30, 30), (2, 28, 30)])
        adapter, runner, _live = _make_adapter(
            visible_rules={"I_MEDAL_0"},
            o_number=ocr,
            image=_FakeArray(),
        )
        with patch("server.teacher_student.time.sleep", return_value=None):
            lab, _conf, src = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(runner.screenshot_calls, 1)
        self.assertEqual(ocr.calls, 2)
        self.assertEqual(lab, "click:I_MEDAL_0")
        self.assertEqual(src, "oas_modal_action")
        self.assertFalse(adapter._cr.pending)

    def test_inert_fire_loop_stops_and_returns_courtyard_when_ocr_unreadable(self):
        # OCR occluded / returns (0, 0, 0) -> must NOT stop on OCR alone,
        # but must stop after 2 consecutive unchanged I_FIRE clicks instead of circuit_breaker.
        ocr = _FakeOcr([(0, 0, 0)])
        adapter, _runner, live = _make_adapter(
            visible_rules={"I_FIRE", "I_MEDAL_0"},
            o_number=ocr,
        )
        # 1st click after opening modal
        lab1, _, src1 = adapter.predict_with_backoff(
            _DummyState(page="page_realm_raid", prev_target="I_MEDAL_0", last_changed=True)
        )
        self.assertEqual(lab1, "click:I_FIRE")
        self.assertEqual(src1, "oas_modal_action")
        self.assertEqual(adapter._rr_fire_unchanged, 0)

        # 2nd click: 1st unchanged response -> allows 1 retry
        lab2, _, src2 = adapter.predict_with_backoff(
            _DummyState(page="page_realm_raid", prev_target="I_FIRE", last_changed=False)
        )
        self.assertEqual(lab2, "click:I_FIRE")
        self.assertEqual(src2, "oas_modal_action")
        self.assertEqual(adapter._rr_fire_unchanged, 1)

        # 3rd step: 2nd consecutive unchanged response -> stops & returns to courtyard
        lab3, _, src3 = adapter.predict_with_backoff(
            _DummyState(page="page_realm_raid", prev_target="I_FIRE", last_changed=False)
        )
        self.assertEqual(lab3, "click:I_UI_BACK_RED")
        self.assertEqual(src3, "return_to_courtyard")
        self.assertTrue(adapter._cr.pending)
        self.assertEqual(adapter._cr.trigger_reason, "ticket_insufficient")
        self.assertTrue(live._rr_no_target)

    def test_real_7a77de9e_frame_zero_tickets_detected(self):
        frame_p = ROOT / "data" / "e2e_trajectories" / "RealmRaid" / "20261208-130826-1348f6ca" / "frames" / "step_0002.jpg"
        if not frame_p.exists():
            self.skipTest("real 7a77de9e frame not present")
        import cv2
        oas_root = str(ROOT / "oas_embedded")
        if oas_root not in sys.path:
            sys.path.append(oas_root)
        from tasks.RealmRaid.assets import RealmRaidAssets

        bgr = cv2.imread(str(frame_p))
        bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        adapter, runner, live = _make_adapter(
            visible_rules={"I_MEDAL_0", "I_UI_BACK_RED"},
            o_number=RealmRaidAssets.O_NUMBER,
            image=rgb,
        )
        with patch("server.teacher_student.time.sleep", return_value=None):
            lab, _conf, src = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(runner.screenshot_calls, 1)
        self.assertEqual(lab, "click:I_UI_BACK_RED")
        self.assertEqual(src, "return_to_courtyard")
        self.assertEqual(adapter._cr.trigger_reason, "ticket_insufficient")
        self.assertTrue(live._rr_no_target)

    def test_multi_battle_continues_after_first_win_and_stops_completed_at_zero(self):
        ocr = _FakeOcr([(2, 28, 30), (1, 29, 30), (0, 30, 30)])
        adapter, runner, live = _make_adapter(
            visible_rules={"I_MEDAL_5", "I_MEDAL_0", "I_UI_BACK_RED"},
            o_number=ocr,
        )
        runner.config = types.SimpleNamespace(
            realm_raid=types.SimpleNamespace(
                raid_config=types.SimpleNamespace(
                    number_attack=30,
                    number_base=0,
                    order_attack="5 > 4 > 3 > 2 > 1 > 0",
                    three_refresh=False,
                    when_attack_fail="Refresh",
                )
            )
        )
        # Battle 1 starts: respects order_attack 5 > 0 -> picks I_MEDAL_5
        lab1, _, src1 = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab1, "click:I_MEDAL_5")
        self.assertEqual(src1, "oas_modal_action")

        # Battle 1 settles with win -> returns to page_realm_raid -> MUST continue to battle 2!
        adapter._generic_battle_entered = True
        adapter._generic_battle_saw_settlement = True
        adapter._rr_battle_entered_for_target = True
        adapter._rr_last_outcome = "win"
        lab2, _, src2 = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab2, "click:I_MEDAL_5")
        self.assertEqual(src2, "oas_modal_action")
        self.assertFalse(adapter._cr.pending)
        self.assertEqual(adapter._rr_battles_settled, 1)

        # Battle 2 settles -> tickets now 0/30 -> returns to courtyard with realm_raid_tickets_exhausted (NOT ticket_insufficient!)
        adapter._rr_battle_entered_for_target = True
        adapter._rr_last_outcome = "win"
        lab3, _, src3 = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab3, "click:I_UI_BACK_RED")
        self.assertEqual(src3, "return_to_courtyard")
        self.assertEqual(adapter._cr.trigger_reason, "realm_raid_tickets_exhausted")
        self.assertEqual(adapter._rr_battles_settled, 2)
        self.assertFalse(live._rr_no_target)

        # Finalize on courtyard -> task_completed=True
        adapter._confirm_courtyard_dual_frame = lambda pg: pg == "page_main"
        done_reason = adapter._finalize_generic_courtyard_completion("page_main", "realm_raid_tickets_exhausted")
        self.assertEqual(done_reason, "realm_raid_tickets_exhausted")
        self.assertIs(live.stats.get("task_completed"), True)
        self.assertEqual(live.stats.get("realm_raid_battles_settled"), 2)

    def test_multi_battle_number_attack_limit_and_defeat_refresh(self):
        ocr = _FakeOcr([(10, 20, 30), (9, 21, 30), (9, 21, 30), (8, 22, 30)])
        adapter, runner, live = _make_adapter(
            visible_rules={"I_FRESH", "I_MEDAL_1", "I_UI_BACK_RED"},
            o_number=ocr,
        )
        runner.config = types.SimpleNamespace(
            realm_raid=types.SimpleNamespace(
                raid_config=types.SimpleNamespace(
                    number_attack=2,
                    number_base=0,
                    order_attack="5 > 4 > 3 > 2 > 1 > 0",
                    three_refresh=False,
                    when_attack_fail="Refresh",
                )
            )
        )
        # Battle 1 lost -> Refresh policy clicks I_FRESH
        adapter._generic_battle_saw_settlement = True
        adapter._rr_battle_entered_for_target = True
        adapter._rr_last_outcome = "lose"
        lab1, _, _ = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab1, "click:I_FRESH")
        self.assertTrue(adapter._rr_refresh_pending)

        # Confirm dialog I_FRESH_ENSURE appears -> confirms intentional refresh!
        adapter._rule_appears = lambda *names: any(n in {"I_FRESH_ENSURE", "I_MEDAL_1"} for n in names)
        lab2, _, _ = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab2, "click:I_FRESH_ENSURE")
        self.assertFalse(adapter._rr_refresh_pending)

        # Battle 2 wins -> reaches number_attack=2 -> returns to courtyard with realm_raid_limit_reached
        adapter._rule_appears = lambda *names: any(n in {"I_MEDAL_1", "I_UI_BACK_RED"} for n in names)
        adapter._rr_battle_entered_for_target = True
        adapter._rr_last_outcome = "win"
        lab3, _, src3 = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab3, "click:I_UI_BACK_RED")
        self.assertEqual(src3, "return_to_courtyard")
        self.assertEqual(adapter._cr.trigger_reason, "realm_raid_limit_reached")
        self.assertEqual(adapter._rr_battles_settled, 2)

    def test_soul_raid_three_win_reward_claimed_before_next_battle(self):
        ocr = _FakeOcr([(10, 20, 30)])
        adapter, _runner, _live = _make_adapter(
            visible_rules={"I_SOUL_RAID", "I_MEDAL_0"},
            o_number=ocr,
        )
        lab, _, src = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab, "click:I_SOUL_RAID")
        self.assertEqual(src, "oas_modal_action")

    def test_deterministic_entry_navigation_skips_llm(self):
        adapter, _runner, _live = _make_adapter(
            visible_rules={"I_MAIN_GOTO_EXPLORATION", "I_EXPLORATION_GOTO_REALM_RAID"},
        )
        lab1, _, src1 = adapter.predict_with_backoff(_DummyState(page="page_main"))
        self.assertEqual(lab1, "click:I_MAIN_GOTO_EXPLORATION")
        self.assertEqual(src1, "oas_modal_action")

        lab2, _, src2 = adapter.predict_with_backoff(_DummyState(page="page_exploration"))
        self.assertEqual(lab2, "click:I_EXPLORATION_GOTO_REALM_RAID")
        self.assertEqual(src2, "oas_modal_action")

    def test_exit_four_partition1_exits_four_times_then_fights_normally(self):
        ocr = _FakeOcr([(10, 20, 30), (9, 21, 30)])
        adapter, runner, live = _make_adapter(
            visible_rules={"I_MEDAL_5", "I_UI_BACK_RED"},
            o_number=ocr,
        )
        runner.config = types.SimpleNamespace(
            realm_raid=types.SimpleNamespace(
                raid_config=types.SimpleNamespace(
                    number_attack=30,
                    number_base=0,
                    exit_four=True,
                    order_attack="5 > 4 > 3 > 2 > 1 > 0",
                    three_refresh=False,
                    when_attack_fail="Refresh",
                )
            )
        )
        # Put I_MEDAL_5 inside C_PARTITION_1 (233, 147, 229, 120) -> top-left #1
        runner.I_MEDAL_5 = types.SimpleNamespace(roi_front=(238, 205, 212, 53), name="RES_MEDAL_5")
        runner.C_PARTITION_1 = types.SimpleNamespace(roi_front=(233, 147, 229, 120))
        runner.C_PARTITION_2 = types.SimpleNamespace(roi_front=(566, 148, 237, 115))
        live._resolve_rule = lambda name: getattr(runner, name, None)
        live._battle_exit_confirm_visible = lambda: True
        adapter.bind_live_runner(live)
        # Exercise the REAL _handle_battle_phase (do not use _make_adapter's no-op stub)
        del adapter._handle_battle_phase
        adapter._generic_battle_entered = False
        adapter._ab = types.SimpleNamespace(
            in_active_fight=False,
            current_fight_prepare_clicked=False,
            current_fight_saw_combat=False,
            current_fight_saw_win_or_reward=False,
            current_fight_saw_defeat=False,
            last_settlement_label=None,
        )

        # 1) Select partition #1 medal -> records _rr_pending_target_index == 1
        lab, _, src = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab, "click:I_MEDAL_5")
        self.assertEqual(src, "oas_modal_action")
        self.assertEqual(adapter._rr_pending_target_index, 1)

        # 2) Click I_FIRE -> arms 4 quick-exits
        cur_rules = {"I_FIRE", "I_MEDAL_5"}
        adapter._rule_appears = lambda *names: any(n in cur_rules for n in names)
        lab, _, _ = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab, "click:I_FIRE")
        self.assertEqual(adapter._rr_exit_four_remaining, 4)
        self.assertTrue(adapter._rr_exit_four_active())
        # Auto-cancel guard MUST stay suppressed while exit_four is active
        self.assertFalse(live._battle_exit_confirm_visible())

        # 3) Perform 4 quick exits + fire_again loops
        for step_idx in range(4):
            # In battle prepare: MUST click I_EXIT, NOT I_PREPARE_HIGHLIGHT
            cur_rules = {"I_EXIT", "I_PREPARE_HIGHLIGHT"}
            lab, _, src = adapter.predict_with_backoff(_DummyState(page="page_battle_prepare"))
            self.assertEqual(lab, "click:I_EXIT")
            self.assertEqual(src, "realm_raid_exit_four")

            # Exit confirmation modal: MUST confirm, NOT cancel
            cur_rules = {"I_EXIT_DIALOG_NEW", "I_EXIT_ENSURE_NEW"}
            lab, _, src = adapter.predict_with_backoff(_DummyState(page="page_battle_prepare"))
            self.assertEqual(lab, "click:I_EXIT_ENSURE_NEW")
            self.assertEqual(src, "realm_raid_exit_four")

            # Defeat screen with I_FIRE_AGAIN: MUST click I_FIRE_AGAIN (NOT SETTLEMENT_CONTINUE)
            cur_rules = {"I_FALSE", "I_FIRE_AGAIN"}
            lab, _, src = adapter.predict_with_backoff(_DummyState(page="page_battle_result"))
            self.assertEqual(lab, "click:I_FIRE_AGAIN")
            self.assertEqual(src, "realm_raid_exit_four")
            self.assertEqual(adapter._rr_exit_four_remaining, 3 - step_idx)
            self.assertTrue(adapter._rr_exit_four_reentry_pending)

            # Simulate new "是否再次挑战?" modal overlaid on I_FIRE_AGAIN on exit #2
            if step_idx == 1:
                cur_rules = {"I_RAID_CONFIRM_Q", "I_RAID_CONFIRM_ENSURE", "I_FIRE_AGAIN"}
                lab, _, src = adapter.predict_with_backoff(_DummyState(page=None))
                self.assertEqual(lab, "click:I_RAID_CONFIRM_ENSURE")
                self.assertEqual(src, "realm_raid_exit_four")
                # Must not double-decrement remaining
                self.assertEqual(adapter._rr_exit_four_remaining, 3 - step_idx)

        # 4) 5th battle entry: exit_four completes -> falls through to click I_PREPARE_HIGHLIGHT!
        self.assertEqual(adapter._rr_exit_four_remaining, 0)
        self.assertTrue(adapter._rr_exit_four_reentry_pending)
        cur_rules = {"I_EXIT", "I_PREPARE_HIGHLIGHT"}
        runner.I_PREPARE_HIGHLIGHT = types.SimpleNamespace(name="GB_PREPARE_HIGHLIGHT", match=lambda *_a, **_k: True)
        runner.appear = lambda r: r is runner.I_PREPARE_HIGHLIGHT
        lab, _, src = adapter.predict_with_backoff(_DummyState(page="page_battle_prepare"))
        self.assertEqual(lab, "click:I_PREPARE_HIGHLIGHT")
        self.assertFalse(adapter._rr_exit_four_active())
        self.assertEqual(adapter._rr_exit_four_done_count, 4)

    def test_exit_four_skips_non_partition1_target(self):
        ocr = _FakeOcr([(10, 20, 30)])
        adapter, runner, live = _make_adapter(
            visible_rules={"I_MEDAL_5"},
            o_number=ocr,
        )
        runner.config = types.SimpleNamespace(
            realm_raid=types.SimpleNamespace(
                raid_config=types.SimpleNamespace(
                    number_attack=30,
                    number_base=0,
                    exit_four=True,
                    order_attack="5 > 4 > 3 > 2 > 1 > 0",
                    three_refresh=False,
                    when_attack_fail="Refresh",
                )
            )
        )
        # Put I_MEDAL_5 inside C_PARTITION_2 (566, 148, 237, 115) -> NOT top-left #1
        runner.I_MEDAL_5 = types.SimpleNamespace(roi_front=(580, 205, 200, 50), name="RES_MEDAL_5")
        runner.C_PARTITION_1 = types.SimpleNamespace(roi_front=(233, 147, 229, 120))
        runner.C_PARTITION_2 = types.SimpleNamespace(roi_front=(566, 148, 237, 115))
        live._resolve_rule = lambda name: getattr(runner, name, None)

        lab1, _, _ = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab1, "click:I_MEDAL_5")
        self.assertEqual(adapter._rr_pending_target_index, 2)

        adapter._rule_appears = lambda *names: "I_FIRE" in names
        lab2, _, _ = adapter.predict_with_backoff(_DummyState(page="page_realm_raid"))
        self.assertEqual(lab2, "click:I_FIRE")
        self.assertEqual(adapter._rr_exit_four_remaining, 0)
        self.assertFalse(adapter._rr_exit_four_active())


if __name__ == "__main__":
    unittest.main()
