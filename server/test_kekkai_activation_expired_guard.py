import json
import sys
import tempfile
import types
import unittest
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import schedules as schedules_mod
from server import teacher_student
from server.teacher_student import HybridTeacherPolicy, is_kekkai_zero_duration


class _DummyState:
    def __init__(self, page="page_guild_card", last_changed=True):
        self.page = page
        self.prev_target = None
        self.last_changed = last_changed
        self.steps_in_page = 1


class TestKekkaiActivationExpiredGuard(unittest.TestCase):
    def test_is_kekkai_zero_duration_cases(self):
        self.assertTrue(is_kekkai_zero_duration("00:00:00"))
        self.assertTrue(is_kekkai_zero_duration("太阴符咒 00:00:00"))
        self.assertTrue(is_kekkai_zero_duration("OO:00:00"))
        self.assertTrue(is_kekkai_zero_duration("000000"))
        self.assertTrue(is_kekkai_zero_duration(timedelta(0)))
        self.assertTrue(is_kekkai_zero_duration(0))
        self.assertFalse(is_kekkai_zero_duration(""))
        self.assertFalse(is_kekkai_zero_duration(None))
        self.assertFalse(is_kekkai_zero_duration("22:31:49"))
        self.assertFalse(is_kekkai_zero_duration("00:00:01"))
        self.assertFalse(is_kekkai_zero_duration(timedelta(seconds=5)))
        self.assertFalse(is_kekkai_zero_duration("无效文本"))

    def test_zero_remaining_time_rejects_already_activated_and_recovers_via_realm_harvest(self):
        visible = {"I_A_CHECK_CARD", "I_A_INVITE", "I_CM_CLOSE", "I_UI_BACK_YELLOW"}
        clicked: list[str] = []
        ocr_state = {"text": "00:00:00"}

        all_rule_names = (
            "I_A_CHECK_CARD",
            "I_CHECK_GUILD_CARD",
            "I_A_INVITE",
            "I_A_EMPTY",
            "I_A_ACTIVATE_YELLOW",
            "I_CM_CLOSE",
            "I_UI_BACK_YELLOW",
            "I_UI_BACK_RED",
            "I_UI_CONFIRM",
            "I_UI_CANCEL",
            "I_CARD_ENTRY_LIANXIN",
            "I_CARDS_MOON_6",
            "I_CHECK_MAIN",
        )
        rules = {
            nm: types.SimpleNamespace(
                name=nm,
                roi_front=(930, 360, 25, 78) if nm == "I_CARD_ENTRY_LIANXIN" else (10, 10, 40, 40),
                roi_back=(930, 360, 25, 78) if nm == "I_CARD_ENTRY_LIANXIN" else (10, 10, 40, 40),
                match=lambda *a: True,
            )
            for nm in all_rule_names
        }

        def _fake_click(rule):
            nm = getattr(rule, "name", str(rule))
            clicked.append(nm)
            return True

        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(image=object(), click_record_clear=lambda: None),
            appear=lambda r, **kw: getattr(r, "name", None) in visible,
            click=_fake_click,
            screenshot=lambda: None,
            O_CARD_ALL_TIME=types.SimpleNamespace(
                ocr_single=lambda img: ocr_state["text"],
                ocr_duration=lambda img: timedelta(0) if ocr_state["text"] == "00:00:00" else timedelta(hours=26),
            ),
            **rules,
        )
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={"click:I_CARD_ENTRY_LIANXIN": 5},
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
        pol = HybridTeacherPolicy(
            "KekkaiActivation",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol.bind_live_runner(live)

        # 1) Frozen _kekkai_progress_stop reports already_activated on 00:00:00 -> MUST be rejected!
        self.assertIsNone(live._kekkai_progress_stop("page_guild_card"))
        self.assertFalse(pol._cr.pending)

        # 2) predict_with_backoff on page_guild_card closes modal back to realm and arms harvest recovery
        lab, _conf, src = pol.predict_with_backoff(_DummyState(page="page_guild_card"))
        self.assertEqual(lab, "click:I_CM_CLOSE")
        self.assertEqual(src, "oas_modal_action")
        self.assertFalse(pol._cr.pending)
        self.assertTrue(pol._ka_need_expired_harvest)
        self.assertEqual(pol._ka_expired_harvest_attempts, 1)
        self.assertNotIn("click:I_CARD_ENTRY_LIANXIN", live._click_cooldown)

        # 3) Back on page_guild_realm -> harvests bubble above 结界卡 sign, then re-enters page_guild_card!
        visible.clear()
        visible.update({"I_CARD_ENTRY_LIANXIN", "I_UI_BACK_YELLOW"})
        lab2, _conf2, src2 = pol.predict_with_backoff(_DummyState(page="page_guild_realm"))
        self.assertIn("KEKKAI_CARD_HARVEST_BUBBLE", clicked)
        self.assertEqual(lab2, "click:I_CARD_ENTRY_LIANXIN")
        self.assertEqual(src2, "oas_modal_action")
        self.assertFalse(pol._ka_need_expired_harvest)
        self.assertEqual(live.stats.get("ka_harvested"), 1)

        # 4) Re-entered page_guild_card -> expired card gone, slot empty -> picks card to activate
        visible.clear()
        visible.update({"I_A_CHECK_CARD", "I_A_EMPTY", "I_CARDS_MOON_6"})
        lab3, _conf3, _src3 = pol.predict_with_backoff(_DummyState(page="page_guild_card"))
        self.assertEqual(lab3, "click:I_CARDS_MOON_6")

    def test_persistent_zero_after_two_harvest_attempts_exits_with_10m_retry(self):
        visible = {"I_A_CHECK_CARD", "I_A_INVITE", "I_CM_CLOSE", "I_UI_BACK_YELLOW"}
        rules = {
            nm: types.SimpleNamespace(name=nm, roi_front=(10, 10, 40, 40), roi_back=(10, 10, 40, 40), match=lambda *a: True)
            for nm in visible
        }
        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(image=object(), click_record_clear=lambda: None),
            appear=lambda r, **kw: getattr(r, "name", None) in visible,
            click=lambda r: True,
            screenshot=lambda: None,
            O_CARD_ALL_TIME=types.SimpleNamespace(ocr_single=lambda img: "00:00:00"),
            **rules,
        )
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: rules.get(nm),
            _queue_progress_stop=lambda pg: None,
            _kekkai_progress_stop=lambda pg: "already_activated",
        )
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )
        pol = HybridTeacherPolicy(
            "KekkaiActivation",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol.bind_live_runner(live)
        pol._ka_expired_harvest_attempts = 2

        lab, _conf, src = pol.predict_with_backoff(_DummyState(page="page_guild_card"))
        self.assertEqual(src, "return_to_courtyard")
        self.assertEqual(lab, "click:I_CM_CLOSE")
        self.assertTrue(pol._cr.pending)
        self.assertEqual(pol._cr.trigger_reason, "card_expired_uncollected")
        self.assertEqual(live.stats.get("next_run_source"), "card_expired_retry_10m")
        self.assertEqual(live.stats.get("next_run_seconds"), 600)
        self.assertTrue(bool(live.stats.get("recommended_next_run")))
        self.assertNotIn("ka_card_res_time", live.stats)

        with tempfile.TemporaryDirectory() as td:
            sched_path = Path(td) / "schedules.json"
            entry = schedules_mod.sync_dynamic_next_run_from_stats(
                "tomoe2", "KekkaiActivation", live.stats, run_id="ka_exp_1", path=sched_path
            )
            self.assertIsNotNone(entry)
            self.assertEqual(entry["source"], "card_expired_retry_10m")
            self.assertEqual(entry["remaining_seconds"], 600)

    def test_empty_ocr_single_does_not_falsely_trigger_zero_duration(self):
        visible = {"I_A_CHECK_CARD", "I_A_INVITE"}
        rules = {nm: types.SimpleNamespace(name=nm, match=lambda *a: True) for nm in visible}
        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(image=object(), click_record_clear=lambda: None),
            appear=lambda r, **kw: getattr(r, "name", None) in visible,
            screenshot=lambda: None,
            O_CARD_ALL_TIME=types.SimpleNamespace(
                ocr_single=lambda img: "",
                ocr_duration=lambda img: timedelta(0),  # OAS ocr_duration returns 0 on empty string!
            ),
            **rules,
        )
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: rules.get(nm),
        )
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )
        pol = HybridTeacherPolicy(
            "KekkaiActivation",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            enable_archive=False,
        )
        pol.bind_live_runner(live)
        sec, explicit_zero = pol._ka_probe_card_remaining_time()
        self.assertIsNone(sec)
        self.assertFalse(explicit_zero)
        self.assertTrue(pol._ka_card_truly_active())

    def test_real_6star_moon_bubble_detected_and_empty_sky_not_false_positive(self):
        p_bubble = ROOT / "data" / "e2e_trajectories" / "KekkaiActivation" / "20261208-123141-c7b6eeb5" / "frames" / "step_0004.jpg"
        p_empty = ROOT / "data" / "e2e_trajectories" / "KekkaiActivation" / "20261207-090328-c1746b6e" / "frames" / "step_0002.jpg"
        if not (p_bubble.is_file() and p_empty.is_file()):
            self.skipTest("Captured trajectory frames not present")

        import cv2

        sign_rule = types.SimpleNamespace(name="I_CARD_ENTRY_LIANXIN", roi_front=(930, 360, 25, 78))

        def _make_pol(img_bgr):
            img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (1280, 720)), cv2.COLOR_BGR2RGB)
            runner = types.SimpleNamespace(
                device=types.SimpleNamespace(image=img_rgb),
                appear=lambda r, **kw: getattr(r, "name", None) == "I_CARD_ENTRY_LIANXIN",
                I_CARD_ENTRY_LIANXIN=sign_rule,
            )
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda nm: sign_rule if nm == "I_CARD_ENTRY_LIANXIN" else None,
            )
            fake_base = types.SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            )
            pol = HybridTeacherPolicy(
                "KekkaiActivation",
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            pol.bind_live_runner(live)
            return pol

        pol_bubble = _make_pol(cv2.imread(str(p_bubble)))
        click_rule = pol_bubble._kekkai_find_card_harvest_bubble_click(force_above_sign=False)
        self.assertIsNotNone(click_rule)
        rx, ry, rw, rh = click_rule.roi_front
        cx, cy = rx + rw // 2, ry + rh // 2
        self.assertTrue(920 <= cx <= 975 and 220 <= cy <= 275, f"Unexpected bubble center: {(cx, cy)}")

        pol_empty = _make_pol(cv2.imread(str(p_empty)))
        self.assertIsNone(pol_empty._kekkai_find_card_harvest_bubble_click(force_above_sign=False))


if __name__ == "__main__":
    unittest.main()
