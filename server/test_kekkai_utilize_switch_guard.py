import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class KekkaiUtilizeSwitchGuardTests(unittest.TestCase):
    def test_switch_friend_list_inset_coords_and_popup_closed_abort(self):
        oas_root = str(ROOT / "oas_embedded")
        if oas_root not in sys.path:
            sys.path.append(oas_root)
        from module.atom.click import RuleClick
        from tasks.KekkaiUtilize.assets import KekkaiUtilizeAssets
        from tasks.KekkaiUtilize.config import SelectFriendList
        from tasks.KekkaiUtilize.script_task import ScriptTask

        clicks = []
        visible = set()
        fake = types.SimpleNamespace(
            I_UTILIZE_FRIEND_GROUP=KekkaiUtilizeAssets.I_UTILIZE_FRIEND_GROUP,
            I_UTILIZE_ZONES_GROUP=KekkaiUtilizeAssets.I_UTILIZE_ZONES_GROUP,
            I_U_ENTER_REALM=KekkaiUtilizeAssets.I_U_ENTER_REALM,
            screenshot=lambda: None,
            appear=lambda img: getattr(img, "name", "") in visible,
            device=types.SimpleNamespace(
                click=lambda x, y, control_name="": clicks.append((x, y, control_name)),
                click_record_clear=lambda: None,
            ),
        )
        # Popup closed: abort cleanly with zero blind clicks.
        self.assertFalse(ScriptTask.switch_friend_list(fake, SelectFriendList.SAME_SERVER))
        self.assertEqual(clicks, [])

        # Popup open on cross-server tab: switching to friend tab clicks strictly inside inset box.
        visible.add(KekkaiUtilizeAssets.I_UTILIZE_ZONES_GROUP.name)

        def _click_and_switch(x, y, control_name=""):
            clicks.append((x, y, control_name))
            visible.add(KekkaiUtilizeAssets.I_UTILIZE_FRIEND_GROUP.name)

        fake.device.click = _click_and_switch
        self.assertTrue(ScriptTask.switch_friend_list(fake, SelectFriendList.SAME_SERVER))
        self.assertEqual(len(clicks), 1)
        cx, cy, _ = clicks[0]
        self.assertGreaterEqual(cx, 228)
        self.assertLessEqual(cx, 313)
        self.assertGreaterEqual(cy, 106)
        self.assertLessEqual(cy, 148)

        rx, ry, rw, rh = tuple(KekkaiUtilizeAssets.I_UTILIZE_FRIEND_GROUP.roi_front)
        safe_roi = (rx + 12, ry + 14, rw - 24, rh - 28)
        rc = RuleClick(roi_front=safe_roi, roi_back=safe_roi, name="test_friend")
        for _ in range(200):
            sx, sy = rc.coord()
            self.assertGreaterEqual(sx, 228)
            self.assertLessEqual(sx, 313)
            self.assertGreaterEqual(sy, 106)
            self.assertLessEqual(sy, 148)

    def test_ku_hard_select_refuses_blind_click_when_popup_closed(self):
        from trace.live import LiveRunner

        emitted = []
        clicked = []
        runner = types.SimpleNamespace(
            C_SELECT_REALM_1=types.SimpleNamespace(name="select_realm_1"),
            click=lambda r: clicked.append(getattr(r, "name", r)),
            appear=lambda r: False,
        )
        live = LiveRunner.__new__(LiveRunner)
        live.task = "KekkaiUtilize"
        live.runner = runner
        live.stats = {}
        live._ku_card_selected = False
        live._emit = lambda **kw: emitted.append(kw)
        live._kekkai_probe_appear = lambda *names: False

        self.assertFalse(live._ku_hard_select_card())
        self.assertFalse(live._ku_card_selected)
        self.assertEqual(clicked, [])
        self.assertEqual(live.stats.get("ku_hard_select"), "not_on_utilize")

    def test_kekkai_should_defer_realm_box_exp_after_harvest(self):
        from trace.live import LiveRunner

        live = LiveRunner.__new__(LiveRunner)
        live.task = "KekkaiUtilize"
        live.runner = types.SimpleNamespace()
        live.stats = {"kekkai_harvest_exp_jug": True, "kekkai_harvest_ap_box": True}
        st = types.SimpleNamespace(page="page_guild_realm")
        self.assertTrue(live._kekkai_should_defer("click:REALM_BOX_EXP", st))
        self.assertTrue(live._kekkai_should_defer("click:REALM_BOX_AP", st))
        self.assertFalse(live._kekkai_should_defer("click:R_SHIKIGAMI", st))

    def test_teacher_select_aborts_cleanly_when_popup_closed_mid_reloc(self):
        from server import teacher_student

        orig_called = []
        visible = {"I_UTILIZE_FRIEND_GROUP", "I_U_ENTER_REALM", "I_U_EMPTY_CARD"}
        rules = {
            nm: types.SimpleNamespace(name=nm, match=lambda *a: True)
            for nm in (
                "I_UTILIZE_FRIEND_GROUP",
                "I_UTILIZE_ZONES_GROUP",
                "I_U_ENTER_REALM",
                "I_U_EMPTY_CARD",
            )
        }
        switch_n = {"n": 0}

        def _switch(grp):
            switch_n["n"] += 1
            if switch_n["n"] >= 2:
                visible.clear()

        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(
                image=object(), image_frame_id=1, click_record_clear=lambda: None
            ),
            config=types.SimpleNamespace(
                kekkai_utilize=types.SimpleNamespace(
                    utilize_config=types.SimpleNamespace(
                        utilize_rule="default",
                        select_friend_list="same_server",
                        min_taiko_value=0,
                        min_fish_value=0,
                    )
                )
            ),
            order_targets=types.SimpleNamespace(
                find_everyone=lambda img, frame_id=None: [
                    (types.SimpleNamespace(name="I_U_FISH_5"), 0.95, (540, 200, 60, 50))
                ]
                if switch_n["n"] == 0
                else []
            ),
            C_SELECT_CARD=types.SimpleNamespace(
                name="select_card", roi_front=(0, 0, 0, 0), roi_back=(0, 0, 0, 0)
            ),
            appear=lambda r, **kw: getattr(r, "name", None) in visible,
            click=lambda r: None,
            screenshot=lambda: None,
            switch_friend_list=_switch,
            _reset_utilize_friend_list=_switch,
            perform_swipe_action=lambda: None,
            check_card_num=lambda: ("斗鱼", 143),
            **rules,
        )
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _ku_card_selected=False,
            _resolve_rule=lambda nm: rules.get(nm),
            _ku_hard_select_card=lambda: (orig_called.append(True) or True),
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
        pol = teacher_student.HybridTeacherPolicy(
            "KekkaiUtilize", base_model=fake_base, enable_archive=False
        )
        pol.bind_live_runner(live)
        self.assertFalse(live._ku_hard_select_card())
        self.assertFalse(live._ku_card_selected)
        self.assertEqual(orig_called, [])

    def test_ku_hard_place_stops_on_courtyard_or_4_zero_confirm_picks(self):
        from trace.live import LiveRunner

        clicked = []
        emitted = []
        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(image=None),
            C_SHIKIGAMI_LEFT_1=types.SimpleNamespace(name="shikigami_left_1"),
            click=lambda r: clicked.append(getattr(r, "name", r)),
            appear=lambda r: False,
        )
        live = LiveRunner.__new__(LiveRunner)
        live.task = "KekkaiUtilize"
        live.runner = runner
        live.stats = {}
        live._click_cooldown = {}
        live._ku_enter_click = 1
        live._ku_confirm_click = 0
        live._ku_place_add = 2
        live._ku_in_friend_realm = lambda: True
        live._ku_foster_slot_available = lambda: False
        live._emit = lambda **kw: emitted.append(kw)
        # Case A: Dropped to friend realm courtyard (no I_UI_BACK_BLUE / I_RS_RECORDS_SHIKI)
        live._kekkai_probe_appear = lambda *names: False
        self.assertFalse(live._ku_hard_place_confirm())
        self.assertEqual(clicked, [])
        self.assertEqual(live.stats.get("ku_hard_place"), "left_growth")

        # Case B: Still on growth, but 4 picks yielded 0 confirms -> slots full
        live._ku_place_add = 4
        live._kekkai_probe_appear = lambda *names: "I_UI_BACK_BLUE" in names
        self.assertFalse(live._ku_hard_place_confirm())
        self.assertEqual(clicked, [])
        self.assertEqual(live.stats.get("ku_hard_place"), "no_slot")

    def test_teacher_returns_utilize_failed_when_friend_slots_full_or_courtyard_dropped(self):
        from server import teacher_student

        visible = {"I_UI_BACK_YELLOW"}
        rules = {
            nm: types.SimpleNamespace(name=nm, match=lambda *a: True)
            for nm in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_RS_RECORDS_SHIKI", "I_UTILIZE_ADD")
        }
        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(image=None),
            appear=lambda r, **kw: getattr(r, "name", None) in visible,
            screenshot=lambda: None,
            **rules,
        )
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _ku_enter_click=1,
            _ku_confirm_click=0,
            _ku_place_add=2,
            _resolve_rule=lambda nm: rules.get(nm),
            _ku_foster_timer_visible=lambda: False,
            _ku_in_friend_realm=lambda: True,
            _ku_friend_realm_name=lambda: True,
            _ku_hard_select_card=lambda: False,
            _ku_hard_enter_realm=lambda: True,
            _ku_hard_place_confirm=lambda: False,
            _kekkai_progress_stop=lambda pg: None,
            _queue_progress_stop=lambda pg: None,
        )
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )
        pol = teacher_student.HybridTeacherPolicy(
            "KekkaiUtilize", base_model=fake_base, enable_archive=False
        )
        pol.bind_live_runner(live)
        st = types.SimpleNamespace(page=None)
        act = pol._handle_task_oas_lifecycle(st, None)
        self.assertIsNotNone(act)
        self.assertEqual(act[0], "click:I_UI_BACK_YELLOW")
        self.assertTrue(pol._cr.pending)
        self.assertEqual(pol._cr.trigger_reason, "utilize_failed")


if __name__ == "__main__":
    unittest.main()
