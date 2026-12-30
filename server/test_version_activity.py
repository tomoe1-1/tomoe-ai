"""单元测试：版本活动（倚梦飞行：绮想之夜探索 / 安可合战战斗）限时活动接入、配置、OCR 页面解析与闭环执行。"""
from __future__ import annotations

import shutil
import sys
import tempfile
import time as _t
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from server import (
    action_policy,
    app as server_app_mod,
    completion as completion_mod,
    grounded_chat as chat_mod,
    mission as mission_mod,
    oas_knowledge,
    oas_task_config,
    registry,
    task_scope,
    teacher_student,
)
from trace.pairs import Pair

WORKSPACE = Path(__file__).resolve().parents[1]
OAS_EMBEDDED = WORKSPACE / "oas_embedded"


def _ocr_box(text: str, x: int, y: int, w: int, h: int, score: float = 0.99) -> dict:
    return {
        "text": text,
        "score": score,
        "box": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
    }


class VersionActivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved_sys_path = list(sys.path)
        oas_str = str(OAS_EMBEDDED.resolve())
        if oas_str not in sys.path:
            sys.path.append(oas_str)

    @classmethod
    def tearDownClass(cls):
        sys.path[:] = cls._saved_sys_path

    def _make_temp_oas_dir(self) -> tuple[tempfile.TemporaryDirectory, Path]:
        td = tempfile.TemporaryDirectory(prefix="tomoe-va-cfg-")
        root = Path(td.name)
        (root / "config").mkdir(parents=True)
        shutil.copy2(OAS_EMBEDDED / "config" / "template.json", root / "config" / "template.json")
        shutil.copy2(OAS_EMBEDDED / "config" / "tomoe1.json", root / "config" / "tomoe1.json")
        (root / "module" / "config" / "i18n").mkdir(parents=True)
        (root / "assets" / "i18n").mkdir(parents=True)
        shutil.copy2(OAS_EMBEDDED / "module" / "config" / "config_menu.py", root / "module" / "config" / "config_menu.py")
        shutil.copy2(OAS_EMBEDDED / "module" / "config" / "i18n" / "zh-CN.json", root / "module" / "config" / "i18n" / "zh-CN.json")
        shutil.copy2(OAS_EMBEDDED / "assets" / "i18n" / "zh-CN.json", root / "assets" / "i18n" / "zh-CN.json")
        return td, root

    def test_version_activity_registered_under_limited_time_group_and_allowed(self):
        client = TestClient(server_app_mod.app)
        res = client.get("/tomoe-ai/tasks")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        act_group = next((g for g in body["groups"] if g["key"] == "Activity Task"), None)
        self.assertIsNotNone(act_group)
        self.assertEqual(act_group["name"], "限时活动")
        act_ids = [t["task"] for t in act_group["tasks"]]
        self.assertIn("VersionActivity", act_ids)
        self.assertEqual(act_ids[0], "VersionActivity")
        va_row = next(t for t in act_group["tasks"] if t["task"] == "VersionActivity")
        self.assertEqual(va_row["name"], "版本活动")

        # 准入策略：VersionActivity 放行，其余旧限时活动继续排除
        self.assertTrue(task_scope.is_task_allowed("VersionActivity"))
        self.assertIsNone(task_scope.exclusion_reason("VersionActivity"))
        for old_act in ("Moonlight", "MomentActivity", "ActivityShikigami", "MetaDemon", "FrogBoss"):
            self.assertFalse(task_scope.is_task_allowed(old_act), old_act)

        # Missions catalog 报告支持执行
        cat_res = client.get("/tomoe-ai/goals/catalog")
        self.assertEqual(cat_res.status_code, 200)
        cat_map = {r["task"]: r for r in cat_res.json()["tasks"]}
        self.assertTrue(cat_map["VersionActivity"]["supported"])
        self.assertFalse(cat_map["VersionActivity"]["excluded"])
        self.assertFalse(cat_map["MetaDemon"]["supported"])

        # action_policy 放行版本活动动作且常规任务仍无法越权进入活动门户
        for safe_act in (
            "click:I_VA_COURTYARD_ACTIVITY",
            "click:C_VA_GOTO_ACTIVITY",
            "click:C_VA_HUB_EXPLORE",
            "click:C_VA_HUB_BATTLE",
            "click:C_VA_HUB_CARD_REALM",
            "click:C_VA_HUB_PRISON_TRIAL",
            "click:C_VA_EXPLORE_BATTLE",
            "click:C_VA_MAP_CARD_REALM_GO",
            "click:C_VA_MAP_PRISON_TRIAL_GO",
            "click:C_VA_EVENT_CHALLENGE",
            "click:C_VA_TRIAL_CHALLENGE",
        ):
            self.assertEqual(action_policy.classify(safe_act), "allow", safe_act)
        for forbidden in oas_knowledge.EXCLUDED_PORTAL_ASSETS:
            self.assertNotIn(f"click:{forbidden}", oas_knowledge.candidate_labels_for_page("Orochi", "page_main"))

    def test_version_activity_config_schema_save_and_summary(self):
        td, temp_oas = self._make_temp_oas_dir()
        try:
            cfg = oas_task_config.get_task_config("VersionActivity", profile="tomoe1", oas_repo=temp_oas)
            self.assertTrue(cfg["ok"])
            self.assertEqual(cfg["task"], "VersionActivity")
            self.assertEqual(cfg["task_name"], "版本活动")
            self.assertTrue(cfg["has_switch_soul"])
            self.assertTrue(cfg["has_mode_options"])

            gmap = {g["key"]: g for g in cfg["groups"]}
            self.assertIn("version_activity_config", gmap)
            self.assertIn("switch_soul", gmap)
            self.assertIn("card_realm_battle_conf", gmap)
            self.assertIn("prison_trial_battle_conf", gmap)
            self.assertEqual(gmap["version_activity_config"]["title"], "版本活动设置（倚梦飞行）")

            va_args = {a["name"]: a for a in gmap["version_activity_config"]["args"]}
            self.assertEqual(va_args["play_modes"]["type"], "multi_enum")
            opt_vals = [o["value"] for o in va_args["play_modes"]["options"]]
            opt_labels = [o["label"] for o in va_args["play_modes"]["options"]]
            self.assertEqual(opt_vals, ["绮想之夜", "安可合战"])
            self.assertEqual(opt_labels, ["绮想之夜（探索）", "安可合战（战斗）"])

            updated = oas_task_config.update_task_config(
                "VersionActivity",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "version_activity_config": {
                        "play_modes": ["绮想之夜", "安可合战"],
                        "card_realm_limit": 20,
                        "prison_trial_limit": 30,
                        "limit_time": "02:00:00",
                    },
                    "switch_soul": {
                        "enable": True,
                        "switch_group_team": "3,1",
                    },
                },
            )
            ug = {g["key"]: {a["name"]: a["value"] for a in g["args"]} for g in updated["groups"]}
            self.assertEqual(ug["version_activity_config"]["play_modes"], ["绮想之夜", "安可合战"])
            self.assertEqual(ug["version_activity_config"]["card_realm_limit"], 20)
            self.assertEqual(ug["version_activity_config"]["prison_trial_limit"], 30)
            self.assertEqual(ug["version_activity_config"]["limit_time"], "02:00:00")
            self.assertTrue(ug["switch_soul"]["enable"])
            self.assertEqual(ug["switch_soul"]["switch_group_team"], "3,1")

            summ = oas_task_config.summarize_all_task_configs(profile="tomoe1", oas_repo=temp_oas)
            va_sum = summ["tasks"]["VersionActivity"]
            self.assertTrue(va_sum["switch_soul_enabled"])
            self.assertIn("3,1", va_sum["switch_soul_label"])
            self.assertIn("绮想之夜（探索）/安可合战（战斗）", va_sum["mode_highlights"])

            # 旧期配置值（牌中幻境 / 罪狱试炼 / 探索 / 战斗）自动平滑迁移不报错
            from tasks.VersionActivity.config import VersionActivityConfig

            migrated = VersionActivityConfig(play_modes=["牌中幻境", "罪狱试炼"])
            self.assertEqual([m.value for m in migrated.play_modes], ["绮想之夜", "安可合战"])
            self.assertEqual(migrated.ordered_modes, ["card_realm", "prison_trial"])
            by_generic = VersionActivityConfig(play_modes=["探索", "战斗"])
            self.assertEqual([m.value for m in by_generic.play_modes], ["绮想之夜", "安可合战"])
        finally:
            td.cleanup()

    def test_analyze_frame_on_all_synthetic_event_screens_and_purchase_guard(self):
        from tasks.VersionActivity.recognizer import analyze_version_activity_frame

        # 1. 活动总览（未选版本活动时不应认为已有命局无归横幅）
        ov_other = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("活动总览", 151, 17, 127, 38),
                _ocr_box("版本活动", 52, 145, 92, 26),
                _ocr_box("召唤活动", 52, 216, 92, 26),
                _ocr_box("前往活动", 1071, 633, 143, 44),
            ],
        )
        self.assertEqual(ov_other["page"], "page_act_list")
        self.assertFalse(ov_other["overview_has_version_banner"])
        self.assertIsNotNone(ov_other["overview_version_row_box"])

        # 2. 活动总览（已选倚梦飞行版本活动，兼容「友」贴纸遮挡末字 -> OCR「版本活」）
        ov_ver = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("活动总览", 151, 16, 127, 38),
                _ocr_box("倚梦飞行", 5, 87, 105, 32),
                _ocr_box("版本活", 54, 144, 57, 27),
                _ocr_box("倚梦飞行", 1087, 76, 118, 497),
                _ocr_box("联动版本活动限时开启", 1209, 218, 31, 216),
                _ocr_box("前往活动", 1071, 633, 145, 44),
            ],
        )
        self.assertEqual(ov_ver["page"], "page_act_list")
        self.assertTrue(ov_ver["overview_has_version_banner"])
        self.assertEqual(ov_ver["overview_version_row_box"], (54, 144, 57, 27))
        self.assertEqual(ov_ver["overview_goto_box"], (1071, 633, 145, 44))

        # 3. 倚梦飞行主页（含竖排繁字「綺想之夜」+「探索」与「安可合战」+「战斗」）
        hub = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("綺想之夜", 729, 146, 72, 191),
                _ocr_box("探索", 717, 268, 27, 50),
                _ocr_box("安可合战", 107, 262, 68, 187),
                _ocr_box("战斗", 96, 386, 26, 48),
                _ocr_box("风物商铺", 1110, 341, 93, 26),
                _ocr_box("牌中事象", 493, 420, 68, 182),
                _ocr_box("每日签到", 734, 646, 96, 31),
            ],
        )
        self.assertEqual(hub["page"], "page_version_activity_hub")
        self.assertEqual(hub["hub_card_realm_box"], (729, 146, 72, 191))
        self.assertEqual(hub["hub_prison_trial_box"], (107, 262, 68, 187))

        # 3b. 绮想之夜（探索模式直战页：右上 50 票，右下「战斗」按钮）
        explore = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("绮想之夜", 148, 12, 134, 45),
                _ocr_box("1/10级", 466, 12, 108, 37),
                _ocr_box("50", 1179, 17, 33, 23),
                _ocr_box("茨木童子", 901, 308, 26, 100),
                _ocr_box("御魂自选补给", 73, 479, 137, 26),
                _ocr_box("奖励预览", 16, 587, 102, 31),
                _ocr_box("牌札加成协战队伍预设式神录", 741, 609, 339, 30),
                _ocr_box("战斗", 1135, 612, 81, 55),
            ],
        )
        self.assertEqual(explore["page"], "page_version_activity_explore")
        self.assertEqual(explore["card_remaining"], 50)
        self.assertEqual(explore["challenge_box"], (1135, 612, 81, 55))

        # 3c. 安可合战（战斗模式挑战页：顶栏五倍为0不误判，普通门票300 + 左下剩余300次 + 顶部抽卡跑马灯不干扰）
        anke = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("安可合战", 151, 16, 131, 38),
                _ocr_box("0", 790, 24, 24, 26),
                _ocr_box("300", 958, 24, 49, 28),
                _ocr_box("5.9万", 1148, 24, 64, 28),
                _ocr_box("居士郎画出一个神秘符咒，召唤出了稀有SSR式神帝释", 482, 73, 567, 24),
                _ocr_box("剩余300次，第0/4次必定双倍掉落", 49, 592, 339, 24),
                _ocr_box("挑战", 1136, 597, 85, 47),
            ],
        )
        self.assertEqual(anke["page"], "page_version_activity_trial")
        self.assertEqual(anke["trial_remaining"], 300)
        self.assertEqual(anke["challenge_box"], (1136, 597, 85, 47))
        self.assertFalse(anke["purchase_or_insufficient"])

        # 安可合战：即便左下文案未识出，顶栏兜底只读普通门票(958,24)->300，绝不把五倍道具 0(790,24) 误判为剩余0次！
        anke_top_fallback = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("安可合战", 151, 16, 131, 38),
                _ocr_box("0", 790, 24, 24, 26),
                _ocr_box("300", 958, 24, 49, 28),
                _ocr_box("挑战", 1136, 597, 85, 47),
            ],
        )
        self.assertEqual(anke_top_fallback["page"], "page_version_activity_trial")
        self.assertEqual(anke_top_fallback["trial_remaining"], 300)

        # 4. 牌中幻境探索地图（第一层/第三层通用）
        mp = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("第三层", 150, 12, 102, 45),
                _ocr_box("探索牌中幻境", 35, 116, 142, 26),
                _ocr_box("剩余挑战次数：88次", 31, 145, 181, 25),
                _ocr_box("罪狱试炼", 87, 201, 90, 26),
                _ocr_box("剩余挑战次数：540次", 31, 232, 185, 24),
                _ocr_box("渡鸦", 1068, 672, 64, 34),
            ],
        )
        self.assertEqual(mp["page"], "page_version_activity_map")
        self.assertEqual(mp["map_floor_label"], "第三层")
        self.assertEqual(mp["card_remaining"], 88)
        self.assertEqual(mp["trial_remaining"], 540)

        # 5. 战斗事件 / 精英战斗 / 未知标题通用战斗弹窗
        ev = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("战斗事件", 68, 45, 247, 71),
                _ocr_box("100", 1165, 16, 47, 27),
                _ocr_box("挑战", 1110, 542, 106, 60),
            ],
        )
        self.assertEqual(ev["page"], "page_version_activity_event")
        self.assertEqual(ev["card_remaining"], 100)
        self.assertEqual(ev["challenge_box"], (1110, 542, 106, 60))

        ev_elite = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("精英战斗", 64, 50, 249, 71),
                _ocr_box("阵容", 332, 59, 45, 28),
                _ocr_box("助手", 332, 80, 45, 27),
                _ocr_box("奖励预览", 75, 538, 92, 26),
                _ocr_box("99", 1179, 17, 31, 25),
                _ocr_box("挑战", 1110, 542, 107, 60),
            ],
        )
        self.assertEqual(ev_elite["page"], "page_version_activity_event")
        self.assertEqual(ev_elite["event_title"], "精英战斗")
        self.assertEqual(ev_elite["card_remaining"], 99)
        self.assertEqual(ev_elite["challenge_box"], (1110, 542, 107, 60))

        ev_unknown_title = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("迷雾之主", 64, 50, 249, 71),
                _ocr_box("阵容", 332, 59, 45, 28),
                _ocr_box("助手", 332, 80, 45, 27),
                _ocr_box("奖励预览", 75, 538, 92, 26),
                _ocr_box("挑战", 1110, 542, 107, 60),
            ],
        )
        self.assertEqual(ev_unknown_title["page"], "page_version_activity_event")
        self.assertEqual(ev_unknown_title["challenge_box"], (1110, 542, 107, 60))

        # 6. 罪狱试炼（且右滑入场半截按钮 cx>1235 时不提前误点）
        tr = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("罪狱试炼", 151, 12, 131, 44),
                _ocr_box("第0/4次必定双倍掉落，剩余600次", 63, 588, 306, 25),
                _ocr_box("挑战", 1118, 595, 106, 56),
            ],
        )
        self.assertEqual(tr["page"], "page_version_activity_trial")
        self.assertEqual(tr["trial_remaining"], 600)
        self.assertEqual(tr["challenge_box"], (1118, 595, 106, 56))

        tr_sliding = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("罪狱试炼", 151, 12, 131, 44),
                _ocr_box("挑战", 1236, 605, 42, 56),
            ],
        )
        self.assertEqual(tr_sliding["page"], "page_version_activity_trial")
        self.assertIsNone(tr_sliding["challenge_box"])

        # 7. 换层确认弹窗（「本层还有未领取的宝箱或道具，是否前往下一层？」）-> 必须点右侧「确定」，绝不点正文或地图底部「下一层」
        next_floor_confirm = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("第一层", 150, 12, 102, 45),
                _ocr_box("某某画出一个神秘符咒，召唤出了稀有SSR式神！", 480, 68, 420, 26),
                _ocr_box("93", 1186, 16, 40, 27),
                _ocr_box("探索牌中幻境", 33, 116, 143, 26),
                _ocr_box("罪狱试炼", 83, 201, 94, 26),
                _ocr_box("本层还有未领取的宝箱或道具，是否", 424, 286, 433, 29),
                _ocr_box("前往下一层？", 426, 317, 148, 26),
                _ocr_box("取消", 489, 417, 71, 40),
                _ocr_box("确定", 717, 417, 71, 40),
                _ocr_box("下一层", 332, 521, 68, 28),
            ],
        )
        self.assertEqual(next_floor_confirm["page"], "page_version_activity_map")
        self.assertFalse(next_floor_confirm["purchase_or_insufficient"])
        self.assertEqual(
            next_floor_confirm["safe_map_event_action"],
            {"kind": "confirm_next_floor", "box": (717, 417, 71, 40), "text": "确定"},
        )

        # 8. 购买/门票不足弹窗拦截（含「确定」按钮也绝不可触发 safe_map_event_action）
        buy = analyze_version_activity_frame(
            None,
            ocr_items=[
                _ocr_box("挑战次数不足，是否使用勾玉购买？", 410, 260, 420, 40),
                _ocr_box("取消", 450, 430, 110, 44),
                _ocr_box("确定", 710, 430, 110, 44),
            ],
        )
        self.assertTrue(buy["purchase_or_insufficient"])
        self.assertIsNone(buy["safe_map_event_action"])
        self.assertEqual(buy["cancel_box"], (450, 430, 110, 44))

    def test_real_uploaded_screenshots_if_present(self):
        import cv2
        from tasks.VersionActivity.recognizer import analyze_version_activity_frame

        base = Path(
            r"C:/Users/12296/.gemini/antigravity/brain/b2b2bce9-af70-43b7-8bd0-a94a0568b97c/.user_uploaded"
        )
        samples = [
            (
                "media_1798592895996_f2263fb4.jpg",
                "page_act_list",
                {"overview_has_version_banner": True},
            ),
            (
                "media_1798592911494_50299917.jpg",
                "page_version_activity_hub",
                {},
            ),
            (
                "media_1798592946046_6aa9b65e.jpg",
                "page_version_activity_explore",
                {"card_remaining": 50},
            ),
            (
                "media_1798592960021_05ff35b8.jpg",
                "page_version_activity_trial",
                {"trial_remaining": 300},
            ),
        ]
        if not all((base / fn).is_file() for fn, _, _ in samples):
            self.skipTest("Uploaded screenshot fixtures not present in this environment")
        for fn, exp_page, exp_fields in samples:
            bgr = cv2.imread(str(base / fn))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = analyze_version_activity_frame(rgb, input_color="rgb")
            self.assertEqual(res["page"], exp_page, fn)
            for k, v in exp_fields.items():
                self.assertEqual(res.get(k), v, f"{fn}:{k}")
            if exp_page == "page_version_activity_hub":
                self.assertIsNotNone(res.get("hub_card_realm_box"), fn)
                self.assertIsNotNone(res.get("hub_prison_trial_box"), fn)
            if exp_page in ("page_version_activity_explore", "page_version_activity_trial"):
                self.assertIsNotNone(res.get("challenge_box"), fn)
                self.assertFalse(res.get("purchase_or_insufficient"), fn)

    def _make_policy_and_runner(self, play_modes, card_limit=1, trial_limit=1):
        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: (None, 0.0),
        )
        events = []
        policy = teacher_student.HybridTeacherPolicy(
            "VersionActivity",
            base_model=fake_base,
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            sink=events.append,
            enable_archive=False,
        )
        active_visible: set[str] = set()
        static_rois = {
            "I_CHECK_MAIN": (807, 108, 76, 45),
            "I_VA_COURTYARD_ACTIVITY": (1184, 146, 39, 39),
            "I_UI_BACK_YELLOW": (18, 16, 47, 46),
            "I_PREPARE_HIGHLIGHT": (1128, 536, 100, 100),
            "I_BATTLE_INFO": (230, 12, 37, 39),
            "I_WIN": (385, 47, 100, 100),
            "I_REWARD": (547, 518, 172, 96),
            "C_UI_REWARD": (1048, 195, 208, 368),
            "C_RANDOM_RIGHT": (1185, 115, 79, 388),
        }
        rules = {
            k: types.SimpleNamespace(name=k, roi_front=list(v), roi_back=list(v), match=lambda *a: True)
            for k, v in static_rois.items()
        }
        va_cfg = types.SimpleNamespace(
            play_modes=list(play_modes),
            card_realm_limit=card_limit,
            prison_trial_limit=trial_limit,
            limit_time_seconds=5400.0,
            ordered_modes=[
                m
                for aliases, m, lim in (
                    (("绮想之夜", "探索", "牌中幻境"), "card_realm", card_limit),
                    (("安可合战", "战斗", "罪狱试炼"), "prison_trial", trial_limit),
                )
                if any(lbl in play_modes for lbl in aliases) and lim > 0
            ],
        )

        class FakeRunner:
            def __init__(self):
                for k, v in rules.items():
                    setattr(self, k, v)
                self.config = types.SimpleNamespace(
                    version_activity=types.SimpleNamespace(version_activity_config=va_cfg)
                )
                self.device = types.SimpleNamespace(image=None, image_frame_id=0, click_record_clear=lambda: None)
                self._va_ocr_items = []

            def appear(self, rule):
                return getattr(rule, "name", None) in active_visible

            def screenshot(self):
                return None

        runner = FakeRunner()
        cur_page = {"page": "page_main"}
        live = types.SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda target: getattr(runner, target, None) or rules.get(target),
            _label_likely_executable=lambda lab: (
                getattr(runner, lab.split(":", 1)[-1], None) is not None
                and (
                    lab.split(":", 1)[-1].startswith("C_")
                    or runner.appear(getattr(runner, lab.split(":", 1)[-1]))
                )
            ),
            _identify_page=lambda settled=False: cur_page["page"],
            _queue_progress_stop=lambda pg: None,
        )
        policy.bind_live_runner(live)
        return policy, live, runner, active_visible, cur_page, events

    def test_full_dual_mode_closed_loop_and_completion_verification(self):
        policy, live, runner, vis, cur_page, _ = self._make_policy_and_runner(
            ["绮想之夜", "安可合战"], card_limit=1, trial_limit=1
        )

        def _set_screen(pg, visible_rules, ocr_items):
            vis.clear()
            vis.update(visible_rules)
            cur_page["page"] = pg
            runner._va_ocr_items = list(ocr_items)
            runner.device.image_frame_id += 1
            policy._va_frame_cache = None

        # 1. 庭院/町中 -> 0-LLM 直接点击右侧「活动」总览入口
        _set_screen("page_town", {"I_VA_COURTYARD_ACTIVITY"}, [])
        lab, _, src_town = policy.predict_with_backoff(Pair("VersionActivity", "page_town", None, 0, None, "click", None, 0, 0))
        self.assertEqual((lab, src_town), ("click:I_VA_COURTYARD_ACTIVITY", "oas_modal_action"))

        _set_screen("page_main", {"I_CHECK_MAIN", "I_VA_COURTYARD_ACTIVITY"}, [])
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_main", None, 0, None, "click", None, 0, 0))
        self.assertEqual(lab, "click:I_VA_COURTYARD_ACTIVITY")

        # 2. 活动总览（先未选中倚梦飞行横幅，且左侧仅见「版本活」） -> 点击左侧「版本活动」
        _set_screen("page_act_list", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("活动总览", 151, 16, 127, 38),
            _ocr_box("版本活", 54, 144, 57, 27),
            _ocr_box("前往活动", 1071, 633, 145, 44),
        ])
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_act_list", "I_VA_COURTYARD_ACTIVITY", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_VA_OVERVIEW_ROW")

        # 3. 活动总览（已选中倚梦飞行） -> 点击右下「前往活动」
        _set_screen("page_act_list", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("活动总览", 151, 16, 127, 38),
            _ocr_box("版本活", 54, 144, 57, 27),
            _ocr_box("倚梦飞行", 1087, 76, 118, 497),
            _ocr_box("前往活动", 1071, 633, 145, 44),
        ])
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_act_list", "C_VA_OVERVIEW_ROW", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_VA_GOTO_ACTIVITY")

        # 4. 倚梦飞行活动主页 -> 进入「绮想之夜」（探索）
        _set_screen("page_version_activity_hub", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("綺想之夜", 729, 146, 72, 191),
            _ocr_box("探索", 717, 268, 27, 50),
            _ocr_box("安可合战", 107, 262, 68, 187),
            _ocr_box("战斗", 96, 386, 26, 48),
            _ocr_box("风物商铺", 1110, 341, 93, 26),
        ])
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_hub", "C_VA_GOTO_ACTIVITY", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_VA_HUB_CARD_REALM")

        # 5. 绮想之夜（探索） -> 直接点击右下角「战斗」
        _set_screen("page_version_activity_explore", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("绮想之夜", 148, 12, 134, 45),
            _ocr_box("50", 1179, 17, 33, 23),
            _ocr_box("战斗", 1135, 612, 81, 55),
        ])
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_explore", "C_VA_HUB_CARD_REALM", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_VA_EXPLORE_BATTLE")

        # 6. 准备 -> 胜利结算
        _set_screen("page_battle_prepare", {"I_PREPARE_HIGHLIGHT"}, [])
        lab, _, src = policy.predict_with_backoff(Pair("VersionActivity", "page_battle_prepare", "C_VA_EXPLORE_BATTLE", 0, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:I_PREPARE_HIGHLIGHT", "battle_prepare_click"))

        _set_screen("page_battle_result", {"I_WIN"}, [])
        lab, _, src = policy.predict_with_backoff(Pair("VersionActivity", "page_battle_result", "I_PREPARE_HIGHLIGHT", 0, True, "click", None, 0, 0))
        self.assertEqual(src, "battle_settlement_click")

        # 7. 绮想之夜结算落回探索页 -> 计入 1/1 次完成 -> 点击左上角返回退回活动主页切换「安可合战」！
        _set_screen("page_version_activity_explore", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("绮想之夜", 148, 12, 134, 45),
            _ocr_box("49", 1179, 17, 33, 23),
            _ocr_box("战斗", 1135, 612, 81, 55),
        ])
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_explore", "SETTLEMENT_RESULT_CONTINUE", 0, True, "click", None, 0, 0))
        self.assertEqual(policy._va_card_battles_settled, 1)
        self.assertEqual(lab, "click:I_UI_BACK_YELLOW")

        # 8. 回到倚梦飞行主页 -> 点击进入「安可合战」（战斗）
        _set_screen("page_version_activity_hub", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("綺想之夜", 729, 146, 72, 191),
            _ocr_box("安可合战", 107, 262, 68, 187),
            _ocr_box("风物商铺", 1110, 341, 93, 26),
        ])
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_hub", "I_UI_BACK_YELLOW", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_VA_HUB_PRISON_TRIAL")

        # 9. 进入安可合战 -> 点击「挑战」
        _set_screen("page_version_activity_trial", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("安可合战", 151, 16, 131, 38),
            _ocr_box("剩余300次，第0/4次必定双倍掉落", 49, 592, 339, 24),
            _ocr_box("挑战", 1136, 597, 85, 47),
        ])
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_trial", "C_VA_HUB_PRISON_TRIAL", 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_VA_TRIAL_CHALLENGE")

        # 10. 安可合战结算
        _set_screen("page_battle_result", {"I_WIN"}, [])
        policy.predict_with_backoff(Pair("VersionActivity", "page_battle_result", "C_VA_TRIAL_CHALLENGE", 0, True, "click", None, 0, 0))

        # 11. 落回安可合战 -> 计入 1/1，两项玩法均达标 -> 触发返庭院点击返回
        _set_screen("page_version_activity_trial", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("安可合战", 151, 16, 131, 38),
            _ocr_box("剩余299次，第1/4次必定双倍掉落", 49, 592, 339, 24),
            _ocr_box("挑战", 1136, 597, 85, 47),
        ])
        lab, _, src = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_trial", "SETTLEMENT_RESULT_CONTINUE", 0, True, "click", None, 0, 0))
        self.assertEqual(policy._va_trial_battles_settled, 1)
        self.assertEqual(policy._va_battles_settled, 2)
        self.assertEqual(src, "return_to_courtyard")
        self.assertEqual(lab, "click:I_UI_BACK_YELLOW")

        # 12. 逐级退回：主页 -> 活动总览 -> 庭院
        _set_screen("page_version_activity_hub", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("綺想之夜", 729, 146, 72, 191),
            _ocr_box("安可合战", 107, 262, 68, 187),
        ])
        lab, _, src = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_hub", "I_UI_BACK_YELLOW", 0, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:I_UI_BACK_YELLOW", "return_to_courtyard"))

        _set_screen("page_act_list", {"I_UI_BACK_YELLOW"}, [
            _ocr_box("活动总览", 151, 16, 127, 38),
        ])
        lab, _, src = policy.predict_with_backoff(Pair("VersionActivity", "page_act_list", "I_UI_BACK_YELLOW", 0, True, "click", None, 0, 0))
        self.assertEqual((lab, src), ("click:I_UI_BACK_YELLOW", "return_to_courtyard"))

        # 13. 回到庭院 -> 放行完成并签发 task_completed=True
        _set_screen("page_main", {"I_CHECK_MAIN"}, [])
        stop_reason = live._queue_progress_stop("page_main")
        self.assertEqual(stop_reason, "version_activity_completed")
        self.assertIs(live.stats.get("task_completed"), True)
        self.assertIs(live.stats.get("courtyard_verified"), True)
        self.assertEqual(live.stats.get("va_card_battles_settled"), 1)
        self.assertEqual(live.stats.get("va_trial_battles_settled"), 1)
        self.assertEqual(live.stats.get("va_battles_settled"), 2)

        # 14. completion.verify_record 验收通过
        now = _t.time()
        st = dict(live.stats, reason=stop_reason)
        rec = {
            "id": "va-run-1",
            "task": "VersionActivity",
            "config": "tomoe1",
            "mode": "model",
            "status": "finished",
            "started": now - 40,
            "finished": now - 1,
            "worker_alive": False,
            "stats": dict(st),
            "events": [
                {"type": "start", "run_id": "va-run-1", "task": "VersionActivity", "config": "tomoe1", "ts": now - 39},
                {"type": "action", "run_id": "va-run-1", "task": "VersionActivity", "config": "tomoe1", "page": "page_main", "ts": now - 2},
                {"type": "done", "run_id": "va-run-1", "task": "VersionActivity", "config": "tomoe1", "terminal": True, "stats": dict(st), "ts": now - 1},
            ],
        }
        v = completion_mod.verify_record(rec, expected_id="va-run-1", expected_task="VersionActivity", now=now)
        self.assertEqual(v["state"], "completed")
        self.assertTrue(v["can_advance"])

    def test_explore_only_zero_tickets_returns_to_courtyard_cleanly(self):
        policy, live, runner, vis, cur_page, _ = self._make_policy_and_runner(
            ["绮想之夜"], card_limit=5, trial_limit=0
        )
        vis.update({"I_UI_BACK_YELLOW"})
        cur_page["page"] = "page_version_activity_explore"
        runner._va_ocr_items = [
            _ocr_box("绮想之夜", 148, 12, 134, 45),
            _ocr_box("0", 1179, 17, 33, 23),
            _ocr_box("战斗", 1135, 612, 81, 55),
        ]
        lab, _, src = policy.predict_with_backoff(
            Pair("VersionActivity", "page_version_activity_explore", "C_VA_HUB_CARD_REALM", 0, True, "click", None, 0, 0)
        )
        self.assertEqual((lab, src), ("click:I_UI_BACK_YELLOW", "return_to_courtyard"))
        self.assertIn("card_realm", policy._va_done_modes)

    def test_prison_trial_only_enters_directly_from_hub_and_purchase_modal_cancels_safely(self):
        policy, live, runner, vis, cur_page, _ = self._make_policy_and_runner(
            ["安可合战"], card_limit=0, trial_limit=5
        )
        # 在倚梦飞行主页直接进「安可合战」
        vis.update({"I_UI_BACK_YELLOW"})
        cur_page["page"] = "page_version_activity_hub"
        runner._va_ocr_items = [
            _ocr_box("綺想之夜", 729, 146, 72, 191),
            _ocr_box("安可合战", 107, 262, 68, 187),
            _ocr_box("风物商铺", 1110, 341, 93, 26),
        ]
        lab, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_hub", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab, "click:C_VA_HUB_PRISON_TRIAL")

        # 若弹出勾玉购买/次数不足框，严禁点确定，必须点取消并结束该玩法
        cur_page["page"] = "page_version_activity_trial"
        runner._va_ocr_items = [
            _ocr_box("挑战次数不足，是否消耗勾玉购买？", 410, 260, 420, 40),
            _ocr_box("取消", 450, 430, 110, 44),
            _ocr_box("确定", 710, 430, 110, 44),
        ]
        runner.device.image_frame_id += 1
        policy._va_frame_cache = None
        lab2, _, _ = policy.predict_with_backoff(Pair("VersionActivity", "page_version_activity_trial", "C_VA_TRIAL_CHALLENGE", 0, True, "click", None, 0, 0))
        self.assertEqual(lab2, "click:C_VA_CANCEL_PURCHASE")
        self.assertIn("prison_trial", policy._va_done_modes)

    def test_grounded_chat_aliases_and_explicit_activity_negation(self):
        rows = lambda: [
            {"task": "DailyTrifles", "name": "每日琐事", "verdict": "READY"},
            {"task": "AreaBoss", "name": "地域鬼王", "verdict": "READY"},
            {"task": "VersionActivity", "name": "版本活动", "verdict": "NO_DATA"},
            {"task": "MetaDemon", "name": "超鬼王", "verdict": "NO_DATA"},
            {"task": "SixRealms", "name": "六道之门", "verdict": "NO_DATA"},
            {"task": "GuildActivityMonitor", "name": "寮活动监控", "verdict": "NO_DATA"},
        ]

        class DummyMgr:
            def list(self): return []
            def get(self, rid): return None
            def start(self, *a, **kw): raise AssertionError("Chat must never start execution")
            def stop(self, *a, **kw): return False

        for phrase in ("开始版本活动", "打倚梦飞行", "去刷绮想之夜", "运行安可合战"):
            with tempfile.TemporaryDirectory() as td:
                s = chat_mod.GroundedChat(DummyMgr(), rows, OAS_EMBEDDED, Path(td) / "chat.json", relay=lambda p: {"reply": "ok"})
                s.mission = mission_mod.Missions(DummyMgr(), rows, OAS_EMBEDDED, Path(td) / "goal.json")
                res = s.reply(phrase)
                self.assertEqual(res["kind"], "goal_prepared", phrase)
                self.assertEqual(res["goal"]["steps"], ["VersionActivity"], phrase)
                self.assertEqual(res["goal"]["state"], "paused", phrase)

        # 用户明确说「限时活动的任务不跑」时，应排除含 VersionActivity 在内的全部限时活动组
        with tempfile.TemporaryDirectory() as td:
            s = chat_mod.GroundedChat(DummyMgr(), rows, OAS_EMBEDDED, Path(td) / "chat.json", relay=lambda p: {"reply": "ok"})
            s.mission = mission_mod.Missions(DummyMgr(), rows, OAS_EMBEDDED, Path(td) / "goal.json")
            res = s.reply("限时活动的任务不跑，六道之门，寮活动监控任务不跑，其他的都可以跑")
            self.assertEqual(res["kind"], "goal_prepared")
            self.assertNotIn("VersionActivity", res["goal"]["steps"])
            self.assertNotIn("MetaDemon", res["goal"]["steps"])
            self.assertIn("DailyTrifles", res["goal"]["steps"])

    def test_worker_action_budget_scales_with_configured_limits(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "test_va_worker_budget", WORKSPACE / "tools" / "model_run_worker.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        va_cfg = types.SimpleNamespace(
            ordered_modes=["card_realm", "prison_trial"],
            card_realm_limit=100,
            prison_trial_limit=50,
        )
        inst = types.SimpleNamespace(
            runner=types.SimpleNamespace(
                config=types.SimpleNamespace(
                    version_activity=types.SimpleNamespace(version_activity_config=va_cfg)
                )
            )
        )
        args = types.SimpleNamespace(oas=str(OAS_EMBEDDED), config="tomoe1")
        budget = mod._resolve_version_activity_action_budget(inst, args, 20)
        self.assertGreaterEqual(budget, 150 * 7 + 60)

    def test_unloaded_map_placeholder_triggers_hub_reload_instead_of_false_completed(self):
        # Regression for 2026-12-14 e997be43:
        # After battle #3, game client returned to a blank fog map titled 「第--层」 (OCR 「第一-层」)
        # with no hexagonal tiles / 奖励预览 / 阵容 while 297 attempts remained. Must wait briefly then
        # back out to page_version_activity_hub and re-enter 牌中幻境 instead of prematurely returning
        # version_activity_completed after 4 inert map-go taps.
        from server import teacher_student
        from tasks.VersionActivity.recognizer import analyze_version_activity_frame
        from trace.pairs import Pair

        unloaded_ocr = [
            _ocr_box("第一-层", 150, 12, 102, 45),
            _ocr_box("探索牌中幻境", 33, 116, 144, 26),
            _ocr_box("剩余挑战次数：297次", 31, 145, 183, 25),
            _ocr_box("战斗罪狱试炼", 33, 201, 143, 26),
            _ocr_box("剩余挑战次数：1800次", 31, 232, 193, 24),
            _ocr_box("渡鸦", 1068, 673, 62, 33),
            _ocr_box("笼梦花", 1172, 673, 82, 33),
        ]
        info_unloaded = analyze_version_activity_frame(None, ocr_items=unloaded_ocr)
        self.assertEqual(info_unloaded["page"], "page_version_activity_map")
        self.assertTrue(info_unloaded["map_unloaded"])
        self.assertEqual(info_unloaded["card_remaining"], 297)

        normal_ocr = [
            _ocr_box("第二层", 150, 12, 102, 45),
            _ocr_box("探索牌中幻境", 33, 116, 144, 26),
            _ocr_box("剩余挑战次数：297次", 31, 145, 183, 25),
            _ocr_box("奖励预览", 19, 585, 101, 31),
            _ocr_box("渡鸦", 1068, 673, 62, 33),
        ]
        self.assertFalse(analyze_version_activity_frame(None, ocr_items=normal_ocr)["map_unloaded"])

        fake_base = types.SimpleNamespace(predict_with_backoff=lambda s, t: (None, 0.0, "abstain"), predict_one=lambda s: (None, 0.0))
        policy = teacher_student.HybridTeacherPolicy(
            "VersionActivity",
            oas_repo=OAS_EMBEDDED,
            base_model=fake_base,
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        va_cfg = types.SimpleNamespace(
            ordered_modes=["card_realm"],
            card_realm_limit=100,
            prison_trial_limit=50,
            limit_time_seconds=5400.0,
        )
        runner = types.SimpleNamespace(
            device=types.SimpleNamespace(image=None),
            config=types.SimpleNamespace(version_activity=types.SimpleNamespace(version_activity_config=va_cfg)),
            I_UI_BACK_YELLOW=types.SimpleNamespace(name="I_UI_BACK_YELLOW"),
        )
        live = types.SimpleNamespace(runner=runner, stats={}, _click_cooldown={})
        policy.live = live
        policy._reset_device_stuck_timer = lambda: None

        current_visible = {"I_UI_BACK_YELLOW"}
        current_info = dict(info_unloaded)
        policy._rule_appears = lambda *names: any(n in current_visible for n in names)
        policy._va_analyze_frame = lambda r: dict(current_info)

        # Wait 2 beats for slow loading, then click I_UI_BACK_YELLOW to reload via hub
        st_map = Pair("VersionActivity", "page_version_activity_map", None, 0, True, "click", None, 0, 0)
        lab1, _, src1 = policy.predict_with_backoff(st_map)
        self.assertEqual((lab1, src1), (None, "cooldown_exhausted"))
        lab2, _, src2 = policy.predict_with_backoff(st_map)
        self.assertEqual((lab2, src2), (None, "cooldown_exhausted"))
        lab3, _, src3 = policy.predict_with_backoff(st_map)
        self.assertEqual((lab3, src3), ("click:I_UI_BACK_YELLOW", "oas_modal_action"))
        self.assertEqual(policy._va_map_reenter_count, 1)
        self.assertNotIn("card_realm", policy._va_done_modes)

        # On hub -> re-enters 牌中幻境
        current_info = {"page": "page_version_activity_hub", "hub_card_realm_box": (252, 220, 65, 110)}
        st_hub = Pair("VersionActivity", "page_version_activity_hub", "I_UI_BACK_YELLOW", 0, True, "click", None, 0, 0)
        lab4, _, _ = policy.predict_with_backoff(st_hub)
        self.assertEqual(lab4, "click:C_VA_HUB_CARD_REALM")

        # Reloaded normal map -> resumes clicking C_VA_MAP_CARD_REALM_GO!
        current_info = analyze_version_activity_frame(None, ocr_items=normal_ocr)
        lab5, _, _ = policy.predict_with_backoff(st_map)
        self.assertEqual(lab5, "click:C_VA_MAP_CARD_REALM_GO")

    def test_hero_test_mxmj_and_team_conflict_not_misclassified_as_va_event(self):
        """回归 7fe50874：英杰试炼「梦墟秘境」或「检测到您已经在队伍中了」弹窗绝不能误判为 page_version_activity_event。"""
        from tasks.VersionActivity.recognizer import analyze_version_activity_frame

        mxmj_ocr = [
            _ocr_box("梦墟秘境", 151, 17, 131, 38),
            _ocr_box("阵容", 416, 14, 40, 22),
            _ocr_box("助手", 417, 35, 39, 20),
            _ocr_box("123/200", 711, 26, 98, 26),
            _ocr_box("关卡进度", 1136, 151, 80, 31),
            _ocr_box("历练", 31, 424, 49, 28),
            _ocr_box("技能", 23, 448, 57, 33),
            _ocr_box("局内", 33, 495, 47, 29),
            _ocr_box("祝福", 26, 524, 52, 30),
            _ocr_box("奖励预览", 30, 571, 104, 33),
            _ocr_box("阴阳术队伍预设式神录", 800, 604, 250, 29),
            _ocr_box("挑战", 1123, 594, 101, 53),
        ]
        res_plain = analyze_version_activity_frame(None, ocr_items=mxmj_ocr)
        self.assertIsNone(res_plain["page"])

        team_modal_ocr = [
            _ocr_box("检测到您已经在队伍中了，请选择返", 426, 287, 430, 25),
            _ocr_box("回旧队伍还是退出当前队伍。", 428, 317, 332, 24),
            _ocr_box("返回队伍", 459, 421, 131, 31),
            _ocr_box("退出", 717, 417, 69, 40),
            _ocr_box("奖励预览", 30, 571, 104, 33),
            _ocr_box("队伍预设", 860, 604, 110, 29),
            _ocr_box("挑战", 1123, 594, 101, 53),
        ]
        res_modal = analyze_version_activity_frame(None, ocr_items=team_modal_ocr)
        self.assertIsNone(res_modal["page"])

        real_fp = Path(r"F:\tomoe-ai\data\model-runs\dfc3796e\cleanup\frame_01.png")
        if real_fp.exists():
            import cv2
            img = cv2.imread(str(real_fp))
            res_real = analyze_version_activity_frame(img, input_color="bgr")
            self.assertIsNone(res_real["page"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
