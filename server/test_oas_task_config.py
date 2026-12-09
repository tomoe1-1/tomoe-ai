"""Unit tests for full OAS task configuration schema, persistence, summary, and runtime hooks."""
from __future__ import annotations

import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from server import app as server_app_mod
from server import oas_task_config, registry, task_scope

WORKSPACE = Path(__file__).resolve().parents[1]
OAS_EMBEDDED = WORKSPACE / "oas_embedded"


class OasTaskConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        cls._saved_sys_path = list(sys.path)

    @classmethod
    def tearDownClass(cls):
        import sys
        sys.path[:] = cls._saved_sys_path
        for k in list(sys.modules):
            if k == "module" or k.startswith("module.") or k == "tasks" or k.startswith("tasks."):
                sys.modules.pop(k, None)

    def _make_temp_oas_config_dir(self) -> tuple[tempfile.TemporaryDirectory, Path]:
        td = tempfile.TemporaryDirectory(prefix="tomoe-oas-cfg-")
        root = Path(td.name)
        # Symlink/junction or copy only template.json + point module/assets via real oas_embedded?
        # Copy template.json + minimal i18n/module refs? Easier: point to temp copy of config/ + i18n + module
        (root / "config").mkdir(parents=True)
        shutil.copy2(OAS_EMBEDDED / "config" / "template.json", root / "config" / "template.json")
        shutil.copy2(OAS_EMBEDDED / "config" / "tomoe1.json", root / "config" / "tomoe1.json")
        # Copy lightweight i18n & config_menu.py so summary/i18n work inside temp repo
        (root / "module" / "config" / "i18n").mkdir(parents=True)
        (root / "assets" / "i18n").mkdir(parents=True)
        shutil.copy2(OAS_EMBEDDED / "module" / "config" / "config_menu.py", root / "module" / "config" / "config_menu.py")
        shutil.copy2(OAS_EMBEDDED / "module" / "config" / "i18n" / "zh-CN.json", root / "module" / "config" / "i18n" / "zh-CN.json")
        shutil.copy2(OAS_EMBEDDED / "assets" / "i18n" / "zh-CN.json", root / "assets" / "i18n" / "zh-CN.json")
        return td, root

    def test_native_catalog_includes_all_62_oas_menu_tasks_while_keeping_44_runnable(self):
        rows = registry.task_table()
        ids = {r["task"] for r in rows}
        self.assertGreaterEqual(len(ids), 62)
        for required in ("Script", "GlobalGame", "Restart", "AutoCheckinBigGod", "Orochi", "Sougenbi", "DailyTrifles", "VersionActivity"):
            self.assertIn(required, ids)
        runnable = [r for r in rows if task_scope.is_task_allowed(r["task"])]
        self.assertEqual(len(runnable), 44)

    def test_all_62_oas_tasks_load_schema_and_localize_cleanly(self):
        summary = oas_task_config.summarize_all_task_configs(profile="tomoe1", oas_repo=OAS_EMBEDDED)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["task_count"], 62)

        orochi = summary["tasks"]["Orochi"]
        self.assertTrue(orochi["has_switch_soul"])
        self.assertTrue(orochi["has_mode_options"])
        self.assertIn("执行任务前切换御魂", orochi["group_titles"])
        self.assertIn("副本设置", orochi["group_titles"])

        sougenbi = summary["tasks"]["Sougenbi"]
        self.assertTrue(sougenbi["has_switch_soul"])
        self.assertTrue(sougenbi["has_mode_options"])

        weekly_purchase = summary["tasks"]["WeeklyPurchase"]
        self.assertGreaterEqual(weekly_purchase["group_count"], 12)

    def test_get_update_and_reset_task_config_with_switch_soul_and_modes(self):
        td, temp_oas = self._make_temp_oas_config_dir()
        try:
            # 1. Read Orochi config
            cfg = oas_task_config.get_task_config("Orochi", profile="tomoe1", oas_repo=temp_oas)
            self.assertTrue(cfg["ok"])
            self.assertEqual(cfg["task"], "Orochi")
            self.assertTrue(cfg["has_switch_soul"])
            self.assertTrue(cfg["has_mode_options"])
            gmap = {g["key"]: g for g in cfg["groups"]}
            self.assertIn("orochi_config", gmap)
            self.assertIn("switch_soul", gmap)
            self.assertEqual(gmap["switch_soul"]["category"], "switch_soul")
            self.assertEqual(gmap["orochi_config"]["category"], "mode")

            # Verify enum options have Chinese labels (official OAS zh-CN.json translates alone -> 单刷)
            oc_args = {a["name"]: a for a in gmap["orochi_config"]["args"]}
            self.assertEqual(oc_args["user_status"]["type"], "enum")
            opt_labels = {o["value"]: o["label"] for o in oc_args["user_status"]["options"]}
            self.assertEqual(opt_labels["alone"], "单刷")
            self.assertEqual(opt_labels["leader"], "队长")

            # 2. Update mode + switch_soul atomically
            updated = oas_task_config.update_task_config(
                "Orochi",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "orochi_config": {
                        "user_status": "alone",
                        "layer": "神罚",
                        "limit_count": 25,
                        "soul_buff_enable": True,
                    },
                    "switch_soul": {
                        "enable": True,
                        "switch_group_team": "2,3",
                        "enable_switch_by_name": False,
                    },
                },
            )
            self.assertTrue(updated["ok"])
            ug = {g["key"]: {a["name"]: a["value"] for a in g["args"]} for g in updated["groups"]}
            self.assertEqual(ug["orochi_config"]["user_status"], "alone")
            self.assertEqual(ug["orochi_config"]["layer"], "神罚")
            self.assertEqual(ug["orochi_config"]["limit_count"], 25)
            self.assertTrue(ug["orochi_config"]["soul_buff_enable"])
            self.assertTrue(ug["switch_soul"]["enable"])
            self.assertEqual(ug["switch_soul"]["switch_group_team"], "2,3")

            # Verify persisted JSON on disk
            saved_raw = json.loads((temp_oas / "config" / "tomoe1.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_raw["orochi"]["orochi_config"]["layer"], "神罚")
            self.assertEqual(saved_raw["orochi"]["switch_soul"]["switch_group_team"], "2,3")

            # 3. Verify summary picks up active switch_soul & mode highlights
            summ = oas_task_config.summarize_all_task_configs(profile="tomoe1", oas_repo=temp_oas)
            self.assertTrue(summ["tasks"]["Orochi"]["switch_soul_enabled"])
            self.assertIn("2,3", summ["tasks"]["Orochi"]["switch_soul_label"])
            self.assertIn("神罚", summ["tasks"]["Orochi"]["mode_highlights"])
            self.assertIn("单刷", summ["tasks"]["Orochi"]["mode_highlights"])

            # 4. Verify new profile auto-bootstraps from template.json
            new_prof = oas_task_config.update_task_config(
                "Sougenbi",
                profile="tomoe_test_new",
                oas_repo=temp_oas,
                groups={
                    "sougenbi_config": {"sougenbi_class": "贪", "limit_count": 15},
                    "switch_soul_config": {"enable": True, "enable_switch_by_name": True, "group_name": "御魂", "team_name": "业原火"},
                },
            )
            self.assertTrue((temp_oas / "config" / "tomoe_test_new.json").is_file())
            ng = {g["key"]: {a["name"]: a["value"] for a in g["args"]} for g in new_prof["groups"]}
            self.assertEqual(ng["sougenbi_config"]["sougenbi_class"], "贪")
            self.assertEqual(ng["switch_soul_config"]["team_name"], "业原火")

            # 5. Verify reset single group
            reset_res = oas_task_config.reset_task_config(
                "Orochi", profile="tomoe1", group="switch_soul", oas_repo=temp_oas
            )
            rg = {g["key"]: {a["name"]: a["value"] for a in g["args"]} for g in reset_res["groups"]}
            self.assertFalse(rg["switch_soul"]["enable"])
            self.assertEqual(rg["switch_soul"]["switch_group_team"], "-1,-1")
            # Unrelated group untouched
            self.assertEqual(rg["orochi_config"]["layer"], "神罚")
        finally:
            td.cleanup()

    def test_multi_enum_and_find_jade_list_groups(self):
        td, temp_oas = self._make_temp_oas_config_dir()
        try:
            res = oas_task_config.update_task_config(
                "GlobalGame",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={"costume_config": {"costume_main_type": ["costume_main", "costume_main_2"]}},
            )
            gmap = {g["key"]: {a["name"]: a["value"] for a in g["args"]} for g in res["groups"]}
            self.assertEqual(gmap["costume_config"]["costume_main_type"], ["costume_main", "costume_main_2"])

            fj = oas_task_config.update_task_config(
                "FindJade",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={"invite_info_list_1": {"name": "测试好友", "default_invite_type": "JadeOnly"}},
            )
            fg = {g["key"]: {a["name"]: a["value"] for a in g["args"]} for g in fj["groups"]}
            self.assertEqual(fg["invite_info_list_1"]["name"], "测试好友")
            self.assertEqual(fg["invite_info_list_1"]["default_invite_type"], "JadeOnly")
        finally:
            td.cleanup()

    def test_switch_soul_plan_resolution_and_prompt_formatting(self):
        td, temp_oas = self._make_temp_oas_config_dir()
        try:
            oas_task_config.update_task_config(
                "Orochi",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "orochi_config": {"user_status": "alone", "layer": "悲鸣"},
                    "switch_soul": {"enable": False, "auto_switch_soul": True, "eleven_switch": "3,2"},
                },
            )
            model, _, _ = oas_task_config._load_config_model("tomoe1", temp_oas)
            plan = oas_task_config.resolve_task_switch_soul_plan("Orochi", model)
            self.assertIsNotNone(plan)
            self.assertEqual(plan["mode"], "by_index")
            self.assertEqual((plan["group"], plan["team"]), (3, 2))
            self.assertIn("悲鸣", plan["reason"])

            prompt = oas_task_config.format_active_task_config_prompt("Orochi", model, temp_oas)
            self.assertIn("悲鸣", prompt)
            self.assertIn("单刷", prompt)

            oas_task_config.update_task_config(
                "AreaBoss",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "switch_soul": {
                        "enable": True,
                        "enable_switch_by_name": True,
                        "group_name": "日常",
                        "team_name": "地鬼",
                    }
                },
            )
            model2, _, _ = oas_task_config._load_config_model("tomoe1", temp_oas)
            plan2 = oas_task_config.resolve_task_switch_soul_plan("AreaBoss", model2)
            self.assertEqual(plan2["mode"], "by_name")
            self.assertEqual((plan2["group"], plan2["team"]), ("日常", "地鬼"))
        finally:
            td.cleanup()

    def test_fastapi_routes_work_end_to_end(self):
        td, temp_oas = self._make_temp_oas_config_dir()
        try:
            client = TestClient(server_app_mod.app)
            r1 = client.get(f"/tomoe-ai/tasks/Orochi/config?profile=tomoe1&oas={temp_oas}")
            self.assertEqual(r1.status_code, 200)
            body = r1.json()
            self.assertTrue(body["ok"])
            self.assertTrue(body["has_switch_soul"])

            r2 = client.post(
                f"/tomoe-ai/tasks/Sougenbi/config?oas={temp_oas}",
                json={
                    "profile": "tomoe1",
                    "groups": {
                        "sougenbi_config": {"sougenbi_class": "嗔"},
                        "switch_soul_config": {"enable": True, "switch_group_team": "1,4"},
                    },
                },
            )
            self.assertEqual(r2.status_code, 200)
            gmap = {g["key"]: {a["name"]: a["value"] for a in g["args"]} for g in r2.json()["groups"]}
            self.assertEqual(gmap["sougenbi_config"]["sougenbi_class"], "嗔")
            self.assertEqual(gmap["switch_soul_config"]["switch_group_team"], "1,4")

            r3 = client.get(f"/tomoe-ai/oas/task-configs/summary?profile=tomoe1&oas={temp_oas}")
            self.assertEqual(r3.status_code, 200)
            self.assertTrue(r3.json()["tasks"]["Sougenbi"]["switch_soul_enabled"])

            # Invalid profile path traversal rejected
            r4 = client.get(f"/tomoe-ai/tasks/Orochi/config?profile=../bad&oas={temp_oas}")
            self.assertEqual(r4.status_code, 400)
        finally:
            td.cleanup()

    def test_advanced_switch_soul_plans_and_independent_by_name(self):
        from datetime import datetime
        td, temp_oas = self._make_temp_oas_config_dir()
        try:
            # 1. Independent enable_switch_by_name=True while enable=False
            oas_task_config.update_task_config(
                "Sougenbi",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "switch_soul_config": {
                        "enable": False,
                        "enable_switch_by_name": True,
                        "group_name": "御魂组",
                        "team_name": "痴卷",
                    }
                },
            )
            m1, _, _ = oas_task_config._load_config_model("tomoe1", temp_oas)
            plans_s = oas_task_config.resolve_task_switch_soul_plans("Sougenbi", m1)
            self.assertEqual(len(plans_s), 1)
            self.assertEqual((plans_s[0]["mode"], plans_s[0]["group"], plans_s[0]["team"]), ("by_name", "御魂组", "痴卷"))
            summ = oas_task_config.summarize_all_task_configs(profile="tomoe1", oas_repo=temp_oas)
            self.assertTrue(summ["tasks"]["Sougenbi"]["switch_soul_enabled"])
            self.assertIn("御魂组/痴卷", summ["tasks"]["Sougenbi"]["switch_soul_label"])

            # 2. EternitySea dual-team switch_soul_config_1 + switch_soul_config_2
            oas_task_config.update_task_config(
                "EternitySea",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "switch_soul_config_1": {"enable": True, "switch_group_team": "1,1"},
                    "switch_soul_config_2": {"enable": True, "switch_group_team": "1,2"},
                },
            )
            m2, _, _ = oas_task_config._load_config_model("tomoe1", temp_oas)
            plans_es = oas_task_config.resolve_task_switch_soul_plans("EternitySea", m2)
            self.assertEqual(len(plans_es), 2)
            self.assertEqual((plans_es[0]["group"], plans_es[0]["team"]), (1, 1))
            self.assertEqual((plans_es[1]["group"], plans_es[1]["team"]), (1, 2))

            # 3. DemonEncounter weekday boss (Monday -> kiryou_utahime; Tuesday best -> best_demon_shinkirou)
            oas_task_config.update_task_config(
                "DemonEncounter",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "demon_soul_config": {"enable": True, "demon_kiryou_utahime": "逢魔,歌姬"},
                    "best_demon_boss_config": {"best_demon_shinkirou_select": True},
                    "best_demon_soul_config": {"enable": True, "best_demon_shinkirou": "逢魔,极蜃气楼"},
                },
            )
            m3, _, _ = oas_task_config._load_config_model("tomoe1", temp_oas)
            mon_plans = oas_task_config.resolve_task_switch_soul_plans("DemonEncounter", m3, now=datetime(2026, 11, 30, 18, 0))
            self.assertEqual((mon_plans[0]["mode"], mon_plans[0]["group"], mon_plans[0]["team"]), ("by_name", "逢魔", "歌姬"))
            tue_plans = oas_task_config.resolve_task_switch_soul_plans("DemonEncounter", m3, now=datetime(2026, 12, 1, 18, 0))
            self.assertEqual((tue_plans[0]["mode"], tue_plans[0]["group"], tue_plans[0]["team"]), ("by_name", "逢魔", "极蜃气楼"))

            # 4. Hunt Mon-Thu kirin vs Fri-Sun netherworld
            oas_task_config.update_task_config(
                "Hunt",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={"hunt_config": {"kirin_group_team": "4,1", "netherworld_group_team": "4,2"}},
            )
            m4, _, _ = oas_task_config._load_config_model("tomoe1", temp_oas)
            thu_p = oas_task_config.resolve_task_switch_soul_plans("Hunt", m4, now=datetime(2026, 12, 3, 19, 0))
            fri_p = oas_task_config.resolve_task_switch_soul_plans("Hunt", m4, now=datetime(2026, 12, 4, 19, 0))
            self.assertEqual((thu_p[0]["group"], thu_p[0]["team"]), (4, 1))
            self.assertEqual((fri_p[0]["group"], fri_p[0]["team"]), (4, 2))

            # 5. GlobalGame.team_flow localized cleanly
            gg = oas_task_config.get_task_config("GlobalGame", profile="tomoe1", oas_repo=temp_oas)
            tf = next(g for g in gg["groups"] if g["key"] == "team_flow")
            self.assertIn("组队", tf["title"])
        finally:
            td.cleanup()

    def test_teacher_student_runtime_honors_oas_dungeon_and_mode_config(self):
        from server import teacher_student
        from trace.pairs import Pair

        fake_base = types.SimpleNamespace(
            predict_with_backoff=lambda s, thr: ("click:GB_BUFF_1", 0.99, "model"),
            predict_topk=lambda s, k=5: [],
            predict_one=lambda s: ("click:GB_BUFF_1", 0.99),
        )

        def _make(task, active_names, cfg_model, extra=None):
            rules = {
                k: types.SimpleNamespace(name=k, roi_front=[10, 10, 40, 40], roi_back=[10, 10, 40, 40], match=lambda *a: True)
                for k in active_names
            }
            clicks = []
            runner = types.SimpleNamespace(
                config=cfg_model,
                appear=lambda r: getattr(r, "name", None) in active_names,
                screenshot=lambda: None,
                device=types.SimpleNamespace(
                    image=None,
                    click=lambda x=0, y=0, **kw: clicks.append((x, y)),
                    click_record_clear=lambda: None,
                ),
                **rules,
            )
            if extra:
                for k, v in extra.items():
                    setattr(runner, k, v)
            live = types.SimpleNamespace(
                runner=runner,
                stats={},
                _click_cooldown={},
                _resolve_rule=lambda t: getattr(runner, t, None) or rules.get(t),
                _label_likely_executable=lambda lab: lab.split(":", 1)[-1] in active_names,
                _identify_page=lambda settled=None: None,
                _exploration_chapter_select=lambda: "orig",
                _queue_progress_stop=lambda pg: None,
            )
            policy = teacher_student.HybridTeacherPolicy(
                task,
                base_model=fake_base,
                llm_callable=lambda msgs: ('{"selected":null}', {}),
                enable_archive=False,
            )
            policy.bind_live_runner(live)
            return policy, live, clicks

        # 1. Orochi selects configured layer '神罚' via L_LAYER_LIST before firing
        selected_layers = []
        orochi_cfg = types.SimpleNamespace(
            orochi=types.SimpleNamespace(
                orochi_config=types.SimpleNamespace(layer="神罚", user_status="alone"),
                general_battle_config=types.SimpleNamespace(lock_team_enable=True),
            )
        )
        p_o, _, clicks_o = _make(
            "Orochi",
            {"I_OROCHI_FIRE"},
            orochi_cfg,
            extra={
                "L_LAYER_LIST": object(),
                "list_find": lambda lst, target: (selected_layers.append(target) or (320, 410)),
            },
        )
        lab, _, src = p_o.predict_with_backoff(Pair("Orochi", "page_orochi", None, 0, True, "click", None, 0, 0))
        self.assertEqual(selected_layers, ["神罚"])
        self.assertEqual(clicks_o, [(320, 410)])
        self.assertEqual((lab, src), ("click:I_OROCHI_FIRE", "oas_modal_action"))

        # 2. Sougenbi switches to configured '贪' (C_C_GREED) before firing
        sg_cfg = types.SimpleNamespace(
            sougenbi=types.SimpleNamespace(
                sougenbi_config=types.SimpleNamespace(sougenbi_class="贪"),
                general_battle_config=types.SimpleNamespace(lock_team_enable=True),
            )
        )
        p_s, _, _ = _make(
            "Sougenbi",
            {"I_S_CHECK_SOUGENBI", "I_S_FIRE"},
            sg_cfg,
            extra={"C_C_GREED": types.SimpleNamespace(name="C_C_GREED")},
        )
        lab_s, _, _ = p_s.predict_with_backoff(Pair("Sougenbi", "page_soul_zones", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab_s, "click:C_C_GREED")

        # 3. EvoZone selects configured '风麒麟' (I_WIND_KIRIN)
        evo_cfg = types.SimpleNamespace(
            evo_zone=types.SimpleNamespace(
                evo_zone_config=types.SimpleNamespace(kirin_type="风麒麟", layer="拾层"),
            )
        )
        p_e, _, _ = _make("EvoZone", {"I_FIRE_KIRIN", "I_WIND_KIRIN", "I_LIGHTNING_KIRIN"}, evo_cfg)
        lab_e, _, _ = p_e.predict_with_backoff(Pair("EvoZone", "page_awake_zones", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab_e, "click:I_WIND_KIRIN")

        # 4. HeroTest selects configured '兵藏秘境' (I_BCMJ) over default I_GBB
        ht_cfg = types.SimpleNamespace(
            hero_test=types.SimpleNamespace(
                herotest=types.SimpleNamespace(layer="兵藏秘境"),
            )
        )
        p_ht, _, _ = _make("HeroTest", {"I_GBB", "I_BCMJ"}, ht_cfg)
        lab_ht, _, _ = p_ht.predict_with_backoff(Pair("HeroTest", "page_hero_test", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab_ht, "click:I_BCMJ")

        # 5. GoryouRealm selects configured '暗黑豹' (C_GR_C_3)
        gr_cfg = types.SimpleNamespace(
            goryou_realm=types.SimpleNamespace(
                goryou_config=types.SimpleNamespace(goryou_class="暗黑豹"),
            )
        )
        p_gr, _, _ = _make(
            "GoryouRealm",
            set(),
            gr_cfg,
            extra={"C_GR_C_3": types.SimpleNamespace(name="C_GR_C_3"), "C_GR_LEVEL_3": types.SimpleNamespace(name="C_GR_LEVEL_3")},
        )
        lab_gr, _, _ = p_gr.predict_with_backoff(Pair("GoryouRealm", "page_goryou_realm", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab_gr, "click:C_GR_C_3")

        # 6. KekkaiActivation respects card_type='斗鱼' (FISH before KAIKO)
        ka_cfg = types.SimpleNamespace(
            kekkai_activation=types.SimpleNamespace(
                activation_config=types.SimpleNamespace(card_type="斗鱼"),
            )
        )
        p_ka, _, _ = _make("KekkaiActivation", {"I_A_CHECK_CARD", "I_A_EMPTY", "I_CARDS_KAIKO_6", "I_CARDS_FISH_6"}, ka_cfg)
        lab_ka, _, _ = p_ka.predict_with_backoff(Pair("KekkaiActivation", "page_guild_card", None, 0, True, "click", None, 0, 0))
        self.assertEqual(lab_ka, "click:I_CARDS_FISH_6")

    def test_souls_tidy_arg_labels_are_accurate(self):
        detail = oas_task_config.get_task_config("SoulsTidy", profile="tomoe1")
        args_by_name = {
            a["name"]: a["label"]
            for g in detail["groups"]
            for a in g["args"]
        }
        self.assertEqual(args_by_name.get("enable_greed"), "是否启用贪吃鬼")
        self.assertEqual(args_by_name.get("enable_maneki"), "是否启用奉纳")

    def test_chess_config_matches_trained_chess_pro_model_and_migrates_legacy(self):
        from chess_pro import AUTO_LINEUP
        from chess_pro.catalog import PLAYBOOKS

        td, temp_oas = self._make_temp_oas_config_dir()
        try:
            # 1. Verify fresh schema exposes all trained ChessPro controls with disambiguated Chinese labels
            cfg = oas_task_config.get_task_config("Chess", profile="tomoe1", oas_repo=temp_oas)
            self.assertTrue(cfg["ok"])
            cc_grp = next(g for g in cfg["groups"] if g["key"] == "chess_config")
            args = {a["name"]: a for a in cc_grp["args"]}
            self.assertEqual(
                list(args.keys()),
                [
                    "policy_mode",
                    "lineup",
                    "stop_goal",
                    "realm_vote",
                    "auto_refresh_grigri",
                    "use_recommended_badge",
                    "run_count",
                    "matchmaking_timeout_seconds",
                    "limit_time",
                ],
            )
            # Legacy dead OAS fields are gone
            for removed in ("lineup_mode", "recommended_lineup_name", "rank_protection", "coin_full_exit", "lineup_bond"):
                self.assertNotIn(removed, args)

            # Policy modes match ChessProPolicyValueNet (hybrid / neural / rule)
            pm_opts = {o["value"]: o["label"] for o in args["policy_mode"]["options"]}
            self.assertEqual(list(pm_opts.keys()), ["hybrid", "neural", "rule"])
            self.assertIn("混合小模型", pm_opts["hybrid"])

            # Lineups 100% synced with AUTO_LINEUP + all 10 S4 PLAYBOOKS
            lu_opts = {o["value"]: o["label"] for o in args["lineup"]["options"]}
            self.assertEqual(list(lu_opts.keys()), [AUTO_LINEUP] + list(PLAYBOOKS.keys()))
            self.assertEqual(lu_opts["auto"], "AI 自动选择")
            self.assertEqual(lu_opts["hanshuang"], "寒霜")
            self.assertEqual(lu_opts["pinganjing"], "平安京")
            self.assertEqual(lu_opts["liudao"], "六道言灵")

            # Realm vote includes S4 realms and disambiguates auto/none vs lineup/stop_goal
            rv_opts = {o["value"]: o["label"] for o in args["realm_vote"]["options"]}
            self.assertIn("智能优选", rv_opts["auto"])
            self.assertIn("不投票", rv_opts["none"])
            for realm in ("孔雀国", "常世之国", "香行域", "铃鹿山", "善见城"):
                self.assertIn(realm, rv_opts)

            sg_opts = {o["value"]: o["label"] for o in args["stop_goal"]["options"]}
            self.assertEqual(list(sg_opts.keys()), ["none", "top2", "first"])
            self.assertIn("打满设定局数", sg_opts["none"])

            # 2. Save updated ChessPro config & verify runtime loader + override precedence
            updated = oas_task_config.update_task_config(
                "Chess",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "chess_config": {
                        "policy_mode": "neural",
                        "lineup": "liudao",
                        "stop_goal": "first",
                        "realm_vote": "孔雀国",
                        "auto_refresh_grigri": False,
                        "use_recommended_badge": True,
                        "run_count": 3,
                        "matchmaking_timeout_seconds": 120,
                        "limit_time": "02:00:00",
                    }
                },
            )
            self.assertTrue(updated["ok"])
            rt = oas_task_config.resolve_chess_runtime_config("tomoe1", oas_repo=temp_oas, lineup_override="auto")
            self.assertEqual(rt["policy_mode"], "neural")
            self.assertEqual(rt["lineup"], "liudao")  # 'auto' default from UI honors saved lineup!
            self.assertEqual(rt["stop_goal"], "first")
            self.assertEqual(rt["realm_vote"], "孔雀国")
            self.assertFalse(rt["auto_refresh_grigri"])
            self.assertTrue(rt["use_recommended_badge"])
            self.assertEqual(rt["run_count"], 3)
            self.assertEqual(rt["matchmaking_timeout_seconds"], 120)
            self.assertEqual(rt["limit_time_seconds"], 7200)

            # Explicit non-auto override from Goal API takes precedence over saved lineup
            rt_ov = oas_task_config.resolve_chess_runtime_config("tomoe1", oas_repo=temp_oas, lineup_override="haiguo")
            self.assertEqual(rt_ov["lineup"], "haiguo")

            # Summary highlights use localized Chinese labels
            summ = oas_task_config.summarize_all_task_configs(profile="tomoe1", oas_repo=temp_oas)
            hl = summ["tasks"]["Chess"]["mode_highlights"]
            self.assertIn("六道言灵", hl)
            self.assertIn("纯小模型决策", hl)

            # 3. Legacy OAS JSON seamlessly migrates without ValidationError
            legacy_path = temp_oas / "config" / "legacy_chess.json"
            legacy_raw = json.loads((temp_oas / "config" / "template.json").read_text(encoding="utf-8-sig"))
            legacy_raw["chess"]["chess_config"] = {
                "lineup_mode": "游戏推荐",
                "recommended_lineup_name": "冥府",
                "realm_vote": "自动",
                "lineup_bond": "冥府",
                "rank_protection": False,
                "run_count": 0,
                "matchmaking_timeout_seconds": 60,
                "limit_time": "00:30:00",
                "coin_full_exit": False,
                "continue_grigri_refresh_below_nine": False,
            }
            legacy_path.write_text(json.dumps(legacy_raw, ensure_ascii=False, indent=2), encoding="utf-8")
            leg_cfg = oas_task_config.get_task_config("Chess", profile="legacy_chess", oas_repo=temp_oas)
            leg_args = {a["name"]: a["value"] for g in leg_cfg["groups"] if g["key"] == "chess_config" for a in g["args"]}
            self.assertEqual(leg_args["lineup"], "mingfu")
            self.assertEqual(leg_args["realm_vote"], "auto")
            self.assertEqual(leg_args["policy_mode"], "hybrid")
            self.assertEqual(leg_args["run_count"], 1)

            # 4. /tomoe-ai/task-models reports trained ChessPro model for Chess
            client = TestClient(server_app_mod.app)
            tm = client.get("/tomoe-ai/task-models?profile=tomoe1")
            self.assertEqual(tm.status_code, 200)
            chess_m = tm.json()["models"]["Chess"]
            self.assertEqual(chess_m["path"], "models/chess_pro/chess_policy_v1.npz")
            self.assertIn("ChessPro", chess_m["label"])
        finally:
            td.cleanup()

    def test_worker_chess_applies_saved_chess_config_and_stop_goal(self):
        import sys
        from unittest.mock import patch

        tools_dir = str(WORKSPACE / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import worker_chess

        td, temp_oas = self._make_temp_oas_config_dir()
        try:
            oas_task_config.update_task_config(
                "Chess",
                profile="tomoe1",
                oas_repo=temp_oas,
                groups={
                    "chess_config": {
                        "policy_mode": "neural",
                        "lineup": "hanshuang",
                        "stop_goal": "top2",
                        "realm_vote": "常世之国",
                        "auto_refresh_grigri": False,
                        "use_recommended_badge": True,
                        "run_count": 3,
                        "matchmaking_timeout_seconds": 75,
                        "limit_time": "01:30:00",
                    }
                },
            )
            calls = []
            runner_inits = []
            ranks_seq = [4, 2, 1]

            class FakeDevice:
                def __init__(self, **kw):
                    self.actions = 12

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return None

                def check_stop(self):
                    return None

                def calibrate_color_order(self):
                    return True

            class FakeRunner:
                def __init__(self, device, vision, **kw):
                    runner_inits.append(kw)

                def play_single_game(self, lineup_key, **kw):
                    calls.append((lineup_key, kw))
                    on_sel = kw.get("on_lineup_selected")
                    if callable(on_sel):
                        on_sel("hanshuang")
                    rk = ranks_seq[len(calls) - 1]
                    return {
                        "rank": rk,
                        "max_round": 24,
                        "game_id": f"g{len(calls)}",
                        "rank_screenshot": f"shot_{len(calls)}.png",
                        "duration_s": 120.0,
                    }

                def return_to_courtyard(self):
                    return True

            args = types.SimpleNamespace(
                task="Chess",
                config="tomoe1",
                oas=str(temp_oas),
                chess_lineup="auto",
                stop=temp_oas / "STOP",
                max_actions=1000,
                preflight_only=True,
            )
            events = []
            match = worker_chess.ChessMatch(args, events.append)
            with (
                patch.object(worker_chess, "Tomoe1Device", FakeDevice),
                patch.object(worker_chess, "LiveChessRunner", FakeRunner),
                patch.object(worker_chess, "ChessVision", lambda: object()),
            ):
                match.prepare()
                stats = match.run(max_actions=1000)

            # Should stop after Game 2 because stop_goal='top2' and Game 2 achieved rank=2!
            self.assertEqual(len(calls), 2)
            self.assertTrue(runner_inits[0]["target_top2"])
            lu, kw = calls[0]
            self.assertEqual(lu, "hanshuang")
            self.assertEqual(kw["policy_mode"], "neural")
            self.assertEqual(kw["realm_vote"], "常世之国")
            self.assertFalse(kw["auto_refresh_grigri"])
            self.assertTrue(kw["use_recommended_badge"])
            self.assertEqual(kw["matchmaking_timeout_s"], 75.0)
            self.assertTrue(stats["task_completed"])
            self.assertTrue(stats["goal_reached"])
            self.assertEqual(stats["games_played"], 2)
            self.assertEqual(stats["ranks"], [4, 2])
            self.assertEqual(stats["best_rank"], 2)
        finally:
            td.cleanup()

    def test_chess_routes_non_tomoe1_profiles_and_ldplayer_to_chess_pro(self):
        import sys
        from unittest.mock import patch

        tools_dir = str(WORKSPACE / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import worker_chess
        from server import runs as server_runs

        td, temp_oas = self._make_temp_oas_config_dir()
        try:
            # 1. Create a non-tomoe1 LDPlayer profile (ld-0 -> 127.0.0.1:5555) with legacy 六角山 typo
            ld_raw = json.loads((temp_oas / "config" / "template.json").read_text(encoding="utf-8-sig"))
            ld_raw.setdefault("script", {}).setdefault("device", {})["serial"] = "127.0.0.1:5555"
            ld_raw["script"]["device"]["emulatorinfo_name"] = "LDPlayer-0"
            ld_raw["chess"]["chess_config"] = {
                "lineup_mode": "游戏推荐",
                "recommended_lineup_name": "六角山",
                "lineup_bond": "六角山",
                "realm_vote": "自动",
            }
            (temp_oas / "config" / "ld-0.json").write_text(
                json.dumps(ld_raw, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            # 2. RunManager.start("Chess", "model", "ld-0", chess_lineup=None) auto-routes to chess_pro!
            rm = server_runs.RunManager()
            started_recs = []

            class DummyLease:
                def acquire(self):
                    return self

                def release(self):
                    return None

            with (
                patch.object(rm, "_run_model", side_effect=lambda rec, oas, ma: started_recs.append((rec, ma))),
                patch("server.device_guard.DeviceLease", return_value=DummyLease()),
                patch("server.loop_control.device_owners", return_value=[]),
            ):
                rec_dict = rm.start(
                    "Chess", "model", "ld-0", temp_oas,
                    allow_experimental=True, max_actions=100, confirmed=True, chess_lineup=None,
                )
            self.assertEqual(rec_dict.get("chess_lineup"), "qijiaoshan")
            self.assertEqual(len(started_recs), 1)
            self.assertEqual(started_recs[0][0].chess_lineup, "qijiaoshan")

            # 3. worker_chess resolves LDPlayer device without MuMu IPC and lifts 100-action UI cap to full match!
            dev_kwargs = []

            class FakeDevice:
                def __init__(self, **kw):
                    dev_kwargs.append(kw)
                    self.actions = 5

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return None

                def check_stop(self):
                    return None

                def calibrate_color_order(self):
                    return True

            class FakeRunner:
                def __init__(self, device, vision, **kw):
                    pass

                def play_single_game(self, lineup_key, **kw):
                    on_sel = kw.get("on_lineup_selected")
                    if callable(on_sel):
                        on_sel(lineup_key)
                    return {
                        "rank": 1,
                        "max_round": 25,
                        "game_id": "ld_g1",
                        "rank_screenshot": "ld_shot.png",
                        "duration_s": 100.0,
                    }

                def return_to_courtyard(self):
                    return True

            args = types.SimpleNamespace(
                task="Chess",
                config="ld-0",
                oas=str(temp_oas),
                chess_lineup="qijiaoshan",
                stop=temp_oas / "STOP",
                max_actions=100,
                preflight_only=True,
            )
            match = worker_chess.ChessMatch(args, lambda _ev: None)
            with (
                patch.object(worker_chess, "all_profiles", return_value={}),
                patch.object(worker_chess, "Tomoe1Device", FakeDevice),
                patch.object(worker_chess, "LiveChessRunner", FakeRunner),
                patch.object(worker_chess, "ChessVision", lambda: object()),
            ):
                match.prepare()
                stats = match.run(max_actions=100)

            self.assertTrue(stats["task_completed"])
            self.assertEqual(stats["chess_lineup"], "qijiaoshan")
            self.assertEqual(dev_kwargs[0]["serial"], "127.0.0.1:5555")
            self.assertIsNone(dev_kwargs[0]["instance"])
            self.assertFalse(dev_kwargs[0]["use_nemu_input"])
            self.assertTrue(dev_kwargs[0]["allow_any_device"])
            self.assertEqual(dev_kwargs[0]["profile_name"], "ld-0")
            self.assertGreaterEqual(dev_kwargs[0]["max_actions"], 1000)
        finally:
            td.cleanup()

    def test_resolve_and_apply_task_buff_plan_for_exploration_and_dungeons(self):
        exp_cfg = types.SimpleNamespace(
            exploration=types.SimpleNamespace(
                exploration_config=types.SimpleNamespace(
                    buff_gold_50_click=True,
                    buff_gold_100_click=False,
                    buff_exp_50_click=True,
                    buff_exp_100_click=True,
                )
            )
        )
        self.assertEqual(
            oas_task_config.resolve_task_buff_plan("Exploration", exp_cfg),
            ["gold_50", "exp_50", "exp_100"],
        )

        orochi_cfg = types.SimpleNamespace(
            orochi=types.SimpleNamespace(orochi_config=types.SimpleNamespace(soul_buff_enable=True))
        )
        self.assertEqual(oas_task_config.resolve_task_buff_plan("Orochi", orochi_cfg), ["soul"])

        evo_cfg = types.SimpleNamespace(
            evo_zone=types.SimpleNamespace(evo_zone_config=types.SimpleNamespace(soul_buff_enable=True))
        )
        self.assertEqual(oas_task_config.resolve_task_buff_plan("EvoZone", evo_cfg), ["awake"])

        sg_disabled = types.SimpleNamespace(
            sougenbi=types.SimpleNamespace(
                sougenbi_config=types.SimpleNamespace(buff_enable=False, buff_gold_100_click=True)
            )
        )
        self.assertEqual(oas_task_config.resolve_task_buff_plan("Sougenbi", sg_disabled), [])

        sg_enabled = types.SimpleNamespace(
            sougenbi=types.SimpleNamespace(
                sougenbi_config=types.SimpleNamespace(buff_enable=True, buff_gold_100_click=True, buff_exp_50_click=True)
            )
        )
        self.assertEqual(
            oas_task_config.resolve_task_buff_plan("Sougenbi", sg_enabled),
            ["gold_100", "exp_50"],
        )

        # apply_task_buffs opens and closes configured buffs cleanly and always closes buff drawer
        calls = []

        class FakeBuffRunner:
            device = types.SimpleNamespace(click_record_clear=lambda: None, stuck_record_clear=lambda: None)

            def goto_page(self, pg):
                calls.append(("goto_page", str(pg)))

            def open_buff(self):
                calls.append(("open_buff", None))

            def close_buff(self):
                calls.append(("close_buff", None))

            def gold_50(self, is_open=True):
                calls.append(("gold_50", is_open))
                return True

            def exp_100(self, is_open=True):
                calls.append(("exp_100", is_open))
                return True

        res_open = oas_task_config.apply_task_buffs(FakeBuffRunner(), ["exp_100", "gold_50"], is_open=True, goto_main=False)
        self.assertTrue(res_open["ok"])
        self.assertEqual(res_open["applied"], ["gold_50", "exp_100"])
        self.assertEqual(calls, [("open_buff", None), ("gold_50", True), ("exp_100", True), ("close_buff", None)])

        calls.clear()
        res_close = oas_task_config.apply_task_buffs(FakeBuffRunner(), ["gold_50", "exp_100"], is_open=False, goto_main=False)
        self.assertTrue(res_close["ok"])
        self.assertEqual(calls, [("open_buff", None), ("gold_50", False), ("exp_100", False), ("close_buff", None)])

        # GeneralBuff OCR normalization handles spaces and fullwidth percent signs
        oas_task_config._ensure_oas_importable(oas_task_config._resolve_oas_repo(None))
        from tasks.Component.GeneralBuff.general_buff import GeneralBuff
        self.assertTrue(GeneralBuff._buff_ocr_matches("战斗胜利获得的经验增加 100％", "战斗胜利获得的经验增加100%"))
        self.assertTrue(GeneralBuff._buff_ocr_matches("金币增加50%", "战斗胜利获得的金币增加50%"))
        self.assertFalse(GeneralBuff._buff_ocr_matches("金币增加100%", "战斗胜利获得的金币增加50%"))


if __name__ == "__main__":
    unittest.main()
