# This Python file uses the following encoding: utf-8
"""版本活动（倚梦飞行：绮想之夜探索 / 安可合战战斗）OAS 页面图定义。"""
from __future__ import annotations

from module.atom.click import RuleClick
from module.logger import logger
from tasks.GameUi.default_pages import page_act_list, page_main
from tasks.GameUi.page_definition import Page
from tasks.GlobalGame.assets import GlobalGameAssets
from tasks.VersionActivity.assets import VersionActivityAssets
from tasks.VersionActivity.recognizer import (
    analyze_version_activity_frame,
    detect_version_activity_page,
    parse_remaining_count,
)


def _is_page(task, expected: str) -> bool:
    img = getattr(getattr(task, "device", None), "image", None)
    if img is None:
        return False
    return detect_version_activity_page(img) == expected


def is_version_activity_hub(task) -> bool:
    return _is_page(task, "page_version_activity_hub")


def is_version_activity_explore(task) -> bool:
    return _is_page(task, "page_version_activity_explore")


def is_version_activity_map(task) -> bool:
    return _is_page(task, "page_version_activity_map")


def is_version_activity_event(task) -> bool:
    return _is_page(task, "page_version_activity_event")


def is_version_activity_trial(task) -> bool:
    return _is_page(task, "page_version_activity_trial")


def enter_overview_to_version_hub(task) -> bool:
    """在活动总览中选中「版本活动」并点击「前往活动」进入倚梦飞行主页。"""
    img = getattr(getattr(task, "device", None), "image", None)
    if img is None:
        return False
    info = analyze_version_activity_frame(img)
    if info.get("page") != "page_act_list":
        return False
    if not info.get("overview_has_version_banner"):
        row_box = info.get("overview_version_row_box")
        if row_box is not None:
            x, y, w, h = row_box
            task.click(RuleClick((x, y, w, h), (x, y, w, h), name="VA_OVERVIEW_VERSION_ROW"), interval=0.6)
            return True
        logger.warning("VersionActivity: 版本活动行未在当前活动总览屏内，尝试向上滑动左侧列表")
        task.device.swipe((115, 540), (115, 220))
        return True
    goto_box = info.get("overview_goto_box")
    if goto_box is not None:
        x, y, w, h = goto_box
        task.click(RuleClick((x, y, w, h), (x, y, w, h), name="VA_GOTO_ACTIVITY"), interval=0.8)
        return True
    task.click(VersionActivityAssets.C_VA_GOTO_ACTIVITY, interval=0.8)
    return True


# OAS 任务级页面图定义（仅在加载 VersionActivity 时注册，不影响常规 43 项任务的全局门禁）
page_version_activity_hub = Page(is_version_activity_hub, key="page_version_activity_hub", priority=36)
page_version_activity_explore = Page(is_version_activity_explore, key="page_version_activity_explore", priority=38)
page_version_activity_trial = Page(is_version_activity_trial, key="page_version_activity_trial", priority=38)
page_version_activity_map = Page(is_version_activity_map, key="page_version_activity_map", priority=37)
page_version_activity_event = Page(is_version_activity_event, key="page_version_activity_event", priority=39)

page_act_list.connect(
    page_version_activity_hub,
    enter_overview_to_version_hub,
    key="page_act_list->page_version_activity_hub",
)
page_version_activity_hub.connect(
    page_act_list,
    GlobalGameAssets.I_UI_BACK_YELLOW,
    key="page_version_activity_hub->page_act_list",
)
page_version_activity_hub.connect(
    page_version_activity_explore,
    VersionActivityAssets.C_VA_HUB_EXPLORE,
    key="page_version_activity_hub->page_version_activity_explore",
)
page_version_activity_hub.connect(
    page_version_activity_trial,
    VersionActivityAssets.C_VA_HUB_BATTLE,
    key="page_version_activity_hub->page_version_activity_trial",
)
page_version_activity_explore.connect(
    page_version_activity_hub,
    GlobalGameAssets.I_UI_BACK_YELLOW,
    key="page_version_activity_explore->page_version_activity_hub",
)
page_version_activity_trial.connect(
    page_version_activity_hub,
    GlobalGameAssets.I_UI_BACK_YELLOW,
    key="page_version_activity_trial->page_version_activity_hub",
)
page_version_activity_map.connect(
    page_version_activity_hub,
    GlobalGameAssets.I_UI_BACK_YELLOW,
    key="page_version_activity_map->page_version_activity_hub",
)
page_version_activity_map.connect(
    page_version_activity_event,
    VersionActivityAssets.C_VA_MAP_CARD_REALM_GO,
    key="page_version_activity_map->page_version_activity_event",
)
page_version_activity_map.connect(
    page_version_activity_trial,
    VersionActivityAssets.C_VA_MAP_PRISON_TRIAL_GO,
    key="page_version_activity_map->page_version_activity_trial",
)
page_version_activity_event.connect(
    page_version_activity_map,
    VersionActivityAssets.C_VA_EVENT_CLOSE,
    key="page_version_activity_event->page_version_activity_map",
)
