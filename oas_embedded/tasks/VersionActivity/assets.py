# This Python file uses the following encoding: utf-8
"""版本活动（命局无归）视觉资产与安全点击区域定义（1280x720 基准坐标）。"""
from __future__ import annotations

from pathlib import Path

from module.atom.click import RuleClick
from module.atom.image import RuleImage
from module.atom.ocr import RuleOcr

_GAMEUI_PAGE_DIR = Path(__file__).resolve().parents[1] / "GameUi" / "page"


class VersionActivityAssets:
    # 庭院右侧「活动」总览入口图标（复用已实测验证模板）
    I_VA_COURTYARD_ACTIVITY = RuleImage(
        roi_front=(1184, 146, 39, 39),
        roi_back=(1160, 108, 86, 440),
        threshold=0.86,
        method="Template matching",
        file=str(_GAMEUI_PAGE_DIR / "version_courtyard_entry.png"),
    )
    I_VA_COURTYARD_ACTIVITY_RECENT = RuleImage(
        roi_front=(1184, 146, 39, 39),
        roi_back=(1160, 108, 86, 440),
        threshold=0.88,
        method="Template matching",
        file=str(_GAMEUI_PAGE_DIR / "version_courtyard_recent.png"),
    )
    # 活动总览标题锚点（与 GameUiAssets.I_CHECK_ACT_LIST 互补）
    I_VA_OVERVIEW_TITLE = RuleImage(
        roi_front=(149, 17, 139, 39),
        roi_back=(130, 8, 180, 60),
        threshold=0.88,
        method="Template matching",
        file=str(_GAMEUI_PAGE_DIR / "version_overview_title.png"),
    )

    # 活动总览左侧「版本活动」页签与右下「前往活动」按钮
    O_VA_OVERVIEW_ROW = RuleOcr(
        roi=(25, 80, 195, 595),
        area=(25, 80, 195, 595),
        mode="Full",
        method="Default",
        keyword="版本活动",
        name="VA_OVERVIEW_VERSION_ROW",
    )
    C_VA_GOTO_ACTIVITY = RuleClick(
        roi_front=(1070, 632, 145, 46),
        roi_back=(1050, 620, 185, 70),
        name="VA_GOTO_ACTIVITY",
    )

    # 命局无归活动主页入口（「牌中幻境」探索 / 「罪狱试炼」战斗）
    C_VA_HUB_CARD_REALM = RuleClick(
        roi_front=(252, 220, 65, 110),
        roi_back=(240, 190, 95, 160),
        name="VA_HUB_CARD_REALM",
    )
    C_VA_HUB_PRISON_TRIAL = RuleClick(
        roi_front=(205, 420, 68, 110),
        roi_back=(195, 395, 95, 155),
        name="VA_HUB_PRISON_TRIAL",
    )

    # 牌中幻境地图（第一层等）左上角快捷跳转「>>」按钮
    C_VA_MAP_CARD_REALM_GO = RuleClick(
        roi_front=(238, 118, 28, 28),
        roi_back=(230, 110, 44, 44),
        name="VA_MAP_CARD_REALM_GO",
    )
    C_VA_MAP_PRISON_TRIAL_GO = RuleClick(
        roi_front=(238, 202, 28, 28),
        roi_back=(230, 194, 44, 44),
        name="VA_MAP_PRISON_TRIAL_GO",
    )

    # 牌中幻境「战斗事件」弹窗：挑战按钮与右上角关闭「X」
    C_VA_EVENT_CHALLENGE = RuleClick(
        roi_front=(1112, 542, 102, 60),
        roi_back=(1095, 528, 136, 92),
        name="VA_EVENT_CHALLENGE",
    )
    C_VA_EVENT_CLOSE = RuleClick(
        roi_front=(1208, 78, 32, 30),
        roi_back=(1196, 68, 56, 50),
        name="VA_EVENT_CLOSE",
    )

    # 罪狱试炼挑战按钮
    C_VA_TRIAL_CHALLENGE = RuleClick(
        roi_front=(1118, 595, 106, 56),
        roi_back=(1100, 580, 142, 92),
        name="VA_TRIAL_CHALLENGE",
    )
