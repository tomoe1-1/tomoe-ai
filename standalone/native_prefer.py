"""Native prefer / stop / exit-cancel rules without OAS RuleImage.

Ports the critical STOP_ON_BATTLE / prepare / exit-cancel contracts from
trace/live.py into a standalone decision layer consumed by NativePlayLoop.
Template ids resolve via standalone.match + play assets only.
"""
from __future__ import annotations

from typing import Iterable, Optional

# Tasks that prove shortest fight then idle-stop (mirror live.py).
STOP_ON_BATTLE_TASKS = frozenset({
    "AreaBoss", "DemonEncounter", "Orochi", "EvoZone", "Exploration",
    "GoldYoukai", "ExperienceYoukai", "Sougenbi", "GoryouRealm",
    "RealmRaid", "Secret", "BondlingFairyland", "RyouToppa",
    "WantedQuests", "Tako", "Hunt",
})

PREPARE_ASSETS = (
    "I_PREPARE_HIGHLIGHT",
    "I_PREPARE_DARK",
    "I_BUFF",
)

BATTLE_ASSETS = (
    "I_BATTLE_INFO",
    "I_BATTLE_STATE_INFO",
    "I_LOCAL",
    "I_FRIENDS",
)

EXIT_DIALOG_ASSETS = (
    "I_EXIT_DIALOG_NEW",
    "I_EXIT_ENSURE_NEW",
    "I_EXIT_ENSURE",
    "I_FALSE",
    "I_UI_CANCEL",
)

CANCEL_ASSETS = (
    "I_FALSE",
    "I_UI_CANCEL",
    "I_E_EXIT_CANCEL",
)

CONFIRM_LEAVE_ASSETS = (
    "I_UI_CONFIRM",
    "I_EXIT_ENSURE",
    "I_EXIT_ENSURE_NEW",
)

# Labels that must be deferred while in battle (never leave / confirm leave).
BATTLE_DEFER_TARGETS = frozenset({
    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
    "UI_UI_BACK_RED", "I_UI_BACK_RED",
    "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE",
    "I_EXIT", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW",
    "I_UI_CONFIRM", "I_UI_CONFIRM_YES", "UI_UI_CONFIRM",
    "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT", "I_UI_CONFIRM_SAMLL",
    "PAGE_CHESS_EXIT", "I_CHESS_EXIT", "CHESS_EXIT",
})

CANCEL_ALLOWED_IN_BATTLE = frozenset({
    "I_FALSE", "I_UI_CANCEL", "UI_UI_CANCEL", "I_E_EXIT_CANCEL",
})

# Bottom-right 准备 drum fallbacks on 1280x720 (from live._hunt_hard_prepare).
PREPARE_COORDS = (
    (1178, 586), (1128, 586), (1178, 620), (1200, 600), (1150, 570), (1220, 630),
)

# NIGHT_NOV8J_EXIT_CANCEL -- Left 取消 on 确认退出战斗 dialog (never 确定).
CANCEL_COORDS = (
    (479, 431), (460, 425), (500, 440), (440, 420), (520, 435),
)

# t86u_HUNT_NETHER -- OAS Hunt/阴界: detail 挑战 + start-round 确定 (≠ exit 取消)
NETHERWORLD_START_Q_ASSETS = ("I_NW_START_Q",)
NETHERWORLD_START_CONFIRM_ASSETS = ("I_NW_START_CONFIRM",)
# OAS C_NW_START_CONFIRM roi (684,421,141,37) center ≈ (755, 439) — RIGHT golden 确定 only
NW_START_CONFIRM_COORDS = (
    (755, 439), (720, 430), (780, 445),
)
# OAS I_NW_CHALLAGE roi (306,590,171,63) center ≈ (391, 621) — bottom-LEFT golden 挑战
NW_CHALLAGE_COORDS = (
    (391, 621), (350, 615), (430, 630),
)




def is_page_exp_main(matches: dict) -> bool:
    """True when exploration chapter/map chrome shows settings (page_exp_main marker)."""
    m = matches.get("I_E_SETTINGS_BUTTON") or {}
    return bool(m.get("ok"))

def classify_battle_page(matches: dict) -> str:
    """Return page_battle / page_battle_prepare / page_battle_result / unknown.

    Prefer battle over prepare when both fire (already in fight).
    """
    def ok(aid: str) -> bool:
        m = matches.get(aid) or {}
        return bool(m.get("ok"))

    if ok("I_WIN") or ok("I_REWARD") or ok("I_BATTLE_STATE_INFO"):
        # result markers; still may overlap battle
        if ok("I_BATTLE_INFO") and not ok("I_PREPARE_HIGHLIGHT") and not ok("I_PREPARE_DARK"):
            return "page_battle"
        if ok("I_WIN") or ok("I_REWARD"):
            return "page_battle_result"
    if ok("I_BATTLE_INFO") or ok("I_LOCAL") or ok("I_FRIENDS"):
        if ok("I_PREPARE_HIGHLIGHT") or ok("I_PREPARE_DARK"):
            return "page_battle_prepare"
        return "page_battle"
    # NIGHT6_BUFF_NOT_PREPARE -- I_BUFF alone false-fires on exploration UI
    if ok("I_PREPARE_HIGHLIGHT") or ok("I_PREPARE_DARK"):
        return "page_battle_prepare"
    return "unknown"


# NIGHT_NOV8_SCROLL_FIRST -- I_MAIN_SCROLL_EXPAND must stay ahead of dock/task clicks when collapsed

# t87u_AB_LEAVE -- AreaBoss panel red-X vs mid-battle exit-confirm
AB_CLOSE_RED_ROI = (1180, 0, 1280, 80)  # OAS ab_close_red ~1194,24
AB_CLOSE_ASSETS = ("I_AB_CLOSE_RED",)


def ab_close_center_ok(cx: int, cy: int) -> bool:
    """True if point is top-right AreaBoss panel close (not exit-dialog 确定)."""
    x0, y0, x1, y1 = AB_CLOSE_RED_ROI
    return x0 <= int(cx) <= x1 and y0 <= int(cy) <= y1


def ab_allow_close_red(page: str | None, blob: str | None = None) -> bool:
    """Panel leave OK; forbidden on battle pages or when exit-dialog OCR present."""
    if page in ("page_battle", "page_battle_prepare", "page_battle_team"):
        return False
    if ocr_exit_cancel_hint(blob) == "cancel_required":
        return False
    if ocr_netherworld_start_hint(blob) == "confirm_required":
        return False
    return True

def prefer_for(task: str, page: Optional[str]) -> list[str]:
    """Thin prefer list for native short-run (click:ASSET ids)."""
    page = page or None
    # DailyTrifles: courtyard/main -> daily entry; yellow-back out of exploration.
    # NIGHT13_DAILYTRIFLES -- mail/courtyard affairs/one-complete + leave stray pages.
    if task == "DailyTrifles":
        if page == "page_main":
            # NIGHT14_CHAT_CLOSE_PREFER / NIGHT19_CHAT_TR_PREFER -- 粉X then chat close -- collapse chat before mail/affairs
            # NIGHT14_MAIL_ONCE_ORDER -- claim/leave before openers
            return [
                "click:I_OVERLAY_CLOSE_PINK",

            # NIGHT23_GUILD_WISH -- enter 阴阳寮祈愿; depth handles already_full/insufficient
            "click:I_MAIN_GOTO_GUILD",
            "click:I_GUILD_TO_WISH",
            "click:I_DT_GW_DONATE_RED",
            "click:I_DT_GW_DONATE",
            "click:I_DT_GW_GIVE",
            "click:I_DT_GW_CONFIRM",
            "click:I_DT_GW_ONE_COLLECT",
            "click:I_DT_GW_THANKS",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_HARVEST_CHAT_CLOSE",
                "click:I_HARVEST_MAIL_CONFIRM",
                "click:I_UI_CONFIRM_YES",
                "click:I_HARVEST_MAIL_ALL",
                "click:I_READ_ALL_MAIL",
                "click:I_REWARD",
                "click:I_RED_CLOSE",
                # NIGHT_NOV8K -- OAS top-right COPY2 first; mid-band COPY last
                "click:I_DT_HARVEST_MAIL_COPY2",
                "click:I_HARVEST_MAIL",
                "click:I_HARVEST_MAIL_COPY",
                "click:I_ONE_CLICK_BLESS",
                "click:I_L_COLLECT",
                "click:I_ENTER_COURTYARD_AFFAIRS",
                "click:I_ENTER_DAILY",
                "click:I_MAIN_GOTO_DAILY",
            ]
        if page == "page_courtyard_affairs":
            # NIGHT15_AFFAIRS_PREFER -- complete/reward first; single back only via runner cap
            return [
                "click:I_UI_CONFIRM_YES",
                "click:I_HARVEST_MAIL_CONFIRM",
                "click:I_REWARD",
                "click:I_ONE_COMPLETE",
                "click:I_ONE_CLICK_BLESS",
                "click:I_L_COLLECT",
                "click:I_DT_COURTYARD_BACK",
                "click:I_UI_BACK_YELLOW",
            ]
        if page == "page_daily":
            return [
                "click:I_ONE_COMPLETE",
                "click:I_STORE_DAILY",
                "click:I_CHECK_IN_DAILY",
                "click:I_CHECK_DAILY",
                "click:I_UI_BACK_YELLOW",
                "click:I_DT_COURTYARD_BACK",
            ]
        if page == "page_growth":
            # NIGHT6_LEAVE_GROWTH -- leave growth via blue back (Daily path).
            return [
                "click:I_UI_BACK_BLUE",
                "click:I_UI_BACK_YELLOW",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
            ]
        if page in ("page_guild", "page_kekkai"):
            # Nov-8e OAS: guild?I_GUILD_TO_WISH donate path before leave (was BACK-only ? never beyond insufficient)
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_GUILD_TO_WISH",
                "click:I_DT_GW_DONATE_RED",
                "click:I_DT_GW_DONATE",
                "click:I_DT_GW_GIVE",
                "click:I_DT_GW_CONFIRM",
                "click:I_DT_GW_ONE_COLLECT",
                "click:I_DT_GW_THANKS",
                "click:I_UI_BACK_YELLOW",
                "click:I_DT_COURTYARD_BACK",
                "click:I_UI_BACK_BLUE",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
            ]
        if page in ("page_chapter_select", "page_town"):
            # NIGHT14_DT_CHAPTER_LEAVE -- leave chapter LIST/town to courtyard; never fight.
            return [
                "click:I_E_EXIT_CONFIRM",
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_BLUE",
                "click:I_UI_BACK_CIRCLE",
                "click:I_DT_COURTYARD_BACK",
            ]
        if page == "page_exploration":
            # NIGHT5_EXPLORATION_FIGHT -- leave exploration via yellow/back only.
            return [
                "click:I_E_EXIT_CONFIRM",
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_BLUE",
                "click:I_UI_BACK_CIRCLE",
                "click:I_DT_COURTYARD_BACK",
            ]
        if page in ("page_battle", "page_battle_prepare"):
            return [
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
            ]
        if page == "page_battle_result":
            # NIGHT13 -- do not thrash mid-result; cancel/exit only if dialog.
            return [
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
            ]
        if page in ("page_mall", "unknown"):
            # Leave shop/unknown via back; never buy.
            # NIGHT14_CHAT_CLOSE_PREFER
            # NIGHT15_UNKNOWN_PREFER -- confirm/reward/one-complete before BACK
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_HARVEST_CHAT_CLOSE",
                "click:I_UI_CONFIRM_YES",
                "click:I_REWARD",
                "click:I_ONE_COMPLETE",
                "click:I_RED_CLOSE",
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_BLUE",
                "click:I_UI_BACK_RED",
                "click:I_DT_COURTYARD_BACK",
            ]
        return []
    # NIGHT13_KU_PLACE -- native-only sketch (no live.py deepen).
    # NIGHT16_KU_PLACE_PREFER -- courtyard→寮→结界→育成; 寄 by template; 智能放入; page-gate.
    if task == "KekkaiUtilize":
        if page == "page_main":
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_HARVEST_CHAT_CLOSE",
                "click:I_MAIN_GOTO_GUILD",
                "click:I_MAIN_SCROLL_EXPAND",
            ]
        if page == "page_guild":
            # OAS: plant_tree_close hook, then I_GUILD_REALM -> page_guild_realm
            return [
                "click:I_PLANT_TREE_CLOSE",
                "click:I_KU_GUILD_COLLAPSE",
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_KU_GUILD_REALM",
                "click:I_UI_BACK_YELLOW",
            ]
        if page in ("page_kekkai", "page_guild_realm"):
            # t80u/t81u OAS: MUST collect harvest bubble above 结界卡 BEFORE foster/growth
            # I_UTILIZE_EXP = 寄养收益; I_KU_CARD_EXP = 结界卡上方经验气泡
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_UTILIZE_EXP",
                "click:I_KU_CARD_EXP",
                "click:I_REWARD",
                "click:I_OCR_SHIKI_GROWTH",
                "click:I_RS_RECORDS_SHIKI",
                "click:I_U_CONFIRM_SMALL",
                "click:I_UI_CONFIRM_YES",
                # ADD only after harvest attempted (runner also gates)
                "click:I_UTILIZE_ADD",
                "click:I_U_ADD_1",
                "click:I_U_ADD_2",
                "click:I_UTILIZE_FRIEND_GROUP",
                "click:I_U_ENTER_REALM",
            ]
        if page in ("page_growth", "page_guild_realm_growth"):
            # NIGHT17: confirm first; own 智能放入; friend + via UTILIZE_ADD (capped); OCR path owns foster
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_KU_GOLD_CONFIRM",
                "click:I_U_CONFIRM_SMALL",
                "click:I_U_CONFIRM_ALTERNATE",
                "click:I_UI_CONFIRM_YES",
                "click:I_AUTO_FILL",
                "click:I_RS_SMART_EXCHANGE",
                "click:I_UTILIZE_ADD",
                "click:I_U_ADD_1",
                "click:I_U_ADD_2",
                "click:I_RS_NO_ADD",
                "click:I_RS_N",
                "click:I_UTILIZE_FRIEND_GROUP",
                "click:I_DETECT_EMPTY_1",
                "click:I_DETECT_EMPTY_2",
                "click:I_DETECT_EMPTY_3",
            ]
        if page in ("page_guild_realm_utilize", "page_kekkai_utilize"):
            return [
                "click:I_U_ENTER_REALM",
                "click:I_UTILIZE_FRIEND_GROUP",
                "click:I_UTILIZE_ZONES_GROUP",
                "click:I_U_ADD_1",
                "click:I_U_ADD_2",
                "click:I_U_CONFIRM_SMALL",
                "click:I_UI_BACK_YELLOW",
            ]
        if page == "unknown":
            # NIGHT_NOV8B5_OAS -- unknown = nav/close only (no fill/add thrash)
            return [
                "click:I_PLANT_TREE_CLOSE",
                "click:I_KU_GUILD_COLLAPSE",
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_HARVEST_CHAT_CLOSE",
                "click:I_KU_GUILD_REALM",
                "click:I_MAIN_GOTO_GUILD",
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_BLUE",
            ]
        return []

    # NIGHT19_DAILY_CHAIN_PREFER -- CollectiveMissions / WeeklyTrifles / WeeklyPurchase / WantedQuests
    if task == "CollectiveMissions":
        # Nov-8e OAS: main?guild?I_CM_CM/banner/shrine?panel; claim/close; no BACK thrash
        if page == "page_main":
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_MAIN_GOTO_GUILD",
                "click:I_MAIN_GOTO_YINYANGLIAO",
                "click:I_MAIN_SCROLL_EXPAND",
            ]
        if page == "page_guild":
            # OAS: shrine dock first; I_CM_CM is on page_shirin; ENTRY_BANNER FP removed
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_CM_SHRINE",
                "click:I_GUILD_TO_SHRIN",
                "click:I_UI_BACK_YELLOW",
            ]
        if page in ("page_shirin", "page_collective_missions", "unknown"):
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_CM_GET_REWARD",
                "click:I_CM_PRESENT",
                "click:I_CM_MATTER",
                "click:I_CM_FEED_SUBMIT",
                "click:I_CM_SWITCH",
                "click:I_CM_CM",
                "click:I_CM_CLOSE",
                "click:I_CM_RECORDS",
                "click:I_REWARD",
                "click:I_L_COLLECT",
                "click:I_ONE_COMPLETE",
                "click:I_UI_CONFIRM_YES",
                "click:I_CM_CLOSE",
                "click:I_UI_BACK_YELLOW",
                "click:I_DT_COURTYARD_BACK",
            ]
        if page in ("page_chapter_select", "page_exploration", "page_town"):
            # t87u-gap: leave explore/chapter thrash before guild→神社; never fight
            return [
                "click:I_E_EXIT_CONFIRM",
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_BLUE",
                "click:I_UI_BACK_CIRCLE",
                "click:I_DT_COURTYARD_BACK",
            ]
        if page in ("page_battle", "page_battle_prepare"):
            return [
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
            ]
        if page == "page_growth":
            return ["click:I_UI_BACK_BLUE", "click:I_UI_BACK_YELLOW"]
        if page in ("page_kekkai", "page_guild_realm"):
            return ["click:I_UI_BACK_YELLOW", "click:I_DT_COURTYARD_BACK"]
        if page == "unknown":
            # t78u OAS anti-thrash
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_CM_CLOSE",
                "click:I_UI_BACK_YELLOW",
            ]
        return [
            "click:I_OVERLAY_CLOSE_PINK",
            "click:I_LOVE_CLOSE_LUCK_RED",
            "click:I_CHAT_CLOSE_BUTTON",
            "click:I_UI_BACK_YELLOW",
            "click:I_MAIN_GOTO_GUILD",
        ]

    if task == "WeeklyTrifles":
        # 庭院→寮→摸鱼；有领则领；进摸鱼页可停
        if page == "page_main":
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_MAIN_GOTO_GUILD",
                "click:I_MAIN_GOTO_YINYANGLIAO",
            ]
        if page == "page_guild":
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_WT_TOUCH_FISH",
                "click:I_REWARD",
                "click:I_L_COLLECT",
                "click:I_UI_BACK_YELLOW",
            ]
        if page in ("page_touch_fish", "unknown"):
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_REWARD",
                "click:I_L_COLLECT",
                "click:I_UI_CONFIRM_YES",
                "click:I_UI_BACK_YELLOW",
                "click:I_DT_COURTYARD_BACK",
            ]
        if page == "page_growth":
            return ["click:I_UI_BACK_BLUE", "click:I_UI_BACK_YELLOW"]
        return [
            "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
            "click:I_UI_BACK_YELLOW",
            "click:I_MAIN_GOTO_GUILD",
        ]

    if task == "WeeklyPurchase":
        # NIGHT20_WP_SHRINE_PREFER -- 庭院→召唤→神龛→黑蛋 buy-or-done; NEVER prefer I_S_NEXT_PERIOD
        if page == "page_main":
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_HARVEST_CHAT_CLOSE",
                "click:I_MAIN_GOTO_SUMMON",
            ]
        if page in ("page_summon", "page_mall"):
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_S_SUMMON_TO_SHRINE",
                "click:I_S_BLACK",
                "click:I_S_BUY_BLACK",
                "click:I_S_BUY_UP",
                "click:I_S_CONFIRM_BLACK",
                "click:I_S_CHECK_BLACK",
                "click:I_S_TOKEN_PAY",
                "click:I_UI_CONFIRM_YES",
                "click:I_U_CONFIRM_SMALL",
            ]
        if page == "page_battle":
            # summon chrome misclassified — shrine only
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_S_SUMMON_TO_SHRINE",
                "click:I_S_BLACK",
                "click:I_S_BUY_BLACK",
                "click:I_S_CONFIRM_BLACK",
                "click:I_UI_CONFIRM_YES",
            ]
        if page == "page_guild":
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_HARVEST_CHAT_CLOSE",
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_BLUE",
                "click:I_DT_COURTYARD_BACK",
            ]
        if page in ("page_growth", "page_kekkai"):
            return ["click:I_UI_BACK_YELLOW", "click:I_UI_BACK_BLUE", "click:I_DT_COURTYARD_BACK"]
        # unknown / other
        if page == "unknown":
            # t78u OAS anti-thrash
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_UI_BACK_YELLOW",
            ]
        return [
            "click:I_OVERLAY_CLOSE_PINK",
            "click:I_LOVE_CLOSE_LUCK_RED",
            "click:I_CHAT_CLOSE_BUTTON",
            "click:I_S_SUMMON_TO_SHRINE",
            "click:I_S_BLACK",
            "click:I_S_BUY_BLACK",
            "click:I_S_BUY_UP",
            "click:I_S_CONFIRM_BLACK",
            "click:I_S_CHECK_BLACK",
            "click:I_S_TOKEN_PAY",
            "click:I_UI_CONFIRM_YES",
            "click:I_MAIN_GOTO_SUMMON",
            "click:I_UI_BACK_YELLOW",
        ]


    if task == "WantedQuests":
        # NIGHT21e -- courtyard 封 entry; no pink on main (FP closes panel)
        # t87u_OAS: checked seal I_WQ_DONE first (completion skin), then SEAL/CHERRY
        if page == "page_main":
            return [
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_HARVEST_CHAT_CLOSE",
                "click:I_WQ_DONE",
                "click:I_WQ_SEAL",
                "click:I_WQ_SEAL_CHERRY",
                "click:I_MAIN_GOTO_EXPLORATION",
            ]
        if page in ("page_exploration", "page_chapter_select"):
            return [
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_WQ_SEAL",
                "click:I_WQ_DONE",
                "click:I_UI_BACK_YELLOW",
            ]
        if page in ("page_wanted",):
            return [
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_WQ_GOTO_1",
                "click:I_WQ_GOTO_2",
                "click:I_WQ_GOTO_3",
                "click:I_WQ_GOTO_4",
                "click:I_WQ_BOX",
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_RED",
            ]
        if page in ("page_battle_prepare", "page_battle"):
            return [
                "click:I_WQ_SEAL",
                "click:I_WQ_DONE",
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
            ]
        if page in ("page_growth", "page_guild", "page_daily", "page_town"):
            return [
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_BLUE",
                "click:I_UI_BACK_RED",
                "click:I_DT_COURTYARD_BACK",
            ]
        if page == "unknown":
            # t78u OAS anti-thrash
            return [
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_UI_BACK_YELLOW",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
            ]
        return [
            "click:I_CHAT_CLOSE_BUTTON",
            "click:I_WQ_SEAL",
            "click:I_WQ_DONE",
            "click:I_WQ_GOTO_1",
            "click:I_MAIN_GOTO_EXPLORATION",
        ]


    if task == "Hunt":
        # t86u_HUNT_NETHER -- OAS: I_NW_CHALLAGE bottom-left 挑战; I_NW_START_CONFIRM
        # right 确定 on 「是否要从N轮开始挑战」(never exit-cancel 取消).
        if page == "page_battle_prepare":
            # Prepare before idle-stop; cancel only if exit dialog also present.
            return [
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
            ]
        if page == "page_battle":
            return ["click:I_FALSE", "click:I_UI_CANCEL"]
        if page == "page_main":
            return ["click:I_MAIN_GOTO_TOWN"]
        if page == "page_town":
            return ["click:I_TOWN_GOTO_HUNT", "click:I_HUNT_HUNT"]
        # hunt lobby / 阴界 detail / 麒麟 / start-round dialog / unknown
        return [
            "click:I_NW_START_CONFIRM",
            "click:I_PREPARE_HIGHLIGHT",
            "click:I_PREPARE_DARK",
            "click:I_NW_CHALLAGE",
            "click:I_KIRIN_CHALLAGE",
            "click:I_NW",
            "click:I_HUNT_HUNT",
            "click:I_TOWN_GOTO_HUNT",
            "click:I_FALSE",
            "click:I_UI_CANCEL",
        ]
    # NIGHT_NOV8B3_AREABOSS -- courtyard→explore→地域鬼王 enter + short fight
    if task == "AreaBoss":
        # t87u_AB_LEAVE: battle = prepare + cancel-exit only (never 确定 / CONFIRM_LEAVE /
        # I_AB_CLOSE_RED). Panel leave = I_AB_CLOSE_RED after fire path (OAS ExitMatcher).
        if page in ("page_battle_prepare", "page_battle"):
            return [
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
            ]
        if page in ("page_area_boss", "page_area_boss_detail"):
            # OAS: fire until close disappears; after fight wait close then click.
            # Prefer fire/battle before close so we do not leave detail pre-fight.
            return [
                "click:I_AB_FIRE",
                "click:I_AB_BATTLE_1",
                "click:I_AB_BATTLE_2",
                "click:I_AB_BATTLE_3",
                "click:I_AB_FILTER",
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
                "click:I_AB_CLOSE_RED",
                "click:I_UI_BACK_YELLOW",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
            ]
        if page in ("page_exploration", "page_chapter_select"):
            return [
                "click:I_EXPLORATION_GOTO_AREA_BOSS",
                "click:I_AREA_BOSS",
                "click:I_UI_BACK_YELLOW",
            ]
        if page == "page_main":
            return [
                "click:I_MAIN_GOTO_EXPLORATION",
                "click:I_MAIN_SCROLL_EXPAND",
                "click:I_MAIN_SCROLL_CLOSE",
            ]
        # unknown: nav + cancel-exit; AB_CLOSE only via depth ROI gate (not blind prefer)
        return [
            "click:I_FALSE",
            "click:I_UI_CANCEL",
            "click:I_E_EXIT_CANCEL",
            "click:I_MAIN_GOTO_EXPLORATION",
            "click:I_EXPLORATION_GOTO_AREA_BOSS",
            "click:I_AREA_BOSS",
            "click:I_UI_BACK_YELLOW",
        ]


    # Global battle pages (tasks without earlier handler): prepare drum then cancel-exit.
    # Never CONFIRM_LEAVE / 确定. AreaBoss handled above this gate.
    if page in ("page_battle", "page_battle_prepare", "page_battle_team"):
        return [
            "click:I_PREPARE_HIGHLIGHT",
            "click:I_PREPARE_DARK",
            "click:I_FALSE",
            "click:I_UI_CANCEL",
            "click:I_E_EXIT_CANCEL",
        ]

    # t86u_DEMON_PREPARE_STOP -- town→逢魔; prepare drum then STOP on real battle
    if task == "DemonEncounter":
        if page == "page_battle_prepare":
            return [
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
            ]
        if page == "page_battle":
            return ["click:I_FALSE", "click:I_UI_CANCEL", "click:I_E_EXIT_CANCEL"]
        if page == "page_main":
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_MAIN_GOTO_TOWN",
            ]
        if page == "page_town":
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_TOWN_GOTO_DEMON_ENCOUNTER",
            ]
        # boss/gather/challenge pages (unknown classified)
        # OAS: I_DE_BOSS once → wait search → map-center (runner) → FIRE/GATHER/CONFIRM → 准备.
        # t87u-de-search: runner gates I_DE_BOSS re-tap while 正在替您搜索 / cooldown.
        return [
            "click:I_OVERLAY_CLOSE_PINK",
            "click:I_PREPARE_HIGHLIGHT",
            "click:I_PREPARE_DARK",
            "click:I_BOSS_FIRE",
            "click:I_DE_SMALL_FIRE",
            "click:I_BEST_BOSS_FIRE",
            "click:I_BOSS_GATHER",
            "click:I_BOSS_CONFIRM",
            "click:I_DE_BOSS",
            "click:I_DE_BOSS_BEST",
            "click:I_DE_FIND",
            "click:I_UI_BACK_YELLOW",
        ]

    if task in ("Orochi", "EvoZone", "Exploration", "GoldYoukai", "ExperienceYoukai",
                "Secret", "GoryouRealm", "RealmRaid", "Sougenbi",
                "BondlingFairyland", "RyouToppa", "WantedQuests", "Tako"):
        if page in ("page_battle_prepare", "page_battle"):
            return [
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
            ]
        if page == "page_main":
            # NIGHT7_SCROLL_EXPAND -- if explore entry hidden, open courtyard scroll first.
            return [
                "click:I_MAIN_GOTO_EXPLORATION",
                "click:I_MAIN_SCROLL_EXPAND",
                "click:I_MAIN_SCROLL_CLOSE",
            ]
        if page == "page_growth":
            # NIGHT6_LEAVE_GROWTH -- shikigami growth stuck; blue back only (not battle BACK).
            return [
                "click:I_UI_BACK_BLUE",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
            ]
        if page == "page_guild":
            # NIGHT8_LEAVE_GUILD -- yellow/courtyard back to main; do not thrash cancel.
            return [
                "click:I_UI_BACK_YELLOW",
                "click:I_DT_COURTYARD_BACK",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
            ]
        if page == "page_kekkai":
            # NIGHT8_LEAVE_KEKKAI -- yellow/courtyard back only; never tap 寄/育成/卡.
            return [
                "click:I_UI_BACK_YELLOW",
                "click:I_DT_COURTYARD_BACK",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
            ]
        if page == "page_chapter_select":
            # NIGHT9_CHAPTER_SELECT -- list visible; click explore after OCR pick.
            return [
                "click:I_E_EXPLORATION_CLICK",
                "click:I_E_EXPLORATION_OPEN",
                "click:I_BOSS_BATTLE_BUTTON",
                "click:I_NORMAL_BATTLE_BUTTON",
                "click:I_BATTLE_START",
            ]
        if page == "page_exploration":
            # NIGHT5_EXPLORATION_FIGHT -- thin path: monster/boss -> challenge start -> explore click/open.
            # NIGHT12: I_E_CHALLENGE_START (纸人/自动挑战) before CLICK/OPEN; never yellow-back here.
            return [
                "click:I_BOSS_BATTLE_BUTTON",
                "click:I_NORMAL_BATTLE_BUTTON",
                "click:I_E_CHALLENGE_START",
                "click:I_E_EXPLORATION_CLICK",
                "click:I_E_EXPLORATION_OPEN",
                "click:I_BATTLE_START",
            ]
        if page == "page_kekkai_toppa":
            # t96u_RYOU: OAS 进攻 / 开始寮突 / 准备; area clicks are CfC+ROI, not prefer-matched.
            return [
                "click:I_FIRE",
                "click:I_START_TOPPA_BUTTON",
                "click:I_FIRE_AGAIN",
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
            ]
        if page == "page_realm_raid":
            # t96u_RYOU: personal 结界突破 lobby -> 寮突页签 or 进攻
            return [
                "click:I_RYOU_TOPPA",
                "click:I_FIRE",
                "click:I_START_TOPPA_BUTTON",
                "click:I_PREPARE_HIGHLIGHT",
                "click:I_PREPARE_DARK",
            ]
        if page == "unknown":
            # t78u OAS anti-thrash -- dismiss/BACK/cancel only (no battle fire)
            return [
                "click:I_OVERLAY_CLOSE_PINK",
                "click:I_LOVE_CLOSE_LUCK_RED",
                "click:I_CHAT_CLOSE_BUTTON",
                "click:I_AB_CLOSE_RED",
                "click:I_UI_BACK_YELLOW",
                "click:I_UI_BACK_BLUE",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
            ]
        if page == "page_shikigami_records":
            # NIGHT8/NIGHT12 chapter-adjacent: challenge/explore then blue-back
            return [
                "click:I_BOSS_BATTLE_BUTTON",
                "click:I_NORMAL_BATTLE_BUTTON",
                "click:I_E_CHALLENGE_START",
                "click:I_E_EXPLORATION_CLICK",
                "click:I_E_EXPLORATION_OPEN",
                "click:I_BATTLE_START",
                "click:I_UI_BACK_BLUE",
                "click:I_FALSE",
                "click:I_UI_CANCEL",
                "click:I_E_EXIT_CANCEL",
                "click:I_MAIN_GOTO_EXPLORATION",
            ]
    return []

def should_defer_label(task: str, page: Optional[str], label: Optional[str]) -> bool:
    if not label:
        return False
    target = label.split(":", 1)[-1]
    if page in ("page_battle", "page_battle_prepare", "page_battle_team"):
        if target in CANCEL_ALLOWED_IN_BATTLE:
            return False
        if target in BATTLE_DEFER_TARGETS:
            return True
        if target in ("I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK") and page == "page_battle":
            # already in real battle; prepare click optional
            return False
    if task == "Hunt" and page in ("page_battle_prepare", "page_battle_team"):
        # force prepare path; defer BACK
        if target in BATTLE_DEFER_TARGETS:
            return True
    return False



def ocr_netherworld_start_hint(blob: str | None) -> str:
    """t86u_HUNT_NETHER: 「是否要从N轮开始挑战」→ right golden 确定 (confirm_required).

    Standing rule: this is NOT mid-battle exit. Never return cancel for this copy.
    """
    t = blob or ""
    if "轮开始挑战" in t or "是否要从" in t:
        return "confirm_required"
    if ("从" in t and "轮" in t and "挑战" in t
            and "退出" not in t and "确认退出" not in t):
        return "confirm_required"
    return ""


def ocr_exit_cancel_hint(blob: str | None) -> str:
    """NIGHT_NOV8J: mid-battle/prepare exit dialog — 取消 only; never 确定.

    Memory: 「确认退出战斗吗」 must tap left 取消. Ad-hoc leave-after-prepare-stop
    that taps 确定 is NOT this path; NativePlayLoop always cancels.
    t86u: NETHERWORLD_START_QUESTION must NOT classify as exit (confirm_required).
    """
    t = blob or ""
    if ocr_netherworld_start_hint(t) == "confirm_required":
        return ""
    if "确认退出" in t or ("退出战斗" in t and "取消" in t):
        return "cancel_required"
    return ""


def must_cancel_exit_dialog(page: str | None, blob: str | None = None) -> bool:
    """True when exit dialog must be cancelled (never confirm leave)."""
    if ocr_netherworld_start_hint(blob) == "confirm_required":
        return False
    if page in ("page_battle", "page_battle_prepare", "page_battle_team"):
        return True
    if ocr_exit_cancel_hint(blob) == "cancel_required":
        return True
    return False


def must_confirm_netherworld_start(blob: str | None = None, matches: dict | None = None) -> bool:
    """True when Hunt 阴界 start-round dialog is up — tap right 确定, never 取消."""
    if ocr_netherworld_start_hint(blob) == "confirm_required":
        return True
    matches = matches or {}
    for aid in NETHERWORLD_START_Q_ASSETS:
        m = matches.get(aid) or {}
        if m.get("ok"):
            return True
    return False


def stop_on_battle(
    task: str,
    page: Optional[str],
    *,
    prepare_clicked: bool = False,
    env_stop: str = "1",
) -> tuple[bool, str]:
    """Mirror live STOP_ON_BATTLE gate. Hunt needs prepare then page_battle."""
    if env_stop == "0":
        return False, ""
    if task not in STOP_ON_BATTLE_TASKS:
        return False, ""
    # Hunt + DemonEncounter + WantedQuests: must tap 准备 (bottom-right drum) before STOP.
    # t87u_wq5: WQ same as Hunt — page_battle_prepare alone is NOT entered_battle.
    if task in ("Hunt", "DemonEncounter", "WantedQuests"):
        if page == "page_battle_result":
            return True, "entered_battle"
        if page == "page_battle" and prepare_clicked:
            return True, "entered_battle"
        if page == "page_battle_prepare" and not prepare_clicked:
            return False, "need_prepare"
        if page == "page_battle" and not prepare_clicked:
            # resume mid-fight (e.g. 自动挑战 already skipped drum): allow STOP
            return True, "entered_battle"
        return False, ""
    # NIGHT7_FIRST_FRAME -- result page still proves battle was entered;
    # freeze immediately with entered_battle (do not wait for budget_exhausted).
    if page in ("page_battle", "page_battle_prepare", "page_battle_result"):
        return True, "entered_battle"
    return False, ""


def exit_dialog_color_heuristic(image_bgr) -> bool:
    """Red cancel left + gold confirm right around y=410..450 on 1280x720."""
    try:
        import numpy as np
        arr = np.asarray(image_bgr)
        if arr.ndim != 3 or arr.shape[0] < 450 or arr.shape[1] < 820:
            return False
        y0, y1, xl0, xl1, xr0, xr1 = 410, 450, 450, 510, 770, 830
        left = arr[y0:y1, xl0:xl1].astype("float32")
        right = arr[y0:y1, xr0:xr1].astype("float32")
        # OpenCV BGR
        lb, lg, lr = left[..., 0].mean(), left[..., 1].mean(), left[..., 2].mean()
        rb, rg, rr = right[..., 0].mean(), right[..., 1].mean(), right[..., 2].mean()
        left_red = lr > 140 and (lr - (lg + lb) / 2) > 35
        right_gold = rr > 150 and rg > 120 and rb < 140 and ((rr + rg) / 2 - rb) > 45
        return bool(left_red and right_gold)
    except Exception:
        return False
