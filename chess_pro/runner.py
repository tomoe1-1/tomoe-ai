"""Live Championship 百鬼棋局 Runner & Multi-Lineup Campaign Controller for tomoe1.

Strictly bound to tomoe1 (127.0.0.1:16384, MuMu VM 0).
Zero interference with tomoe2 (16448 / VM 2) or frozen models.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import gc
import json
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Callable, Optional
import urllib.request
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n", line_buffering=True)

from chess_pro import AUTO_LINEUP, MATCH_TIME_LIMIT_S
from chess_pro.brain import BOSS_ROUNDS, ChessBrain
from chess_pro.catalog import (
    BOND_TIERS, PLAYBOOKS, SOUL_BY_ROMAJI, UNIT_BY_ROMAJI, choose_opening_playbook, extract_bond_from_badge, get_playbook, preferred_slot_for_unit, score_grigri, unit_wants_front_row,
)
from chess_pro.device import ALLOWED_INSTANCE, ALLOWED_SERIAL, StopRequested, Tomoe1Device
from chess_pro.postmortem import record_postmortem
from chess_pro.vision import (
    CHESS_START_XY,
    CLOSE_SPECIFICS_XY,
    EXPERIENCE_XY,
    MARKET_TOGGLE_XY,
    REFRESH_XY,
    SELL_DROP_XY,
    SET_POSITIONS,
    SHOP_SLOTS,
    ChessObservation,
    ChessVision,
    HandCard,
)

DATA_DIR = ROOT / "data" / "chess_pro"
SHOTS_DIR = DATA_DIR / "shots"
S4_TMPL_DIR = DATA_DIR / "s4_templates"
GAMES_LOG = DATA_DIR / "games.jsonl"
EVENTS_LOG = DATA_DIR / "events.jsonl"
LEDGER_PATH = ROOT / "models" / "chess_pro_ledger.json"

DEFAULT_CAMPAIGN = [
    "arakawa",
    "mingfu",
    "haiguo",
    "hanshuang",
    "dajiangshan",
    "pinganjing",
    "huyao",
    "liuhuo",
    "qijiaoshan",
]


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _append_jsonl(path: Path, row: dict) -> None:
    line = json.dumps(row, ensure_ascii=False) + "\n"
    for attempt in range(4):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
            return
        except OSError:
            if attempt >= 3:
                return
            time.sleep(0.6)


def load_ledger() -> dict:
    if LEDGER_PATH.is_file():
        try:
            return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "schema_version": 1,
        "device": ALLOWED_SERIAL,
        "updated_at": _now_iso(),
        "total_games": 0,
        "total_first_places": 0,
        "lineups_won_first": [],
        "by_lineup": {},
        "recent_games": [],
    }


def update_ledger(record: dict) -> dict:
    ledger = load_ledger()
    key = record["lineup"]
    rank = record.get("rank")
    by_lu = ledger.setdefault("by_lineup", {})
    entry = by_lu.setdefault(
        key,
        {
            "display_name": get_playbook(key).display_name,
            "games": 0,
            "first_places": 0,
            "top4": 0,
            "best_rank": None,
            "ranks": [],
            "first_place_proofs": [],
        },
    )
    entry["games"] += 1
    if isinstance(rank, int) and 1 <= rank <= 8:
        entry["ranks"].append(rank)
        if entry["best_rank"] is None or rank < entry["best_rank"]:
            entry["best_rank"] = rank
        if rank <= 4:
            entry["top4"] += 1
        # v171a Anti-false-#1 sanity guard (fixes 9136dc R19 HP=13 alive=7 Unity default '第一名' UI prefab glitch
        # that did NOT increment official lobby 夺冠数=5!): an 8-player ranked #1 cannot end before R22 with >=4 alive!
        suspicious_early_1st = bool(
            rank == 1
            and int(record.get("max_round") or 0) < 22
            and int(record.get("final_alive") or 0) >= 4
        )
        if rank == 1 and not suspicious_early_1st:
            entry["first_places"] += 1
            entry["first_place_proofs"].append(
                {
                    "game_id": record["game_id"],
                    "finished_at": record["finished_at"],
                    "rounds": record.get("max_round"),
                    "screenshot": record.get("rank_screenshot"),
                }
            )

    ledger["total_games"] = int(ledger.get("total_games", 0)) + 1
    ledger["total_first_places"] = sum(v.get("first_places", 0) for v in by_lu.values())
    ledger["lineups_won_first"] = sorted(k for k, v in by_lu.items() if v.get("first_places", 0) > 0)
    recent = ledger.setdefault("recent_games", [])
    recent.append(
        {
            "game_id": record["game_id"],
            "lineup": key,
            "display_name": get_playbook(key).display_name,
            "rank": rank,
            "max_round": record.get("max_round"),
            "realm": record.get("realm"),
            "finished_at": record["finished_at"],
            "rank_screenshot": record.get("rank_screenshot"),
        }
    )
    ledger["recent_games"] = recent[-80:]
    ledger["updated_at"] = _now_iso()

    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    return ledger


def load_top2_cleared_lineups() -> set[str]:
    """Return all lineup keys that have ALREADY achieved at least 2nd place (rank <= 2) in live games."""
    cleared: set[str] = set()
    if not GAMES_LOG.is_file():
        return cleared
    try:
        with GAMES_LOG.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lu = rec.get("lineup")
                rk = rec.get("rank")
                if lu in PLAYBOOKS and isinstance(rk, int) and 1 <= rk <= 2:
                    cleared.add(lu)
    except Exception:
        pass
    return cleared


def load_recent_lineup_counts(window: int = 12) -> dict[str, int]:
    """Count how often each lineup was played in the most recent `window` live games
    so 0-0 opening ties rotate cleanly across un-cleared lineups instead of repeating one."""
    counts: Counter[str] = Counter()
    if not GAMES_LOG.is_file():
        return {}
    try:
        rows: list[str] = []
        with GAMES_LOG.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append(s)
        for line in rows[-window:]:
            rec = json.loads(line)
            lu = rec.get("lineup")
            if lu in PLAYBOOKS:
                counts[lu] += 1
    except Exception:
        pass
    return dict(counts)


class LiveChessRunner:
    """Real-time championship 百鬼棋局 agent executing on tomoe1."""

    def __init__(
        self,
        device: Tomoe1Device,
        vision: ChessVision,
        debug_shots: bool = True,
        *,
        device_leased: bool = False,
        target_top2: bool = False,
    ) -> None:
        self.device = device
        self.vision = vision
        self.debug_shots = bool(debug_shots)
        self.device_leased = device_leased
        self.target_top2 = bool(target_top2)
        self._load_extra_s4_templates()
        self._stale_slot_misses: Counter[int] = Counter()
        self._stale_miss_last_round: dict[int, int] = {}
        self._round_state_no: int = -1
        self._round_touched_slots: set[int] = set()
        self._round_swaps_done: int = 0
        self._round_repos_done: int = 0
        self._round_recalls_done: int = 0
        self._round_board_pop_full: bool = False
        self._round_leveled_in_shop: bool = False
        self._round_just_leveled_for_deploy: bool = False
        self._round_bench_recoveries: int = 0
        self._round_carry_sell_recoveries: int = 0
        self._round_stripped_slots: set[int] = set()
        self._round_stripped_donors: set[int] = set()
        self._round_verified_slots: set[int] = set()
        self._unverified_auto_slots: set[int] = set()
        self._slot_soul_bounces: Counter[int] = Counter()
        self._unstrippable_probe_cache: dict[int, tuple[str, int]] = {}
        self._match_emblem_bounces: Counter[str] = Counter()
        self._saved_specifics_shot: bool = False
        self._saved_hyakki_shot: bool = False
        self._round_bounced_equips: dict[str, set[int]] = {}
        self._round_full_equip_slots: set[int] = set()
        self._last_hand_shiki: Counter[str] = Counter()
        self._bought_since_hand: Counter[str] = Counter()
        self._match_events: list[dict] = []
        self._active_game_id: str = ""
        if hasattr(self.device, "on_wanted_invite") and getattr(self.device, "on_wanted_invite", None) is None:
            self.device.on_wanted_invite = self._on_device_wanted_invite

    def _on_device_wanted_invite(self, row: dict) -> None:
        ev_name = "accepted_wanted_invite" if row.get("action") == "accept" else "handled_wanted_invite"
        print(
            f"[chess_pro] global wanted invite #{row.get('invite_index')}: "
            f"action={row.get('action')} policy={row.get('policy')} "
            f"reward={row.get('reward_kind')} xy={row.get('xy')} "
            f"vanished={row.get('vanished')} replaced={row.get('replaced')}"
        )
        if self._active_game_id:
            self._log_event(
                self._active_game_id,
                ev_name,
                round=max(0, int(self._round_state_no)),
                action=row.get("action"),
                policy=row.get("policy"),
                reward_kind=row.get("reward_kind"),
                xy=row.get("xy"),
                vanished=row.get("vanished"),
                replaced=row.get("replaced"),
            )

    def _load_extra_s4_templates(self) -> None:
        if not S4_TMPL_DIR.is_dir():
            return
        for png in sorted(S4_TMPL_DIR.glob("store_*.png")):
            rom = png.stem[len("store_") :]
            if rom not in self.vision.store_shiki:
                bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    self.vision.store_shiki[rom] = rgb
                    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    self.vision.store_shiki_half[rom] = cv2.resize(g, (max(4, g.shape[1] // 2), max(4, g.shape[0] // 2)))

    def _maybe_cache_s4_template(self, rgb: np.ndarray, slot: int, romaji: str) -> None:
        if romaji in self.vision.store_shiki:
            return
        sx, sy, sw, sh = SHOP_SLOTS[slot]
        # Inner portrait crop (stable across highlights)
        crop = rgb[sy + 14 : sy + sh - 18, sx + 18 : sx + sw - 18]
        if crop.size == 0:
            return
        S4_TMPL_DIR.mkdir(parents=True, exist_ok=True)
        out = S4_TMPL_DIR / f"store_{romaji}.png"
        cv2.imwrite(str(out), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        self.vision.store_shiki[romaji] = crop.copy()
        g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        self.vision.store_shiki_half[romaji] = cv2.resize(g, (max(4, g.shape[1] // 2), max(4, g.shape[0] // 2)))
        if romaji not in self.vision.hand_shiki_left_half:
            sub = g[: max(8, int(g.shape[0] * 0.82)), :]
            resized = cv2.resize(sub, (40, max(8, int(sub.shape[0] * 40 / max(1, sub.shape[1])))))
            lw = max(8, int(40 * 0.65))
            self.vision.hand_shiki_left_half[romaji] = np.ascontiguousarray(resized[:, :lw])

    def _log_event(self, game_id: str, event: str, **fields) -> None:
        row = {"ts": _now_iso(), "game_id": game_id, "event": event, **fields}
        self._match_events.append(row)
        _append_jsonl(EVENTS_LOG, row)

    # --- Co-op Wanted Invite Handling (OAS FriendInvitation semantics) -------

    def _handle_wanted_invite(
        self,
        rgb: np.ndarray,
        game_id: str = "",
        round_no: int = 0,
    ) -> tuple[bool, np.ndarray]:
        """Accept (or apply configured policy to) any '协助悬赏封印' popup(s) including queued cards."""
        if not self.vision.is_wanted_invite_open(rgb):
            return False, rgb
        try:
            from standalone.wanted_invite import handle_wanted_invite

            def _on_ev(row: dict) -> None:
                ev_name = "accepted_wanted_invite" if row.get("action") == "accept" else "handled_wanted_invite"
                print(
                    f"[chess_pro] wanted invite #{row.get('invite_index')}: "
                    f"action={row.get('action')} policy={row.get('policy')} "
                    f"reward={row.get('reward_kind')} xy={row.get('xy')} "
                    f"vanished={row.get('vanished')} replaced={row.get('replaced')}"
                )
                if game_id:
                    self._log_event(
                        game_id,
                        ev_name,
                        round=round_no,
                        action=row.get("action"),
                        policy=row.get("policy"),
                        reward_kind=row.get("reward_kind"),
                        xy=row.get("xy"),
                        vanished=row.get("vanished"),
                        replaced=row.get("replaced"),
                    )

            res = handle_wanted_invite(
                screenshot_fn=self.device.screenshot,
                tap_fn=lambda x, y: self.device.tap(x, y, after_s=0.35),
                initial_image=rgb,
                input_color="rgb",
                profile="tomoe1",
                max_invites=5,
                verify_timeout_s=2.6,
                poll_interval_s=0.22,
                stable_frames=1,
                allow_ocr=True,
                ocr_fn=lambda bgr, roi: self.vision.ocr_rec_only(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), roi, min_score=0.40
                ),
                on_event=_on_ev,
            )
            last_img = res.get("last_image")
            return bool(res.get("handled")), (last_img if last_img is not None else self.device.screenshot())
        except Exception:
            info = self.vision.detect_wanted_invite(rgb)
            if info.get("present") and info.get("click_xy"):
                cx, cy = info["click_xy"]
                self.device.tap(int(cx), int(cy), after_s=0.38)
                if game_id:
                    self._log_event(
                        game_id,
                        "accepted_wanted_invite" if info.get("action") == "accept" else "handled_wanted_invite",
                        round=round_no,
                        action=info.get("action"),
                        xy=[int(cx), int(cy)],
                    )
                return True, self.device.screenshot()
            return False, rgb

    # --- Shop Open / Close Control -------------------------------------------

    def _is_shop_open_checked(self, rgb: np.ndarray, allow_ocr_fallback: bool = True) -> bool:
        try:
            return bool(self.vision.is_shop_open(rgb, allow_ocr_fallback=allow_ocr_fallback))
        except TypeError:
            return bool(self.vision.is_shop_open(rgb))

    def _sync_visual_full_equip_slots(
        self, brain: ChessBrain, rgb: np.ndarray, board_stars: Optional[dict[int, int]]
    ) -> dict[int, int]:
        """v144.1: Visually detect all 2/2 full board units via overhead equip diamonds (<1.5ms) and mark them full
        BEFORE planning any soul/emblem drag so we NEVER spam-drag souls onto 2/2 full shikigami!"""
        fn = getattr(self.vision, "read_board_equip_counts", None)
        if not callable(fn) or not board_stars:
            return {}
        try:
            counts = fn(rgb, board_stars=board_stars) or {}
        except Exception:
            return {}
        for sl, cnt in counts.items():
            if cnt >= 2:
                self._round_full_equip_slots.add(sl)
                brain.mark_slot_equips_full(sl)
        return counts

    def ensure_shop_state(self, want_open: bool, max_tries: int = 3) -> bool:
        for _ in range(max_tries):
            rgb = self.device.screenshot()
            handled_wi, rgb = self._handle_wanted_invite(rgb)
            if handled_wi:
                rgb = self.device.screenshot()
            if self.vision.is_specifics_open(rgb):
                self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                rgb = self.device.screenshot()
            is_open = self._is_shop_open_checked(rgb, allow_ocr_fallback=True)
            if is_open == want_open:
                return True
            if self.vision.is_game_over(rgb) or self.vision.is_grigri_visible(rgb):
                return False
            # Tap ONCE, then poll up to ~0.85s for slow late-game shop slide animation to settle
            # BEFORE ever tapping again (prevents double-tapping the shop closed on itself!).
            self.device.tap(*MARKET_TOGGLE_XY, after_s=0.35)
            for _poll in range(3):
                rgb = self.device.screenshot()
                if self._is_shop_open_checked(rgb, allow_ocr_fallback=(_poll == 2)) == want_open:
                    return True
                if self.vision.is_game_over(rgb) or self.vision.is_grigri_visible(rgb):
                    return False
                time.sleep(0.18)
        rgb = self.device.screenshot()
        return self._is_shop_open_checked(rgb, allow_ocr_fallback=True) == want_open

    # --- Navigation to Lobby & Courtyard -------------------------------------

    def ensure_chess_lobby_or_game(self, timeout_s: float = 90.0) -> str:
        """Navigate safely from courtyard/town/entertainment/result to Chess lobby or active game."""
        deadline = time.monotonic() + timeout_s
        blank_ocr_streak = 0
        while time.monotonic() < deadline:
            rgb = self.device.screenshot()
            handled_wi, rgb = self._handle_wanted_invite(rgb)
            if handled_wi:
                continue
            if self.vision.is_reconnect_confirm_open(rgb):
                # v137: Dismiss/resolve '是否回到百鬼棋局中?' reconnect modal (fixes 3-hour lobby tap loop!)
                self.device.tap(750, 443, after_s=1.2)
                rgb_rc = self.device.screenshot()
                if self.vision.is_reconnect_confirm_open(rgb_rc):
                    self.device.tap(460, 443, after_s=1.0)
                continue
            obs = self.vision.observe(rgb)
            if obs.screen in ("lobby", "in_game", "grigri", "discover", "hyakki", "realm_vote", "matchmaking"):
                return obs.screen

            if obs.screen == "game_over":
                self._dismiss_game_over(rgb)
                continue

            if obs.screen == "result_rank":
                self._exit_result_rank(rgb)
                continue

            # Courtyard -> Town -> Entertainment -> Chess (strictly safe nav templates)
            for nav_key, roi, thr in (
                ("page_entertainment_goto_chess", (0, 0, 1280, 720), 0.71),
                ("page_town_goto_entertainment", (0, 0, 1280, 720), 0.71),
                ("page_main_goto_town", (0, 0, 1280, 720), 0.71),
            ):
                pos = self.vision.appear_ui(rgb, nav_key, roi, thr)
                if pos is not None:
                    self.device.tap(*pos, after_s=1.0)
                    break
            else:
                # Check OCR fallback for courtyard/town/settlement/rank-up buttons
                boxes = self.vision.ocr_boxes(rgb, (0, 0, 1280, 720), min_score=0.65)
                joined = "".join(t for t, _, _ in boxes)
                clicked = False
                # v142.1: Close stray left-side Chat drawer ("该频道下无法发言" / 系统+世界+附近) BEFORE anything else!
                is_chat_open = ("该频道下无法发言" in joined) or ("世界" in joined and "附近" in joined and "阴阳寮" in joined)
                if not clicked and is_chat_open:
                    self.device.tap(515, 405, after_s=0.8)
                    clicked = True
                # Dismiss universal team-conflict modal ("检测到您已经在队伍中了，请选择返回旧队伍还是退出当前队伍。") via right yellow 「退出」
                if (
                    not clicked
                    and "退出游戏" not in joined
                    and (
                        "已经在队伍中" in joined
                        or "返回旧队伍" in joined
                        or "退出当前队伍" in joined
                        or ("返回队伍" in joined and "退出" in joined)
                    )
                ):
                    exit_pt = (751, 437)
                    for text, _, (x0, y0, x1, y1) in boxes:
                        clean_t = str(text or "").replace(" ", "").strip()
                        if (
                            "退出" in clean_t
                            and not any(bad in clean_t for bad in ("队伍", "当前", "返回", "游戏"))
                            and x0 >= 600
                            and y0 >= 370
                        ):
                            exit_pt = ((x0 + x1) // 2, (y0 + y1) // 2)
                            break
                    self.device.tap(*exit_pt, after_s=1.0)
                    clicked = True
                # v142.1: Confirm "退出探索吗?" / exit stray Exploration/Dungeon map ("出战消耗" / "自动挑战") back to courtyard!
                if not clicked and ("探索吗" in joined or "退出探索" in joined or "离开探索" in joined) and "确认" in joined:
                    for text, _, (x0, y0, x1, y1) in boxes:
                        if "确认" in text:
                            self.device.tap((x0 + x1) // 2, (y0 + y1) // 2, after_s=1.2)
                            clicked = True
                            break
                if not clicked and any(k in joined for k in ("出战消耗", "自动挑战", "队伍预设", "梦墟秘境", "梦虚秘境", "兵藏秘境", "传承试炼", "鬼兵演武")):
                    back_pos = (
                        self.vision.appear_ui(rgb, "ui_ui_back_yellow", (0, 0, 120, 120), 0.70)
                        or self.vision.appear_ui(rgb, "page_back_yollow", (0, 0, 220, 160), 0.68)
                        or self.vision.appear_ui(rgb, "page_back_y", (0, 0, 220, 160), 0.68)
                    )
                    self.device.tap(*(back_pos if back_pos is not None else (48, 48)), after_s=1.2)
                    clicked = True
                # Escape safely back to courtyard if inside Shop / Pavilion sub-menu!
                if any(k in joined for k in ("热门推荐", "魂玉屋", "皮肤屋", "周边屋", "寄售屋", "神秘商店", "礼包屋", "杂货铺")):
                    back_pos = (
                        self.vision.appear_ui(rgb, "page_back_yollow", (0, 0, 220, 160), 0.70)
                        or self.vision.appear_ui(rgb, "page_back_y", (0, 0, 220, 160), 0.70)
                    )
                    if back_pos is not None:
                        self.device.tap(*back_pos, after_s=1.2)
                        clicked = True
                # Dismiss stray Duel passive-skill modal ("部分被动阴阳术已卸下，是否一键装备？") or exit stray Duel page
                if not clicked and (
                    ("被动阴阳术" in joined or "一键装备" in joined) and "忽略" in joined
                ):
                    for text, _, (x0, y0, x1, y1) in boxes:
                        if "忽略" in text:
                            self.device.tap((x0 + x1) // 2, (y0 + y1) // 2, after_s=1.0)
                            clicked = True
                            break
                if not clicked and "斗技" in joined and any(k in joined for k in ("本周胜场", "荣誉殿堂", "段位", "排名")):
                    back_pos = (
                        self.vision.appear_ui(rgb, "ui_ui_back_yellow", (0, 0, 120, 120), 0.72)
                        or self.vision.appear_ui(rgb, "page_back_yollow", (0, 0, 220, 160), 0.70)
                        or self.vision.appear_ui(rgb, "page_back_y", (0, 0, 220, 160), 0.70)
                    )
                    if back_pos is not None:
                        self.device.tap(*back_pos, after_s=1.2)
                        clicked = True
                # Never let top-left title "百鬼棋局 · 第六名" steal taps from "返回大厅" on scoreboard!
                is_chess_scoreboard = (
                    "返回大厅" in joined
                    or ("再来一局" in joined and any(k in joined for k in ("名次", "阵容", "羁绊", "百鬼币")))
                )
                if not clicked:
                    kw_order = (
                        ("返回大厅", "退出")
                        if is_chess_scoreboard
                        else ("返回大厅", "百鬼棋局", "鼬乐园", "町中", "开始匹配", "退出")
                    )
                    for kw in kw_order:
                        for text, _, (x0, y0, x1, y1) in boxes:
                            if kw not in text:
                                continue
                            # Skip non-clickable top-left header "百鬼棋局 · 第X名"
                            if kw == "百鬼棋局" and y0 < 120 and x0 < 450:
                                continue
                            self.device.tap((x0 + x1) // 2, (y0 + y1) // 2, after_s=0.9)
                            clicked = True
                            break
                        if clicked:
                            break
                if not clicked and "进入游戏" in joined and ("用户协议" in joined or "遥远之忆" in joined or "隐私政策" in joined):
                    for text, _, (x0, y0, x1, y1) in boxes:
                        if "进入游戏" in text:
                            self.device.tap((x0 + x1) // 2, (y0 + y1) // 2, after_s=2.5)
                            clicked = True
                            break
                # Strictly guard celebration tap so Courtyard marquee ("获得了...") NEVER taps Shop at (640, 610)!
                in_courtyard = any(k in joined for k in ("探索", "召唤", "阴阳寮", "花合战", "式神录"))
                if not clicked and not in_courtyard and (
                    any(
                        k in joined
                        for k in (
                            "初心", "初段", "通艺", "卓绝", "名家", "名士", "大名士", "无双", "弈师", "宗师",
                            "段位", "百鬼积分", "/100", "/200", "/300",
                            "点击空白", "点击任意", "点击继续",
                        )
                    )
                    or re.search(r"\d+/(?:100|200|300)", joined)
                ):
                    self.device.tap(640, 500, after_s=1.0)
                    clicked = True
                if not clicked and not joined.strip():
                    # v141.1: Blank rank-change intro animation (zero OCR text until tapped once!) -> safe center tap!
                    blank_ocr_streak += 1
                    if blank_ocr_streak >= 4:
                        self.device.tap(640, 360, after_s=1.2)
                        blank_ocr_streak = 0
                        clicked = True
                else:
                    blank_ocr_streak = 0
                if not clicked:
                    time.sleep(0.8)
        rgb = self.device.screenshot()
        return self.vision.observe(rgb).screen

    def _dismiss_game_over(self, rgb: np.ndarray) -> None:
        # On game-over banner ("第X名 恭喜大人获得"), click "返回大厅" (468, 616) or matched template
        boxes = self.vision.ocr_boxes(rgb, (260, 560, 420, 110), min_score=0.65)
        for text, _, (x0, y0, x1, y1) in boxes:
            if "返回大厅" in text:
                self.device.tap((x0 + x1) // 2, (y0 + y1) // 2, after_s=1.2)
                return
        pos = (
            self.vision.appear_ui(rgb, "c_game_over_1", (535, 390, 225, 55), 0.72)
            or self.vision.appear_ui(rgb, "c_game_over_2", (535, 390, 225, 55), 0.72)
        )
        if pos is not None:
            self.device.tap(*pos, after_s=1.2)
        else:
            self.device.tap(468, 616, after_s=1.2)

    def _exit_result_rank(self, rgb: np.ndarray) -> None:
        # If share overlay (pink X at top-right or 朋友圈/微信 bar) is open, close it first!
        boxes_bot = self.vision.ocr_boxes(rgb, (160, 650, 960, 70), min_score=0.60)
        if any(k in t for t, _, _ in boxes_bot for k in ("朋友圈", "微信", "小红书", "存到本地")):
            self.device.tap(1219, 60, after_s=1.0)
            rgb = self.device.screenshot()
        for key, roi in (
            ("page_chess_rank_goto_lobby", (0, 0, 1280, 720)),
            ("page_chess_exit_to_lobby", (0, 0, 1280, 720)),
            ("page_chess_exit_to_lobby_2", (0, 0, 1280, 720)),
            ("c_back", (0, 0, 1280, 720)),
            ("page_back_yollow", (0, 0, 220, 160)),
            ("page_back_y", (0, 0, 220, 160)),
        ):
            pos = self.vision.appear_ui(rgb, key, roi, 0.74)
            if pos is not None:
                self.device.tap(*pos, after_s=0.9)
                return
        # OCR fallback for "返回大厅" / "返回" / "退出" / "确认" / "点击继续"
        boxes = self.vision.ocr_boxes(rgb, (0, 580, 1280, 140), min_score=0.65)
        for kw in ("返回大厅", "返回", "退出", "继续", "确定"):
            for text, _, (x0, y0, x1, y1) in boxes:
                if kw in text:
                    self.device.tap((x0 + x1) // 2, (y0 + y1) // 2, after_s=0.9)
                    return
        self.device.tap(135, 667, after_s=0.9)

    def wait_until_tomoe1_free(self, timeout_s: float = 1800.0) -> None:
        """Ensure run_server.py has no active worker on tomoe1 before sending input."""
        # Ensure we wait until any run_server worker finishes + 5s settle
        deadline = time.monotonic() + timeout_s
        warned = False
        while time.monotonic() < deadline:
            busy = False
            try:
                with urllib.request.urlopen("http://127.0.0.1:22271/tomoe-ai/runs", timeout=2) as r:
                    data = json.loads(r.read().decode("utf-8", "replace"))
                    for run in data.get("runs") or []:
                        if run.get("config") == "tomoe1" and run.get("status") == "running":
                            busy = True
                            if not warned:
                                print(
                                    f"[chess_pro] Waiting for run_server worker {run.get('id')} "
                                    f"({run.get('task')}) on tomoe1 to finish..."
                                )
                                warned = True
                            break
            except Exception:
                busy = False
            if not busy:
                if warned:
                    time.sleep(5.0)
                return
            time.sleep(3.0)
        raise RuntimeError("Timed out waiting for concurrent run_server worker on tomoe1")

    def return_to_courtyard(self) -> bool:
        """After settlement, finish any remaining result screens then follow lobby → entertainment → town → courtyard."""
        last_click_at: dict[str, float] = {}
        courtyard_frames = 0
        for _ in range(45):
            self.device.check_stop()
            rgb = self.device.screenshot()
            handled_wi, rgb = self._handle_wanted_invite(rgb)
            if handled_wi:
                continue
            now = time.monotonic()
            # Finish any lingering post-game settlement screens (game_over / stage-2 rank banner / stage-3 scoreboard)
            # before expecting lobby back-navigation!
            if self.vision.is_game_over(rgb):
                courtyard_frames = 0
                if (now - last_click_at.get("game_over", 0.0)) >= 1.8:
                    self._dismiss_game_over(rgb)
                    last_click_at["game_over"] = time.monotonic()
                else:
                    time.sleep(0.5)
                continue
            if self.vision.is_result_rank(rgb):
                courtyard_frames = 0
                if (now - last_click_at.get("result_rank", 0.0)) >= 1.8:
                    self._exit_result_rank(rgb)
                    last_click_at["result_rank"] = time.monotonic()
                else:
                    time.sleep(0.5)
                continue
            match = self.vision.appear_ui
            if self.vision.is_lobby(rgb):
                page = "lobby"
                back = match(rgb, "ui_ui_back_yellow", (0, 0, 100, 100), 0.78)
            elif match(rgb, "page_check_entertainment", (151, 18, 102, 40), 0.78):
                page = "entertainment"
                back = match(rgb, "ui_ui_back_yellow", (0, 0, 100, 100), 0.78)
            elif match(rgb, "page_check_town", (765, 98, 402, 96), 0.78):
                page = "town"
                back = match(rgb, "page_town_goto_main", (302, 216, 868, 127), 0.78)
            else:
                page, back = "unknown", None
                if (match(rgb, "page_check_main", (49, 98, 1033, 70), 0.90)
                        or match(rgb, "page_main_scroll_close", (1162, 595, 77, 112), 0.78)
                        or (match(rgb, "page_main_goto_shikigami_records", (1080, 590, 120, 100), 0.78)
                            and match(rgb, "page_main_goto_team", (395, 590, 120, 100), 0.78))):
                    courtyard_frames += 1
                    if courtyard_frames == 2:
                        return True
                    time.sleep(0.25)
                    continue
                # Dismiss post-settlement / reward / confirmation overlays safely
                back = (
                    match(rgb, "ui_ui_back_yellow", (0, 0, 100, 100), 0.80)
                    or match(rgb, "ui_ui_back_blue", (0, 0, 120, 120), 0.80)
                    or match(rgb, "ui_ui_back_red", (1050, 0, 230, 200), 0.80)
                )
                if back is not None:
                    page = "overlay_back"
                elif (now - last_click_at.get("settlement_ocr", 0.0)) >= 2.0:
                    # Fallback OCR for celebration / rank-up / bottom "返回大厅" / "点击空白处继续"
                    try:
                        bot_boxes = self.vision.ocr_boxes(rgb, (0, 560, 1280, 160), min_score=0.60)
                    except Exception:
                        bot_boxes = []
                    bot_joined = "".join(t for t, _, _ in bot_boxes)
                    for kw in ("返回大厅", "退出"):
                        for text, _, (x0, y0, x1, y1) in bot_boxes:
                            if kw in text:
                                back = ((x0 + x1) // 2, (y0 + y1) // 2)
                                page = "settlement_ocr"
                                break
                        if back is not None:
                            break
                    if back is None and any(
                        k in bot_joined
                        for k in ("点击空白", "点击继续", "点击任意", "百鬼积分", "段位")
                    ):
                        back = (640, 500)
                        page = "settlement_ocr"
            courtyard_frames = 0
            now = time.monotonic()
            if back is not None and (now - last_click_at.get(page, 0.0)) >= 2.2:
                self.device.tap(*back, jitter=0, after_s=1.2)
                last_click_at[page] = now
            else:
                time.sleep(0.6)
        return False

    # --- Event Resolvers (Grigri, Discover, Hyakki, Realm) -------------------

    def _handle_grigri(self, game_id: str, brain: ChessBrain, rgb: np.ndarray) -> None:
        # Wait cleanly while Grigri cards finish fly-in / white-flash fade-in animation before OCR!
        # Require real Chinese titles (>= 2 chars with CJK), never counting mid-animation noise like 'R1'/'7'/'·'!
        def _valid_grigri_name(nm: str) -> bool:
            s = str(nm or "").strip()
            return len(s) >= 2 and any("\u4e00" <= ch <= "\u9fff" for ch in s)

        options = self.vision.scan_grigri(rgb)
        for _ in range(4):
            card_bright = float(rgb[360:420, 270:1010].mean())
            named_cnt = sum(1 for o in options if _valid_grigri_name(o.name))
            if named_cnt >= 3 and card_bright < 205.0:
                break
            if named_cnt >= 2 and card_bright < 185.0:
                break
            time.sleep(0.55)
            rgb2 = self.device.screenshot()
            if not self.vision.is_grigri_visible(rgb2):
                return
            rgb = rgb2
            options2 = self.vision.scan_grigri(rgb2)
            if sum(1 for o in options2 if _valid_grigri_name(o.name)) >= named_cnt:
                options = options2
        if not options:
            self.device.tap(643, 270, after_s=0.45)
            return
        action, chosen = brain.choose_grigri_action(options)
        self._log_event(
            game_id,
            "grigri_decision",
            round=brain.round_no,
            action=action,
            chosen=chosen.name,
            options=[{"idx": o.index, "name": o.name, "raw": o.raw_ocr, "ref": o.refresh_left} for o in options],
        )
        def _best_grigri_pick(opts):
            return max(
                opts,
                key=lambda o: (
                    1 if _valid_grigri_name(o.name) else 0,
                    score_grigri(o.name, getattr(o, "quality", None), brain.playbook, brain.round_no, brain.realm),
                ),
            )

        def _commit_grigri_pick(primary_opt, all_opts, after_ref: int) -> None:
            # v134 Anti-stuck guard (fixes fab987 15x loop): verify grigri actually closes before
            # recording pick; if stuck, retry card center (y=385), then fall back to next valid card!
            ranked = sorted(
                all_opts,
                key=lambda o: (
                    1 if o.index == primary_opt.index else 0,
                    1 if _valid_grigri_name(o.name) else 0,
                    score_grigri(o.name, getattr(o, "quality", None), brain.playbook, brain.round_no, brain.realm),
                ),
                reverse=True,
            )
            valid_ranked = [o for o in ranked if _valid_grigri_name(o.name)] or ranked[:1]
            chosen_opt = valid_ranked[0]
            tried_bench_unblock = False
            for attempt_idx, cand in enumerate(valid_ranked[:3]):
                tap_points = [cand.click_xy]
                if attempt_idx == 0:
                    tap_points.append((cand.click_xy[0], 385))
                for pt_idx, (tx, ty) in enumerate(tap_points):
                    self.device.tap(tx, ty, after_s=1.15)
                    rgb_chk = self.device.screenshot()
                    if not self.vision.is_grigri_visible(rgb_chk):
                        chosen_opt = cand
                        brain.record_grigri_picked(chosen_opt.name)
                        brain.stats["grigri_picks"] += 1
                        self._log_event(
                            game_id,
                            "grigri_picked",
                            round=brain.round_no,
                            picked=chosen_opt.name,
                            after_refreshes=after_ref,
                            options=[o.name for o in all_opts],
                        )
                        return
                    # v143c: Item/emblem Grigri (e.g. 七角山纹章 in b09ba3 R17!) is blocked by the game when
                    # bench is 8/8 full! Hide Grigri via '收起' (1200, 450), sell 1 expendable bench unit,
                    # re-expand Grigri, and retry picking our #1 choice before falling back!
                    if attempt_idx == 0 and pt_idx == 0 and not tried_bench_unblock and hasattr(self.vision, "scan_hand"):
                        hand_gr = self.vision.scan_hand(rgb_chk, scan_badges=True)
                        if len(hand_gr) >= 8:
                            tried_bench_unblock = True
                            self.device.tap(*REFRESH_XY, after_s=0.55)
                            rgb_hid = self.device.screenshot()
                            hand_hid = self.vision.scan_hand(rgb_hid, scan_badges=True)
                            brain.sync_hand(hand_hid)
                            sells_gr = brain.plan_bench_sells(hand_hid, urgent=True)
                            if sells_gr:
                                sold_ok, hand_post_gr, _ = self._safe_sell_hand_card(game_id, brain, sells_gr[0])
                                if sold_ok:
                                    brain.record_sell(sells_gr[0].name, star=sells_gr[0].star)
                                    brain.stats["sells"] += 1
                                    brain.sync_hand(hand_post_gr)
                                    self._log_event(
                                        game_id, "grigri_bench_unblock_sell",
                                        round=brain.round_no, unit=sells_gr[0].name, for_grigri=cand.name,
                                    )
                            if not self.vision.is_grigri_visible(self.device.screenshot()):
                                self.device.tap(*REFRESH_XY, after_s=0.55)
            self._log_event(
                game_id,
                "grigri_pick_stuck",
                round=brain.round_no,
                attempted=chosen_opt.name,
                options=[o.name for o in all_opts],
            )

        if action == "refresh":
            self.device.tap(*chosen.refresh_xy, after_s=0.65)
            rgb2 = self.device.screenshot()
            if self.vision.is_grigri_visible(rgb2):
                options2 = self.vision.scan_grigri(rgb2)
                if options2:
                    # Force pick best after refresh (or allow 2nd weak refresh if still available)
                    act2, chosen2 = brain.choose_grigri_action(options2)
                    if act2 == "refresh" and chosen2.refresh_left > 0:
                        self.device.tap(*chosen2.refresh_xy, after_s=0.65)
                        rgb3 = self.device.screenshot()
                        if self.vision.is_grigri_visible(rgb3):
                            options3 = self.vision.scan_grigri(rgb3)
                            if options3:
                                # ALWAYS pick the highest-scored valid option after 2nd refresh — NEVER tap the
                                # worst/blank card returned by choose_grigri_action('refresh') (fixes ebc0eb R10 43s loop!)
                                chosen3 = _best_grigri_pick(options3)
                                _commit_grigri_pick(chosen3, options3, after_ref=2)
                                return
                    pick2 = _best_grigri_pick(options2) if act2 == "refresh" else chosen2
                    _commit_grigri_pick(pick2, options2, after_ref=1)
                    return
        pick0 = _best_grigri_pick(options) if action == "refresh" else chosen
        _commit_grigri_pick(pick0, options, after_ref=0)

    def _handle_discover_popup(self, game_id: str, brain: ChessBrain, rgb: np.ndarray) -> None:
        options = self.vision.scan_discover_options(rgb)
        if not options:
            self.device.tap(640, 343, after_s=0.35)
            return
        best = brain.choose_discover_option(options)
        self._log_event(
            game_id,
            "discover_pick",
            round=brain.round_no,
            picked={"idx": best.index, "kind": best.kind, "name": best.name, "display": best.display},
            options=[{"idx": o.index, "kind": o.kind, "name": o.name, "display": o.display} for o in options],
        )
        self.device.tap(*best.click_xy, after_s=0.40)
        brain.stats["discover_picks"] += 1

    def _use_discover_cards_in_hand(self, game_id: str, brain: ChessBrain, hand_cards: list[HandCard]) -> bool:
        """Click any '发现御魂/发现纹章/发现式神' cards in hand and make smart 3-choice picks."""
        acted = False
        for card in hand_cards:
            if card.kind != "discover":
                continue
            self.device.tap(*card.xy, after_s=0.30)
            rgb = self.device.screenshot()
            use_pos = self.vision.appear_ui(rgb, "c_use_soul", (995, 135, 195, 65), 0.72)
            if use_pos is not None:
                self.device.tap(*use_pos, after_s=0.45)
                rgb = self.device.screenshot()
            if len(self.vision.discover_choices_visible(rgb)) >= 2:
                self._handle_discover_popup(game_id, brain, rgb)
                acted = True
            elif self.vision.is_specifics_open(rgb):
                self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
        return acted

    # --- Board, Deploy, Equip & Cleanup Actions ------------------------------

    def _sync_board_with_observation(
        self, brain: ChessBrain, obs: ChessObservation, *, allow_prune: bool = True
    ) -> set[int]:
        """Reconcile tracked brain.board with visually observed jade stars (NEVER amnesia-wipe valid units!).

        v130: Never count cloud-spawning Step A, mid-shop recovery, or tilted Boss-round frames toward
        stale pruning (fixes 01a71e/38862e/1d752b losing 3-4/8 tracked carries!), count at most 1 miss
        per non-boss Step C round, and protect active unique 5-cost bond units!
        """
        obs_slots = set(obs.board_stars.keys())
        if obs_slots:
            brain.sync_board_stars(obs.board_stars)
            for slot in list(brain.board.keys()):
                if slot in obs_slots:
                    self._stale_slot_misses[slot] = 0
                elif (
                    allow_prune
                    and brain.round_no not in BOSS_ROUNDS
                    and self._stale_miss_last_round.get(slot) != brain.round_no
                ):
                    self._stale_slot_misses[slot] += 1
                    self._stale_miss_last_round[slot] = brain.round_no
            if allow_prune and brain.round_no not in BOSS_ROUNDS and len(obs_slots) >= 2:
                unique_5_bonds = {
                    "ootakemaru": "海国少主",
                    "arakawa_no_nushi": "荒川之主",
                    "enma": "冥府之主",
                    "taira_no_masakado": "狩日将军",
                    "kuzu_no_ha": "九尾妖狐",
                    "yuki_gozen": "雪巫女",
                    "shuten_douji": "鬼王",
                    "hiromori_shikaotoko": "森林王者",
                }
                active_bonds = obs.left_bonds or brain.observed_bonds or {}
                full_obs_visible = len(obs_slots) >= min(brain.level, len(brain.board))
                for slot in list(brain.board.keys()):
                    bu_chk = brain.board.get(slot)
                    if bu_chk is None:
                        continue
                    ub = unique_5_bonds.get(bu_chk.romaji)
                    if ub and active_bonds.get(ub, 0) >= 1 and not full_obs_visible:
                        continue
                    # Prune after 2 Step-C rounds if a full board is visible elsewhere, or 3 distinct
                    # non-boss Step-C rounds when board population is not confirmed full!
                    if (full_obs_visible and self._stale_slot_misses[slot] >= 2) or (
                        self._stale_slot_misses[slot] >= 3 and not self._round_board_pop_full
                    ):
                        brain.record_recall(slot)
                        self._stale_slot_misses[slot] = 0
                # Also prune if tracked count mathematically exceeds max possible board population!
                max_cap = brain.level + (1 if brain.goldfish_slot else 0)
                while len(brain.board) > max_cap:
                    cands = [s for s in brain.board.keys() if s not in obs_slots]
                    if not cands:
                        break
                    stale = max(
                        cands,
                        key=lambda s: (
                            self._stale_slot_misses[s],
                            0 if (unique_5_bonds.get(brain.board[s].romaji) and active_bonds.get(unique_5_bonds[brain.board[s].romaji], 0) >= 1) else 1,
                            -brain.board[s].star,
                        ),
                    )
                    if self._stale_slot_misses[stale] < 1 and len(brain.board) <= max_cap:
                        break
                    brain.record_recall(stale)
                    self._stale_slot_misses[stale] = 0

        return obs_slots | set(brain.board.keys())

    def _reconcile_auto_deploys(
        self, game_id: str, brain: ChessBrain, obs: ChessObservation, hand_cards: list[HandCard]
    ) -> None:
        """Detect units the game auto-deployed at combat start (copy-equivalent hand diff -> new board slots).

        Tracks BOTH unique auto-deploys AND duplicate auto-deploys (`allow_duplicate=True`) so
        `plan_worker_swap` can immediately replace 0-synergy duplicate units on board!
        """
        if not obs.board_stars:
            return
        new_slots = [s for s in sorted(obs.board_stars.keys()) if s not in brain.board]
        if not new_slots:
            return
        cur_shiki: Counter[str] = Counter()
        for c in hand_cards:
            if c.kind == "shikigami" and c.name:
                cur_shiki[c.name] += 3 ** (max(1, min(3, getattr(c, "star", 1))) - 1)
        expected = self._last_hand_shiki + self._bought_since_hand
        missing_copies = expected - cur_shiki
        candidates: list[tuple[int, str]] = []
        # Ground-truth unique 5-cost bond check (e.g. 雪巫女 -> yuki_gozen, 九尾妖狐 -> kuzu_no_ha):
        # guarantees an auto-deployed 5-cost main carry is ALWAYS tracked on brain.board and NEVER recalled!
        unique_bond_to_unit = {
            "海国少主": "ootakemaru",
            "荒川之主": "arakawa_no_nushi",
            "冥府之主": "enma",
            "狩日将军": "taira_no_masakado",
            "九尾妖狐": "kuzu_no_ha",
            "雪巫女": "yuki_gozen",
            "鬼王": "shuten_douji",
            "森林王者": "hiromori_shikaotoko",
        }
        seen_cand_roms: set[str] = set()
        if obs.left_bonds:
            for ub, rom_5 in unique_bond_to_unit.items():
                if obs.left_bonds.get(ub, 0) >= 1 and not any(bu.romaji == rom_5 for bu in brain.board.values()):
                    candidates.append((0, rom_5))
                    seen_cand_roms.add(rom_5)
        for rom, cnt in missing_copies.items():
            if cnt <= 0 or rom in seen_cand_roms:
                continue
            already_on = any(bu.romaji == rom for bu in brain.board.values())
            # 2+ copies vanishing from hand for a unit ALREADY on board is a 1*->2* or 2*->3* star-up merge,
            # NOT two auto-deployed duplicates! Skipping prevents false duplicate entries that trick
            # plan_worker_swap into recalling our real 2* primary core (e.g. 0060ad R23 recalling 2* 夜叉!).
            if already_on and cnt >= 2:
                continue
            # Never stamp more than 1 auto-deployed slot per romaji in a single round!
            is_dup_cand = 1 if already_on else 0
            candidates.append((is_dup_cand, rom))
        if not candidates:
            return
        # Prioritize non-duplicate lineup units first, then auto-deployed duplicates so Tier-0 swap catches them!
        candidates.sort(
            key=lambda item: (
                item[0],
                0 if item[1] in brain.playbook.unit_map else 1,
                -(UNIT_BY_ROMAJI[item[1]].cost if item[1] in UNIT_BY_ROMAJI else 1),
            )
        )
        avail = set(new_slots)
        # v148d: Never assign a guessed hand-diff auto-deploy to a slot that ALREADY has board souls recorded
        # (fixes e06f20 R17 overwriting equipped kanihime+dizangxiang on slot 11 as 'yasha'!).
        equipped_new_slots = {s for s in avail if brain.slot_souls.get(s)}
        for _, rom in candidates:
            if not avail:
                break
            is_ground_truth_5g = rom in seen_cand_roms
            cand_avail = avail if is_ground_truth_5g else (avail - equipped_new_slots)
            if not cand_avail:
                continue
            plan = brain.playbook.unit_map.get(rom)
            want_front = unit_wants_front_row(rom, brain.playbook)
            if plan is not None and plan.position in cand_avail:
                slot = plan.position
            else:
                row_matches = [s for s in sorted(cand_avail) if ((s % 2 == 1) == want_front)]
                slot = row_matches[0] if row_matches else min(cand_avail)
            avail.discard(slot)
            star = obs.board_stars.get(slot, 1)
            is_worker = not brain.is_lineup_unit(rom)
            brain.record_deploy(rom, slot, is_worker=is_worker, star=star, allow_duplicate=True)
            self._unverified_auto_slots.add(slot)
            self._log_event(
                game_id, "auto_deploy_tracked", round=brain.round_no, unit=rom, star=star, slot=slot
            )

    @staticmethod
    def _resolve_landed_slot(
        stars_before: dict[int, int],
        stars_after: dict[int, int],
        target_slot: int,
        expected_romaji: str,
        brain: ChessBrain,
    ) -> tuple[Optional[int], bool]:
        """v148a: Reconcile the ACTUAL physical board slot a dragged unit landed on using read_board_stars!

        Fixes the 10/10 v147 desync where worker_swap/deploy dragged toward slot S, snapped to adjacent slot S'
        (e.g. abc707 R9 slot 8 -> slot 12, 52252e R15 slot 6, 0dcba4 R16 slot 4/6), and triggered phantom_pop_evicted!
        Returns (actual_slot, merged_into_existing).
        """
        if not stars_after:
            return target_slot, False
        added = [s for s in sorted(stars_after.keys()) if s not in stars_before]
        if target_slot in stars_after and target_slot not in stars_before:
            return target_slot, False
        if added:
            tx, ty = SET_POSITIONS.get(target_slot, (640, 450))
            best_sl = min(
                added,
                key=lambda s: (
                    (SET_POSITIONS.get(s, (tx, ty))[0] - tx) ** 2
                    + (SET_POSITIONS.get(s, (tx, ty))[1] - ty) ** 2
                ),
            )
            return best_sl, False
        if target_slot in stars_after:
            return target_slot, False
        # Check if the drag triggered an in-place star-up merge on an existing board copy of the same unit
        for sl, bu in brain.board.items():
            if bu.romaji == expected_romaji and stars_after.get(sl, 0) > stars_before.get(sl, bu.star):
                return sl, True
        return None, False

    def _do_board_management(
        self,
        game_id: str,
        brain: ChessBrain,
        allow_deploy: bool = True,
        read_bonds: bool = True,
        pre_shop: bool = False,
        mid_shop_recovery: bool = False,
    ) -> list[HandCard]:
        """With shop closed: discover cards -> deploy/swap -> equip souls/emblems -> sell junk."""
        if not self.ensure_shop_state(want_open=False):
            return []

        rgb = self.device.screenshot()
        handled_wi, rgb = self._handle_wanted_invite(rgb, game_id=game_id, round_no=brain.round_no)
        if handled_wi:
            rgb = self.device.screenshot()
        if self.vision.is_grigri_visible(rgb):
            self._handle_grigri(game_id, brain, rgb)
            rgb = self.device.screenshot()
        if len(self.vision.discover_choices_visible(rgb)) >= 2:
            self._handle_discover_popup(game_id, brain, rgb)
            rgb = self.device.screenshot()

        # In Step C (not pre_shop and allow_deploy) OR mid-shop bench recovery, Step A/B ALREADY read HP & econ
        # seconds ago (cannot change during prep!), so skip redundant HP & gold/lv/exp OCR to enter worker_swap ~1s faster!
        # v143d: If Step B just leveled up, read econ HUD once in Step C so brain.level is 100% synced before deploy!
        need_full_hud = (pre_shop and not mid_shop_recovery) or not allow_deploy
        just_leveled_in_shop = bool(getattr(self, "_round_leveled_in_shop", False))
        need_econ_hud = need_full_hud or just_leveled_in_shop
        self._round_leveled_in_shop = False
        obs = self.vision.observe(
            rgb,
            read_hp=need_full_hud,
            read_board=allow_deploy,
            read_bonds=read_bonds,
            read_econ=need_econ_hud,
        )
        # Wait cleanly while units finish cloud-spawning or boss intro camera settles (e.g. R15 逢魔 / R17 符咒 / R20)
        # v127: Skip 3-5s spawn wait in R12+ Step A (pre_shop=True) so Step B immediately opens at rem~20-22s;
        # Step C runs full board sync right after Step B once every unit has finished spawning!
        if allow_deploy and obs.mode == "备" and not mid_shop_recovery and not (pre_shop and brain.round_no >= 12):
            r_cur = obs.round_no or brain.round_no
            max_waits = 4 if r_cur in (5, 9, 11, 15, 17, 21) else 3
            for _ in range(max_waits):
                need_wait = (
                    (not obs.board_stars and r_cur >= 2)
                    or (
                        obs.remaining_s is not None
                        and obs.remaining_s >= 22
                        and len(obs.board_stars) < min(brain.level, max(2, brain.level - 1))
                    )
                )
                if not need_wait:
                    break
                time.sleep(0.75)
                rgb = self.device.screenshot()
                if self.vision.is_grigri_visible(rgb):
                    self._handle_grigri(game_id, brain, rgb)
                    rgb = self.device.screenshot()
                obs.board_stars = self.vision.read_board_stars(rgb)
                _, _, rem_now = self.vision.read_round_mode_time(rgb)
                if rem_now is not None:
                    obs.remaining_s = rem_now
        if obs.left_bonds:
            brain.update_observed_bonds(obs.left_bonds)
        prev_lv_bm = brain.level
        brain.update_hud(
            round_no=obs.round_no,
            gold=obs.gold,
            level=obs.level,
            exp_cur=obs.exp_cur,
            exp_max=obs.exp_max,
            hp=obs.own_hp,
            alive_players=obs.alive_players,
            streak=obs.streak,
        )
        if brain.level > prev_lv_bm or just_leveled_in_shop:
            # v139/v148b: Level increased -> immediately unlock deployment even if Step A hit pop_full earlier!
            self._round_board_pop_full = False
            self._round_just_leveled_for_deploy = True
            if brain.level > prev_lv_bm:
                brain.observed_board_count = min(brain.observed_board_count, prev_lv_bm)
        # Reset per-round anti-ping-pong locks cleanly on every new round
        if brain.round_no != self._round_state_no:
            self._round_state_no = brain.round_no
            self._round_touched_slots = set()
            self._round_swaps_done = 0
            self._round_repos_done = 0
            self._round_recalls_done = 0
            self._round_board_pop_full = False
            self._round_leveled_in_shop = False
            self._round_just_leveled_for_deploy = False
            self._round_bench_recoveries = 0
            self._round_carry_sell_recoveries = 0
            self._round_stripped_slots = set()
            self._round_stripped_donors = set()
            self._round_verified_slots = set()
            self._round_bounced_equips = {}
            self._round_full_equip_slots = set()

        hand_cards = self.vision.scan_hand(rgb)
        brain.sync_hand(hand_cards)

        # Reconcile any units the game auto-deployed onto the board since our last hand snapshot!
        if allow_deploy and obs.mode == "备":
            self._reconcile_auto_deploys(game_id, brain, obs, hand_cards)
            self._bought_since_hand.clear()

        # 1. Activate discover cards first so newly gained souls/emblems get equipped immediately!
        if any(c.kind == "discover" for c in hand_cards):
            if self._use_discover_cards_in_hand(game_id, brain, hand_cards):
                rgb = self.device.screenshot()
                hand_cards = self.vision.scan_hand(rgb)
                brain.sync_hand(hand_cards)

        # v148b/v153c/v180a Step-A fast-track: at R12+ spawn-smoke (obs.board_stars empty) OR R16+ critical survival with
        # a big bank (HP<=20 & G>=30, e.g. 01a6f0 R19 74g @ 13 HP where Step A burned 16s before opening shop!),
        # jump straight to Step B shop — EXCEPT when a verified lineup main_dps / 4-5g P1 core is visibly stranded in
        # the wrong row (fixes f74d53 R22-R27 stranding 寻森小鹿男 in front row slot 7 for 6 straight rounds!).
        has_urgent_carry_inv = bool(
            pre_shop
            and not mid_shop_recovery
            and allow_deploy
            and obs.mode == "备"
            and self._round_repos_done < 1
            and len(obs.board_stars) >= 2
            and (obs.remaining_s is None or obs.remaining_s >= 10)
            and any(
                sl in obs.board_stars
                and sl not in self._unverified_auto_slots
                and not bu.is_worker
                and bu.romaji in brain.playbook.unit_map
                and UNIT_BY_ROMAJI.get(bu.romaji) is not None
                and (
                    UNIT_BY_ROMAJI[bu.romaji].role == "main_dps"
                    or (UNIT_BY_ROMAJI[bu.romaji].cost >= 4 and brain.playbook.unit_map[bu.romaji].priority == 1)
                )
                and brain.expected_row_for_unit(bu.romaji) == ("back" if (sl % 2 == 1) else "front")
                for sl, bu in brain.board.items()
            )
        )
        if (
            pre_shop
            and not mid_shop_recovery
            and allow_deploy
            and obs.mode == "备"
            and len(hand_cards) < 8
            and not has_urgent_carry_inv
            and (
                (brain.round_no >= 12 and not obs.board_stars)
                or (brain.round_no >= 16 and brain.hp <= 20 and brain.gold >= 30)
            )
        ):
            self._last_hand_shiki = Counter()
            for c in hand_cards:
                if c.kind == "shikigami" and c.name:
                    self._last_hand_shiki[c.name] += 3 ** (max(1, min(3, getattr(c, "star", 1))) - 1)
            return hand_cards

        # Always initialize is_boss_tilted before conditional blocks so Step 6 never hits UnboundLocalError when
        # combat ('战') starts right before Step 2 (fixes b9c866 R15 crash!).
        is_boss_tilted = brain.round_no in BOSS_ROUNDS and not obs.board_stars

        if allow_deploy and obs.mode == "备":
            occupied = self._sync_board_with_observation(
                brain,
                obs,
                allow_prune=(not pre_shop and not mid_shop_recovery and brain.round_no not in BOSS_ROUNDS),
            )
            # Evict stale phantom 1* primary-bond entries when ground-truth left_bonds proves
            # fewer primary-bond units are on board AND that unit sits in hand!
            if brain.observed_bonds:
                for p_sl, p_rom in brain.reconcile_phantom_board_units(
                    hand_cards, touched_slots=self._round_touched_slots, observed_stars=obs.board_stars
                ):
                    self._log_event(game_id, "phantom_evicted", round=brain.round_no, slot=p_sl, unit=p_rom)
            # On Boss rounds (R9/R15/R21/R27 逢魔之战), when tilted 3D camera hides jade stars (board_stars empty),
            # skip blind recalls/swaps and cap deploy/equip bounces so we don't burn prep time!
            is_boss_tilted = brain.round_no in BOSS_ROUNDS and not obs.board_stars

            # 2a-pre (v180a): Step-A urgent carry front/back fix (MAX 1 drag when rem>=10s)!
            # Prevents multi-round stranding (f74d53 R22-R27 寻森小鹿男 stuck in front row slot 7 for 6 rounds
            # because Step B always rolled down to rem=2-4s and starved Step C 2c-row!).
            if (
                pre_shop
                and not mid_shop_recovery
                and not is_boss_tilted
                and self._round_repos_done < 1
                and len(obs.board_stars) >= 2
                and (obs.remaining_s is None or obs.remaining_s >= 10)
            ):
                repo_a = brain.plan_row_reposition(
                    observed_stars=obs.board_stars,
                    unverified_slots=self._unverified_auto_slots,
                    max_moves=1,
                )
                if repo_a:
                    src_a, dst_a, is_swap_a = repo_a[0]
                    src_bu_a = brain.board.get(src_a)
                    src_u_a = UNIT_BY_ROMAJI.get(src_bu_a.romaji) if src_bu_a else None
                    src_p_a = brain.playbook.unit_map.get(src_bu_a.romaji) if src_bu_a else None
                    is_urgent_carry_a = bool(
                        src_bu_a is not None
                        and not src_bu_a.is_worker
                        and src_p_a is not None
                        and src_u_a is not None
                        and (src_u_a.role == "main_dps" or (src_u_a.cost >= 4 and src_p_a.priority == 1))
                    )
                    if is_urgent_carry_a:
                        sx_a, sy_a = SET_POSITIONS[src_a]
                        dx_a, dy_a = SET_POSITIONS[dst_a]
                        self.device.press_and_drag(
                            (sx_a, max(120, sy_a - 16)), (dx_a, dy_a), hold_s=0.22, drag_s=0.44, after_s=0.20
                        )
                        rgb_after_a = self.device.screenshot()
                        stars_after_a = self.vision.read_board_stars(rgb_after_a)
                        if not is_swap_a:
                            moved_a_ok = (dst_a in stars_after_a) and (src_a not in stars_after_a)
                        else:
                            h_a, w_a = rgb.shape[:2]
                            def _patch_diff_a(px: int, py: int) -> float:
                                x0, x1 = max(0, px - 26), min(w_a, px + 26)
                                y0, y1 = max(0, py - 46), min(h_a, py + 6)
                                if x1 <= x0 or y1 <= y0:
                                    return 0.0
                                return float(np.mean(np.abs(
                                    rgb_after_a[y0:y1, x0:x1].astype(np.float32)
                                    - rgb[y0:y1, x0:x1].astype(np.float32)
                                )))
                            moved_a_ok = (
                                (src_a in stars_after_a)
                                and (dst_a in stars_after_a)
                                and max(_patch_diff_a(sx_a, sy_a), _patch_diff_a(dx_a, dy_a)) >= 8.0
                            )
                        rgb = rgb_after_a
                        if moved_a_ok:
                            brain.apply_row_reposition(src_a, dst_a, is_swap_a)
                            if len(stars_after_a) >= 2:
                                obs.board_stars = stars_after_a
                            elif not is_swap_a:
                                st_mv_a = obs.board_stars.pop(src_a, src_bu_a.star)
                                obs.board_stars[dst_a] = st_mv_a
                            occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                            self._round_touched_slots.add(src_a)
                            self._round_touched_slots.add(dst_a)
                            for _s_set in (self._round_verified_slots, self._round_stripped_slots, self._round_full_equip_slots):
                                has_s, has_d = (src_a in _s_set), (dst_a in _s_set)
                                _s_set.discard(src_a)
                                _s_set.discard(dst_a)
                                if has_s:
                                    _s_set.add(dst_a)
                                if is_swap_a and has_d:
                                    _s_set.add(src_a)
                            b_s = self._slot_soul_bounces.pop(src_a, 0)
                            b_d = self._slot_soul_bounces.pop(dst_a, 0)
                            if b_s:
                                self._slot_soul_bounces[dst_a] = b_s
                            if is_swap_a and b_d:
                                self._slot_soul_bounces[src_a] = b_d
                            _uc = getattr(self, "_unstrippable_probe_cache", None)
                            if _uc is not None:
                                _uc.pop(src_a, None)
                                _uc.pop(dst_a, None)
                            self._round_repos_done += 1
                            self._log_event(
                                game_id,
                                "row_repositioned",
                                round=brain.round_no,
                                unit=src_bu_a.romaji,
                                src=src_a,
                                dst=dst_a,
                                is_swap=is_swap_a,
                                phase="pre_shop",
                            )
                        else:
                            self._log_event(
                                game_id,
                                "row_reposition_bounced",
                                round=brain.round_no,
                                unit=src_bu_a.romaji,
                                src=src_a,
                                dst=dst_a,
                                is_swap=is_swap_a,
                                phase="pre_shop",
                            )

            # 2a. Recall AT MOST 1 untracked 1* unit per round ONLY when a 3* or 2* core waits in hand!
            #     v148d: Also unmask AT MOST 1 untracked 2* or _unverified_auto_slots unit (verify-only via specifics!)
            #     at R14+ when primary_bond < target_pb and a missing primary/4-5g P1 unit waits in hand
            #     (fixes 0dcba4 R20 2* kanihime blocking 6 冥府 & e06f20 R17-19 slot 11 kanihime disguised as yasha!).
            #     Deferred to Step C (not pre_shop) so Step B immediately gets maximum prep time to level & roll!
            failed_recalls: set[int] = set()
            verify_only_used = 0
            cur_bonds_2a = brain.active_bond_counts()
            pb_2a = brain.playbook.primary_bond
            pb_tiers_2a = BOND_TIERS.get(pb_2a, (2, 4, 6))
            target_pb_2a = 6 if 6 in pb_tiers_2a else (5 if 5 in pb_tiers_2a else (pb_tiers_2a[-1] if pb_tiers_2a else 6))
            needs_prim_2a = bool(
                brain.round_no >= 14
                and target_pb_2a >= 4
                and cur_bonds_2a.get(pb_2a, 0) < target_pb_2a
            )
            while not pre_shop and self._round_recalls_done < 1 and not is_boss_tilted:
                unknown_slots = sorted(
                    s
                    for s, st in obs.board_stars.items()
                    if s not in brain.board
                    and s not in failed_recalls
                    and s not in self._round_touched_slots
                    and st == 1  # NEVER blindly recall an unknown 2* or 3* unit!
                )
                verify_only_slots: list[int] = []
                if needs_prim_2a and verify_only_used < 1:
                    verify_only_slots = sorted(
                        s
                        for s, st in obs.board_stars.items()
                        if s not in failed_recalls
                        and s not in self._round_touched_slots
                        and s not in self._round_verified_slots
                        and (
                            (s not in brain.board and st == 2)
                            or (s in self._unverified_auto_slots and st <= 2)
                        )
                    )
                waiting_strong = [
                    c for c in hand_cards
                    if c.kind == "shikigami"
                    and c.name
                    and (
                        c.star >= 3
                        or (
                            c.star >= 2
                            and c.name in brain.playbook.unit_map
                            and max((bu.star for bu in brain.board.values() if bu.romaji == c.name), default=0) < c.star
                        )
                        or (
                            needs_prim_2a
                            and not any(bu.romaji == c.name for bu in brain.board.values())
                            and UNIT_BY_ROMAJI.get(c.name) is not None
                            and (
                                pb_2a in UNIT_BY_ROMAJI[c.name].bonds
                                or (
                                    c.name in brain.playbook.unit_map
                                    and brain.playbook.unit_map[c.name].priority == 1
                                    and UNIT_BY_ROMAJI[c.name].cost >= 4
                                )
                            )
                        )
                    )
                ]
                is_verify_only_pass = False
                if unknown_slots and waiting_strong and len(obs.board_stars) >= brain.level and len(hand_cards) < 8:
                    # v152c: Don't burn 2s on Step 2a when prep timer is tight (<8s) or a known Tier-0/1 swap already
                    # exists (fixes 2bbff2 R16/R17/R19 burning Step C time on specifics instead of swapping in carries!).
                    _, mode_2a, rem_2a = self.vision.read_round_mode_time(rgb)
                    if (mode_2a is not None and mode_2a != "备") or (rem_2a is not None and rem_2a < 8):
                        break
                    sw_known_2a = brain.plan_worker_swap(
                        hand_cards, observed_stars=obs.board_stars, touched_slots=self._round_touched_slots
                    )
                    if sw_known_2a is not None and sw_known_2a[0] in brain.board and rem_2a is not None and rem_2a < 11:
                        break
                    recall_slot = unknown_slots[-1]
                elif verify_only_slots and waiting_strong and len(obs.board_stars) >= brain.level:
                    _, mode_2a, rem_2a = self.vision.read_round_mode_time(rgb)
                    if (mode_2a is not None and mode_2a != "备") or (rem_2a is not None and rem_2a < 8):
                        break
                    sw_known_2a = brain.plan_worker_swap(
                        hand_cards, observed_stars=obs.board_stars, touched_slots=self._round_touched_slots
                    )
                    if sw_known_2a is not None and sw_known_2a[0] in brain.board and rem_2a is not None and rem_2a < 11:
                        break
                    recall_slot = verify_only_slots[-1]
                    is_verify_only_pass = True
                else:
                    break
                if not is_verify_only_pass and len(hand_cards) >= 8:
                    break
                # Pre-recall specifics ground-truth verify: NEVER blindly pull an unverified unit at R14+
                # (fixes d8ab9a R23 alive=3 blindly yanking slot 3 without specifics confirmation!).
                verified_safe_recall = False
                if recall_slot not in self._round_verified_slots:
                    self._round_verified_slots.add(recall_slot)
                    self._unverified_auto_slots.discard(recall_slot)
                    if is_verify_only_pass:
                        verify_only_used += 1
                    rx, ry = SET_POSITIONS[recall_slot]
                    self.device.tap(rx, max(120, ry - 15), after_s=0.26)
                    rgb_rv = self.device.screenshot()
                    if self.vision.is_specifics_open(rgb_rv):
                        u_rom_r, sp_items_r = self.vision.read_specifics_souls(rgb_rv)
                        self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                        rem_r_names = [it["name"] for it in sp_items_r]
                        brain.slot_souls[recall_slot] = rem_r_names
                        if u_rom_r:
                            is_dup_r = any(bu.romaji == u_rom_r and bu.slot != recall_slot for bu in brain.board.values())
                            brain.record_deploy(
                                u_rom_r,
                                recall_slot,
                                is_worker=not brain.is_lineup_unit(u_rom_r),
                                star=obs.board_stars.get(recall_slot, 1),
                                allow_duplicate=True,
                            )
                            brain.board[recall_slot].souls = list(rem_r_names)
                            self._log_event(
                                game_id, "recall_unknown_verified", round=brain.round_no,
                                slot=recall_slot, actual=u_rom_r, items=rem_r_names, is_dup=is_dup_r,
                            )
                            # Protect non-duplicate lineup units, equipped units, and verify-only 2* slots —
                            # let Step 2c plan_worker_swap execute the exact optimal swap with verified truth!
                            if is_verify_only_pass or (brain.is_lineup_unit(u_rom_r) and not is_dup_r) or len(rem_r_names) > 0:
                                failed_recalls.add(recall_slot)
                                continue
                            verified_safe_recall = True
                if is_verify_only_pass or (brain.round_no >= 14 and not verified_safe_recall):
                    failed_recalls.add(recall_slot)
                    continue
                before_n = len(hand_cards)
                self.device.press_and_drag(SET_POSITIONS[recall_slot], (640, 625), hold_s=0.18, drag_s=0.30, after_s=0.15)
                rgb = self.device.screenshot()
                hand_after = self.vision.scan_hand(rgb, scan_badges=True)
                stars_after = self.vision.read_board_stars(rgb)
                if len(hand_after) > before_n or recall_slot not in stars_after:
                    occupied.discard(recall_slot)
                    obs.board_stars.pop(recall_slot, None)
                    self._round_board_pop_full = False
                    self._round_recalls_done += 1
                    self._log_event(game_id, "recall_unknown", round=brain.round_no, slot=recall_slot)
                else:
                    failed_recalls.add(recall_slot)
                hand_cards = hand_after
                brain.sync_hand(hand_cards)

            # 2b. VERIFIED Deploy (reads ground-truth N/M floor population so a full board NEVER spam-bounces,
            #     AND purges stale phantom brain.board entries whenever N < M matches flat obs.board_stars!)
            # v139: Also check whenever obs.board_stars < brain.level OR brain.board/obs.board_stars slot sets differ
            # (fixes dff1f5/0a3cb4/84a596/da3d73 fighting board=Lv-1 because 1 stale slot inflated len(occupied)==Lv!)
            pop_cur_live: Optional[int] = None
            pop_cap_live: Optional[int] = None
            need_pop_check = (
                len(occupied) < brain.level
                or len(obs.board_stars) < brain.level
                or set(brain.board.keys()) != set(obs.board_stars.keys())
                or is_boss_tilted
            )
            if need_pop_check and not self._round_board_pop_full:
                pop_cur, pop_cap = self.vision.read_board_population(rgb, expected_level=brain.level)
                pop_cur_live, pop_cap_live = pop_cur, pop_cap
                if pop_cur is not None and pop_cap is not None:
                    brain.observed_board_count = max(brain.observed_board_count, pop_cur)
                    if pop_cur >= pop_cap:
                        self._round_board_pop_full = True
                    elif (
                        not is_boss_tilted
                        and pop_cur < pop_cap
                        and len(obs.board_stars) == pop_cur
                        and len(obs.board_stars) >= 2
                        and any(sl not in obs.board_stars for sl in brain.board.keys())
                    ):
                        # v155b: Anti-mass-wipe guard (fixes f8a5de R27 OCR glitch '2/9' wiping 7 real units!).
                        # If >=2 tracked slots appear missing, confirm on a 2nd live frame & cap eviction to <=2 slots!
                        missing_pop = [sl for sl in list(brain.board.keys()) if sl not in obs.board_stars]
                        evict_ok = True
                        if len(missing_pop) >= 2:
                            time.sleep(0.22)
                            rgb_pop2 = self.device.screenshot()
                            pop_cur2, pop_cap2 = self.vision.read_board_population(rgb_pop2, expected_level=brain.level)
                            stars_pop2 = self.vision.read_board_stars(rgb_pop2)
                            if (
                                pop_cur2 is not None
                                and pop_cap2 is not None
                                and pop_cur2 < pop_cap2
                                and len(stars_pop2) == pop_cur2
                                and len(stars_pop2) >= 2
                            ):
                                pop_cur, pop_cap = pop_cur2, pop_cap2
                                obs.board_stars = stars_pop2
                                missing_pop = [sl for sl in list(brain.board.keys()) if sl not in stars_pop2]
                            else:
                                evict_ok = False
                        if evict_ok and 1 <= len(missing_pop) <= 2:
                            for sl_g in missing_pop:
                                if len(missing_pop) >= 2 and any(
                                    "纹章" in s or "朱印" in s for s in brain.slot_souls.get(sl_g, [])
                                ):
                                    continue
                                g_rom = brain.board[sl_g].romaji
                                brain.record_recall(sl_g)
                                self._log_event(
                                    game_id, "phantom_pop_evicted", round=brain.round_no, slot=sl_g, unit=g_rom, pop=f"{pop_cur}/{pop_cap}"
                                )
                            occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
            bounced_slots: set[int] = set()
            consecutive_bounces = 0
            hand_scanned_with_badges = True
            # v145c: Ground-truth floor N/M free_pop override so phantom brain.board entries can NEVER block
            # deploying missing units when floor literally says e.g. 5/6 or 7/8!
            live_free_pop: Optional[int] = (
                max(0, pop_cap_live - pop_cur_live)
                if (pop_cur_live is not None and pop_cap_live is not None and pop_cur_live < pop_cap_live)
                else None
            )
            # v127/v147b: In R12+ Step A / mid_shop_recovery (pre_shop=True), skip deploy whenever bench has >=2 free
            # slots (<=6 cards) OR the board is ALREADY full (len(brain.board) >= brain.level & not confirmed short)!
            # Eliminates the 4-5s double deploy_bounced tax right after R18 Hyakki (33a439/6101f8/e744fc R19!).
            board_already_full_pre = bool(
                len(brain.board) >= brain.level
                and not (live_free_pop is not None and live_free_pop > 0)
            )
            skip_pre_dep = bool(
                pre_shop
                and (
                    (brain.round_no >= 12 and len(hand_cards) <= 6)
                    or (brain.round_no >= 12 and board_already_full_pre)
                    or (mid_shop_recovery and board_already_full_pre)
                )
            )
            max_dep_ops = 0 if (self._round_board_pop_full or skip_pre_dep) else (1 if is_boss_tilted else 6)
            for _ in range(max_dep_ops):
                # v149b: Check combat transition BEFORE dragging (eliminates 2-4x deploy_bounced straight into '战'!)
                _, mode_dp0, rem_dp0 = self.vision.read_round_mode_time(rgb if _ == 0 else rgb_after)
                if (mode_dp0 is not None and mode_dp0 != "备") or (rem_dp0 is not None and rem_dp0 < 1):
                    break
                deploy_occ = (
                    set(obs.board_stars.keys())
                    if (
                        live_free_pop is not None
                        and live_free_pop > 0
                        and len(occupied) >= brain.level
                        and len(obs.board_stars) < brain.level
                    )
                    else occupied
                )
                deploys = brain.plan_deployments(
                    hand_cards,
                    occupied_slots=deploy_occ,
                    blocked_slots=bounced_slots | self._round_touched_slots,
                    free_pop_override=live_free_pop,
                )
                if not deploys:
                    break
                card, slot, is_worker = deploys[0]
                before_cnt = sum(1 for c in hand_cards if c.kind == "shikigami" and c.name == card.name)
                shiki_before = [c for c in hand_cards if c.kind == "shikigami"]
                before_total = len(shiki_before)
                before_high_stars = Counter((c.name, c.star) for c in shiki_before if c.star >= 2)

                # Use OAS-proven slower drag (0.22s hold + 0.46s drag) for reliable card pickup!
                stars_before_dep = dict(obs.board_stars)
                self.device.press_and_drag(card.xy, SET_POSITIONS[slot], hold_s=0.22, drag_s=0.46, after_s=0.18)
                rgb_after = self.device.screenshot()
                hand_after = self.vision.scan_hand(rgb_after, scan_badges=True)
                after_cnt = sum(1 for c in hand_after if c.kind == "shikigami" and c.name == card.name)
                shiki_after = [c for c in hand_after if c.kind == "shikigami"]
                after_total = len(shiki_after)

                # If bounced on a non-full board (e.g. 2/3, 4/5, 7/8 after level-up), verify floor population
                # and retry ONCE with firmer drag at slightly higher card center before declaring board full!
                truly_full = is_boss_tilted
                confirmed_short = False
                stars_chk: dict[int, int] = {}
                pop_cur2: Optional[int] = None
                if after_cnt >= before_cnt and not is_boss_tilted:
                    _, mode_dp1, rem_dp1 = self.vision.read_round_mode_time(rgb_after)
                    combat_started_dp = (mode_dp1 is not None and mode_dp1 != "备") or (rem_dp1 is not None and rem_dp1 < 1)
                    if combat_started_dp:
                        truly_full = True
                    else:
                        pop_cur2, pop_cap2 = self.vision.read_board_population(rgb_after, expected_level=brain.level)
                        stars_chk = self.vision.read_board_stars(rgb_after)
                        confirmed_short = bool(
                            pop_cur2 is not None and pop_cap2 is not None and pop_cur2 < pop_cap2
                        )
                        truly_full = (
                            (pop_cur2 is not None and pop_cap2 is not None and pop_cur2 >= pop_cap2)
                            or len(stars_chk) >= brain.level
                        )
                    if not truly_full and not combat_started_dp:
                        tx_r, ty_r = SET_POSITIONS[slot]
                        retry_src = (min(1250, card.xy[0] + 6), max(595, card.xy[1] - 10))
                        self.device.press_and_drag(retry_src, (tx_r, max(120, ty_r - 6)), hold_s=0.25, drag_s=0.50, after_s=0.20)
                        rgb_after = self.device.screenshot()
                        hand_after = self.vision.scan_hand(rgb_after, scan_badges=True)
                        after_cnt = sum(1 for c in hand_after if c.kind == "shikigami" and c.name == card.name)
                        shiki_after = [c for c in hand_after if c.kind == "shikigami"]
                        after_total = len(shiki_after)

                if after_cnt < before_cnt:
                    consecutive_bounces = 0
                    if after_total < before_total:
                        # TRUE deploy into an empty board slot! v148a: Verify ACTUAL landed slot via read_board_stars!
                        stars_post_dep = self.vision.read_board_stars(rgb_after) if not is_boss_tilted else {}
                        landed_slot, merged_in = self._resolve_landed_slot(
                            stars_before_dep, stars_post_dep, slot, card.name or "", brain
                        )
                        if landed_slot is None and not is_boss_tilted and stars_post_dep:
                            time.sleep(0.16)
                            rgb_after = self.device.screenshot()
                            stars_post_dep = self.vision.read_board_stars(rgb_after)
                            landed_slot, merged_in = self._resolve_landed_slot(
                                stars_before_dep, stars_post_dep, slot, card.name or "", brain
                            )
                        hand_cards = hand_after
                        brain.sync_hand(hand_cards)
                        self._round_just_leveled_for_deploy = False
                        if merged_in and landed_slot is not None and landed_slot in brain.board:
                            brain.board[landed_slot].star = max(brain.board[landed_slot].star, stars_post_dep.get(landed_slot, card.star))
                            if stars_post_dep:
                                obs.board_stars = stars_post_dep
                                occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                            self._round_touched_slots.add(landed_slot)
                        else:
                            actual_dep_slot = landed_slot if landed_slot is not None else slot
                            if actual_dep_slot != slot:
                                self._log_event(
                                    game_id, "deploy_slot_snapped", round=brain.round_no,
                                    unit=card.name, target=slot, actual=actual_dep_slot,
                                )
                            self._round_touched_slots.add(actual_dep_slot)
                            brain.record_deploy(card.name, actual_dep_slot, is_worker=is_worker, star=card.star, allow_duplicate=True)
                            self._unverified_auto_slots.discard(actual_dep_slot)
                            if stars_post_dep:
                                obs.board_stars = stars_post_dep
                            obs.board_stars[actual_dep_slot] = max(card.star, obs.board_stars.get(actual_dep_slot, card.star))
                            occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                            if live_free_pop is not None:
                                live_free_pop = max(0, live_free_pop - 1)
                            brain.stats["deploys"] += 1
                            self._log_event(
                                game_id, "deploy", round=brain.round_no, unit=card.name, star=card.star, slot=actual_dep_slot, is_worker=is_worker
                            )
                    else:
                        # UNINTENDED SWAP onto an already-occupied slot!
                        # v145c: Check floor N/M BEFORE marking _round_board_pop_full — if obs.board_stars missed 1 unit
                        # on a 7/8 board (e.g. f26db4 R17!), mark this slot occupied & KEEP deploying to an open slot!
                        pop_cur_sw, pop_cap_sw = (
                            self.vision.read_board_population(rgb_after, expected_level=brain.level)
                            if not is_boss_tilted
                            else (None, None)
                        )
                        still_has_free_pop = bool(
                            pop_cur_sw is not None and pop_cap_sw is not None and pop_cur_sw < pop_cap_sw
                        )
                        if still_has_free_pop:
                            live_free_pop = max(0, pop_cap_sw - pop_cur_sw)
                        else:
                            self._round_board_pop_full = True
                        before_all = Counter((c.name, c.star) for c in shiki_before)
                        after_all = Counter((c.name, c.star) for c in shiki_after)
                        kicked_all = [
                            c for c in shiki_after
                            if after_all[(c.name, c.star)] > before_all[(c.name, c.star)]
                        ]
                        for kc in kicked_all:
                            for sl_k, bu_k in list(brain.board.items()):
                                if bu_k.romaji == kc.name and bu_k.star <= kc.star:
                                    brain.record_recall(sl_k)
                        # v139: Also revert accidental 1* non-primary / off-lineup deploy_swapped_full that kicks out
                        # a 1* primary-bond or lineup unit (fixes 89228b R21 dropping 寒霜 6->5 for 1* yume_san_byakuzou!)
                        card_u_sw = UNIT_BY_ROMAJI.get(card.name) if card.name else None
                        card_is_prim_sw = bool(card_u_sw and brain.playbook.primary_bond in card_u_sw.bonds)
                        card_is_lu_sw = brain.is_lineup_unit(card.name)
                        kicked = []
                        for kc in kicked_all:
                            if kc.star > card.star:
                                kicked.append(kc)
                            elif kc.star == card.star and kc.name:
                                kc_u = UNIT_BY_ROMAJI.get(kc.name)
                                kc_is_prim = bool(kc_u and brain.playbook.primary_bond in kc_u.bonds)
                                if (kc_is_prim and not card_is_prim_sw) or (
                                    brain.is_lineup_unit(kc.name) and not card_is_lu_sw
                                ):
                                    kicked.append(kc)
                        if kicked:
                            restore = max(kicked, key=lambda c: c.star)
                            self.device.press_and_drag(restore.xy, SET_POSITIONS[slot], hold_s=0.20, drag_s=0.34, after_s=0.18)
                            rgb_undo = self.device.screenshot()
                            hand_cards = self.vision.scan_hand(rgb_undo, scan_badges=False)
                            brain.sync_hand(hand_cards)
                            brain.record_deploy(restore.name, slot, is_worker=False, star=restore.star)
                            occupied.add(slot)
                            self._log_event(
                                game_id, "deploy_swap_reverted", round=brain.round_no, restored=restore.name, star=restore.star, slot=slot
                            )
                        else:
                            hand_cards = hand_after
                            brain.sync_hand(hand_cards)
                            brain.record_deploy(card.name, slot, is_worker=is_worker, star=card.star, allow_duplicate=True)
                            self._unverified_auto_slots.discard(slot)
                            obs.board_stars[slot] = card.star
                            occupied.add(slot)
                            brain.stats["deploys"] += 1
                            self._log_event(
                                game_id, "deploy_swapped_full", round=brain.round_no, unit=card.name, star=card.star, slot=slot
                            )
                        bounced_slots.add(slot)
                        if still_has_free_pop:
                            continue
                        break
                else:
                    # v147c/v149b: Only try a 2nd board slot after a deploy bounce when ground-truth N/M CONFIRMS
                    # pop_cur2 < pop_cap2 (confirmed_short) AND prep phase is still active! Removes v148 just_lv_short
                    # double-bounce inflation on +1 pop / full boards (AvgDbnc 0.445 -> <0.18!).
                    obs.board_stars = self.vision.read_board_stars(rgb_after)
                    occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                    bounced_slots.add(slot)
                    consecutive_bounces += 1
                    self._log_event(
                        game_id, "deploy_bounced", round=brain.round_no, unit=card.name, star=card.star, slot=slot
                    )
                    hand_cards = hand_after
                    brain.sync_hand(hand_cards)
                    # v182b: Stop after 1 bounce on Boss rounds or when board stars already show >= level-1
                    # (1 OCR-missed star on a full board fools confirmed_short into double-bouncing 2* cards!).
                    near_full_stars = len(obs.board_stars) >= max(1, brain.level - 1)
                    if (
                        (not confirmed_short)
                        or truly_full
                        or brain.round_no in BOSS_ROUNDS
                        or near_full_stars
                        or consecutive_bounces >= 2
                    ):
                        self._round_board_pop_full = True
                        brain.observed_board_count = max(brain.observed_board_count, brain.level)
                        break

            # Pre-swap bench unblock (Step C only, v152c): ONLY run on TRUE 8/8 full bench (at 7 cards, 2-step recall
            # ALREADY fits without selling!) AND ONLY when rem > 7s (with <=7s left, go STRAIGHT to Step 2c 0.9s atomic
            # 1-drag swap instead of burning 4.5-9s selling/equipping into combat — fixes 2bbff2 R17 & 302434 R22!).
            # Cap at 1 unblock op so Step 2c worker_swap ALWAYS executes first!
            if not pre_shop and not is_boss_tilted and len(hand_cards) >= 8:
                _, mode_unb_chk, rem_unb_chk = self.vision.read_round_mode_time(self.device.screenshot())
                unb_time_ok = (mode_unb_chk is None or mode_unb_chk == "备") and (rem_unb_chk is None or rem_unb_chk > 7)
                if unb_time_ok and not hand_scanned_with_badges:
                    rgb_unb = self.device.screenshot()
                    hand_cards = self.vision.scan_hand(rgb_unb, scan_badges=True)
                    brain.sync_hand(hand_cards)
                    hand_scanned_with_badges = True
                for _unb_try in range(1 if unb_time_ok else 0):
                    if len(hand_cards) < 8:
                        break
                    pending_swap = brain.plan_worker_swap(
                        hand_cards, observed_stars=obs.board_stars, touched_slots=self._round_touched_slots
                    )
                    need_swap_space = bool(pending_swap is not None and not pending_swap[2])
                    need_strip_space = bool(brain.plan_soul_strips(observed_stars=obs.board_stars))
                    if not (need_swap_space or need_strip_space):
                        break
                    swap_target_name = pending_swap[1].name if pending_swap is not None else ""
                    made_progress = False
                    # 1. Sell expendable OFF-LINEUP junk first (even at 7 cards -> frees clean slot for recall/strip
                    #    without prematurely dumping carry souls onto workers we're about to swap out!).
                    junk_sells = [
                        c for c in brain.plan_bench_sells(hand_cards, urgent=True)
                        if c.kind == "shikigami" and c.name and c.name != swap_target_name
                        and not brain.is_lineup_unit(c.name)
                    ]
                    if junk_sells:
                        sold_ok, hand_after_u, rgb_u = self._safe_sell_hand_card(game_id, brain, junk_sells[0])
                        if sold_ok:
                            brain.record_sell(junk_sells[0].name, star=junk_sells[0].star)
                            brain.stats["sells"] += 1
                            self._log_event(game_id, "sell", round=brain.round_no, unit=junk_sells[0].name)
                            made_progress = True
                        if rgb_u is not None:
                            hand_cards = hand_after_u
                            brain.sync_hand(hand_cards)
                            g_u = self.vision.read_gold(rgb_u)
                            if g_u is not None and brain.gold <= g_u <= brain.gold + 15:
                                brain.gold = g_u
                        if made_progress:
                            continue
                    # 2. On TRUE 8/8+ hard bench full: equip 1 emblem first (or 1 soul), or sell 1 strict overflow card!
                    if len(hand_cards) >= 8 and any(c.kind in ("soul", "emblem") for c in hand_cards):
                        self._sync_visual_full_equip_slots(brain, self.device.screenshot(), obs.board_stars)
                        eq_unb = brain.plan_soul_equips(
                            hand_cards,
                            observed_stars=obs.board_stars,
                            excluded_slots={k: (v | self._round_full_equip_slots) for k, v in self._round_bounced_equips.items()},
                        )
                        eq_emblems = [(ec, es) for ec, es in eq_unb if ec.kind == "emblem"]
                        eq_items = eq_emblems or [(ec, es) for ec, es in eq_unb if ec.kind == "soul"]
                        if eq_items:
                            ec0, es0 = eq_items[0]
                            tx0, ty0 = SET_POSITIONS[es0]
                            before_len_u = len(hand_cards)
                            self.device.press_and_drag(
                                ec0.xy, (tx0, ty0 - 5 if es0 % 2 == 1 else ty0), hold_s=0.22, drag_s=0.44, after_s=0.26
                            )
                            rgb_unb2 = self.device.screenshot()
                            hand_cards = self.vision.scan_hand(rgb_unb2, scan_badges=True)
                            brain.sync_hand(hand_cards)
                            if len(hand_cards) < before_len_u:
                                brain.record_soul_equipped(es0, ec0.name, is_emblem=(ec0.kind == "emblem"))
                                brain.stats["equips"] += 1
                                self._log_event(
                                    game_id, "equip", round=brain.round_no, kind=ec0.kind, item=ec0.name, slot=es0
                                )
                                made_progress = True
                            else:
                                self._round_bounced_equips.setdefault(ec0.name, set()).add(es0)
                                if ec0.kind == "soul":
                                    self._round_full_equip_slots.add(es0)
                            if made_progress:
                                continue
                    if len(hand_cards) >= 8 and need_swap_space:
                        unb_sells = [
                            c for c in brain.plan_bench_sells(hand_cards, urgent=True)
                            if c.kind == "shikigami" and c.name and c.name != swap_target_name
                        ]
                        if unb_sells:
                            sold_ok, hand_after_u, rgb_u = self._safe_sell_hand_card(game_id, brain, unb_sells[0])
                            if sold_ok:
                                brain.record_sell(unb_sells[0].name, star=unb_sells[0].star)
                                brain.stats["sells"] += 1
                                self._log_event(game_id, "sell", round=brain.round_no, unit=unb_sells[0].name)
                                made_progress = True
                            if rgb_u is not None:
                                hand_cards = hand_after_u
                                brain.sync_hand(hand_cards)
                                g_u = self.vision.read_gold(rgb_u)
                                if g_u is not None and brain.gold <= g_u <= brain.gold + 15:
                                    brain.gold = g_u
                    if not made_progress:
                        break

            # 2c. Controlled, VERIFIED swaps (Step C only; skip on tilted boss camera!)
            # v122: Allow up to 4 swaps on late rolldown rounds (R16+ Lv7+, fixes 5cbec2 R20 leaving 2* 狸猫 + 鲸汐千姬
            # stranded at 5/6 大江山!), lower rem cutoff to <3s, and cap specifics reverifies to 2 to save prep time!
            reverify_sw_tries = 0
            max_round_swaps = 4 if (brain.round_no >= 16 and brain.level >= 7) else 2
            swap_loop_iters = 0 if (pre_shop or is_boss_tilted) else (8 if max_round_swaps >= 4 else 6)
            for _swap_try in range(swap_loop_iters):
                if self._round_swaps_done >= max_round_swaps:
                    break
                # Stop immediately if combat already began (swaps ALWAYS bounce during combat '战'!).
                _, mode_sw_chk, rem_sw_chk = self.vision.read_round_mode_time(self.device.screenshot())
                if mode_sw_chk is not None and mode_sw_chk != "备":
                    break
                if rem_sw_chk is not None and rem_sw_chk < 2:
                    break
                # Refresh ground-truth left-sidebar bonds if an earlier deploy/auto_deploy cleared observed_bonds,
                # so plan_worker_swap ALWAYS knows when 6/6 primary bond is active and never shatters it!
                if not brain.observed_bonds:
                    lb_fresh = self.vision.read_left_bonds(self.device.screenshot())
                    if lb_fresh:
                        brain.update_observed_bonds(lb_fresh)
                if brain.observed_bonds:
                    for p_sl, p_rom in brain.reconcile_phantom_board_units(
                        hand_cards, touched_slots=self._round_touched_slots, observed_stars=obs.board_stars
                    ):
                        self._log_event(game_id, "phantom_evicted", round=brain.round_no, slot=p_sl, unit=p_rom)
                swap = brain.plan_worker_swap(
                    hand_cards, observed_stars=obs.board_stars, touched_slots=self._round_touched_slots
                )
                if swap is None:
                    break
                old_slot, new_card, should_sell_old = swap
                old_unit = brain.board.get(old_slot)

                # Guard against dragging a phantom slot that is NOT actually present on a flat board scan!
                # v152b: NEVER silently amnesia-wipe an equipped/emblem-bearing unit just because its star badge was
                # momentarily occluded (fixes 8f6ba0 slot 1 海国纹章, eaf000 slot 4 狐妖纹章, f7d0fa slot 6, 66c749 slot 1!).
                # For unequipped slots, require a 2nd live star scan confirming >= brain.level OTHER slots & log it!
                if len(obs.board_stars) >= 2 and old_slot not in obs.board_stars and old_slot in brain.board:
                    has_slot_items = bool(brain.slot_souls.get(old_slot)) or bool(old_unit and old_unit.souls)
                    if not has_slot_items and len(obs.board_stars) >= brain.level:
                        stars_chk2 = self.vision.read_board_stars(self.device.screenshot())
                        if stars_chk2 and len(stars_chk2) >= brain.level and old_slot not in stars_chk2:
                            ev_rom = old_unit.romaji if old_unit else None
                            brain.record_recall(old_slot)
                            occupied.discard(old_slot)
                            self._log_event(
                                game_id, "phantom_swap_evicted", round=brain.round_no, slot=old_slot, unit=ev_rom
                            )
                    self._round_touched_slots.add(old_slot)
                    continue

                # Pre-recall specifics ground-truth verify (R13+): prevents stale brain.board from ever recalling
                # our own 4/5-cost primary carry, while skipping known low-cost workers/duplicates to save 1.5s/swap!
                rom_cnt_sw = Counter(bu.romaji for bu in brain.board.values())
                old_u_def = UNIT_BY_ROMAJI.get(old_unit.romaji) if old_unit is not None else None
                skip_verify_known_low = bool(
                    old_unit is not None
                    and old_u_def is not None
                    and old_u_def.cost <= 2
                    and (old_unit.is_worker or rom_cnt_sw[old_unit.romaji] > 1)
                )
                if (
                    brain.round_no >= 13
                    and not is_boss_tilted
                    and old_slot not in self._round_verified_slots
                    and not should_sell_old
                    and not skip_verify_known_low
                    and reverify_sw_tries < 2
                ):
                    if rem_sw_chk is None or rem_sw_chk >= 7:
                        reverify_sw_tries += 1
                        self._round_verified_slots.add(old_slot)
                        self._unverified_auto_slots.discard(old_slot)
                        vx, vy = SET_POSITIONS[old_slot]
                        self.device.tap(vx, max(120, vy - 15), after_s=0.26)
                        rgb_v = self.device.screenshot()
                        if self.vision.is_specifics_open(rgb_v):
                            u_rom_v, sp_items_v = self.vision.read_specifics_souls(rgb_v)
                            sp_ro_v = bool(getattr(self.vision, "last_specifics_readonly", False))
                            rem_v_names = [it["name"] for it in sp_items_v]
                            prev_rom = old_unit.romaji if old_unit is not None else None
                            # v155c: If we are about to recall this unit to bench (not sell, not aborting swap)
                            # and it wears real non-emblem souls, strip them BEFORE closing specifics so they
                            # return to hand instead of sitting trapped on a benched card (fixes 3b2773 R21 kujira)!
                            stripped_sw = False
                            if (
                                not sp_ro_v
                                and (u_rom_v is None or u_rom_v == prev_rom)
                                and len(hand_cards) <= 6
                            ):
                                strip_cap_sw = max(0, 7 - len(hand_cards))
                                is_old_worker_sw = bool(
                                    old_unit is not None and (old_unit.is_worker or not brain.is_lineup_unit(old_unit.romaji))
                                )
                                souls_on_old = [
                                    it for it in sp_items_v
                                    if it["kind"] == "soul"
                                    or (
                                        it["kind"] == "emblem"
                                        and is_old_worker_sw
                                        and extract_bond_from_badge(it["name"]) == brain.playbook.primary_bond
                                    )
                                ]
                                for it_sw in reversed(souls_on_old[:strip_cap_sw]):
                                    mx, my = it_sw["minus_xy"]
                                    self.device.tap(mx, my, after_s=0.26)
                                    rgb_v2 = self.device.screenshot()
                                    _, sp_after_v = self.vision.read_specifics_souls(rgb_v2)
                                    if len(sp_after_v) < len(sp_items_v):
                                        sp_items_v = sp_after_v
                                        stripped_sw = True
                                        self._log_event(
                                            game_id, "soul_stripped", round=brain.round_no, slot=old_slot,
                                            unit=(u_rom_v or prev_rom), soul=it_sw["name"], minus_xy=[mx, my],
                                        )
                                rem_v_names = [it["name"] for it in sp_items_v]
                            self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                            if not sp_ro_v:
                                brain.slot_souls[old_slot] = rem_v_names
                            if u_rom_v:
                                if old_slot in brain.board:
                                    brain.board[old_slot].romaji = u_rom_v
                                    brain.board[old_slot].is_worker = not brain.is_lineup_unit(u_rom_v)
                                    if not sp_ro_v:
                                        brain.board[old_slot].souls = list(rem_v_names)
                                else:
                                    u_v = UNIT_BY_ROMAJI.get(u_rom_v)
                                    # If we own <= 3 total copies of a 4/5-cost (impossible to have 2 on board!),
                                    # purge any stale phantom duplicate on another slot (fixes 0d707d R22/R23 雪御前!).
                                    allow_dup_v = not (u_v is not None and u_v.cost >= 4 and brain.copies_owned(u_rom_v) <= 3)
                                    brain.record_deploy(
                                        u_rom_v,
                                        old_slot,
                                        is_worker=not brain.is_lineup_unit(u_rom_v),
                                        star=obs.board_stars.get(old_slot, 1),
                                        allow_duplicate=allow_dup_v,
                                    )
                                    if not sp_ro_v:
                                        brain.board[old_slot].souls = list(rem_v_names)
                                if u_rom_v != prev_rom:
                                    self._log_event(
                                        game_id, "worker_swap_reverified", round=brain.round_no,
                                        slot=old_slot, stale=prev_rom, actual=u_rom_v, items=rem_v_names,
                                    )
                                    continue
                                if not sp_ro_v and stripped_sw:
                                    # Re-scan hand if we just stripped souls off old_slot before recalling!
                                    hand_cards = self.vision.scan_hand(self.device.screenshot(), scan_badges=True)
                                    brain.sync_hand(hand_cards)

                if not should_sell_old and len(hand_cards) >= 8:
                    # Bench is 8/8 full -> try direct 1-drag atomic swap onto exact grid center (tx, ty)!
                    matching = [c for c in hand_cards if c.kind == "shikigami" and c.name == new_card.name]
                    if not matching:
                        break
                    fresh_card = max(matching, key=lambda c: c.star)
                    before_cnt = len(matching)
                    before_shiki_total_1d = sum(1 for c in hand_cards if c.kind == "shikigami")
                    stars_before_1d = dict(obs.board_stars)
                    tx, ty = SET_POSITIONS[old_slot]
                    # Use proven OAS deploy_swapped_full drag speed (0.46s) onto exact grid center (tx, ty)!
                    self.device.press_and_drag(fresh_card.xy, (tx, ty), hold_s=0.22, drag_s=0.46, after_s=0.24)
                    rgb_after = self.device.screenshot()
                    hand_after = self.vision.scan_hand(rgb_after, scan_badges=True)
                    after_cnt = sum(1 for c in hand_after if c.kind == "shikigami" and c.name == fresh_card.name)
                    after_shiki_total_1d = sum(1 for c in hand_after if c.kind == "shikigami")
                    self._round_touched_slots.add(old_slot)
                    if after_cnt < before_cnt:
                        stars_post_1d = self.vision.read_board_stars(rgb_after)
                        added_1d = [s for s in sorted(stars_post_1d.keys()) if s not in stars_before_1d]
                        landed_1d = old_slot
                        recalled_old_1d = True
                        if after_shiki_total_1d < before_shiki_total_1d and added_1d:
                            # Deployed into an empty slot instead of swapping old_slot!
                            landed_1d = min(
                                added_1d,
                                key=lambda s: (SET_POSITIONS[s][0] - tx) ** 2 + (SET_POSITIONS[s][1] - ty) ** 2,
                            )
                            recalled_old_1d = old_slot not in stars_post_1d
                        elif stars_post_1d and old_slot not in stars_post_1d and added_1d:
                            landed_1d = min(
                                added_1d,
                                key=lambda s: (SET_POSITIONS[s][0] - tx) ** 2 + (SET_POSITIONS[s][1] - ty) ** 2,
                            )
                        hand_cards = hand_after
                        brain.sync_hand(hand_cards)
                        if recalled_old_1d:
                            brain.record_recall(old_slot)
                        if landed_1d != old_slot:
                            self._log_event(
                                game_id, "worker_swap_slot_snapped", round=brain.round_no,
                                unit=fresh_card.name, target=old_slot, actual=landed_1d,
                            )
                        brain.record_deploy(fresh_card.name, landed_1d, is_worker=False, star=fresh_card.star)
                        brain.observed_bonds = {}  # v136: force fresh left-sidebar bond read before Swap #2 (fixes d17e13 5->4->3!)
                        self._unverified_auto_slots.discard(landed_1d)
                        if stars_post_1d:
                            obs.board_stars = stars_post_1d
                        obs.board_stars[landed_1d] = max(fresh_card.star, obs.board_stars.get(landed_1d, fresh_card.star))
                        occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                        self._round_touched_slots.add(landed_1d)
                        self._round_swaps_done += 1
                        brain.stats["worker_swaps"] += 1
                        self._log_event(
                            game_id,
                            "worker_swap",
                            round=brain.round_no,
                            sold=None,
                            recalled_slot=(old_slot if recalled_old_1d else None),
                            deployed=fresh_card.name,
                            star=fresh_card.star,
                            slot=landed_1d,
                        )
                    else:
                        hand_cards = hand_after
                        brain.sync_hand(hand_cards)
                        self._log_event(
                            game_id, "worker_swap_direct_bounced", round=brain.round_no, slot=old_slot, target=fresh_card.name
                        )
                    continue

                # v155c: If recalling an equipped unit to bench (not selling, hand<=6, rem>=8) whose souls weren't
                # already stripped in pre-recall verify above, strip its non-emblem souls before benching!
                old_slot_non_emblem = [
                    s for s in brain.slot_souls.get(old_slot, [])
                    if "纹章" not in s and "朱印" not in s
                ]
                if (
                    not should_sell_old
                    and not is_boss_tilted
                    and old_slot_non_emblem
                    and len(hand_cards) <= 6
                    and (rem_sw_chk is None or rem_sw_chk >= 8)
                ):
                    sx_r, sy_r = SET_POSITIONS[old_slot]
                    self.device.tap(sx_r, max(120, sy_r - 15), after_s=0.26)
                    rgb_rs = self.device.screenshot()
                    if self.vision.is_specifics_open(rgb_rs):
                        u_rs, sp_rs = self.vision.read_specifics_souls(rgb_rs)
                        sp_ro_rs = bool(getattr(self.vision, "last_specifics_readonly", False))
                        stripped_rs = False
                        if not sp_ro_rs:
                            strip_cap_rs = max(0, 7 - len(hand_cards))
                            souls_rs = [it for it in sp_rs if it["kind"] == "soul"]
                            for it_rs in reversed(souls_rs[:strip_cap_rs]):
                                mx, my = it_rs["minus_xy"]
                                self.device.tap(mx, my, after_s=0.26)
                                rgb_rs2 = self.device.screenshot()
                                _, sp_rs_after = self.vision.read_specifics_souls(rgb_rs2)
                                if len(sp_rs_after) < len(sp_rs):
                                    sp_rs = sp_rs_after
                                    stripped_rs = True
                                    self._log_event(
                                        game_id, "soul_stripped", round=brain.round_no, slot=old_slot,
                                        unit=(u_rs or (old_unit.romaji if old_unit else None)),
                                        soul=it_rs["name"], minus_xy=[mx, my],
                                    )
                            rem_rs = [it["name"] for it in sp_rs]
                            brain.slot_souls[old_slot] = rem_rs
                            if old_slot in brain.board:
                                brain.board[old_slot].souls = list(rem_rs)
                        self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                        if not sp_ro_rs and stripped_rs:
                            hand_cards = self.vision.scan_hand(self.device.screenshot(), scan_badges=True)
                            brain.sync_hand(hand_cards)

                # Verified 2-step recall (to bench if keeping, or to EXPERIENCE_XY if confirmed off-lineup worker) -> deploy!
                # Grab unit torso (oy-18) FIRST then feet (oy); if 2-step recall still bounces, fall back ONCE
                # to direct atomic 1-drag swap onto exact grid center (ox, oy)!
                before_hand_n = len(hand_cards)
                before_gold = brain.gold
                drop_dst = EXPERIENCE_XY if should_sell_old else (640, 645)
                ox, oy = SET_POSITIONS[old_slot]
                recalled_ok = False
                stars_after_rec = obs.board_stars
                hand_after_rec = hand_cards
                for rec_src in ((ox, max(120, oy - 18)), (ox, oy)):
                    self.device.press_and_drag(rec_src, drop_dst, hold_s=0.22, drag_s=0.46, after_s=0.18)
                    rgb = self.device.screenshot()
                    stars_after_rec = self.vision.read_board_stars(rgb)
                    hand_after_rec = self.vision.scan_hand(rgb, scan_badges=True)
                    gold_after_rec = self.vision.read_gold(rgb)
                    if gold_after_rec is not None:
                        if should_sell_old:
                            if gold_after_rec >= brain.gold:
                                brain.gold = gold_after_rec
                        else:
                            brain.update_hud(gold=gold_after_rec, in_shop=False)
                    recalled_ok = (
                        (old_slot in obs.board_stars and old_slot not in stars_after_rec)
                        or (should_sell_old and gold_after_rec is not None and gold_after_rec > before_gold)
                        or (not should_sell_old and len(hand_after_rec) > before_hand_n)
                    )
                    if recalled_ok:
                        break
                self._round_touched_slots.add(old_slot)
                hand_cards = hand_after_rec
                if not recalled_ok:
                    # Atomic 1-drag direct swap fallback onto exact grid center (ox, oy) before giving up on this slot!
                    matching_fb = [c for c in hand_cards if c.kind == "shikigami" and c.name == new_card.name]
                    direct_ok = False
                    if matching_fb:
                        fb_card = max(matching_fb, key=lambda c: c.star)
                        fb_before = len(matching_fb)
                        fb_shiki_before = sum(1 for c in hand_cards if c.kind == "shikigami")
                        stars_before_fb = dict(obs.board_stars)
                        self.device.press_and_drag(fb_card.xy, (ox, oy), hold_s=0.22, drag_s=0.46, after_s=0.22)
                        rgb_fb = self.device.screenshot()
                        hand_fb = self.vision.scan_hand(rgb_fb, scan_badges=True)
                        fb_after = sum(1 for c in hand_fb if c.kind == "shikigami" and c.name == fb_card.name)
                        fb_shiki_after = sum(1 for c in hand_fb if c.kind == "shikigami")
                        if fb_after < fb_before:
                            stars_post_fb = self.vision.read_board_stars(rgb_fb)
                            added_fb = [s for s in sorted(stars_post_fb.keys()) if s not in stars_before_fb]
                            landed_fb = old_slot
                            recalled_old_fb = True
                            if fb_shiki_after < fb_shiki_before and added_fb:
                                landed_fb = min(
                                    added_fb,
                                    key=lambda s: (SET_POSITIONS[s][0] - ox) ** 2 + (SET_POSITIONS[s][1] - oy) ** 2,
                                )
                                recalled_old_fb = old_slot not in stars_post_fb
                            elif stars_post_fb and old_slot not in stars_post_fb and added_fb:
                                landed_fb = min(
                                    added_fb,
                                    key=lambda s: (SET_POSITIONS[s][0] - ox) ** 2 + (SET_POSITIONS[s][1] - oy) ** 2,
                                )
                            direct_ok = True
                            hand_cards = hand_fb
                            brain.sync_hand(hand_cards)
                            if recalled_old_fb:
                                brain.record_recall(old_slot)
                            if landed_fb != old_slot:
                                self._log_event(
                                    game_id, "worker_swap_slot_snapped", round=brain.round_no,
                                    unit=fb_card.name, target=old_slot, actual=landed_fb,
                                )
                            brain.record_deploy(fb_card.name, landed_fb, is_worker=False, star=fb_card.star)
                            brain.observed_bonds = {}  # v136: force fresh left-sidebar bond read before Swap #2!
                            self._unverified_auto_slots.discard(landed_fb)
                            if stars_post_fb:
                                obs.board_stars = stars_post_fb
                            obs.board_stars[landed_fb] = max(fb_card.star, obs.board_stars.get(landed_fb, fb_card.star))
                            occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                            self._round_touched_slots.add(landed_fb)
                            self._round_swaps_done += 1
                            brain.stats["worker_swaps"] += 1
                            self._log_event(
                                game_id, "worker_swap", round=brain.round_no, sold=None,
                                recalled_slot=(old_slot if recalled_old_fb else None),
                                deployed=fb_card.name, star=fb_card.star, slot=landed_fb,
                            )
                        else:
                            hand_cards = hand_fb
                    if not direct_ok:
                        self._log_event(
                            game_id, "worker_swap_recall_bounced", round=brain.round_no, slot=old_slot, target=new_card.name
                        )
                        brain.sync_hand(hand_cards)
                    continue

                brain.record_recall(old_slot)
                brain.observed_bonds = {}  # v136: force fresh left-sidebar bond read before Swap #2 (fixes d17e13 5->4->3!)
                self._slot_soul_bounces.pop(old_slot, None)
                _uc_sw = getattr(self, "_unstrippable_probe_cache", None)
                if _uc_sw is not None:
                    _uc_sw.pop(old_slot, None)
                if should_sell_old and old_unit is not None:
                    brain.record_sell(old_unit.romaji, star=old_unit.star)
                occupied.discard(old_slot)
                obs.board_stars = stars_after_rec
                obs.board_stars.pop(old_slot, None)
                self._round_board_pop_full = False

                target_slot = preferred_slot_for_unit(new_card.name, brain.playbook, occupied) or old_slot
                matching = [c for c in hand_cards if c.kind == "shikigami" and c.name == new_card.name]
                if not matching:
                    brain.sync_hand(hand_cards)
                    break
                fresh_card = max(matching, key=lambda c: c.star)
                before_cnt = len(matching)
                stars_before_sw2 = dict(obs.board_stars)
                # v148a: Use OAS-proven slower drag (0.22s hold + 0.46s drag) instead of fast 0.34s that dropped
                # units onto adjacent slots (fixing abc707 slot 8->12, 52252e slot 6, 0dcba4 slot 4/5/6)!
                self.device.press_and_drag(fresh_card.xy, SET_POSITIONS[target_slot], hold_s=0.22, drag_s=0.46, after_s=0.20)
                rgb_after = self.device.screenshot()
                hand_after = self.vision.scan_hand(rgb_after, scan_badges=True)
                after_cnt = sum(1 for c in hand_after if c.kind == "shikigami" and c.name == fresh_card.name)
                deployed_slot = target_slot
                if after_cnt >= before_cnt and target_slot != old_slot:
                    matching2 = [c for c in hand_after if c.kind == "shikigami" and c.name == fresh_card.name]
                    if matching2:
                        fresh2 = max(matching2, key=lambda c: c.star)
                        self.device.press_and_drag(fresh2.xy, SET_POSITIONS[old_slot], hold_s=0.22, drag_s=0.46, after_s=0.20)
                        rgb_after = self.device.screenshot()
                        hand_after = self.vision.scan_hand(rgb_after, scan_badges=True)
                        after_cnt = sum(1 for c in hand_after if c.kind == "shikigami" and c.name == fresh_card.name)
                        deployed_slot = old_slot
                hand_cards = hand_after
                brain.sync_hand(hand_cards)
                if after_cnt < before_cnt:
                    # v148a: Verify ACTUAL landed board slot via read_board_stars so brain.board never drifts!
                    stars_post_sw2 = self.vision.read_board_stars(rgb_after)
                    landed_sw2, merged_sw2 = self._resolve_landed_slot(
                        stars_before_sw2, stars_post_sw2, deployed_slot, fresh_card.name or "", brain
                    )
                    if landed_sw2 is None and stars_post_sw2:
                        time.sleep(0.16)
                        rgb_after = self.device.screenshot()
                        stars_post_sw2 = self.vision.read_board_stars(rgb_after)
                        landed_sw2, merged_sw2 = self._resolve_landed_slot(
                            stars_before_sw2, stars_post_sw2, deployed_slot, fresh_card.name or "", brain
                        )
                    if merged_sw2 and landed_sw2 is not None and landed_sw2 in brain.board:
                        brain.board[landed_sw2].star = max(brain.board[landed_sw2].star, stars_post_sw2.get(landed_sw2, fresh_card.star))
                        actual_sw_slot = landed_sw2
                    else:
                        actual_sw_slot = landed_sw2 if landed_sw2 is not None else deployed_slot
                        if actual_sw_slot != deployed_slot:
                            self._log_event(
                                game_id, "worker_swap_slot_snapped", round=brain.round_no,
                                unit=fresh_card.name, target=deployed_slot, actual=actual_sw_slot,
                            )
                        brain.record_deploy(fresh_card.name, actual_sw_slot, is_worker=False, star=fresh_card.star)
                    self._unverified_auto_slots.discard(actual_sw_slot)
                    if stars_post_sw2:
                        obs.board_stars = stars_post_sw2
                    obs.board_stars[actual_sw_slot] = max(fresh_card.star, obs.board_stars.get(actual_sw_slot, fresh_card.star))
                    occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                    self._round_touched_slots.add(actual_sw_slot)
                    self._round_swaps_done += 1
                    brain.stats["worker_swaps"] += 1
                    self._log_event(
                        game_id,
                        "worker_swap",
                        round=brain.round_no,
                        sold=(old_unit.romaji if (should_sell_old and old_unit) else None),
                        recalled_slot=old_slot,
                        deployed=fresh_card.name,
                        star=fresh_card.star,
                        slot=actual_sw_slot,
                    )

            # 2c-row. Verified Front/Back Row Repositioning (Step C only, MAX 2 moves per prep round):
            # Fixes front/back inversions left by atomic 1-drag worker swaps or game auto-deploys (e.g., 雪御前/封阳君/
            # 蝉冰雪女/鲸汐千姬/雪童子 stranded on odd front-row slots, or 梦山白藏主/雪女/花鸟卷 stranded on even back-row slots!).
            if not pre_shop and not is_boss_tilted and self._round_repos_done < 2 and len(obs.board_stars) >= 2:
                rgb_rp0 = self.device.screenshot()
                _, mode_rp, rem_rp = self.vision.read_round_mode_time(rgb_rp0)
                if (mode_rp is None or mode_rp == "备") and (rem_rp is None or rem_rp >= 3):
                    stars_live_rp = self.vision.read_board_stars(rgb_rp0)
                    if len(stars_live_rp) >= 2:
                        obs.board_stars = stars_live_rp
                        occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                    # If an auto-deployed unit looks inverted (e.g., 荒川之主/封阳君/雪御前 on odd front slot!),
                    # do 1 quick specifics check (when rem >= 7) to confirm true identity so Step 2c-row moves it!
                    if (rem_rp is None or rem_rp >= 7) and self._unverified_auto_slots:
                        unv_inv = [
                            sl for sl in sorted(self._unverified_auto_slots)
                            if sl in obs.board_stars
                            and sl in brain.board
                            and not brain.board[sl].is_worker
                            and sl not in self._round_verified_slots
                            and brain.expected_row_for_unit(brain.board[sl].romaji)
                            == ("back" if (sl % 2 == 1) else "front")
                        ]
                        if unv_inv:
                            vsl = unv_inv[0]
                            self._round_verified_slots.add(vsl)
                            self._unverified_auto_slots.discard(vsl)
                            vx_r, vy_r = SET_POSITIONS[vsl]
                            self.device.tap(vx_r, max(120, vy_r - 15), after_s=0.26)
                            rgb_vr = self.device.screenshot()
                            if self.vision.is_specifics_open(rgb_vr):
                                u_rom_vr, sp_items_vr = self.vision.read_specifics_souls(rgb_vr)
                                self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                                if u_rom_vr and vsl in brain.board:
                                    brain.board[vsl].romaji = u_rom_vr
                                    brain.board[vsl].is_worker = not brain.is_lineup_unit(u_rom_vr)
                                    brain.board[vsl].souls = [it["name"] for it in sp_items_vr]
                                    brain.slot_souls[vsl] = list(brain.board[vsl].souls)
                                rgb_rp0 = self.device.screenshot()
                    repo_moves = brain.plan_row_reposition(
                        observed_stars=obs.board_stars,
                        unverified_slots=self._unverified_auto_slots,
                        max_moves=max(0, 2 - self._round_repos_done),
                    )
                    rgb_prev_rp = rgb_rp0
                    for src_sl, dst_sl, is_swap_rp in repo_moves:
                        if self._round_repos_done >= 2:
                            break
                        _, mode_rp2, rem_rp2 = self.vision.read_round_mode_time(rgb_prev_rp)
                        if (mode_rp2 is not None and mode_rp2 != "备") or (rem_rp2 is not None and rem_rp2 < 3):
                            break
                        sx, sy = SET_POSITIONS[src_sl]
                        dx, dy = SET_POSITIONS[dst_sl]
                        src_bu = brain.board.get(src_sl)
                        src_rom = src_bu.romaji if src_bu else None
                        self.device.press_and_drag(
                            (sx, max(120, sy - 16)), (dx, dy), hold_s=0.22, drag_s=0.44, after_s=0.20
                        )
                        rgb_after_rp = self.device.screenshot()
                        stars_after_rp = self.vision.read_board_stars(rgb_after_rp)
                        if not is_swap_rp:
                            moved_ok = (dst_sl in stars_after_rp) and (src_sl not in stars_after_rp)
                        else:
                            h_rp, w_rp = rgb_prev_rp.shape[:2]
                            def _patch_diff(px: int, py: int) -> float:
                                x0, x1 = max(0, px - 26), min(w_rp, px + 26)
                                y0, y1 = max(0, py - 46), min(h_rp, py + 6)
                                if x1 <= x0 or y1 <= y0:
                                    return 0.0
                                return float(np.mean(np.abs(
                                    rgb_after_rp[y0:y1, x0:x1].astype(np.float32)
                                    - rgb_prev_rp[y0:y1, x0:x1].astype(np.float32)
                                )))
                            moved_ok = (
                                (src_sl in stars_after_rp)
                                and (dst_sl in stars_after_rp)
                                and max(_patch_diff(sx, sy), _patch_diff(dx, dy)) >= 8.0
                            )
                        rgb_prev_rp = rgb_after_rp
                        if moved_ok:
                            brain.apply_row_reposition(src_sl, dst_sl, is_swap_rp)
                            if len(stars_after_rp) >= 2:
                                obs.board_stars = stars_after_rp
                            elif not is_swap_rp:
                                st_mv = obs.board_stars.pop(src_sl, src_bu.star if src_bu else 1)
                                obs.board_stars[dst_sl] = st_mv
                            occupied = set(obs.board_stars.keys()) | set(brain.board.keys())
                            self._round_touched_slots.add(src_sl)
                            self._round_touched_slots.add(dst_sl)
                            for _s_set in (self._round_verified_slots, self._round_stripped_slots, self._round_full_equip_slots):
                                has_s, has_d = (src_sl in _s_set), (dst_sl in _s_set)
                                _s_set.discard(src_sl)
                                _s_set.discard(dst_sl)
                                if has_s:
                                    _s_set.add(dst_sl)
                                if is_swap_rp and has_d:
                                    _s_set.add(src_sl)
                            b_s = self._slot_soul_bounces.pop(src_sl, 0)
                            b_d = self._slot_soul_bounces.pop(dst_sl, 0)
                            if b_s:
                                self._slot_soul_bounces[dst_sl] = b_s
                            if is_swap_rp and b_d:
                                self._slot_soul_bounces[src_sl] = b_d
                            _uc_rp = getattr(self, "_unstrippable_probe_cache", None)
                            if _uc_rp is not None:
                                _uc_rp.pop(src_sl, None)
                                _uc_rp.pop(dst_sl, None)
                            self._round_repos_done += 1
                            self._log_event(
                                game_id,
                                "row_repositioned",
                                round=brain.round_no,
                                unit=src_rom,
                                src=src_sl,
                                dst=dst_sl,
                                is_swap=is_swap_rp,
                            )
                        else:
                            self._log_event(
                                game_id,
                                "row_reposition_bounced",
                                round=brain.round_no,
                                unit=src_rom,
                                src=src_sl,
                                dst=dst_sl,
                                is_swap=is_swap_rp,
                            )
                            break

            # 2c-dup. v146 Smart 黄金复制术 / 白银复制术 Usage (Step C only, flat board, verified identity!):
            # Runs right after deploy/swap and BEFORE soul strip/equip so a newly merged 2* 5-cost or 3* carry
            # IMMEDIATELY receives top BiS soul priority on the exact same turn!
            if not pre_shop and not is_boss_tilted and any(c.kind == "duplicator" for c in hand_cards):
                dup_bounced_slots: set[int] = set()
                for _dup_try in range(2):
                    rgb_dp0 = self.device.screenshot()
                    _, mode_dp, rem_dp = self.vision.read_round_mode_time(rgb_dp0)
                    if (mode_dp is not None and mode_dp != "备") or (rem_dp is not None and rem_dp < 3):
                        break
                    dup_plan = brain.plan_duplicator_use(
                        hand_cards,
                        observed_stars=obs.board_stars,
                        unverified_slots=self._unverified_auto_slots,
                        excluded_slots=dup_bounced_slots,
                    )
                    if dup_plan is None:
                        break
                    dup_card, dup_slot, dup_rom, dup_reason = dup_plan
                    dx_u, dy_u = SET_POSITIONS[dup_slot]
                    # Pre-use ground-truth identity verify: NEVER risk wasting our one-time 黄金复制术 on a drifted slot!
                    if dup_slot not in self._round_verified_slots and (rem_dp is None or rem_dp >= 5):
                        self._round_verified_slots.add(dup_slot)
                        self._unverified_auto_slots.discard(dup_slot)
                        self.device.tap(dx_u, max(120, dy_u - 15), after_s=0.26)
                        rgb_dv = self.device.screenshot()
                        if self.vision.is_specifics_open(rgb_dv):
                            u_rom_dv, sp_items_dv = self.vision.read_specifics_souls(rgb_dv)
                            self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                            rem_dv = [it["name"] for it in sp_items_dv]
                            brain.slot_souls[dup_slot] = rem_dv
                            if u_rom_dv and dup_slot in brain.board:
                                brain.board[dup_slot].romaji = u_rom_dv
                                brain.board[dup_slot].is_worker = not brain.is_lineup_unit(u_rom_dv)
                                brain.board[dup_slot].souls = list(rem_dv)
                                if u_rom_dv != dup_rom:
                                    self._log_event(
                                        game_id, "duplicator_target_reverified", round=brain.round_no,
                                        slot=dup_slot, expected=dup_rom, actual=u_rom_dv,
                                    )
                                    continue
                    dup_before_cnt = sum(1 for c in hand_cards if c.kind == "duplicator" and c.name == dup_card.name)
                    drop_dup_xy = (dx_u, dy_u - 5 if dup_slot % 2 == 1 else dy_u)
                    self.device.press_and_drag(dup_card.xy, drop_dup_xy, hold_s=0.22, drag_s=0.46, after_s=0.38)
                    rgb_dp_after = self.device.screenshot()
                    if self.vision.is_specifics_open(rgb_dp_after):
                        self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                        rgb_dp_after = self.device.screenshot()
                    hand_dp_after = self.vision.scan_hand(rgb_dp_after, scan_badges=True)
                    dup_after_cnt = sum(1 for c in hand_dp_after if c.kind == "duplicator" and c.name == dup_card.name)
                    stars_dp_after = self.vision.read_board_stars(rgb_dp_after)
                    if stars_dp_after:
                        obs.board_stars = stars_dp_after
                    if dup_after_cnt < dup_before_cnt:
                        hand_cards = hand_dp_after
                        brain.record_buy(dup_rom)
                        brain.sync_hand(hand_cards)
                        if stars_dp_after:
                            brain.sync_board_stars(stars_dp_after)
                        self._round_touched_slots.add(dup_slot)
                        self._log_event(
                            game_id,
                            "duplicator_used",
                            round=brain.round_no,
                            item=dup_card.name,
                            target=dup_rom,
                            slot=dup_slot,
                            reason=dup_reason,
                            new_star=obs.board_stars.get(dup_slot),
                        )
                    else:
                        dup_bounced_slots.add(dup_slot)
                        hand_cards = hand_dp_after
                        brain.sync_hand(hand_cards)
                        self._log_event(
                            game_id,
                            "duplicator_bounced",
                            round=brain.round_no,
                            item=dup_card.name,
                            target=dup_rom,
                            slot=dup_slot,
                        )
                        break

            # 2d. Prep-phase Soul Strip ('➖' unequip, Step C only): reclaim souls off 1-cost/worker/P2 fillers
            #     (and mismatched attack souls off 2-cost P1 tanks like 狂骨 on 雪女!) so Step 3 transfers them
            #     onto 4/5-cost carries & 3* cores (equip works even after combat starts, so strip_min_rem=3!).
            strip_max_hand = 7
            strip_min_rem = 3
            strip_cap = 2
            # v132: If worker_swap just recalled a unit filling bench to 8/8 and a soul strip is pending
            # (e.g. 242fa7 kaku 2* holding 2 attack souls while 2* suzuka_gozen & ootakemaru stand naked!),
            # sell 1 expendable off-lineup junk card first so soul_strip immediately unlocks!
            if (
                not pre_shop
                and not is_boss_tilted
                and len(hand_cards) >= 8
                and brain.plan_soul_strips(observed_stars=obs.board_stars)
            ):
                junk_st = [
                    c for c in brain.plan_bench_sells(hand_cards, urgent=True)
                    if c.kind == "shikigami" and c.name and not brain.is_lineup_unit(c.name)
                ]
                if junk_st:
                    sold_ok, hand_after_st, rgb_st = self._safe_sell_hand_card(game_id, brain, junk_st[0])
                    if sold_ok:
                        brain.record_sell(junk_st[0].name, star=junk_st[0].star)
                        brain.stats["sells"] += 1
                        self._log_event(game_id, "sell", round=brain.round_no, unit=junk_st[0].name)
                    if rgb_st is not None:
                        hand_cards = hand_after_st
                        brain.sync_hand(hand_cards)
            if not pre_shop and not is_boss_tilted and len(hand_cards) <= strip_max_hand:
                def _is_cached_unstrippable_ghost(sl_chk: int) -> bool:
                    # v180e (fixes 39239c R17-R26 opening specifics on omoikane@3 ['冥府纹章', '__full_0__'] 7 rounds in a row!):
                    # If we ALREADY verified slot `sl_chk` on the same unit recently and found ZERO strippable souls,
                    # skip re-opening it just because a '__full_*' placeholder was re-added by icon count OCR!
                    _uc_g = getattr(self, "_unstrippable_probe_cache", None)
                    cached = _uc_g.get(sl_chk) if _uc_g is not None else None
                    if not cached:
                        return False
                    c_rom, c_rnd = cached
                    bu_chk = brain.board.get(sl_chk)
                    if bu_chk is None or bu_chk.romaji != c_rom or brain.round_no >= c_rnd + 5:
                        return False
                    raw_chk = [
                        s for s in brain.slot_souls.get(sl_chk, bu_chk.souls)
                        if "纹章" not in s and "朱印" not in s
                    ]
                    return bool(raw_chk) and all(s.startswith("__full_") for s in raw_chk)

                strip_slots = [
                    sl for sl in brain.plan_soul_strips(observed_stars=obs.board_stars)
                    if sl not in self._round_stripped_slots and not _is_cached_unstrippable_ghost(sl)
                ]
                # v170c (fixes 515042 R34 holding 冥府纹章 at 8 冥府 while non-primary 青行灯 was 2/2 full!):
                # When hand holds a primary emblem that activates a >=6-piece (or prismatic 8/9!) primary tier,
                # and ZERO non-primary board units have an open soul slot, strip 1 non-emblem soul off the
                # lowest-priority non-primary unit (prefer support/tank over main_dps!) so the emblem equips immediately!
                prismatic_emblem_room_slot: Optional[int] = None
                pb_prim = brain.playbook.primary_bond
                pb_tiers_em = BOND_TIERS.get(pb_prim, (2, 4, 6))
                cur_prim_em = brain.active_bond_counts().get(pb_prim, 0)
                has_tier_prim_emblem = any(
                    c.kind == "emblem"
                    and extract_bond_from_badge(c.name) == pb_prim
                    and (cur_prim_em + 1) in pb_tiers_em
                    and (cur_prim_em + 1) >= 6
                    for c in hand_cards
                )
                if has_tier_prim_emblem and brain.board:
                    non_prim_board = [
                        (sl_np, bu_np)
                        for sl_np, bu_np in brain.board.items()
                        if UNIT_BY_ROMAJI.get(bu_np.romaji) is not None
                        and pb_prim not in UNIT_BY_ROMAJI[bu_np.romaji].bonds
                        and not any(
                            extract_bond_from_badge(it_s) == pb_prim
                            for it_s in brain.slot_souls.get(sl_np, bu_np.souls)
                            if ("纹章" in it_s or "朱印" in it_s)
                        )
                    ]
                    has_open_np = any(
                        len(brain.slot_souls.get(sl_np, bu_np.souls)) < 2
                        for sl_np, bu_np in non_prim_board
                    )
                    if non_prim_board and not has_open_np:
                        full_np_cands = [
                            (sl_np, bu_np)
                            for sl_np, bu_np in non_prim_board
                            if sl_np not in self._round_stripped_slots
                        ]
                        if full_np_cands:
                            full_np_cands.sort(
                                key=lambda pair: (
                                    1 if UNIT_BY_ROMAJI[pair[1].romaji].role == "main_dps" else 0,
                                    UNIT_BY_ROMAJI[pair[1].romaji].cost,
                                    pair[1].star,
                                )
                            )
                            prismatic_emblem_room_slot = full_np_cands[0][0]
                            if prismatic_emblem_room_slot not in strip_slots:
                                strip_slots.insert(0, prismatic_emblem_room_slot)
                # v164b: Cap upgrade-transfer strips to the exact free soul slots on needy carries
                # (fixes 09dbd6 R25 stripping 4 souls off BOTH 3* 白狼 & 2* 山风 for ONE 2-slot 寻森小鹿男!).
                needy_free_budget = sum(
                    max(0, 2 - len(brain.slot_souls.get(nsl, brain.board[nsl].souls)))
                    for nsl in brain._needy_soul_slots()
                    if nsl in brain.board
                )
                transfer_souls_stripped = 0
                # Also probe at most 1 untracked 2*/3* board slot (e.g. 2* 妖刀姬 on slot 10 after swap drift)
                # so brain.board learns its true identity & 0/2 soul count (protected carries are NEVER stripped!).
                if brain.round_no >= 12 and obs.board_stars and len(strip_slots) < strip_cap:
                    untracked_high = sorted(
                        (
                            sl
                            for sl, st in obs.board_stars.items()
                            if st >= 2 and sl not in brain.board and sl not in self._round_stripped_slots
                        ),
                        key=lambda s: (-obs.board_stars[s], 0 if s % 2 == 0 else 1, -s),
                    )
                    if untracked_high:
                        strip_slots.append(untracked_high[0])
                for sl in strip_slots[:strip_cap]:
                    _, mode_st, rem_st = self.vision.read_round_mode_time(self.device.screenshot())
                    if mode_st is not None and mode_st != "备":
                        break
                    if rem_st is not None and rem_st < strip_min_rem:
                        break
                    self._round_stripped_slots.add(sl)
                    sx_u, sy_u = SET_POSITIONS[sl]
                    # Tap unit torso first (more reliable than feet); fallback once to feet if panel didn't open
                    self.device.tap(sx_u, max(120, sy_u - 15), after_s=0.30)
                    rgb_sp = self.device.screenshot()
                    if not self.vision.is_specifics_open(rgb_sp):
                        self.device.tap(sx_u, sy_u, after_s=0.30)
                        rgb_sp = self.device.screenshot()
                    if not self.vision.is_specifics_open(rgb_sp):
                        continue
                    if self.debug_shots and not self._saved_specifics_shot:
                        self._saved_specifics_shot = True
                        self.device.save_screenshot(SHOTS_DIR / f"{game_id}_specifics_r{brain.round_no}_s{sl}.png", rgb_sp)
                    unit_rom_sp, sp_items = self.vision.read_specifics_souls(rgb_sp)
                    sp_readonly = bool(getattr(self.vision, "last_specifics_readonly", False))
                    # Visually ground-truth sync: if specifics reveals a real unit on a tracked OR untracked slot,
                    # update/register brain.board so carries aren't stripped AND off-comp workers get swapped out!
                    if unit_rom_sp:
                        self._unverified_auto_slots.discard(sl)
                        if sl in brain.board:
                            if brain.board[sl].romaji != unit_rom_sp:
                                brain.board[sl].romaji = unit_rom_sp
                                brain.board[sl].is_worker = not brain.is_lineup_unit(unit_rom_sp)
                        else:
                            u_sp = UNIT_BY_ROMAJI.get(unit_rom_sp)
                            allow_dup_sp = not (u_sp is not None and u_sp.cost >= 4 and brain.copies_owned(unit_rom_sp) <= 3)
                            brain.record_deploy(
                                unit_rom_sp,
                                sl,
                                is_worker=not brain.is_lineup_unit(unit_rom_sp),
                                star=obs.board_stars.get(sl, 1),
                                allow_duplicate=allow_dup_sp,
                            )
                    sp_u = UNIT_BY_ROMAJI.get(unit_rom_sp) if unit_rom_sp else None
                    sp_plan = brain.playbook.unit_map.get(unit_rom_sp) if unit_rom_sp else None
                    sp_star = brain.board[sl].star if sl in brain.board else obs.board_stars.get(sl, 1)
                    # v132: Only protect cost>=3 P1 carries or 3* cost>=2 chase carries here!
                    # Allows 1-cost (hakurou) & <=2* 2-cost chase_3star donors (hangan in a9f2a1!) to strip
                    # souls directly onto naked 4/5-cost P1 carries (enma/hiromori_shikaotoko) via should_strip_soul_from!
                    is_protected_carry = bool(
                        sp_plan is not None
                        and (
                            (sp_u is not None and sp_u.cost >= 3 and sp_plan.priority == 1)
                            or (sp_plan.chase_3star and sp_u is not None and sp_u.cost >= 2 and sp_star >= 3)
                        )
                    )
                    self._log_event(
                        game_id, "specifics_opened", round=brain.round_no, slot=sl,
                        unit=(unit_rom_sp or (brain.board[sl].romaji if sl in brain.board else None)),
                        items=[{"kind": it["kind"], "name": it["name"], "minus_xy": list(it["minus_xy"])} for it in sp_items],
                    )
                    # Only strip non-emblem souls off verified low-value donors — OR strip ONLY mismatched attack souls
                    # (破势/狂骨/伤魂鸟/网切) off ANY tank/support (including 4-cost P1 青行灯/蝉冰雪女, fixes fc5b78!).
                    all_souls_sp = [it for it in sp_items if it["kind"] == "soul"]
                    sp_pref = sp_plan.preferred_souls if sp_plan else (sp_u.preferred_souls if sp_u else ())
                    is_support_or_tank_sp = bool(
                        sp_u is not None and sp_u.role in ("front_tank", "fire_support", "shield_support")
                    )
                    is_main_dps_sp = bool(sp_u is not None and sp_u.role == "main_dps")
                    mismatched_atk_sp = [
                        it for it in all_souls_sp
                        if SOUL_BY_ROMAJI.get(it["name"]) is not None
                        and SOUL_BY_ROMAJI[it["name"]].category == "attack"
                        and it["name"] not in sp_pref
                    ]
                    hard_ban_dps_sp = frozenset({
                        "bangjing", "niepanzhihuo", "beifu", "dizangxiang",
                        "jingji", "qingnvfang", "diaopinghuo", "mumei", "wangliangzhixia", "huoling", "zhaocaimao",
                    })
                    mismatched_def_sp = [
                        it for it in all_souls_sp
                        if (it["name"] in hard_ban_dps_sp or it["name"] == "zheng")
                        and it["name"] not in sp_pref
                    ]
                    if is_protected_carry:
                        if is_support_or_tank_sp:
                            strip_targets = mismatched_atk_sp
                        elif is_main_dps_sp:
                            # v154c: Also allow <=2* 3-cost non-chase DPS (e.g. 本真三尾狐 -> naked 5g 葛叶!)
                            # to pass through to brain.should_strip_soul_from()'s strict +2-cost gate!
                            if sp_u is not None and sp_u.cost == 3 and sp_star <= 2 and (sp_plan is None or not sp_plan.chase_3star):
                                strip_targets = all_souls_sp
                            else:
                                strip_targets = mismatched_def_sp
                        else:
                            strip_targets = []
                    else:
                        is_p1_cost2_tank = bool(
                            sp_plan is not None
                            and sp_plan.priority == 1
                            and sp_u is not None
                            and sp_u.cost == 2
                            and is_support_or_tank_sp
                        )
                        if is_p1_cost2_tank:
                            strip_targets = mismatched_atk_sp if mismatched_atk_sp else all_souls_sp
                        else:
                            strip_targets = all_souls_sp
                    # v118/v161 Zero-ping-pong filter: ONLY unequip a soul if a strictly higher-value receiver exists,
                    # AND allow moving primary emblems off temporary workers onto permanent lineup holders (or stripping
                    # off-lineup junk emblems off main_dps carries)!
                    emblem_strip_targets = [
                        it for it in sp_items
                        if it["kind"] == "emblem"
                        and brain.should_strip_emblem_from(sl, it["name"], observed_stars=obs.board_stars)
                    ]
                    strip_targets = [
                        it for it in strip_targets
                        if brain.should_strip_soul_from(sl, it["name"], observed_stars=obs.board_stars)
                    ] + emblem_strip_targets
                    # v170c: If this slot was opened specifically to make room for a 6/8/9-tier primary emblem,
                    # strip exactly 1 non-emblem soul (lowest-tier soul first) even on a 2* 4g support like 青行灯!
                    if (
                        prismatic_emblem_room_slot is not None
                        and sl == prismatic_emblem_room_slot
                        and not strip_targets
                        and all_souls_sp
                    ):
                        lowest_soul_sp = min(
                            all_souls_sp,
                            key=lambda it: (SOUL_BY_ROMAJI[it["name"]].tier_score if it["name"] in SOUL_BY_ROMAJI else 50.0),
                        )
                        strip_targets = [lowest_soul_sp]
                    stripped_any = False
                    for it in reversed(strip_targets):
                        is_emblem_it = it.get("kind") == "emblem"
                        is_emblem_room_it = (prismatic_emblem_room_slot is not None and sl == prismatic_emblem_room_slot)
                        is_mismatch_it = (it in mismatched_atk_sp) or (it in mismatched_def_sp)
                        if (
                            not is_emblem_it
                            and not is_emblem_room_it
                            and not is_mismatch_it
                            and needy_free_budget > 0
                            and transfer_souls_stripped >= needy_free_budget
                        ):
                            continue
                        mx, my = it["minus_xy"]
                        self.device.tap(mx, my, after_s=0.28)
                        rgb_sp2 = self.device.screenshot()
                        _, sp_after = self.vision.read_specifics_souls(rgb_sp2)
                        if len(sp_after) < len(sp_items):
                            stripped_any = True
                            if not is_emblem_it and not is_mismatch_it:
                                transfer_souls_stripped += 1
                            sp_items = sp_after
                            self._log_event(
                                game_id, "soul_stripped", round=brain.round_no, slot=sl,
                                unit=(unit_rom_sp or (brain.board[sl].romaji if sl in brain.board else None)),
                                soul=it["name"], minus_xy=[mx, my],
                            )
                    self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.16)
                    # Always sync slot soul ledger with visually verified prep specifics panel (clears stale '__full_' ghosts!),
                    # EXCEPT when combat started mid-inspection ('仅可查看') -> NEVER wipe real tracked souls to []!
                    if not sp_readonly:
                        rem_names = [it["name"] for it in sp_items]
                        brain.slot_souls[sl] = rem_names
                        if sl in brain.board:
                            brain.board[sl].souls = list(rem_names)
                        if len(rem_names) < 2:
                            self._round_full_equip_slots.discard(sl)
                            self._slot_soul_bounces.pop(sl, None)
                        if not hasattr(self, "_unstrippable_probe_cache"):
                            self._unstrippable_probe_cache = {}
                        if not stripped_any and not strip_targets:
                            rom_cache = unit_rom_sp or (brain.board[sl].romaji if sl in brain.board else "")
                            if rom_cache:
                                self._unstrippable_probe_cache[sl] = (rom_cache, brain.round_no)
                        else:
                            self._unstrippable_probe_cache.pop(sl, None)
                    if stripped_any:
                        # NEVER re-equip a soul back onto the exact low-cost donor we just stripped on the same turn!
                        self._round_stripped_donors.add(sl)

            # 3. VERIFIED Equip ALL souls, emblems & protect cards!
            # v127/v147b: In Step A / mid_shop_recovery (pre_shop=True), NEVER burn 5-15s equipping souls before Step B
            # opens (fixes R18 Hyakki -> R19 11-28s delays in 33a439/6101f8/e744fc/f37a2d!). Only allow 1 quick equip
            # in pre_shop if bench is truly 8/8 full with ZERO sellable junk AND not critical-HP/big-bank fast-track!
            has_quick_sells = bool(pre_shop and brain.plan_bench_sells(hand_cards, urgent=True))
            shiki_cnt_s3 = sum(1 for c in hand_cards if c.kind == "shikigami")
            has_unequipped_items_pre = any(c.kind in ("soul", "emblem") for c in hand_cards)
            hyakki_bench_clog = bool(pre_shop and len(hand_cards) >= 8 and has_unequipped_items_pre)
            fast_track_shop = bool(
                pre_shop
                and not mid_shop_recovery
                and not hyakki_bench_clog
                and brain.round_no >= 12
                and shiki_cnt_s3 < 8
                and (brain.gold >= 30 or (brain.hp <= 20 and brain.gold >= 16))
            )
            run_step3 = (not pre_shop) or hyakki_bench_clog or (len(hand_cards) >= 8 and not has_quick_sells and not fast_track_shop)
            rgb_after = rgb
            if run_step3:
                rgb_pre_eq = self.device.screenshot()
                rgb_after = rgb_pre_eq
                hand_cards = self.vision.scan_hand(rgb_pre_eq, scan_badges=True)
                brain.sync_hand(hand_cards)
                if not obs.board_stars:
                    obs.board_stars = self.vision.read_board_stars(rgb_pre_eq)
                if not is_boss_tilted:
                    self._sync_visual_full_equip_slots(brain, rgb_pre_eq, obs.board_stars)

            max_eq_ops = 0 if not run_step3 else ((3 if hyakki_bench_clog else 1) if pre_shop else 16)
            boss_bounces = 0
            total_step3_bounces = 0
            for eq_idx in range(max_eq_ops):
                if pre_shop and len(hand_cards) <= 6:
                    break
                has_primary_emblem_now = any(
                    c.kind == "emblem" and extract_bond_from_badge(c.name) == brain.playbook.primary_bond
                    for c in hand_cards
                )
                if pre_shop:
                    _, mode_eq, rem_eq = self.vision.read_round_mode_time(rgb_pre_eq if eq_idx == 0 else rgb_after)
                    if mode_eq is not None and mode_eq != "备":
                        break
                    # v134 Post-Hyakki bench clear: when hand >= 8 with unequipped souls/emblems (e.g. R19 after
                    # R18 Hyakki!), allow equipping down to rem=10 (max 3 items) so hand drops cleanly below 8
                    # WITHOUT triggering false Step-4 lineup sells!
                    hyakki_overflow_eq = len(hand_cards) >= 8 and any(c.kind in ("soul", "emblem") for c in hand_cards)
                    eq_cutoff = 6 if mid_shop_recovery else (10 if (hyakki_overflow_eq and eq_idx < 3) else 14)
                    if rem_eq is not None and rem_eq <= eq_cutoff:
                        break
                merged_excl = {k: (v | self._round_full_equip_slots) for k, v in self._round_bounced_equips.items()}
                # Exclude known 2/2 full slots (and same-round stripped low-cost donors for souls!)
                for hc in hand_cards:
                    if hc.kind in ("soul", "emblem", "protect"):
                        base_ex = merged_excl.setdefault(hc.name, set(self._round_full_equip_slots))
                        if hc.kind == "soul" and self._round_stripped_donors:
                            base_ex.update(self._round_stripped_donors)
                equips = brain.plan_soul_equips(
                    hand_cards, observed_stars=obs.board_stars, excluded_slots=merged_excl
                )
                if not equips and not pre_shop and self._round_stripped_donors:
                    # v164c: If every higher-priority needy carry is now 2/2 full (or bounced once like 09dbd6 R25
                    # slot 10 小鹿男!), let surplus stripped attack souls return to 3* 白狼 / 2* 山风 instead of
                    # rotting unused in hand!
                    fallback_excl = {k: (v | self._round_full_equip_slots) for k, v in self._round_bounced_equips.items()}
                    equips = brain.plan_soul_equips(
                        hand_cards, observed_stars=obs.board_stars, excluded_slots=fallback_excl
                    )
                if pre_shop:
                    equips = [(c, s) for c, s in equips if c.kind != "protect"]
                if not equips:
                    break
                card, slot = equips[0]
                canon_key = (
                    (extract_bond_from_badge(card.name) or card.name)
                    if card.kind == "emblem"
                    else card.name
                )
                # v144.1/v182c: Cap per-soul bounces to 2 (3 per round / 4 per match for emblems — fixes 51ce03 易形纹章
                # burning 4 bounces across R19-R20!) & total Step 3 bounces to 3.
                max_bounces = 3 if card.kind == "emblem" else (1 if card.kind == "protect" else 2)
                emb_m_bnc = getattr(self, "_match_emblem_bounces", None)
                if card.kind == "emblem" and emb_m_bnc is not None and emb_m_bnc.get(canon_key, 0) >= 4:
                    continue
                if len(self._round_bounced_equips.get(card.name, set())) >= max_bounces:
                    self._round_bounced_equips.setdefault(card.name, set()).update(
                        set(obs.board_stars.keys()) | set(brain.board.keys())
                    )
                    continue
                before_cnt = sum(
                    1
                    for c in hand_cards
                    if c.kind == card.kind
                    and (((extract_bond_from_badge(c.name) or c.name) if c.kind == "emblem" else c.name) == canon_key)
                )
                # Apply verified OAS SOUL_ODD_SET_Y_OFFSET (-5px for front-row odd slots) + OAS-grade 0.44s drag
                # Settled after_s=0.28s prevents false bounces AND lets hand finish re-centering before Step 4!
                tx, ty = SET_POSITIONS[slot]
                # PRE-EQUIP IDENTITY VERIFY:
                # 1) Attack souls on unverified/untracked slots -> supports/tanks NEVER receive 破势/狂骨!
                # 2) v144c: Defense/tank/fire souls on unverified back-row even slots -> drifted main_dps
                #    carries (e.g. 妖刀姬 on slot 6 mis-tracked as 姑获鸟 in 4fd9ae!) NEVER receive 蚌精/被服!
                sdef_eq = SOUL_BY_ROMAJI.get(card.name) if card.kind == "soul" else None
                need_atk_verify = bool(
                    sdef_eq is not None
                    and sdef_eq.category == "attack"
                    and (slot in self._unverified_auto_slots or slot not in brain.board)
                )
                need_def_backrow_verify = bool(
                    sdef_eq is not None
                    and sdef_eq.category != "attack"
                    and (slot % 2 == 0)
                    and (slot in self._unverified_auto_slots or slot not in brain.board or brain.round_no >= 14)
                )
                if (
                    (need_atk_verify or need_def_backrow_verify)
                    and allow_deploy
                    and not is_boss_tilted
                    and slot not in self._round_verified_slots
                ):
                    _, mode_ev, rem_ev = self.vision.read_round_mode_time(self.device.screenshot())
                    if (mode_ev is None or mode_ev == "备") and (rem_ev is None or rem_ev >= 4):
                        self._round_verified_slots.add(slot)
                        self._unverified_auto_slots.discard(slot)
                        self.device.tap(tx, max(120, ty - 15), after_s=0.26)
                        rgb_ev = self.device.screenshot()
                        rgb_after = rgb_ev
                        if self.vision.is_specifics_open(rgb_ev):
                            u_rom_ev, sp_items_ev = self.vision.read_specifics_souls(rgb_ev)
                            self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                            rem_ev_names = [it["name"] for it in sp_items_ev]
                            brain.slot_souls[slot] = rem_ev_names
                            prev_ev = brain.board[slot].romaji if slot in brain.board else None
                            if u_rom_ev:
                                if slot in brain.board:
                                    brain.board[slot].romaji = u_rom_ev
                                    brain.board[slot].is_worker = not brain.is_lineup_unit(u_rom_ev)
                                    brain.board[slot].souls = list(rem_ev_names)
                                else:
                                    u_ev_d = UNIT_BY_ROMAJI.get(u_rom_ev)
                                    # v168b (fixes 3e5523 R26 double-破势 on 白藏主!): If another slot holding u_rom_ev
                                    # is ALSO visibly present in obs.board_stars or already verified this round, it is a
                                    # REAL duplicate on board — NEVER erase it back into an untracked phantom!
                                    other_live_ev = any(
                                        sl_o != slot
                                        and bu_o.romaji == u_rom_ev
                                        and (sl_o in obs.board_stars or sl_o in self._round_verified_slots)
                                        for sl_o, bu_o in brain.board.items()
                                    )
                                    allow_dup_ev = other_live_ev or not (
                                        u_ev_d is not None and u_ev_d.cost >= 4 and brain.copies_owned(u_rom_ev) <= 3
                                    )
                                    brain.record_deploy(
                                        u_rom_ev,
                                        slot,
                                        is_worker=not brain.is_lineup_unit(u_rom_ev),
                                        star=obs.board_stars.get(slot, 1),
                                        allow_duplicate=allow_dup_ev,
                                    )
                                    brain.board[slot].souls = list(rem_ev_names)
                                if u_rom_ev != prev_ev:
                                    self._log_event(
                                        game_id, "equip_target_reverified", round=brain.round_no,
                                        slot=slot, stale=prev_ev, actual=u_rom_ev, soul=card.name,
                                    )
                                    continue
                    elif need_atk_verify and slot not in brain.board:
                        self._round_bounced_equips.setdefault(card.name, set()).add(slot)
                        continue
                drop_xy = (tx, ty - 5 if slot % 2 == 1 else ty)
                self.device.press_and_drag(card.xy, drop_xy, hold_s=0.22, drag_s=0.44, after_s=0.28)
                rgb_after = self.device.screenshot()
                # If a Grigri/Discover popup opened mid-drag, handle it cleanly and DO NOT falsely lock slot!
                if self.vision.is_grigri_visible(rgb_after):
                    self._handle_grigri(game_id, brain, rgb_after)
                    rgb_after = self.device.screenshot()
                    hand_cards = self.vision.scan_hand(rgb_after, scan_badges=True)
                    brain.sync_hand(hand_cards)
                    obs.board_stars = self.vision.read_board_stars(rgb_after) or obs.board_stars
                    continue
                if self.vision.is_game_over(rgb_after):
                    break
                # ALWAYS scan_badges=True inside Step 3! Souls like 伤魂鸟/破势/蝠翼/应声虫 rely on badge OCR;
                # passing False after equipping 1 soul previously blinded Step 3 to remaining souls in hand!
                hand_after = self.vision.scan_hand(rgb_after, scan_badges=True)
                after_cnt = sum(
                    1
                    for c in hand_after
                    if c.kind == card.kind
                    and (((extract_bond_from_badge(c.name) or c.name) if c.kind == "emblem" else c.name) == canon_key)
                )
                stars_now = self.vision.read_board_stars(rgb_after)
                slot_confirmed_present = (slot in stars_now) or (slot in obs.board_stars)
                # 守护之印 (hakuzosu_protect) is a NON-CONSUMABLE reusable bench card: dragging it onto a valid
                # occupied ally moves the guard mark while keeping the card in hand (after_cnt == before_cnt)!
                protect_applied = bool(card.kind == "protect" and not is_boss_tilted and slot_confirmed_present)
                if after_cnt < before_cnt or protect_applied:
                    if card.kind == "protect":
                        if slot in brain.board:
                            brain.board[slot].has_protect = True
                        brain.mark_slot_protect_ineligible(slot)
                        brain.protect_equipped_once = True
                    else:
                        brain.record_soul_equipped(slot, card.name, is_emblem=(card.kind == "emblem"))
                        _uc_eq = getattr(self, "_unstrippable_probe_cache", None)
                        if _uc_eq is not None:
                            _uc_eq.pop(slot, None)
                    brain.stats["equips"] += 1
                    self._log_event(
                        game_id, "equip", round=brain.round_no, kind=card.kind, item=card.name, slot=slot
                    )
                else:
                    total_step3_bounces += 1
                    self._round_bounced_equips.setdefault(card.name, set()).add(slot)
                    if card.kind == "emblem":
                        if not hasattr(self, "_match_emblem_bounces"):
                            self._match_emblem_bounces = Counter()
                        self._match_emblem_bounces[canon_key] += 1
                    if card.kind == "soul":
                        # Always skip this slot for the rest of THIS round so remaining souls equip onto other units!
                        self._round_full_equip_slots.add(slot)
                    vis_after_eq = self._sync_visual_full_equip_slots(brain, rgb_after, stars_now or obs.board_stars) if not is_boss_tilted else {}
                    # Persist full/ineligible status whenever unit is confirmed present (either before or after drag)!
                    if slot_confirmed_present:
                        if card.kind == "soul":
                            self._slot_soul_bounces[slot] += 1
                            bu_here = brain.board.get(slot)
                            u_here = UNIT_BY_ROMAJI.get(bu_here.romaji) if bu_here else None
                            real_eq_cnt = sum(1 for s in brain.slot_souls.get(slot, []) if not s.startswith("__full_"))
                            is_high_carry_slot = bool(bu_here and (bu_here.star >= 3 or (u_here and u_here.cost >= 4)))
                            # Never permanently lock a 0-soul 4/5-cost carry after ONE drag slip UNLESS visuals confirm 2/2 full!
                            if (not is_high_carry_slot) or real_eq_cnt >= 1 or vis_after_eq.get(slot, 0) >= 2 or self._slot_soul_bounces[slot] >= 2:
                                brain.mark_slot_equips_full(slot)
                        elif card.kind == "emblem":
                            brain.mark_slot_emblem_ineligible(slot, card.name)
                        elif card.kind == "protect":
                            brain.mark_slot_protect_ineligible(slot)
                            if len(brain.slot_protect_ineligible) >= 2:
                                brain.protect_equipped_once = True
                    elif len(stars_now) >= 2 and slot in brain.board:
                        # Board is flat and visible, yet this tracked slot has no unit -> purge phantom ghost!
                        brain.record_recall(slot)
                    self._log_event(
                        game_id, "equip_bounced", round=brain.round_no, kind=card.kind, item=card.name, slot=slot
                    )
                    if is_boss_tilted:
                        boss_bounces += 1
                        if boss_bounces >= 1:
                            hand_cards = hand_after
                            brain.sync_hand(hand_cards)
                            break
                    if card.kind == "soul" and total_step3_bounces >= 3:
                        hand_cards = hand_after
                        brain.sync_hand(hand_cards)
                        break
                hand_cards = hand_after
                brain.sync_hand(hand_cards)

        # 4. Bench cleanup (4-layer verified upward-arc sell; NEVER drags souls, emblems, or sliding hand cards!)
        # In pre_shop (Step A): cap sells tightly & guard prep timer (rem > 15s, or > 16s at critical HP + bank)
        # so Step A NEVER burns 12-15s selling cards before Step B opens at R19 (fixes ba6fcf 36g & 640c36 41g!).
        failed_sells: Counter[str] = Counter()
        if pre_shop:
            shiki_cnt_pre = sum(1 for c in hand_cards if c.kind == "shikigami")
            if mid_shop_recovery:
                # v166a: Shop explicitly paused at rem>=9s because bench hit 8/8 full (fixes c80d16 75g & 74c554 51g!):
                # MUST actually sell 1-3 junk cards down to rem=5s until bench drops <=6 so rolling immediately resumes!
                max_sell_ops = 3 if len(hand_cards) >= 7 else 0
            elif brain.hp <= 15 and brain.gold >= 25:
                # v138: Critical HP + bank (fixes 0a4165 R23 HP=4 G=49 burning 8s selling 2 cards in Step A!):
                # skip pre-shop sells unless bench is truly 8/8+ full (max 1) so Step B gets full prep timer!
                max_sell_ops = 1 if len(hand_cards) >= 8 else 0
            elif len(hand_cards) >= 9 and shiki_cnt_pre >= 7:
                max_sell_ops = 2
            elif len(hand_cards) >= 8:
                max_sell_ops = 1
            elif len(hand_cards) >= 7 and shiki_cnt_pre >= 7:
                max_sell_ops = 1
            else:
                max_sell_ops = 0
        else:
            max_sell_ops = 10 if len(hand_cards) >= 10 else 6
        pre_sell_rem_cutoff = 5 if mid_shop_recovery else (16 if (brain.hp <= 26 and brain.gold >= 30) else 15)
        for _ in range(max_sell_ops):
            if pre_shop and len(hand_cards) <= 6:
                break
            if pre_shop:
                _, mode_sl, rem_sl = self.vision.read_round_mode_time(self.device.screenshot())
                if (mode_sl is not None and mode_sl != "备") or (rem_sl is not None and rem_sl <= pre_sell_rem_cutoff):
                    break
            sells = [c for c in brain.plan_bench_sells(hand_cards, urgent=len(hand_cards) >= 7) if failed_sells[c.name] < 2]
            if not sells:
                break
            card = sells[0]
            sold_ok, hand_after, rgb = self._safe_sell_hand_card(game_id, brain, card)
            if sold_ok:
                brain.record_sell(card.name, star=card.star)
                brain.stats["sells"] += 1
                self._log_event(game_id, "sell", round=brain.round_no, unit=card.name)
            else:
                failed_sells[card.name] += 1
            if rgb is not None:
                hand_cards = hand_after
                brain.sync_hand(hand_cards)
                g_now = self.vision.read_gold(rgb)
                if g_now is not None and brain.gold <= g_now <= brain.gold + 15:
                    brain.gold = g_now

        # 5. 卡利息卖卡 (Step C only — uses ACTUAL final post-shop gold instead of selling before Step B!)
        for _ in range(0 if pre_shop else 2):
            int_sells = [c for c in brain.plan_interest_sells(hand_cards) if failed_sells[c.name] < 2]
            if not int_sells:
                break
            card = int_sells[0]
            sold_ok, hand_after, rgb = self._safe_sell_hand_card(game_id, brain, card)
            if sold_ok:
                brain.record_sell(card.name, star=card.star)
                brain.stats["interest_sells"] += 1
                self._log_event(
                    game_id, "interest_sell", round=brain.round_no, unit=card.name, gold_before=brain.gold
                )
            else:
                failed_sells[card.name] += 1
            if rgb is not None:
                hand_cards = hand_after
                brain.sync_hand(hand_cards)
                g_now = self.vision.read_gold(rgb)
                if g_now is not None and brain.gold <= g_now <= brain.gold + 15:
                    brain.gold = g_now

        # 6. Post-sell equip catch: if selling a recalled unit returned an emblem/soul to bench during prep, equip it!
        if allow_deploy and not pre_shop and any(c.kind in ("soul", "emblem") for c in hand_cards):
            self._sync_visual_full_equip_slots(brain, self.device.screenshot(), obs.board_stars)
            for _ in range(5):
                merged_excl = {k: (v | self._round_full_equip_slots) for k, v in self._round_bounced_equips.items()}
                for hc in hand_cards:
                    if hc.kind in ("soul", "emblem", "protect"):
                        base_ex = merged_excl.setdefault(hc.name, set(self._round_full_equip_slots))
                        if hc.kind == "soul" and self._round_stripped_donors:
                            base_ex.update(self._round_stripped_donors)
                equips_post = brain.plan_soul_equips(
                    hand_cards, observed_stars=obs.board_stars, excluded_slots=merged_excl
                )
                if not equips_post:
                    break
                ecard, eslot = equips_post[0]
                if ecard.kind == "protect":
                    break
                tx, ty = SET_POSITIONS[eslot]
                # v168b (fixes ab4296 R19 post-sell dumping 阴摩罗+贝吹坊 onto untracked 一目连@12!):
                # Enforce the EXACT same pre-equip identity verification in Step 6 as in Step 3!
                sdef_pe = SOUL_BY_ROMAJI.get(ecard.name) if ecard.kind == "soul" else None
                need_atk_pe = bool(
                    sdef_pe is not None
                    and sdef_pe.category == "attack"
                    and (eslot in self._unverified_auto_slots or eslot not in brain.board)
                )
                need_def_pe = bool(
                    sdef_pe is not None
                    and sdef_pe.category != "attack"
                    and (eslot % 2 == 0)
                    and (eslot in self._unverified_auto_slots or eslot not in brain.board or brain.round_no >= 14)
                )
                if (need_atk_pe or need_def_pe) and not is_boss_tilted and eslot not in self._round_verified_slots:
                    _, mode_pe, rem_pe = self.vision.read_round_mode_time(self.device.screenshot())
                    if (mode_pe is None or mode_pe == "备") and (rem_pe is None or rem_pe >= 4):
                        self._round_verified_slots.add(eslot)
                        self._unverified_auto_slots.discard(eslot)
                        self.device.tap(tx, max(120, ty - 15), after_s=0.26)
                        rgb_pev = self.device.screenshot()
                        if self.vision.is_specifics_open(rgb_pev):
                            u_rom_pe, sp_items_pe = self.vision.read_specifics_souls(rgb_pev)
                            self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                            rem_pe_names = [it["name"] for it in sp_items_pe]
                            brain.slot_souls[eslot] = rem_pe_names
                            prev_pe = brain.board[eslot].romaji if eslot in brain.board else None
                            if u_rom_pe:
                                if eslot in brain.board:
                                    brain.board[eslot].romaji = u_rom_pe
                                    brain.board[eslot].is_worker = not brain.is_lineup_unit(u_rom_pe)
                                    brain.board[eslot].souls = list(rem_pe_names)
                                else:
                                    u_pe_d = UNIT_BY_ROMAJI.get(u_rom_pe)
                                    other_live_pe = any(
                                        sl_o != eslot
                                        and bu_o.romaji == u_rom_pe
                                        and (sl_o in obs.board_stars or sl_o in self._round_verified_slots)
                                        for sl_o, bu_o in brain.board.items()
                                    )
                                    allow_dup_pe = other_live_pe or not (
                                        u_pe_d is not None and u_pe_d.cost >= 4 and brain.copies_owned(u_rom_pe) <= 3
                                    )
                                    brain.record_deploy(
                                        u_rom_pe,
                                        eslot,
                                        is_worker=not brain.is_lineup_unit(u_rom_pe),
                                        star=obs.board_stars.get(eslot, 1),
                                        allow_duplicate=allow_dup_pe,
                                    )
                                    brain.board[eslot].souls = list(rem_pe_names)
                                if u_rom_pe != prev_pe:
                                    self._log_event(
                                        game_id, "equip_target_reverified", round=brain.round_no,
                                        slot=eslot, stale=prev_pe, actual=u_rom_pe, soul=ecard.name,
                                    )
                                    continue
                    elif need_atk_pe and eslot not in brain.board:
                        # Cannot safely verify untracked slot -> never blind-equip attack soul onto possible support!
                        self._round_bounced_equips.setdefault(ecard.name, set()).add(eslot)
                        continue
                canon_k = (extract_bond_from_badge(ecard.name) or ecard.name) if ecard.kind == "emblem" else ecard.name
                b_cnt = sum(
                    1
                    for c in hand_cards
                    if c.kind == ecard.kind
                    and (((extract_bond_from_badge(c.name) or c.name) if c.kind == "emblem" else c.name) == canon_k)
                )
                self.device.press_and_drag(
                    ecard.xy, (tx, ty - 5 if eslot % 2 == 1 else ty), hold_s=0.22, drag_s=0.44, after_s=0.28
                )
                rgb_pe = self.device.screenshot()
                hand_pe = self.vision.scan_hand(rgb_pe, scan_badges=True)
                a_cnt = sum(
                    1
                    for c in hand_pe
                    if c.kind == ecard.kind
                    and (((extract_bond_from_badge(c.name) or c.name) if c.kind == "emblem" else c.name) == canon_k)
                )
                if a_cnt < b_cnt:
                    brain.record_soul_equipped(eslot, ecard.name, is_emblem=(ecard.kind == "emblem"))
                    brain.stats["equips"] += 1
                    self._log_event(
                        game_id, "equip", round=brain.round_no, kind=ecard.kind, item=ecard.name, slot=eslot
                    )
                else:
                    self._round_bounced_equips.setdefault(ecard.name, set()).add(eslot)
                    if ecard.kind == "soul":
                        self._round_full_equip_slots.add(eslot)
                hand_cards = hand_pe
                brain.sync_hand(hand_cards)

        self._last_hand_shiki = Counter()
        for c in hand_cards:
            if c.kind == "shikigami" and c.name:
                self._last_hand_shiki[c.name] += 3 ** (max(1, min(3, getattr(c, "star", 1))) - 1)
        return hand_cards

    def _safe_sell_hand_card(
        self,
        game_id: str,
        brain: ChessBrain,
        card: HandCard,
    ) -> tuple[bool, list[HandCard], Optional[np.ndarray]]:
        """4-layer ironclad verified sell for a SINGLE shikigami card.

        NEVER drags a soul, emblem, discover, or protect card:
          1. Strictly requires card.kind == 'shikigami'.
          2. Waits 0.25s for hand re-centering, re-scans with scan_badges=True, and verifies
             fresh coordinates (if hand shifted >14px, waits another 0.22s & confirms stability!).
          3. Aborts immediately if ANY non-shikigami card sits within 42px of fresh_xy[0] OR
             pixel-level vision.is_non_shikigami_hand_card(rgb, fresh_xy[0]) triggers!
          4. Uses sell_arc_drag (lifts STRAIGHT UP to y=475 above hand bar before arcing to
             EXPERIENCE_XY) with after_s=0.35s, then re-scans with scan_badges=True.
        """
        if card.kind != "shikigami" or not card.name:
            return False, [], None

        time.sleep(0.24)
        rgb_pre = self.device.screenshot()
        if self.vision.is_specifics_open(rgb_pre):
            self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.18)
            rgb_pre = self.device.screenshot()
        hand_pre = self.vision.scan_hand(rgb_pre, scan_badges=True)

        def _find_match(hcards: list[HandCard], ref_x: int) -> Optional[HandCard]:
            cands = [c for c in hcards if c.kind == "shikigami" and c.name == card.name]
            if not cands:
                return None
            same_star = [c for c in cands if c.star == card.star]
            pool = same_star or cands
            return min(pool, key=lambda c: abs(c.xy[0] - ref_x))

        fresh = _find_match(hand_pre, card.xy[0])
        if fresh is None:
            return False, hand_pre, rgb_pre

        # If hand was still sliding when previous step returned, wait once more and verify stability!
        if abs(fresh.xy[0] - card.xy[0]) > 14:
            time.sleep(0.22)
            rgb_pre2 = self.device.screenshot()
            hand_pre2 = self.vision.scan_hand(rgb_pre2, scan_badges=True)
            fresh2 = _find_match(hand_pre2, fresh.xy[0])
            if fresh2 is None or abs(fresh2.xy[0] - fresh.xy[0]) > 10:
                self._log_event(
                    game_id, "sell_aborted_sliding", round=brain.round_no, unit=card.name,
                    old_x=card.xy[0], x1=fresh.xy[0], x2=(fresh2.xy[0] if fresh2 else None),
                )
                return False, hand_pre2, rgb_pre2
            rgb_pre, hand_pre, fresh = rgb_pre2, hand_pre2, fresh2

        # Hard guard: NEVER touch a slot occupied by (or pixel-matching) a soul, emblem, discover, or protect card!
        non_shiki_near = any(
            c.kind != "shikigami" and abs(c.xy[0] - fresh.xy[0]) <= 42
            for c in hand_pre
        )
        if non_shiki_near or self.vision.is_non_shikigami_hand_card(rgb_pre, fresh.xy[0]):
            self._log_event(
                game_id, "sell_blocked_non_shiki", round=brain.round_no, unit=card.name, xy=list(fresh.xy)
            )
            return False, hand_pre, rgb_pre

        before_cnt = sum(1 for c in hand_pre if c.kind == "shikigami" and c.name == card.name)
        drag_fn = getattr(self.device, "sell_arc_drag", None)
        if callable(drag_fn):
            drag_fn(fresh.xy, EXPERIENCE_XY, hold_s=0.22, drag_s=0.44, after_s=0.35)
        else:
            self.device.press_and_drag(fresh.xy, EXPERIENCE_XY, hold_s=0.24, drag_s=0.46, after_s=0.35)
        rgb = self.device.screenshot()
        if self.vision.is_specifics_open(rgb):
            self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.16)
            rgb = self.device.screenshot()
        hand_after = self.vision.scan_hand(rgb, scan_badges=True)
        after_cnt = sum(1 for c in hand_after if c.kind == "shikigami" and c.name == card.name)
        return (after_cnt < before_cnt), hand_after, rgb

    # --- Fast Shopping & Economy Loop ----------------------------------------

    def _do_shop_and_economy(
        self,
        game_id: str,
        brain: ChessBrain,
        phase_mode: str = "备",
        min_rem_s: int = 5,
        hand_size_est: int = 0,
        initial_hand: Optional[list[HandCard]] = None,
    ) -> int:
        """Open shop, buy all targets, level/refresh dynamically until done or timer low."""
        if not self.ensure_shop_state(want_open=True):
            return 0

        actions_done = 0
        if phase_mode == "备":
            max_steps = 60 if (brain.hp <= 26 or brain.round_no >= 24 or brain.gold >= 75) else 42
        else:
            max_steps = 24 if (brain.hp <= 36 or brain.round_no >= 22 or brain.gold >= 56) else 10
        last_attempted_buys: set[tuple[int, Optional[str]]] = set()
        last_refresh_sig: Optional[set[tuple[int, Optional[str]]]] = None
        same_shop_refreshes = 0
        bought_from_this_shop = 0
        bench_full_blocked_roms: set[str] = set()
        # v132: Only seed pending_bench_units if plan_worker_swap ACTUALLY has an actionable swap
        # waiting from Step A (max 1 seeded unit — prevents P2 bench clutter from inflating n_pend>=3
        # and stranding 58g at 3 HP in 3012b3 R22 / 31g at 23 HP in 26c0aa R20!).
        pending_bench_units: set[str] = set()
        if initial_hand and phase_mode == "备":
            sw_init = brain.plan_worker_swap(
                initial_hand,
                observed_stars=brain.observed_stars,
                touched_slots=getattr(self, "_round_touched_slots", set()),
            )
            if sw_init is not None and sw_init[1].name:
                pending_bench_units.add(sw_init[1].name)
            elif len(brain.board) < brain.level:
                for dep_c, _, _ in brain.plan_deployments(initial_hand, occupied_slots=set(brain.board.keys()))[:1]:
                    if dep_c.name:
                        pending_bench_units.add(dep_c.name)
        last_spend_gold: Optional[int] = None
        last_spend_round: Optional[int] = None
        need_lv_exp_read = True
        last_lv_read_round: Optional[int] = None
        has_refund_grigri = any("返金" in gn for gn in brain.grigris_picked)
        for _ in range(max_steps):
            rgb = self.device.screenshot()
            handled_wi, rgb = self._handle_wanted_invite(rgb, game_id=game_id, round_no=brain.round_no)
            if handled_wi:
                continue
            if self.vision.is_game_over(rgb) or self.vision.is_grigri_visible(rgb):
                break
            if not self._is_shop_open_checked(rgb, allow_ocr_fallback=True):
                break

            rno, mode, rem = self.vision.read_round_mode_time(rgb)
            gold = self.vision.read_gold(rgb)
            # v145a: If gold suddenly drops >=12g inside the shop (e.g. 返金符咒 coin-refund animation occluding
            # the tens digit: 38->3 in dbd845, 35->0 in 08c119, 37->2 in d58012!), wait 0.28s and re-read ONCE!
            if gold is not None and (brain.gold - gold) >= 12:
                time.sleep(0.28)
                rgb_gchk = self.device.screenshot()
                if self._is_shop_open_checked(rgb_gchk, allow_ocr_fallback=True):
                    rgb = rgb_gchk
                    gold_re = self.vision.read_gold(rgb)
                    if gold_re is not None:
                        gold = gold_re
                    rno_re, mode_re, rem_re = self.vision.read_round_mode_time(rgb)
                    if rno_re is not None:
                        rno = rno_re
                    if mode_re is not None:
                        mode = mode_re
                    if rem_re is not None:
                        rem = rem_re
            # v125: Level & EXP only change on entry, level_up, shop reopen, or round change —
            # skipping redundant read_level/read_exp on pure refresh/buy iterations speeds rolling ~2x!
            if need_lv_exp_read or (rno is not None and last_lv_read_round is not None and rno != last_lv_read_round):
                lv = self.vision.read_level(rgb)
                ecur, emax = self.vision.read_exp(rgb)
                need_lv_exp_read = lv is None
                if rno is not None:
                    last_lv_read_round = rno
            else:
                lv = None
                ecur, emax = None, None
            free_ref = self.vision.read_free_refresh(rgb)

            # STALE-HUD ANTI-DOUBLE-SPEND GUARD: after tapping EXP (or healthy pre-R21 buys), MuMu's gold counter
            # can take ~0.35-0.55s to finish animating down. Never trigger or overwrite real refunded gold on 返金符咒!
            if (
                not has_refund_grigri
                and last_spend_gold is not None
                and last_spend_round is not None
                and (rno is None or rno == last_spend_round)
                and gold is not None
                and gold > last_spend_gold
            ):
                time.sleep(0.28)
                rgb2 = self.device.screenshot()
                if self.vision.is_shop_open(rgb2):
                    rgb = rgb2
                    rno2, mode2, rem2 = self.vision.read_round_mode_time(rgb)
                    if rno2 is not None:
                        rno = rno2
                    if mode2 is not None:
                        mode = mode2
                    if rem2 is not None:
                        rem = rem2
                    gold2 = self.vision.read_gold(rgb)
                    if need_lv_exp_read or lv is not None:
                        lv2 = self.vision.read_level(rgb)
                        ecur2, emax2 = self.vision.read_exp(rgb)
                        if lv2 is not None:
                            lv = lv2
                            need_lv_exp_read = False
                        if ecur2 is not None:
                            ecur = ecur2
                        if emax2 is not None:
                            emax = emax2
                    free_ref = self.vision.read_free_refresh(rgb)
                    if gold2 is not None:
                        gold = gold2
                if (rno is None or rno == last_spend_round) and gold is not None and gold > last_spend_gold:
                    gold = last_spend_gold
            last_spend_gold = None
            last_spend_round = None

            prev_lv_sh = brain.level
            brain.update_hud(round_no=rno, gold=gold, level=lv, exp_cur=ecur, exp_max=emax, in_shop=True)
            if brain.level > prev_lv_sh:
                # v139: Any HUD-confirmed level-up immediately clears Step A's pop_full lock (fixes 84a596 R17 Lv8 7/8!)
                self._round_board_pop_full = False
                brain.observed_board_count = min(brain.observed_board_count, prev_lv_sh)

            if mode is not None and mode != phase_mode:
                break
            if rem is not None and rem <= min_rem_s:
                break

            shop = self.vision.scan_shop(rgb, ocr_unknowns=True)
            # ANTI-ROLL-PAST GUARD: if fewer than 3 cards recognized and we haven't bought 3+ from this shop,
            # cards may still be finishing flip animation — wait 0.45s and re-scan BEFORE ever clicking refresh!
            if len(shop) + bought_from_this_shop < 4:
                time.sleep(0.45)
                rgb = self.device.screenshot()
                if self.vision.is_shop_open(rgb):
                    shop2 = self.vision.scan_shop(rgb, ocr_unknowns=True)
                    if len(shop2) >= len(shop):
                        shop = shop2

            for sc in shop:
                if sc.source == "ocr_name" and sc.romaji:
                    self._maybe_cache_s4_template(rgb, sc.slot, sc.romaji)

            # Detect full bench (same slot+unit failed to purchase on previous iteration) -> revert ledger & exit shop!
            cur_shop_sig = {(c.slot, c.romaji) for c in shop}
            if last_refresh_sig is not None:
                if cur_shop_sig == last_refresh_sig:
                    same_shop_refreshes += 1
                    if same_shop_refreshes == 1:
                        # v137: Short settle on first unchanged shop so brief emulator lag spikes finish flipping
                        # instead of aborting a 32g R22 rolldown (fixes b83f13 R22 shop_unchanged_break!).
                        time.sleep(0.35)
                    elif same_shop_refreshes >= 3:
                        self._log_event(game_id, "shop_unchanged_break", round=brain.round_no, gold=brain.gold)
                        break
                else:
                    same_shop_refreshes = 0
                    last_refresh_sig = None

            failed_buys = last_attempted_buys & cur_shop_sig
            if failed_buys:
                for _, f_rom in failed_buys:
                    if f_rom:
                        brain.record_sell(f_rom, star=1)
                        self._bought_since_hand[f_rom] = max(0, self._bought_since_hand[f_rom] - 1)
                # Distinguish out-of-gold (stale phantom gold!) vs true 8/8 full bench before closing shop!
                min_fail_price = min(
                    (c.price for c in shop if (c.slot, c.romaji) in failed_buys and c.price > 0),
                    default=0,
                )
                g_real = self.vision.read_gold(rgb)
                if g_real is not None and min_fail_price > 0 and g_real < min_fail_price:
                    brain.gold = g_real
                    brain._gold_drop_pending = None
                    self._log_event(
                        game_id, "shop_gold_sync_break", round=brain.round_no, gold=g_real, needed=min_fail_price
                    )
                    break
                self._log_event(game_id, "shop_bench_full_break", round=brain.round_no)
                # v153b: Mark failed romajis as blocked on 8/8 full bench (fixes 01a6f0 R17 3x infinite retry loop
                # clicking the exact same hotarugusa x2 cards on an 8/8 bench!) until bench drops < 8.
                for _, f_rom in failed_buys:
                    if f_rom:
                        bench_full_blocked_roms.add(f_rom)
                hand_size_est = max(hand_size_est, 8)
                # Auto-recover up to TWICE per prep round: v127 lowers cutoff to rem>=9 when rich (>=24g) or low HP (<=26)
                # since fast mid_shop_recovery takes ~2.5s (fixes 0f5a07 R20 Lv9 G=50 HP=13 exiting on full bench!).
                rec_min_rem = 9 if (brain.gold >= 24 or brain.hp <= 26) else 13
                if phase_mode == "备" and self._round_bench_recoveries < 2 and (rem is None or rem >= rec_min_rem):
                    self._round_bench_recoveries += 1
                    cleaned_hand = self._do_board_management(
                        game_id, brain, allow_deploy=True, read_bonds=False, pre_shop=True, mid_shop_recovery=True
                    )
                    hand_size_est = len(cleaned_hand)
                    if hand_size_est < 8:
                        bench_full_blocked_roms.clear()
                    # v131: If 2+ bench carries are ALREADY waiting to swap onto the board and rem<=10,
                    # exit straight to Step C instead of burning 3.5s reopening shop & starving worker_swap (5c7ff6 R17)!
                    if len(pending_bench_units) >= 2 and rem is not None and rem <= 10:
                        break
                    if len(cleaned_hand) < 8 and self.ensure_shop_state(want_open=True):
                        last_attempted_buys = set()
                        need_lv_exp_read = True
                        continue
                    # Even if bench stayed 8/8 (all protected pairs/cores), reopen shop when merge-rolling
                    # so hand_size_est=8 filters non-merges while Step B finishes rolling for 2*/3* upgrades!
                    if (
                        (brain.hp <= 36 or brain.round_no >= 17 or brain.gold >= 30)
                        and brain.near_upgrade_units()
                        and self.ensure_shop_state(want_open=True)
                    ):
                        last_attempted_buys = set()
                        need_lv_exp_read = True
                        continue
                break

            # STEP 1 (v69): LEVEL UP (升阶) FIRST — BEFORE ordinary shop buys AND BEFORE refreshing!
            # Investing excess gold above 50g into EXP first (a) strictly protects the 50g max-interest line
            # and (b) unlocks higher-level 4/5-cost shop odds before any free/paid refresh!
            # Leveling does NOT clear the 5 cards currently shown in the shop; only defer leveling if
            # a rare low-gold urgent hit (instant 2*/3* merge or 4/5-cost P1 carry) would become unaffordable!
            econ_lv = brain.decide_economy_action(free_refresh=0)
            lv_skipped_this_iter = False
            # v122 Battle-phase ('战') discipline: during combat we CANNOT deploy units and interest settles right
            # after combat — NEVER spend below max_interest_gold (50g) on EXP during '战' (fixes 48088b R17 50g->1g)!
            # Still allow spending strictly zero-interest excess gold above 50g (e.g. 返金符咒·贰 refunds).
            if phase_mode == "战" and econ_lv == "level_up" and not brain.no_interest_realm:
                eff_cap_btl = brain.max_interest_gold if brain.hp >= 62 else min(50, brain.max_interest_gold)
                if brain.gold - brain.exp_click_cost < eff_cap_btl:
                    econ_lv = "stop"
            if econ_lv == "level_up":
                exp_cost = brain.exp_click_cost
                strict_int = (not brain.no_interest_realm) and brain.round_no <= 20 and brain.hp > 42
                exp_needed = max(0, brain.exp_max - brain.exp_cur)
                clicks_needed = (exp_needed + 3) // 4 if exp_needed > 0 else 1
                eff_cap = brain.max_interest_gold if (brain.hp >= (72 if brain.round_no >= 10 else 62) and not (brain.round_no >= 10 and brain.streak <= -4 and brain.hp < 78)) else min(50, brain.max_interest_gold)
                # v156b Single Source of Truth: call brain.level_up_burst_plan() directly so runner NEVER drifts from brain!
                burst_floor, will_finish_burst, allow_partial_low_hp = brain.level_up_burst_plan(
                    clicks_needed, phase_mode=phase_mode
                )
                # When this click is ONLY partial EXP (won't finish a level this turn!), reserve enough
                # above-50g excess to buy wanted core cards ALREADY sitting in the current shop so
                # partial EXP never starves our R08-R16 board to 1x 2* while still holding >= 50g!
                partial_shop_reserve = 0
                if not will_finish_burst and burst_floor >= eff_cap:
                    want_buys_now = brain.pick_shop_buys(shop, hand_size=hand_size_est)
                    if want_buys_now:
                        partial_shop_reserve = sum(c.price for c in want_buys_now)
                eff_burst_floor = burst_floor + partial_shop_reserve
                max_burst = clicks_needed if will_finish_burst else 5
                planned_clicks = min(max_burst, max(0, (brain.gold - eff_burst_floor) // exp_cost))
                # Hard survival guard: NEVER pump partial EXP clicks at critical HP (<=34) when level-up cannot finish
                # unless brain.level_up_burst_plan() explicitly approved an escape push!
                if not will_finish_burst and brain.hp <= 34 and not allow_partial_low_hp:
                    planned_clicks = 0
                if planned_clicks == 0:
                    lv_skipped_this_iter = True
                if planned_clicks > 0:
                    planned_cost = planned_clicks * exp_cost
                    has_urgent_gold_conflict = False
                    for sc in shop:
                        if sc.price <= brain.gold and (brain.gold - planned_cost) < sc.price:
                            sc_copies = min(8, brain.copies_owned(sc.romaji)) if sc.romaji else 0
                            sc_merges = bool(getattr(sc, "is_merge_glow", False)) or sc_copies in (2, 5, 8)
                            if (hand_size_est < 8 or sc_merges) and brain.is_interest_exempt_buy(
                                sc, sc_copies, hand_size=hand_size_est
                            ) and brain.score_shop_card(sc, hand_size=hand_size_est) >= 120.0:
                                has_urgent_gold_conflict = True
                                break
                    if not has_urgent_gold_conflict:
                        burst = 0
                        leveled_now = False
                        while burst < max_burst and brain.gold >= eff_burst_floor + exp_cost and brain.level < brain.playbook.final_level:
                            will_level = (brain.exp_cur + 4) >= brain.exp_max
                            if (
                                strict_int
                                and not will_finish_burst
                                and not will_level
                                and burst_floor >= eff_cap
                                and brain.interest_for_gold(brain.gold - exp_cost) < brain.interest_for_gold(brain.gold)
                            ):
                                break
                            self.device.tap(*EXPERIENCE_XY, after_s=0.14)
                            brain.gold = max(0, brain.gold - exp_cost)
                            brain.exp_cur += 4
                            actions_done += 1
                            burst += 1
                            brain.stats["level_ups"] += 1
                            if will_level:
                                leveled_now = True
                                self._round_board_pop_full = False
                                self._round_leveled_in_shop = True
                                break
                        if burst > 0:
                            self._log_event(
                                game_id,
                                "level_up",
                                round=brain.round_no,
                                clicks=burst,
                                gold=brain.gold,
                                level=brain.level,
                                hp=brain.hp,
                            )
                            if not has_refund_grigri:
                                last_spend_gold = brain.gold
                                last_spend_round = brain.round_no
                            need_lv_exp_read = True
                            # Wait for MuMu HUD gold/exp/level animation (and 返金符咒 coin refund!) to settle!
                            settle_lv_s = 0.75 if (leveled_now and has_refund_grigri) else (0.50 if leveled_now else 0.38)
                            time.sleep(settle_lv_s)
                            continue

            # STEP 2: Buy qualifying cards from the current shop (post-level-up, honoring 50g interest line)
            if hand_size_est < 8 and bench_full_blocked_roms:
                bench_full_blocked_roms.clear()
            buys = brain.pick_shop_buys(shop, hand_size=hand_size_est)
            if hand_size_est >= 8 and bench_full_blocked_roms:
                buys = [c for c in buys if c.romaji not in bench_full_blocked_roms]
            # v122 Battle-phase ('战') discipline: protect interest breakpoints on routine shop buys during combat;
            # still buy instant merges, 4/5-cost P1 carries, 5/6 primary bond completions, or excess-gold cards!
            if phase_mode == "战" and buys and not brain.no_interest_realm:
                filtered_btl_buys = []
                sim_g_btl = brain.gold
                for bc in buys:
                    bc_copies = min(8, brain.copies_owned(bc.romaji)) if bc.romaji else 0
                    drops_int = brain.interest_for_gold(sim_g_btl - bc.price) < brain.interest_for_gold(sim_g_btl)
                    if drops_int and not brain.is_interest_exempt_buy(bc, bc_copies, hand_size=hand_size_est):
                        continue
                    filtered_btl_buys.append(bc)
                    sim_g_btl -= bc.price
                buys = filtered_btl_buys
            if buys:
                last_refresh_sig = None
                same_shop_refreshes = 0
                last_attempted_buys = {(c.slot, c.romaji) for c in buys}
                for card in buys:
                    merges = bool(getattr(card, "is_merge_glow", False)) or bool(
                        card.romaji and brain.copies_owned(card.romaji) in (2, 5, 8)
                    )
                    # v131: Count ANY buy of a lineup/4-5g unit NOT yet on board (INCLUDING bench 2* merges,
                    # which are even MORE urgent to swap in — fixes 5c7ff6 R17 leaving 4x2* 寒霜 on bench!).
                    # Units ALREADY on board merge in-place and need zero Step C deploy!
                    needs_step_c_deploy = bool(
                        card.romaji
                        and not brain.is_on_board(card.romaji)
                        and (
                            brain.is_lineup_unit(card.romaji)
                            or (UNIT_BY_ROMAJI.get(card.romaji) is not None and UNIT_BY_ROMAJI[card.romaji].cost >= 4)
                        )
                    )
                    if needs_step_c_deploy and card.romaji:
                        pending_bench_units.add(card.romaji)
                    self.device.tap(*card.click_xy, after_s=0.14)
                    brain.gold = max(0, brain.gold - card.price)
                    brain.record_buy(card.romaji)
                    if card.romaji:
                        self._bought_since_hand[card.romaji] += 1
                    # Merging 3 copies shrinks hand by >= 1 slot instead of inflating hand_size_est to 8!
                    if merges:
                        hand_size_est = max(0, hand_size_est - 1)
                    else:
                        hand_size_est += 1
                    bought_from_this_shop += 1
                    actions_done += 1
                    brain.stats["buys"] += 1
                    self._log_event(
                        game_id,
                        "buy",
                        round=brain.round_no,
                        unit=card.romaji or card.name,
                        price=card.price,
                        slot=card.slot,
                        gold_after=brain.gold,
                    )
                if not has_refund_grigri and not brain.no_interest_realm and brain.hp > 42 and brain.round_no <= 20:
                    last_spend_gold = brain.gold
                    last_spend_round = brain.round_no
                time.sleep(0.24)
                continue  # Re-scan after buys for updated gold/stars/free refresh
            last_attempted_buys = set()

            # STEP 3: Sell-to-buy rescue: if a 4/5-cost main_dps carry (e.g. 葛叶/言灵) is in shop and we're short 1-6g,
            # close shop, sell expendable low-value bench fillers (e.g. 妖狐/御馔津/挂件), reopen shop and BUY IT!
            if (
                phase_mode == "备"
                and self._round_carry_sell_recoveries < 1
                and (rem is None or rem >= 5)
                and any(c.price > brain.gold for c in shop)
            ):
                # Peek hand quickly by closing shop only if an unaffordable high-priority carry exists
                probe_dummy = [HandCard("shikigami", "kanihime", "蟹姬", (200, 630), (170, 560, 60, 110), 0.99, star=1)]
                has_unaffordable_carry = any(
                    c.price > brain.gold
                    and c.price - brain.gold <= 6
                    and c.romaji
                    and brain.playbook.unit_map.get(c.romaji) is not None
                    and brain.playbook.unit_map[c.romaji].priority == 1
                    and UNIT_BY_ROMAJI.get(c.romaji) is not None
                    and UNIT_BY_ROMAJI[c.romaji].cost >= 4
                    and brain.copies_owned(c.romaji) < 3
                    for c in shop
                )
                if has_unaffordable_carry and self.ensure_shop_state(want_open=False):
                    rgb_h = self.device.screenshot()
                    cur_hand = self.vision.scan_hand(rgb_h, scan_badges=True)
                    brain.sync_hand(cur_hand)
                    plan_stb = brain.plan_sell_for_shop_carry(shop, cur_hand)
                    if plan_stb is not None:
                        target_carry, to_sell = plan_stb
                        self._round_carry_sell_recoveries += 1
                        sold_count = 0
                        for scard in to_sell:
                            g_before_s = brain.gold
                            sold_ok, cur_hand, rgb_s = self._safe_sell_hand_card(game_id, brain, scard)
                            g_s = self.vision.read_gold(rgb_s) if rgb_s is not None else None
                            if sold_ok or (g_s is not None and g_s > g_before_s):
                                if g_s is not None and g_s >= brain.gold:
                                    brain.gold = g_s
                                brain.record_sell(scard.name, star=scard.star)
                                brain.stats["sells"] += 1
                                sold_count += 1
                                self._log_event(
                                    game_id, "sell_for_carry", round=brain.round_no,
                                    sold=scard.name, target=target_carry.romaji, gold_after=brain.gold,
                                )
                            if brain.gold >= target_carry.price:
                                break
                        brain.sync_hand(cur_hand)
                        hand_size_est = len(cur_hand) if cur_hand else max(0, hand_size_est - sold_count)
                    if self.ensure_shop_state(want_open=True):
                        need_lv_exp_read = True
                        if plan_stb is not None:
                            continue

            # STEP 4: Free/Paid Refresh (ONLY AFTER leveling up and buying everything wanted in current shop!)
            econ = brain.decide_economy_action(free_refresh=free_ref)
            # v122 Battle-phase ('战') discipline: NEVER pay 2g to refresh during battle '战' (destroys end-of-round
            # interest AND buys undeployable bench cards, fixes 48088b R17 50g->1g & 5cbec2 R19 23g->1g!);
            # only allow free_refresh (or 善见域 paid refresh) when bench has clean room (<= 5)!
            if phase_mode == "战":
                if econ == "refresh" and not (brain.no_interest_realm and hand_size_est <= 5):
                    econ = "stop"
                elif econ == "free_refresh" and hand_size_est > 5:
                    econ = "stop"
            # v119 safety net: if Step 1 couldn't execute level_up (e.g. partial EXP blocked at HP<=34),
            # fall back to refresh instead of exiting shop with 50-90g unspent (fixes 6959e9 R21-R25 90g)!
            if (
                phase_mode == "备"
                and econ == "level_up"
                and lv_skipped_this_iter
                and (brain.hp <= 34 or (brain.round_no >= 22 and brain.gold >= 30))
                and brain.gold >= max(brain.gold_reserve() + 2, brain._min_affordable_refresh_gold())
                and brain.round_no >= 5
            ):
                econ = "free_refresh" if free_ref > 0 else "refresh"
            if econ in ("free_refresh", "refresh"):
                # v122 Prep-timer swap guarantee: closing shop + observe + scan_hand takes ~3.3s before Step C swaps!
                # Reserve 9-11s when >=3 core upgrades/merges are already waiting on bench (fixes 5cbec2 R17/R19,
                # 48088b R17, 7a9b99 R17 leaving 2* carries on bench with sw=0!), and >=8s even on HP<=26 rolldowns!
                if phase_mode == "备" and rem is not None:
                    n_pend = len(pending_bench_units)
                    # v145c/v148b: If we JUST leveled up in shop (e.g. R17/R22 Lv7->Lv8!) OR board is short of
                    # brain.level, guarantee >=6s Step C deploy window so 3* carries NEVER bounce into combat!
                    actual_board_est = max(len(brain.board), brain.observed_board_count)
                    need_deploy_now = bool(
                        (getattr(self, "_round_leveled_in_shop", False) and len(brain.board) < brain.level)
                        or (0 < actual_board_est < brain.level)
                    )
                    if need_deploy_now:
                        n_pend = max(n_pend, 1)
                    if brain.round_no >= 12:
                        if brain.hp <= 15:
                            # v148b/v153c/v159b: Keep rem=3 when 0 deploys/swaps wait, and roll down to rem=4/5 on >=40g
                            # critical survival banks (fixes 52aa79 R20 58g@13HP & e5f9a5 R22 61g@13HP!).
                            if brain.gold >= 52:
                                stop_roll_rem = 3 if n_pend == 0 else (4 if n_pend == 1 else 5)
                            elif brain.gold >= 24:
                                stop_roll_rem = 3 if n_pend == 0 else (5 if n_pend == 1 else 6)
                            elif brain.gold >= 12:
                                stop_roll_rem = 3 if n_pend == 0 else (6 if n_pend == 1 else 7)
                            else:
                                stop_roll_rem = 3 if n_pend == 0 else (7 if n_pend == 1 else 8)
                        elif brain.hp <= 20 and brain.gold >= 30:
                            # v153c: Never die holding 38g at 18 HP because n_pend>=3 set stop_roll_rem=9 (fixes 29c34f R20!).
                            stop_roll_rem = 3 if n_pend == 0 else (5 if n_pend == 1 else 7)
                        elif brain.level >= brain.playbook.final_level and brain.gold >= 24:
                            # v156d: At max level Lv9 with >=24g (fixes 2728fe R22 stopping at 42g after 4 rolls!),
                            # roll down to rem=4/6/8 so we actually 2* our 5-cost carries before lethal damage!
                            stop_roll_rem = 4 if n_pend == 0 else (6 if n_pend == 1 else 8)
                        elif (
                            brain.playbook.key == "qijiaoshan"
                            and brain.level in (6, 7)
                            and (
                                (n_pend == 0 and brain.gold >= (30 if brain.round_no in (15, 21, 27) else 52))
                                or brain.gold >= 56
                                or (brain.hp <= 30 and brain.gold >= 36)
                            )
                        ):
                            # v134/v148b/v159b: 七角山 at Lv6/Lv7 rolls excess >=56g (or bleeding <=30 HP >=36g) even with
                            # 2+ bench units waiting (fixes c425d5 R14-17 66g->42g @ 29HP & 52aa79 R16-17 80g!).
                            stop_roll_rem = 4 if n_pend == 0 else (6 if n_pend == 1 else 7)
                        elif n_pend >= 3:
                            stop_roll_rem = 9 if (brain.hp <= 26 and brain.gold >= 30) else 10
                        elif brain.gold >= 70:
                            # v138 Mega-bank (>=70g, e.g. b583c0 118g R16 / 99g R17): roll down aggressively
                            # to rem=4/6/7 instead of exiting at rem=8-9 holding 84g unspent!
                            stop_roll_rem = 4 if n_pend == 0 else (6 if n_pend == 1 else 7)
                        elif brain.gold >= 60:
                            # Mega-bank (>=60g): roll down to rem=5 when 0 swaps wait, or 8-9s when carries wait!
                            stop_roll_rem = 5 if n_pend == 0 else (8 if n_pend == 1 else 9)
                        elif brain.hp <= 18 and n_pend < 2:
                            stop_roll_rem = 5 if n_pend == 0 else 8
                        elif brain.round_no in (15, 21, 27) and brain.gold >= 30 and n_pend < 2:
                            # Boss rounds have a short ~16-18s prep timer; roll down to rem=6 when 0 swaps wait!
                            stop_roll_rem = 6 if n_pend == 0 else 8
                        elif brain.hp <= 26 and brain.gold >= 36:
                            # v149c: Fixes a5b92e (HP=20, 41g) & 28aca0 (HP=17, 41g) exiting at rem=8 with 41g!
                            stop_roll_rem = 4 if n_pend == 0 else (6 if n_pend == 1 else 8)
                        elif brain.hp <= 26 and brain.gold >= 24:
                            stop_roll_rem = 5 if n_pend == 0 else (7 if n_pend == 1 else 8)
                        elif brain.level >= 8 and brain.round_no >= 17 and (
                            brain.gold >= 34 or (brain.round_no == 17 and brain.gold >= 20)
                        ):
                            # v145c: After R17 Grigri + Lv8 spike leaves ~10-12s prep (or R17+ >=34g bank),
                            # roll down to rem=5/7/9 instead of exiting at rem=9-10 with 24-37g unspent!
                            stop_roll_rem = 5 if n_pend == 0 else (7 if n_pend == 1 else 9)
                        else:
                            stop_roll_rem = 10
                        if need_deploy_now:
                            stop_roll_rem = max(stop_roll_rem, 6)
                    else:
                        stop_roll_rem = 7 if econ == "refresh" else 6
                    if rem <= stop_roll_rem:
                        break
                # NEVER pay 2g to roll past core cards when estimated hand is full (>= 8)!
                # v147a: Check can_merge_roll FIRST! When 1-away 2*/3* merges are ALREADY waiting (e.g. e744fc
                # qijiaoshan 130g holding 3 chases!), DO NOT burn 10s×2 closing/reopening shop in mid_shop_recovery —
                # keep merge-rolling at 1.1s/roll (buying a merge succeeds at 8/8 and shrinks bench for free!).
                if econ == "refresh" and hand_size_est >= 8:
                    qjs_pair_merge_roll = bool(
                        brain.playbook.key == "qijiaoshan"
                        and (brain.hp <= 26 or brain.gold >= 40)
                        and any(
                            p_k.chase_3star and 5 <= brain.copies_owned(r_k) <= 8
                            for r_k, p_k in brain.playbook.unit_map.items()
                        )
                    )
                    can_merge_roll = bool(
                        (
                            (brain.hp <= 36 or brain.round_no >= 17 or brain.gold >= 30)
                            and brain.near_upgrade_units()
                        )
                        or qjs_pair_merge_roll
                    )
                    skip_rec_for_merge = bool(
                        can_merge_roll
                        and (brain.playbook.key == "qijiaoshan" or brain.gold >= 40 or brain.hp <= 26)
                    )
                    recovered_closed = False
                    rec_min_rem_r = 7 if (brain.hp <= 26 and brain.gold >= 24) else (9 if brain.gold >= 24 else 13)
                    if (
                        not skip_rec_for_merge
                        and phase_mode == "备"
                        and self._round_bench_recoveries < 1
                        and (rem is None or rem >= rec_min_rem_r)
                    ):
                        self._round_bench_recoveries += 1
                        cleaned_hand = self._do_board_management(
                            game_id, brain, allow_deploy=True, read_bonds=False, pre_shop=True, mid_shop_recovery=True
                        )
                        recovered_closed = True
                        hand_size_est = len(cleaned_hand)
                        # v131: If 2+ bench carries are ALREADY waiting to swap onto the board and rem<=10,
                        # exit straight to Step C instead of burning 3.5s reopening shop & starving worker_swap (5c7ff6 R17)!
                        if len(pending_bench_units) >= 2 and rem is not None and rem <= 10:
                            break
                        if len(cleaned_hand) < 8 and self.ensure_shop_state(want_open=True):
                            need_lv_exp_read = True
                            continue
                    if not can_merge_roll:
                        self._log_event(game_id, "shop_bench_full_no_roll", round=brain.round_no, gold=brain.gold)
                        break
                    # CRITICAL: _do_board_management closed the shop! Reopen BEFORE tapping REFRESH_XY
                    # (fixes da81fa R19-21 41g/39g/27g, 5f1a78 R22 19g & 5004af R22-23 23g/9g silent prep aborts!).
                    if recovered_closed and not self.ensure_shop_state(want_open=True):
                        break
                    if recovered_closed:
                        need_lv_exp_read = True
                # v125: 0.50s tap wait + ~0.40s screenshot/OCR = ~0.90s before scan_shop (with ANTI-ROLL-PAST guard);
                # never set last_spend_gold on refresh so 返金符咒 refunds are never stalled or overwritten!
                self._log_event(
                    game_id,
                    econ,
                    round=brain.round_no,
                    gold=brain.gold,
                    level=brain.level,
                    hp=brain.hp,
                    shop_seen=[c.romaji or c.name for c in shop],
                )
                self.device.tap(*REFRESH_XY, after_s=0.50)
                last_refresh_sig = cur_shop_sig
                if econ == "refresh":
                    brain.refreshes_this_round += 1
                    brain.gold = max(0, brain.gold - 2)
                bought_from_this_shop = 0
                actions_done += 1
                brain.stats[econ] += 1
            else:
                break

        return actions_done

    # --- Full Single-Game Driver ---------------------------------------------

    def _choose_opening_lineup(self, game_id: str, brain: ChessBrain, rgb: np.ndarray) -> str:
        owned = [unit.romaji for unit in brain.board.values()]
        owned.extend(card.name for card in self.vision.scan_hand(rgb, scan_badges=False)
                     if card.kind == "shikigami")
        # Detect auto-deployed free 5-cost legendaries (e.g. 香行域 R1 大岳丸/荒川之主/平将门) from left sidebar!
        unique_bond_to_unit = {
            "海国少主": "ootakemaru",
            "荒川之主": "arakawa_no_nushi",
            "冥府之主": "enma",
            "狩日将军": "taira_no_masakado",
            "九尾妖狐": "kuzu_no_ha",
            "雪巫女": "yuki_gozen",
            "鬼王": "shuten_douji",
            "森林王者": "hiromori_shikaotoko",
        }
        left_bonds = self.vision.read_left_bonds(rgb)
        opening_board_5costs: list[str] = []
        for ub, rom in unique_bond_to_unit.items():
            if left_bonds.get(ub, 0) >= 1 and rom not in owned:
                owned.append(rom)
                opening_board_5costs.append(rom)
        if left_bonds.get("六道", 0) >= 1:
            if left_bonds.get("鬼火", 0) >= 1 and "kotodama" not in owned:
                owned.append("kotodama")
                opening_board_5costs.append("kotodama")
            elif left_bonds.get("遗念", 0) >= 1 and "tsukuyomi" not in owned:
                owned.append("tsukuyomi")
                opening_board_5costs.append("tsukuyomi")
        # Immediately register auto-deployed R1 free 5-cost (e.g. 香行域 平将门/大岳丸) on brain.board
        # so we equip BiS souls on it AND never break 6-bond later by swapping in a duplicate!
        if opening_board_5costs:
            r1_stars = self.vision.read_board_stars(rgb)
            open_r1_slots = [s for s in sorted(r1_stars.keys()) if s not in brain.board]
            for rom in opening_board_5costs:
                brain.owned_copies_ledger[rom] = max(1, brain.owned_copies_ledger[rom])
                if open_r1_slots:
                    sl = open_r1_slots.pop(0)
                    brain.record_deploy(rom, sl, is_worker=False, star=r1_stars.get(sl, 1))
                    self._log_event(game_id, "auto_deploy_tracked", round=brain.round_no, unit=rom, star=r1_stars.get(sl, 1), slot=sl)
        affordable = []
        if self.ensure_shop_state(want_open=True, max_tries=1):
            shop_frame = self.device.screenshot()
            gold = self.vision.read_gold(shop_frame)
            affordable = [
                card.romaji for card in self.vision.scan_shop(shop_frame)
                if card.romaji and card.price > 0 and (gold is None or card.price <= gold)
            ]
        if self.target_top2:
            excl = load_top2_cleared_lineups()
            if len(excl) >= len(PLAYBOOKS):
                excl = set(load_ledger().get("lineups_won_first", []))
        else:
            excl = set(load_ledger().get("lineups_won_first", []))
        recent_cnts = load_recent_lineup_counts(window=12)
        brain.playbook = choose_opening_playbook(owned, affordable, exclude_lineups=excl, recent_counts=recent_cnts)
        lineup = brain.playbook.key
        self._log_event(game_id, "lineup_selected", lineup=lineup, round=brain.round_no,
                        owned=owned, affordable=affordable, excluded=sorted(excl))
        return lineup

    def play_single_game(
        self,
        lineup_key: str,
        use_recommended_badge: bool = False,
        policy_mode: str = "hybrid",
        max_duration_s: float = MATCH_TIME_LIMIT_S,
        *,
        on_lineup_selected: Optional[Callable[[str], None]] = None,
        realm_vote: str = "auto",
        auto_refresh_grigri: bool = True,
        matchmaking_timeout_s: Optional[float] = None,
    ) -> dict:
        """Play one complete 百鬼棋局 match from lobby to verified rank settlement."""
        game_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{lineup_key}_{uuid.uuid4().hex[:6]}"
        brain = ChessBrain(
            lineup_key=lineup_key,
            use_recommended_badge=use_recommended_badge,
            policy_mode=policy_mode,
            realm_vote=realm_vote,
            auto_refresh_grigri=auto_refresh_grigri,
        )
        started_at = _now_iso()
        t0 = time.monotonic()
        self._stale_slot_misses.clear()
        self._stale_miss_last_round.clear()
        self._round_state_no = -1
        self._round_touched_slots = set()
        self._round_swaps_done = 0
        self._round_repos_done = 0
        self._round_recalls_done = 0
        self._round_board_pop_full = False
        self._round_leveled_in_shop = False
        self._round_just_leveled_for_deploy = False
        self._round_bench_recoveries = 0
        self._round_carry_sell_recoveries = 0
        self._round_stripped_slots = set()
        self._round_stripped_donors = set()
        self._round_verified_slots = set()
        self._unverified_auto_slots = set()
        self._slot_soul_bounces.clear()
        self._unstrippable_probe_cache.clear()
        self._match_emblem_bounces.clear()
        self._saved_specifics_shot = False
        self._saved_hyakki_shot = False
        self._round_bounced_equips = {}
        self._round_full_equip_slots = set()
        self._last_hand_shiki.clear()
        self._bought_since_hand.clear()
        self._match_events = []
        self._active_game_id = game_id

        active_mode = brain.policy_mode if brain.policy_net.loaded else "rule"
        print(
            f"[chess_pro] === Starting match {game_id} | lineup={lineup_key} ({brain.playbook.display_name}) "
            f"| policy={active_mode} ==="
        )
        if not self.device_leased:
            self.wait_until_tomoe1_free()
        lineup_pending = lineup_key == AUTO_LINEUP
        if not lineup_pending and on_lineup_selected is not None:
            on_lineup_selected(brain.playbook.key)
        self._log_event(
            game_id, "game_start", lineup=lineup_key,
            display="AI 自动选择" if lineup_pending else brain.playbook.display_name, policy_mode=active_mode,
        )

        screen = self.ensure_chess_lobby_or_game()
        active_match_screens = {"in_game", "grigri", "discover", "hyakki", "realm_vote"}
        match_screens = active_match_screens | {"matchmaking"}
        match_seen = screen in match_screens
        in_match_seen = screen in active_match_screens
        if self.device_leased and not match_seen and screen != "lobby":
            raise RuntimeError("chess_lobby_unavailable: 未能进入百鬼棋局，请确认游戏已登录且画面可操作")
        if screen == "lobby":
            rgb = self.device.screenshot()
            # v132: Guard against delayed post-game summary screen fading in right after ensure_chess_lobby_or_game
            # (fixes 68a69d tapping 分享 at (1193,629) and recording a fake 0-round rank=4 match!).
            if self.vision.is_result_rank(rgb):
                self._exit_result_rank(rgb)
                screen = self.ensure_chess_lobby_or_game(timeout_s=20.0)
                rgb = self.device.screenshot()
            if screen == "lobby" and self.vision.is_reconnect_confirm_open(rgb):
                self.device.tap(750, 443, after_s=1.2)
                rgb = self.device.screenshot()
                if self.vision.is_reconnect_confirm_open(rgb):
                    self.device.tap(460, 443, after_s=1.0)
                    rgb = self.device.screenshot()
                screen = self.ensure_chess_lobby_or_game(timeout_s=20.0)
                rgb = self.device.screenshot()
            if screen == "lobby" and not self.vision.is_result_rank(rgb):
                if self.debug_shots:
                    self.device.save_screenshot(SHOTS_DIR / "latest_lobby.png", rgb)
                start_pos = self.vision.appear_ui(rgb, "c_chess_start", (1140, 575, 105, 105), 0.72) or CHESS_START_XY
                self.device.tap(*start_pos, after_s=1.2)
                self._log_event(game_id, "clicked_start")

        realm_voted = False
        realm_detected = False
        matchmaking_since: Optional[float] = None
        last_prep_round = 0
        last_battle_shop_round = 0
        missed_prep_battle_rounds: set[int] = set()
        last_gold_change_round = 0
        prev_loop_gold: Optional[int] = None
        max_round = 1
        final_rank: Optional[int] = None
        rank_shot_path: Optional[str] = None
        last_shot_round = 0
        idle_unknowns = 0
        hyakki_own_row: Optional[int] = None
        hyakki_row_round: int = -1

        while time.monotonic() - t0 < max_duration_s:
            rgb = self.device.screenshot()
            handled_wi, rgb = self._handle_wanted_invite(rgb, game_id=game_id, round_no=brain.round_no)
            if handled_wi:
                continue
            if self.vision.is_reconnect_confirm_open(rgb):
                self.device.tap(750, 443, after_s=1.2)
                rgb_rc = self.device.screenshot()
                if self.vision.is_reconnect_confirm_open(rgb_rc):
                    self.device.tap(460, 443, after_s=1.0)
                continue
            obs = self.vision.observe(rgb, read_hp=False, read_board=False)
            match_seen = match_seen or obs.screen in match_screens
            in_match_seen = in_match_seen or obs.screen in active_match_screens
            if obs.screen != "matchmaking":
                matchmaking_since = None

            if obs.specifics_open:
                self.device.tap(*CLOSE_SPECIFICS_XY, after_s=0.14)
                continue

            if obs.screen == "in_game" and self.vision.is_leave_confirm_open(rgb):
                self.device.tap(525, 442, after_s=0.35)
                self._log_event(game_id, "dismissed_leave_confirm")
                continue

            # 1. Game Over / Result Settlement
            if obs.screen == "game_over":
                if not match_seen:
                    # Dismiss leftover result screen from previous match instead of logging a phantom duplicate!
                    leave_pos = self.vision.appear_ui(rgb, "c_chess_leave", (550, 560, 260, 110), 0.72) or CHESS_LEAVE_XY
                    self.device.tap(*leave_pos, after_s=1.2)
                    continue
                rank = obs.game_over_rank or self.vision.read_game_over_rank(rgb)
                if rank is None:
                    # Wait briefly for big calligraphy "第X名" banner to finish fading in!
                    time.sleep(0.75)
                    rgb = self.device.screenshot()
                    rank = self.vision.read_game_over_rank(rgb)
                if rank is not None:
                    final_rank = rank
                shot = SHOTS_DIR / f"{game_id}_gameover_rank{final_rank}.png"
                self.device.save_screenshot(shot, rgb)
                rank_shot_path = str(shot)
                print(f"[chess_pro] GAME OVER detected! rank={final_rank} shot={shot}")
                self._dismiss_game_over(rgb)
                time.sleep(1.2)
                # Also capture result_rank screen for double confirmation
                rgb2 = self.device.screenshot()
                if final_rank is None:
                    final_rank = self.vision.read_game_over_rank(rgb2)
                if self.vision.is_result_rank(rgb2):
                    shot2 = SHOTS_DIR / f"{game_id}_result_rank{final_rank}.png"
                    self.device.save_screenshot(shot2, rgb2)
                    if rank_shot_path is None:
                        rank_shot_path = str(shot2)
                    self._exit_result_rank(rgb2)
                self.ensure_chess_lobby_or_game(timeout_s=35.0)
                break

            if obs.screen == "result_rank":
                if not match_seen:
                    # v132: Dismiss stale post-game summary from previous match instead of logging a phantom duplicate!
                    self._exit_result_rank(rgb)
                    continue
                if final_rank is None:
                    final_rank = self.vision.read_game_over_rank(rgb)
                if final_rank is None:
                    time.sleep(0.75)
                    rgb = self.device.screenshot()
                    final_rank = self.vision.read_game_over_rank(rgb)
                shot = SHOTS_DIR / f"{game_id}_result_rank{final_rank}.png"
                self.device.save_screenshot(shot, rgb)
                rank_shot_path = str(shot)
                print(f"[chess_pro] RESULT RANK detected! rank={final_rank} shot={shot}")
                self._exit_result_rank(rgb)
                if final_rank is None:
                    # Calligraphy banner ("第一名/第三名") can miss OCR; read crisp leaderboard rank right after tapping!
                    time.sleep(1.3)
                    rgb2 = self.device.screenshot()
                    r2 = self.vision.read_game_over_rank(rgb2)
                    if r2 is not None:
                        final_rank = r2
                        shot2 = SHOTS_DIR / f"{game_id}_leaderboard_rank{final_rank}.png"
                        self.device.save_screenshot(shot2, rgb2)
                        rank_shot_path = str(shot2)
                        print(f"[chess_pro] LEADERBOARD RANK confirmed! rank={final_rank} shot={shot2}")
                self.ensure_chess_lobby_or_game(timeout_s=35.0)
                break

            if obs.screen == "courtyard":
                # v138: Recover cleanly when redirected to courtyard (e.g. post-maintenance '进入游戏')!
                idle_unknowns += 1
                if not in_match_seen or idle_unknowns >= 6:
                    print("[chess_pro] Courtyard detected inside match loop -> re-entering 百鬼棋局 lobby!")
                    self.ensure_chess_lobby_or_game(timeout_s=45.0)
                    idle_unknowns = 0
                    continue
                time.sleep(0.6)
                continue

            if obs.screen == "lobby":
                if self.debug_shots:
                    self.device.save_screenshot(SHOTS_DIR / "latest_lobby.png", rgb)
                # If we already played rounds and landed back in lobby, game finished!
                if max_round >= 4 or (self.device_leased and in_match_seen):
                    print(f"[chess_pro] Returned to lobby after round {max_round}, rank={final_rank}")
                    break
                # Still in lobby (e.g. match didn't start yet)
                start_pos = self.vision.appear_ui(rgb, "c_chess_start", (1140, 575, 105, 105), 0.72) or CHESS_START_XY
                self.device.tap(*start_pos, after_s=1.5)
                continue

            if obs.screen == "matchmaking":
                if matchmaking_since is None:
                    matchmaking_since = time.monotonic()
                elif (
                    matchmaking_timeout_s is not None
                    and matchmaking_timeout_s > 0
                    and (time.monotonic() - matchmaking_since) >= float(matchmaking_timeout_s)
                ):
                    cancel_pos = self.vision.appear_ui(rgb, "c_cancel_waiting", (570, 585, 140, 70), 0.72)
                    if cancel_pos is not None:
                        self.device.tap(*cancel_pos, after_s=1.2)
                    matchmaking_since = None
                    self._log_event(game_id, "matchmaking_timeout_retry", timeout_s=float(matchmaking_timeout_s))
                    continue
                time.sleep(0.8)
                continue

            # 2. Realm Vote
            if obs.screen == "realm_vote":
                if not realm_voted:
                    opts = self.vision.scan_realm_vote(rgb)
                    if opts:
                        vote = brain.choose_realm_vote(opts)
                        if vote:
                            rname, rxy = vote
                            self.device.tap(*rxy, after_s=0.5)
                            realm_voted = True
                            self._log_event(game_id, "realm_vote", voted=rname, options=list(opts.keys()))
                            if self.debug_shots:
                                self.device.save_screenshot(SHOTS_DIR / f"{game_id}_realm_vote.png", rgb)
                        else:
                            realm_voted = True
                            self._log_event(game_id, "realm_vote_skipped", pref=brain.realm_vote, options=list(opts.keys()))
                time.sleep(0.6)
                continue

            # 3. Grigri & Discover popups
            if obs.screen == "grigri":
                missed_prep_battle_rounds.clear()
                if self.debug_shots:
                    self.device.save_screenshot(SHOTS_DIR / f"{game_id}_grigri_r{brain.round_no}.png", rgb)
                self._handle_grigri(game_id, brain, rgb)
                continue

            if obs.screen == "discover":
                missed_prep_battle_rounds.clear()
                self._handle_discover_popup(game_id, brain, rgb)
                continue

            # 4. Hyakki Draft ('鬼' — R6/R12/R18/R24/R30 bean-throwing)
            # v162a: Calibrated right-to-left lead-aiming (226 px/s) + single-OCR fresh-frame capture!
            # Fixes 16.2% hit rate caused by 2.2s stale observe()+3x OCR lag firing ~450px behind targets!
            if obs.screen == "hyakki":
                missed_prep_battle_rounds.clear()
                if obs.round_no:
                    brain.update_hud(round_no=obs.round_no)
                    max_round = max(max_round, brain.round_no)
                if self.debug_shots and not self._saved_hyakki_shot:
                    self._saved_hyakki_shot = True
                    self.device.save_screenshot(SHOTS_DIR / f"{game_id}_hyakki_r{brain.round_no}.png", rgb)
                if hyakki_row_round != brain.round_no:
                    hyakki_own_row = self.vision.detect_hyakki_own_row(rgb)
                    hyakki_row_round = brain.round_no
                if hyakki_own_row is not None:
                    our_turn = not self.vision.is_hyakki_row_locked(rgb, hyakki_own_row)
                else:
                    our_turn, _ = self.vision.scan_hyakki(rgb)
                if our_turn:
                    # v167: Capture a fresh RAW frame (skips wanted-invite popup overhead during bean-throwing!)
                    # and start dt_s RIGHT AFTER frame capture so lead-aiming never over-leads by capture latency!
                    rgb_hk = self.device._raw_screenshot() if hasattr(self.device, "_raw_screenshot") else self.device.screenshot()
                    t_cap = time.monotonic()
                    loot = self.vision.scan_hyakki_loot_fast(rgb_hk)
                    if loot:
                        best = brain.choose_hyakki_loot(loot, remaining_s=obs.remaining_s)
                        if best:
                            dt_s = time.monotonic() - t_cap
                            # v168c (fixes 3e5523 R24 dt_ms=3178ms firing 786px left at empty air!):
                            # Skip CPU-stalled stale OCR frames so next 0.10s tick captures a clean fresh frame!
                            if dt_s <= 0.90:
                                bx_lead, by_lead = brain.predict_hyakki_lead_xy(best["xy"], dt_s)
                                if bx_lead >= 75:
                                    # Synchronized 3-tap moving lead burst tracking 226 px/s leftward walk!
                                    self.device.tap(min(1080, bx_lead), by_lead, after_s=0.10)
                                    self.device.tap(max(65, min(1080, bx_lead - 32)), by_lead, after_s=0.10)
                                    self.device.tap(max(65, min(1080, bx_lead - 64)), by_lead, after_s=0.14)
                                    brain.stats["hyakki_picks"] += 1
                                    self._log_event(
                                        game_id, "hyakki_pick", round=brain.round_no,
                                        picked=best, lead_xy=[bx_lead, by_lead], dt_ms=int(dt_s * 1000),
                                    )
                    elif obs.remaining_s is not None and obs.remaining_s <= 6:
                        # Emergency center grab if OCR missed loot text
                        self.device.tap(540, 440, after_s=0.25)
                time.sleep(0.10)
                continue

            # 5. Main In-Game Loop ('备' / '战' / '待')
            if obs.screen == "in_game":
                idle_unknowns = 0
                brain.update_hud(
                    round_no=obs.round_no,
                    gold=obs.gold,
                    level=obs.level,
                    exp_cur=obs.exp_cur,
                    exp_max=obs.exp_max,
                )
                max_round = max(max_round, brain.round_no)

                # Detect confirmed realm during R1-R3
                if not realm_detected and (obs.round_no is None or obs.round_no <= 3):
                    conf_realm = self.vision.detect_confirmed_realm(rgb)
                    if conf_realm:
                        brain.set_realm(conf_realm)
                        realm_detected = True
                        self._log_event(
                            game_id, "realm_confirmed", realm=conf_realm, no_interest=brain.no_interest_realm
                        )
                        print(f"[chess_pro] Confirmed realm: {conf_realm} (no_interest={brain.no_interest_realm})")

                # Periodic milestone debug screenshots
                if self.debug_shots and brain.round_no in (1, 5, 11, 15, 20, 25) and brain.round_no != last_shot_round:
                    last_shot_round = brain.round_no
                    self.device.save_screenshot(SHOTS_DIR / f"{game_id}_r{brain.round_no}.png", rgb)

                if obs.mode == "备":
                    missed_prep_battle_rounds.clear()
                    if obs.gold is not None:
                        prev_loop_gold = obs.gold
                        last_gold_change_round = obs.round_no or brain.round_no
                    if lineup_pending:
                        if obs.remaining_s is not None and obs.remaining_s <= 5:
                            time.sleep(0.25)
                            continue
                        lineup_key = self._choose_opening_lineup(game_id, brain, rgb)
                        lineup_pending = False
                        if on_lineup_selected is not None:
                            on_lineup_selected(lineup_key)
                    cur_r = obs.round_no or brain.round_no
                    is_new_prep = cur_r != last_prep_round
                    if is_new_prep:
                        last_prep_round = cur_r
                        # Step A: Board management, discover cards, initial deploy & bounded soul equips
                        # Skip heavy read_left_bonds & cap equip ops in Step A so Step B has maximum prep time to level/roll!
                        hand = self._do_board_management(game_id, brain, allow_deploy=True, read_bonds=False, pre_shop=True)
                        # Step B: Open shop -> buy + dynamic economy (level / refresh / ALL-IN)
                        # v123: Reserve >=8s at R12+ (7s at HP<=26 big roll; 5s at HP<=18 1-hit survival so we never die holding 12g!)
                        min_rem_b = 4
                        if cur_r >= 12:
                            if brain.hp <= 15 and brain.gold >= 24:
                                min_rem_b = 3
                            elif brain.hp <= 18:
                                min_rem_b = 5
                            elif brain.hp <= 26 and brain.gold >= 40:
                                min_rem_b = 4
                            elif brain.gold >= 70:
                                min_rem_b = 4
                            elif brain.gold >= 60:
                                min_rem_b = 5
                            elif cur_r in (15, 21, 27) and brain.gold >= 30:
                                min_rem_b = 5
                            elif brain.hp <= 26 and brain.gold >= 24:
                                min_rem_b = 6
                            elif cur_r >= 17 and brain.gold >= 40:
                                min_rem_b = 6
                            else:
                                min_rem_b = 8
                        bought_or_rolled = self._do_shop_and_economy(
                            game_id,
                            brain,
                            phase_mode="备",
                            min_rem_s=min_rem_b,
                            hand_size_est=len(hand),
                            initial_hand=hand,
                        )
                        # Step C: ALWAYS run final deploy, worker swap, soul strip/equip & interest sells before combat!
                        # (Step A is now ultra-fast bench-prep only, so Step C executes swaps/equips on the final post-roll board.)
                        self._do_board_management(game_id, brain, allow_deploy=True, read_bonds=True)
                        s = brain.board_strength_summary()
                        bonds_str = " ".join(
                            f"{b}={c}" for b, c in sorted(brain.active_bond_counts().items(), key=lambda x: -x[1])[:4]
                        )
                        p1st = int(round(brain.predict_win_prob() * 100.0))
                        print(
                            f"[chess_pro] R{brain.round_no:02d} prep done | Lv{brain.level} "
                            f"G={brain.gold}/{brain.max_interest_gold} HP={brain.hp} "
                            f"streak={brain.streak:+d} alive={brain.alive_players} "
                            f"board={s['n_units']}({s['n_2star']}x2*,{s['n_3star']}x3*) "
                            f"P1st={p1st}% [{bonds_str}]"
                        )
                    else:
                        # Prep already completed for this round — NEVER loop board deploy/swap repeatedly!
                        time.sleep(0.55)
                    continue

                if obs.mode == "战":
                    if lineup_pending:
                        time.sleep(0.55)
                        continue
                    cur_r = obs.round_no or brain.round_no
                    if obs.gold is not None:
                        if prev_loop_gold is not None and obs.gold != prev_loop_gold:
                            last_gold_change_round = cur_r
                            missed_prep_battle_rounds.clear()
                        prev_loop_gold = obs.gold
                    # v143b: Spectator-mode detector (fixes 92c852 17 rounds, fcf366 9 rounds, 96ef58 5 rounds
                    # stuck spectating after accidental '继续观战' tap!): if 2+ distinct non-Hyakki rounds advance
                    # straight into '战' with zero '备' prep phases and frozen gold, exit spectator mode cleanly!
                    if (
                        last_prep_round >= 4
                        and cur_r >= 10
                        and cur_r > last_prep_round
                        and cur_r not in (6, 12, 18, 24, 30)
                        and cur_r > last_gold_change_round
                    ):
                        missed_prep_battle_rounds.add(cur_r)
                        if len(missed_prep_battle_rounds) >= 2:
                            time.sleep(0.55)
                            rgb_sp = self.device.screenshot()
                            obs_sp = self.vision.observe(rgb_sp, read_hp=False, read_board=False)
                            if obs_sp.screen == "in_game" and obs_sp.mode == "战":
                                self._log_event(
                                    game_id, "spectator_exit_triggered",
                                    round=cur_r, last_prep_round=last_prep_round,
                                    missed_rounds=sorted(missed_prep_battle_rounds),
                                )
                                print(
                                    f"[chess_pro] Spectator mode detected (R{cur_r}, last prep R{last_prep_round}, "
                                    f"frozen gold={obs.gold}) -> exiting to lobby!"
                                )
                                self.device.tap(32, 34, after_s=0.95)
                                rgb_cf = self.device.screenshot()
                                boxes_cf = self.vision.ocr_boxes(rgb_cf, (280, 380, 720, 150), min_score=0.60)
                                confirmed_sp = False
                                for text_cf, _, (x0, y0, x1, y1) in boxes_cf:
                                    if any(k in text_cf for k in ("确定", "确认", "返回大厅", "退出")):
                                        self.device.tap((x0 + x1) // 2, (y0 + y1) // 2, after_s=1.4)
                                        confirmed_sp = True
                                        break
                                if not confirmed_sp and self.vision.is_leave_confirm_open(rgb_cf):
                                    self.device.tap(755, 442, after_s=1.4)
                                missed_prep_battle_rounds.clear()
                                continue
                    # v143b prevention: skip late battle-phase bench/shop taps when dying (HP<=15, rem<=14)
                    # so a late tap never accidentally hits '继续观战' when the death banner pops up!
                    near_death_battle_end = bool(
                        brain.hp <= 15 and obs.remaining_s is not None and obs.remaining_s <= 14
                    )
                    if (
                        not near_death_battle_end
                        and cur_r != last_battle_shop_round
                        and (obs.remaining_s is None or obs.remaining_s >= 8)
                    ):
                        last_battle_shop_round = cur_r
                        # Clean bench first if needed, then buy targets & close shop cleanly!
                        hand_battle = self._do_board_management(game_id, brain, allow_deploy=False)
                        self._do_shop_and_economy(
                            game_id, brain, phase_mode="战", min_rem_s=6, hand_size_est=len(hand_battle)
                        )
                        if not self.vision.is_game_over(self.device.screenshot()):
                            self.ensure_shop_state(want_open=False)
                    time.sleep(0.55)
                    continue

                time.sleep(0.45)
                continue

            # Unknown transitional frame (loading screen / animation / rank-up celebration)
            idle_unknowns += 1
            if idle_unknowns >= 10 and idle_unknowns % 6 == 0:
                pos = self.vision.appear_ui(rgb, "c_use_soul", (995, 135, 195, 65), 0.72)
                if pos is not None:
                    self.device.tap(*pos, after_s=0.4)
                else:
                    boxes = self.vision.ocr_boxes(rgb, (160, 350, 960, 360), min_score=0.65)
                    joined = "".join(t for t, _, _ in boxes)
                    in_courtyard = any(k in joined for k in ("探索", "召唤", "阴阳寮", "花合战", "式神录"))
                    if "进入游戏" in joined:
                        print("[chess_pro] Title screen ('进入游戏') detected -> tapping to enter courtyard!")
                        self.device.tap(640, 595, after_s=6.0)
                        idle_unknowns = 0
                    elif in_courtyard and (not in_match_seen or idle_unknowns >= 16):
                        print("[chess_pro] Courtyard OCR detected inside match loop -> re-entering 百鬼棋局 lobby!")
                        self.ensure_chess_lobby_or_game(timeout_s=45.0)
                        idle_unknowns = 0
                    elif not in_courtyard and any(
                        k in joined
                        for k in (
                            "初心", "初段", "通艺", "卓绝", "名家", "名士", "大名士", "无双", "弈师", "宗师",
                            "段位", "百鬼积分", "/100", "/200", "/300",
                            "点击", "返回大厅", "继续",
                        )
                    ):
                        self.device.tap(640, 500, after_s=1.0)
                    elif not in_courtyard and not joined.strip() and not in_match_seen and idle_unknowns >= 16:
                        # v141.1: Dismiss stuck blank rank-change intro screen safely via center tap!
                        self.device.tap(640, 360, after_s=1.2)
                        idle_unknowns = 0
                    elif idle_unknowns >= 18 and idle_unknowns % 12 == 0:
                        # Self-healing crash recovery on the active device: if Onmyoji crashed back to
                        # Android launcher, automatically relaunch it so a match never stalls on desktop!
                        try:
                            import subprocess
                            target_serial = str(getattr(self.device, "serial", ALLOWED_SERIAL) or ALLOWED_SERIAL)
                            adb_exe = str(getattr(self.device, "adb_path", "") or "")
                            if not adb_exe or not Path(adb_exe).is_file():
                                fallback_adb = Path(r"D:\MuMuPlayer\nx_main\adb.exe")
                                adb_exe = str(fallback_adb) if fallback_adb.is_file() else ""
                            if adb_exe:
                                chk = subprocess.run(
                                    [adb_exe, "-s", target_serial, "shell", "dumpsys", "window"],
                                    capture_output=True, text=True, timeout=8,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                )
                                win_out = chk.stdout or ""
                                fg_lines = [ln for ln in win_out.splitlines() if "mCurrentFocus" in ln or "mFocusedApp" in ln]
                                if fg_lines and not any("onmyoji" in ln.lower() for ln in fg_lines):
                                    print(f"[chess_pro] Onmyoji not in foreground on {target_serial} -> auto-relaunching client!")
                                    subprocess.run(
                                        [
                                            adb_exe, "-s", target_serial, "shell", "monkey",
                                            "-p", "com.netease.onmyoji.wyzymnqsd_cps",
                                            "-c", "android.intent.category.LAUNCHER", "1",
                                        ],
                                        capture_output=True, text=True, timeout=10,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                    )
                                    time.sleep(12.0)
                                    idle_unknowns = 0
                        except Exception:
                            pass
            time.sleep(0.5)

        duration_s = round(time.monotonic() - t0, 1)
        summary = brain.board_strength_summary()
        record = {
            "game_id": game_id,
            "started_at": started_at,
            "finished_at": _now_iso(),
            "duration_s": duration_s,
            "lineup": None if lineup_pending else lineup_key,
            "display_name": None if lineup_pending else brain.playbook.display_name,
            "realm": brain.realm,
            "no_interest_realm": brain.no_interest_realm,
            "rank": final_rank,
            "max_round": max_round,
            "final_level": brain.level,
            "final_gold": brain.gold,
            "final_hp": brain.hp,
            "final_alive": brain.alive_players,
            "board_summary": summary,
            "board_units": [
                {"slot": s, "romaji": u.romaji, "star": u.star, "souls": u.souls}
                for s, u in sorted(brain.board.items())
            ],
            "stats": dict(brain.stats),
            "rank_screenshot": rank_shot_path,
        }
        if not lineup_pending and (final_rank is not None or max_round >= 12):
            postmortem_summary = None
            if final_rank != 1:
                try:
                    pm = record_postmortem(record, self._match_events)
                    if pm is not None:
                        pm_metrics = pm.get("metrics") or {}
                        postmortem_summary = {
                            "findings": [f["code"] for f in (pm.get("findings") or [])[:5]],
                            "top_actions": (pm.get("top_actions") or [])[:3],
                            "deploy_bounce_rate": pm_metrics.get("deploy_bounce_rate"),
                            "equip_bounce_rate": pm_metrics.get("equip_bounce_rate"),
                            "est_wasted_prep_s": pm_metrics.get("est_wasted_prep_s"),
                        }
                        record["postmortem"] = postmortem_summary
                        top_titles = "；".join(f["title"] for f in (pm.get("findings") or [])[:3]) or "无显著硬伤"
                        print(
                            f"[chess_pro] [自动复盘] rank={final_rank} 未登顶 | 问题={top_titles} "
                            f"| 报告已写入 models/chess_pro_postmortem_latest.md"
                        )
                except Exception as pm_exc:  # noqa: BLE001
                    print(f"[chess_pro] [自动复盘] 生成失败: {pm_exc}")
            _append_jsonl(GAMES_LOG, record)
            ledger = update_ledger(record)
            print(
                f"[chess_pro] === Match {game_id} finished | lineup={lineup_key} rank={final_rank} "
                f"R{max_round} Lv{brain.level} {duration_s}s | total_1st={ledger['total_first_places']} "
                f"lineups_1st={ledger['lineups_won_first']} ==="
            )
        # v182a: Force cyclic/OpenCV buffer cleanup between games to avoid long-run cv::OutOfMemoryError!
        self._match_events.clear()
        gc.collect()
        return record


def run_calibrate() -> int:
    """Read-only live calibration check on tomoe1 (ZERO touches/clicks!)."""
    with Tomoe1Device(serial=ALLOWED_SERIAL, instance=ALLOWED_INSTANCE, read_only=True) as dev:
        ok_cal = dev.calibrate_color_order()
        t0 = time.monotonic()
        rgb = dev.screenshot()
        cap_ms = (time.monotonic() - t0) * 1000.0
        vis = ChessVision()
        t1 = time.monotonic()
        obs = vis.observe(rgb, read_hp=True, read_board=True)
        obs_ms = (time.monotonic() - t1) * 1000.0
        out_path = SHOTS_DIR / f"calibrate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        dev.save_screenshot(out_path, rgb)

        print("=== CHESS_PRO LIVE CALIBRATION (READ-ONLY) ===")
        print(f"  device         : {dev.serial} (VM {dev.instance})")
        print(f"  nemu_handle    : {dev._handle} | color_calibrated={ok_cal} | is_rgba={dev._nemu_is_rgba}")
        print(f"  capture_ms     : {cap_ms:.1f} ms | shape={rgb.shape}")
        print(f"  observe_ms     : {obs_ms:.1f} ms")
        print(f"  templates      : ui={len(vis.ui)} hand={len(vis.hand_shiki)} store={len(vis.store_shiki)} souls={len(vis.hand_souls)} grigri={len(vis.grigri_icons)} nav={len(vis.nav_ui)}")
        print(f"  observation    : {obs}")
        if obs.screen == "in_game":
            if obs.shop_open:
                shop = vis.scan_shop(rgb)
                print(f"  shop_cards     : {[(c.slot, c.name, c.price, c.source, round(c.score, 2)) for c in shop]}")
            else:
                hand = vis.scan_hand(rgb)
                print(f"  hand_cards     : {[(c.kind, c.display, c.xy) for c in hand]}")
        print(f"  saved_shot     : {out_path}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Championship 百鬼棋局 AI Runner (tomoe1 only)")
    parser.add_argument("--calibrate", action="store_true", help="Read-only live frame & OCR calibration check")
    parser.add_argument("--lineup", type=str, default=None, help=f"Play a single lineup ({AUTO_LINEUP},{','.join(PLAYBOOKS)})")
    parser.add_argument("--games", type=int, default=1, help="Number of games for --lineup mode")
    parser.add_argument(
        "--campaign",
        type=str,
        default=None,
        help="Comma-separated lineups to win 1st place across (e.g. arakawa,mingfu,haiguo,hanshuang,dajiangshan)",
    )
    parser.add_argument("--max-per-lineup", type=int, default=4, help="Max attempts per lineup in --campaign mode")
    parser.add_argument("--use-rec-badge", action="store_true", help="Honor in-game '荐' recommendation badges")
    parser.add_argument(
        "--target-top2",
        action="store_true",
        help="In --lineup auto mode, dynamically focus ONLY on lineups that have not yet achieved <= 2nd place",
    )
    parser.add_argument(
        "--target-1st",
        action="store_true",
        help="Auto-exit once the selected lineup (or all 10 lineups in --lineup auto mode) achieves 1st place",
    )
    parser.add_argument(
        "--policy-mode",
        type=str,
        default="hybrid",
        choices=("hybrid", "neural", "rule"),
        help="Decision engine mode: hybrid (small-model + safety), neural (pure small-model), rule (baseline)",
    )
    parser.add_argument(
        "--realm-vote",
        type=str,
        default="auto",
        help="Opening realm vote preference: auto | none | specific realm name (e.g. 孔雀国, 常世之国)",
    )
    parser.add_argument(
        "--no-refresh-grigri",
        action="store_true",
        help="Disable automatic free refresh on low-scoring grigris",
    )
    args = parser.parse_args(argv)

    if args.calibrate:
        return run_calibrate()

    # Single-instance OS mutex so two chess_pro.runner processes NEVER fight over tomoe1 touches!
    import msvcrt
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = DATA_DIR / "runner.lock"
    lock_fh = lock_path.open("a+b")
    lock_fh.seek(0, 2)
    if lock_fh.tell() == 0:
        lock_fh.write(b"0")
        lock_fh.flush()
    lock_fh.seek(0)
    try:
        msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lock_fh.close()
        print(f"[chess_pro] Another chess_pro.runner already owns tomoe1 ({lock_path} locked); exiting cleanly.")
        return 0

    try:
        with Tomoe1Device(serial=ALLOWED_SERIAL, instance=ALLOWED_INSTANCE, read_only=False) as dev:
            dev.calibrate_color_order()
            vis = ChessVision()
            runner = LiveChessRunner(dev, vis, debug_shots=True, target_top2=args.target_top2)

            if args.campaign:
                keys = [k.strip() for k in args.campaign.split(",") if k.strip()]
                for key in keys:
                    get_playbook(key)  # Validate upfront
                for key in keys:
                    ledger = load_ledger()
                    if ledger.get("by_lineup", {}).get(key, {}).get("first_places", 0) > 0:
                        print(f"[chess_pro] Lineup {key} ALREADY has verified 1st place! Skipping to next.")
                        continue
                    for attempt in range(1, args.max_per_lineup + 1):
                        for _retry in range(2):
                            print(f"[chess_pro] Campaign target={key} attempt {attempt}/{args.max_per_lineup} mode={args.policy_mode}")
                            rec = runner.play_single_game(
                                key,
                                use_recommended_badge=args.use_rec_badge,
                                policy_mode=args.policy_mode,
                                realm_vote=args.realm_vote,
                                auto_refresh_grigri=not args.no_refresh_grigri,
                            )
                            if not (rec.get("max_round", 0) <= 2 and rec.get("duration_s", 999) < 60.0):
                                break
                            print(f"[chess_pro] Settlement transition artifact skipped ({rec.get('duration_s')}s), retrying {key}...")
                            time.sleep(2.0)
                        if rec.get("rank") == 1:
                            print(f"[chess_pro] VICTORY! {key} ({get_playbook(key).display_name}) WON 1ST PLACE!")
                            break
                        time.sleep(2.0)
                return 0

            key = args.lineup or "arakawa"
            for i in range(args.games):
                rec = runner.play_single_game(
                    key,
                    use_recommended_badge=args.use_rec_badge,
                    policy_mode=args.policy_mode,
                    realm_vote=args.realm_vote,
                    auto_refresh_grigri=not args.no_refresh_grigri,
                )
                if args.target_1st and rec.get("rank") == 1:
                    if key != AUTO_LINEUP:
                        print(f"[chess_pro] 1ST PLACE CLEARED for {key}! rank=1")
                        break
                    if len(load_ledger().get("lineups_won_first", [])) >= len(PLAYBOOKS):
                        print("[chess_pro] ALL 10/10 LINEUPS ACHIEVED 1ST PLACE!")
                        break
                if args.target_top2 and rec.get("rank") in (1, 2):
                    if key != AUTO_LINEUP:
                        print(f"[chess_pro] TOP-2 CLEARED for {key}! rank={rec.get('rank')}")
                        break
                    if all(
                        (load_ledger().get("by_lineup", {}).get(k, {}).get("best_rank") or 99) <= 2
                        for k in PLAYBOOKS
                    ):
                        print("[chess_pro] ALL 10/10 LINEUPS ACHIEVED TOP-2!")
                        break
                if i + 1 < args.games:
                    time.sleep(2.0)
        return 0
    finally:
        try:
            lock_fh.seek(0)
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        lock_fh.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except StopRequested as exc:
        print(f"[chess_pro] Stopped cleanly: {exc}")
        raise SystemExit(0)
    except Exception as exc:
        print(f"[chess_pro] ERROR: {exc}", flush=True)
        traceback.print_exc()
        raise SystemExit(1)
