"""百鬼棋局外部知识源: 把网络攻略转成可训练/可服务的策略先验.

这是 RL 闭环之外的"并行老师" (human prior):
  * gen_synthetic_policy_samples()  -> 由攻略规则生成 (典型局面 -> 人类推荐动作)
                                      的低成本合成样本, 以低权重混入策略头训练,
                                      专门补 refresh / level_up 等稀疏类.
  * knowledge_action()              -> 决策期启发式; 当 RL 置信度低时作兜底,
                                      让顾问在稀疏/未知局面仍有据可依.

所有外部知识都经晋升闸 (should_promote) 保护: 合成样本权重低, 且候选模型
不得比在役模型退化, 所以知识只能"引导"不能"污染"已学好的策略.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CORPUS_PATH = ROOT / "knowledge" / "bai_gui_qiju_corpus.json"

# 同步到 trace.chess_features.ACTIONS 的顺序
ACTION_NAMES = ("buy", "refresh", "level_up", "deploy", "equip_soul", "bean")
_idx = {a: i for i, a in enumerate(ACTION_NAMES)}

# RL 置信度低于此阈值时, 顾问改用知识兜底 (仅填补 RL 的薄弱处)
KNOWLEDGE_CONF_THRESHOLD = 0.35
# 合成知识样本在策略训练中的相对权重 (远低于真实确认样本)
SYNTHETIC_WEIGHT = 0.3


def load_corpus(path: Path | None = None) -> dict:
    p = path or CORPUS_PATH
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


_CORPUS = load_corpus()


def _milestones() -> list[dict]:
    """Return the corpus leveling milestones, sorted by round.

    The old ``recommended_level_by_round`` table was applied to single rounds
    but its values look like stage targets (round 7 -> level 8), which would
    spend all early economy on levels.  The S4 corpus replaces it with explicit
    milestones and keeps the old table only as a deprecated reference.
    """
    plan = (_CORPUS.get("rules") or {}).get("leveling_plan") or {}
    out = []
    for item in plan.get("milestones") or []:
        try:
            target = int(item["target_level"])
            out.append({
                "round": int(item["round"]),
                "target_level": target,
                "aggressive_target_level": int(item.get("aggressive_target_level", target)),
                "reserve_gold": int(item.get("reserve_gold", 0)),
            })
        except Exception:
            continue
    out.sort(key=lambda x: x["round"])
    return out


def _target_level(round_no: int) -> int:
    """Conservative population target for a single round (not a big stage)."""
    target = 2
    for m in _milestones():
        if round_no >= m["round"]:
            target = m["target_level"]
        else:
            break
    return target


def _aggressive_target_level(round_no: int) -> int:
    """Guide high-roll target (e.g. round 15 -> 8); not the default fallback."""
    target = 2
    for m in _milestones():
        if round_no >= m["round"]:
            target = m["aggressive_target_level"]
        else:
            break
    return target


def _reserve_gold(round_no: int) -> int:
    table = (_CORPUS.get("rules") or {}).get("economy_reserve_by_phase") or {}
    if round_no >= 15:
        key = "late_15_plus"
    elif round_no >= 8:
        key = "mid_8_14"
    else:
        key = "early_1_7"
    try:
        return int(table.get(key, 30))
    except Exception:
        return 30


def _count(value, fallback=None) -> int:
    """Best-effort count for a field that may be an int or a card list."""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value)
    try:
        return int(value)
    except Exception:
        pass
    if fallback is not None:
        if isinstance(fallback, (list, tuple, dict, set)):
            return len(fallback)
        try:
            return int(fallback)
        except Exception:
            pass
    return 0


def _make_event(gold=0, level=1, round_no=1, board_count=0, deployed_count=0,
                shop_filled=0, shop_target_hits=0, hand_soul=0, grigri=0,
                lineup="", avg_price=3.0, mode="战", phase="await_preparation"):
    """Build a fake traced event shaped exactly like a real one, so vectorize()
    yields a state vector identical in layout to the live training data."""
    return {
        "observation": {
            "round_no": round_no, "level": level, "gold": gold,
            "remaining_seconds": 30, "in_game": True,
            "grigri_visible": bool(grigri), "mode": mode,
        },
        "board": {
            "lineup": [lineup] if lineup else [],
            "deployed_positions": list(range(int(deployed_count))),
            "board_count": int(board_count),
            "deployed_count": int(deployed_count),
        },
        "hand": {"shikigami": board_count, "souls": hand_soul, "unknown": 0},
        "flags": {"economy_pending": False, "formation_pending": False,
                  "shop_assumed_open": True},
        "lineup": lineup,
        "shop": {
            "filled": shop_filled, "target_hits": shop_target_hits,
            "max_price": avg_price, "min_price": 1.0, "avg_price": avg_price,
        },
        "phase": phase,
    }


def _grid(**kw):
    """Cartesian-ish small expansion of one scenario into several samples."""
    keys = list(kw.keys())
    import itertools
    vals = [kw[k] if isinstance(kw[k], (list, tuple)) else [kw[k]] for k in keys]
    for combo in itertools.product(*vals):
        yield dict(zip(keys, combo))


def gen_synthetic_policy_samples(lineups, weight: float = SYNTHETIC_WEIGHT,
                                 n_per_class: int = 40):
    """Generate (X, y, w) synthetic knowledge-labeled samples.

    Each sample is a prototypical board position labeled by the human rules in
    the corpus. They bootstrap classes the live RL loop rarely confirms (e.g.
    refresh / level_up) without ever overriding confirmed transitions.
    """
    from trace.chess_features import vectorize

    rows = []  # (state_vec, action_idx, weight)
    scenarios = []

    # buy: 商店有目标卡, 金币够买; 前期也允许买强力打工卡
    scenarios += [("buy", e) for e in _grid(
        round_no=[2, 4, 6, 8, 10], gold=[50, 35, 20], level=[2, 4, 6],
        board_count=[2, 4, 6], deployed_count=[2, 4, 6],
        shop_filled=[3, 5], shop_target_hits=[1, 2], hand_soul=0, grigri=0,
        avg_price=[3.0, 4.0])]
    # refresh: 6回目后商店满但无目标卡 -> 小D找体系件 (前5回目不空刷)
    scenarios += [("refresh", e) for e in _grid(
        round_no=[6, 8, 10, 12], level=[4, 5, 6, 7], gold=[55, 40, 25],
        board_count=[4, 6], deployed_count=[4, 6],
        shop_filled=[5], shop_target_hits=[0], hand_soul=0, grigri=0,
        avg_price=[3.0])]
    # level_up: 人口低于 leveling_plan 里程碑, 且金币留出缓冲
    scenarios += [("level_up", e) for e in _grid(
        round_no=[5, 7, 9, 11, 15], level=[2, 3, 4, 5, 6, 7],
        gold=[45, 30, 20], board_count=[4, 6], deployed_count=[3, 5],
        shop_filled=[3], shop_target_hits=[0, 1], hand_soul=0, grigri=0,
        avg_price=[3.0])]
    # deploy: 有式神未上阵
    scenarios += [("deploy", e) for e in _grid(
        round_no=[2, 4, 6, 9], gold=[30, 10], level=[3, 5, 7],
        board_count=[5, 7], deployed_count=[2, 4],
        shop_filled=[3], shop_target_hits=[0], hand_soul=0, grigri=0,
        avg_price=[3.0])]
    # equip_soul: 手里有御魂且已上阵
    scenarios += [("equip_soul", e) for e in _grid(
        round_no=[3, 5, 7, 10], gold=[30, 10], level=[4, 6, 8],
        board_count=[4, 6], deployed_count=[4, 6],
        shop_filled=[3], shop_target_hits=[0], hand_soul=[1, 2], grigri=0,
        avg_price=[3.0])]
    # bean: 豆子可用
    scenarios += [("bean", e) for e in _grid(
        round_no=[3, 5, 7, 10], gold=[30, 10], level=[4, 6, 8],
        board_count=[4, 6], deployed_count=[4, 6],
        shop_filled=[3], shop_target_hits=[0], hand_soul=0, grigri=1,
        avg_price=[3.0])]

    per_class = {}
    for label, kw in scenarios:
        # A level_up label must actually be below the current milestone.
        # Round 15 is the special "sell workers and push 8" node, but only
        # when the heuristic's level/gold gates are satisfied; otherwise the
        # conservative target applies.
        if label == "level_up":
            target = _target_level(kw["round_no"])
            if (kw["round_no"] == 15 and kw["level"] >= 5
                    and kw["gold"] >= 30):
                target = _aggressive_target_level(15)
            if kw["level"] >= target or kw["gold"] < 12:
                continue
        per_class[label] = per_class.get(label, 0) + 1
        if per_class[label] > n_per_class:
            continue
        ev = _make_event(**kw)
        try:
            vec = vectorize(ev, lineups)
        except Exception:
            continue
        rows.append((np.asarray(vec, dtype=np.float64),
                     _idx[label], float(weight)))

    if not rows:
        return None, None, None
    X = np.stack([r[0] for r in rows])
    y = np.asarray([r[1] for r in rows], dtype=np.int64)
    w = np.asarray([r[2] for r in rows], dtype=np.float64)
    return X, y, w


def knowledge_action(event: dict) -> dict:
    """Heuristic advisor from the corpus. Returns {action, confidence, reason}.

    Used by ChessAdvisor as a fallback when the RL brain is uncertain. Pure
    read-only; never raises.

    Notes for S4 live traces:
      * ``level`` is frequently null in chess_control events; treating null as
        level 1 caused bogus level_up calls.  We return no level action when
        the level is unknown.
      * ``board.lineup`` is not always populated even when ``board_count`` is;
        prefer the explicit counts, then fall back to list lengths.
      * The old round->level table was a stage table.  Use the corpus
        ``leveling_plan`` milestones, which keep the early economy intact.
    """
    try:
        obs = event.get("observation") or {}
        board = event.get("board") or {}
        hand = event.get("hand") or {}
        shop = event.get("shop") or {}

        gold = max(0.0, float(obs.get("gold") or 0))
        level_raw = obs.get("level")
        level = None
        if level_raw is not None:
            try:
                level = int(level_raw)
            except Exception:
                level = None
        round_no = max(1, int(obs.get("round_no") or 1))
        grigri = bool(obs.get("grigri_visible"))

        deployed = max(_count(board.get("deployed_count")),
                       _count(board.get("deployed_positions")))
        board_count = max(_count(board.get("board_count")),
                          _count(board.get("lineup")))
        hand_soul = _count(hand.get("souls"))
        target_hits = int(shop.get("target_hits") or 0)
        filled = int(shop.get("filled") or 0)
        avg_price = float(shop.get("avg_price") or 3.0)

        if hand_soul > 0 and deployed > 0:
            return {"action": "equip_soul", "confidence": 0.6,
                    "reason": "手里有御魂且已上阵, 给核心装魂强化战力"}
        if grigri:
            return {"action": "bean", "confidence": 0.5,
                    "reason": "豆子可用, 消耗换资源/经验"}
        if deployed < board_count:
            return {"action": "deploy", "confidence": 0.7,
                    "reason": f"有{board_count - deployed}个式神未上阵, 先部署"}

        # 15回目逢魔是锁血节点, 但攻略的"冲8"是高ROLL线:
        # 只有已有5人口且金币>=30才尝试, 避免把普通局的经济打空.
        if (round_no == 15 and level is not None and level >= 5
                and level < _aggressive_target_level(15) and gold >= 30):
            return {"action": "level_up", "confidence": 0.7,
                    "reason": ("15回目逢魔节点, 人口>=5且金币>=30, "
                               "按攻略高ROLL线冲8人口锁血")}

        # 用 S4 leveling_plan 的保守里程碑, 不在前4回目主动升级.
        if level is not None and round_no >= 5:
            target = _target_level(round_no)
            if level < target:
                reserve = _reserve_gold(round_no)
                floor = max(12.0, reserve * 0.5)
                if gold >= floor and (gold - 4.0) >= reserve * 0.4:
                    return {"action": "level_up", "confidence": 0.6,
                            "reason": (f"人口{level}低于回目{round_no}目标{target}, "
                                       f"保留{reserve}金缓冲后升级")}

        # 有目标体系卡: 先买; 早期给利息留出缓冲, 后期可破例.
        if target_hits > 0 and gold >= avg_price:
            reserve = _reserve_gold(round_no)
            keep = 0.0 if round_no >= 15 else reserve * 0.6
            if gold - avg_price >= keep:
                return {"action": "buy", "confidence": 0.7,
                        "reason": f"商店有{target_hits}个目标体系卡, 金币{gold:.0f}够买"}

        # 6回目后再小D; 前5回目不空刷, 避免经济崩盘.
        if filled >= 5 and target_hits == 0 and round_no >= 6:
            reserve = _reserve_gold(round_no)
            if gold >= max(20.0, reserve * 0.6):
                return {"action": "refresh", "confidence": 0.6,
                        "reason": "商店满格但无目标卡, 小D找2星核心(7级重点刷2/3费)"}

        # 兜底: 有钱先买可上阵单位; 前4回目若已有场面则不再乱花.
        if gold >= 10:
            if round_no <= 4 and gold < 30 and board_count > 0:
                return {"action": "deploy", "confidence": 0.4,
                        "reason": "前4回目已有场面, 留钱吃利息, 不空D"}
            return {"action": "buy", "confidence": 0.4,
                    "reason": f"无更优选项, 金币{gold:.0f}买可上阵单位"}
        if gold >= 4 and level is not None and round_no >= 5:
            return {"action": "level_up", "confidence": 0.35,
                    "reason": "金币有限, 升人口提高高费卡概率"}
        # 不盲刷: 没有商店信息或金币不足时, 铺场/保留资源比空D更稳.
        return {"action": "deploy", "confidence": 0.3, "reason": "无资源, 优先铺场"}
    except Exception:
        return {"action": None, "confidence": 0.0, "reason": "knowledge unavailable"}


def _selftest() -> int:
    """Cheap regression test for the S4 economy/level rules."""
    assert _CORPUS.get("season_playbook"), "season_playbook missing"
    assert _CORPUS["rules"]["leveling_plan"]["milestones"], "leveling_plan missing"
    assert _target_level(3) == 2
    assert _target_level(5) == 3
    assert _target_level(11) == 6
    assert _target_level(15) == 6
    assert _target_level(17) == 7
    assert _target_level(25) == 8
    assert _aggressive_target_level(15) == 8
    assert _aggressive_target_level(25) == 9

    cases = [
        # (name, event kwargs, expected action)
        ("round3_hold_econ",
         dict(round_no=3, level=2, gold=22, board_count=3, deployed_count=3,
              shop_filled=5, shop_target_hits=0), "deploy"),
        ("round5_buy_target",
         dict(round_no=5, level=3, gold=35, board_count=4, deployed_count=4,
              shop_filled=5, shop_target_hits=1, avg_price=4.0), "buy"),
        ("round5_level_to_3",
         dict(round_no=5, level=2, gold=35, board_count=4, deployed_count=4,
              shop_filled=3, shop_target_hits=0), "level_up"),
        ("round11_level_to_6",
         dict(round_no=11, level=5, gold=40, board_count=6, deployed_count=6,
              shop_filled=5, shop_target_hits=0), "level_up"),
        ("round15_push_8",
         dict(round_no=15, level=6, gold=40, board_count=6, deployed_count=6,
              shop_filled=3, shop_target_hits=0), "level_up"),
        ("round15_no_gold_hold",
         dict(round_no=15, level=6, gold=20, board_count=6, deployed_count=6,
              shop_filled=3, shop_target_hits=0), "buy"),
        ("null_level_no_level_up",
         dict(round_no=8, level=None, gold=40, board_count=6, deployed_count=6,
              shop_filled=5, shop_target_hits=0), "refresh"),
        ("null_level_buy_when_empty",
         dict(round_no=3, level=None, gold=22, board_count=0, deployed_count=0,
              shop_filled=5, shop_target_hits=1, avg_price=1.0), "buy"),
        ("round11_buy_not_refresh",
         dict(round_no=11, level=6, gold=40, board_count=6, deployed_count=6,
              shop_filled=5, shop_target_hits=1, avg_price=4.0), "buy"),
        ("equip_first",
         dict(round_no=3, level=2, gold=30, board_count=3, deployed_count=2,
              hand_soul=1, shop_filled=3), "equip_soul"),
        ("bean_before_buy",
         dict(round_no=5, level=3, gold=30, board_count=4, deployed_count=4,
              grigri=1, shop_filled=3), "bean"),
        ("round7_small_roll",
         dict(round_no=7, level=4, gold=40, board_count=5, deployed_count=5,
              shop_filled=5, shop_target_hits=0), "refresh"),
        ("round9_level_before_roll",
         dict(round_no=9, level=4, gold=40, board_count=5, deployed_count=5,
              shop_filled=5, shop_target_hits=0), "level_up"),
        ("round13_low_gold_no_blind_refresh",
         dict(round_no=13, level=None, gold=3, board_count=0, deployed_count=0,
              shop_filled=0, shop_target_hits=0), "deploy"),
    ]
    for name, kw, expected in cases:
        ev = _make_event(**kw)
        got = knowledge_action(ev)
        assert got["action"] == expected, (name, expected, got)
        assert got["reason"] != "knowledge unavailable", (name, got)
    print(f"selftest: {len(cases)}/{len(cases)} ok")
    return 0


if __name__ == "__main__":
    X, y, w = gen_synthetic_policy_samples(["mingfu", "qijiaoshan"])
    if X is not None:
        print(f"synthetic samples: {len(X)}  dim={X.shape[1]}")
        from collections import Counter
        print("per class:", dict(Counter(int(c) for c in y)))
    print("demo knowledge_action(buy-ish):",
          knowledge_action(_make_event(gold=40, level=4, round_no=4,
                                       board_count=4, deployed_count=4,
                                       shop_filled=5, shop_target_hits=2,
                                       avg_price=4.0)))
    raise SystemExit(_selftest())
