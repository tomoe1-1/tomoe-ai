"""An explicit local knowledge prior for a provisional Chess lineup.

This module does not predict actions, read a device, or call OAS. A lineup is a
compatibility input to the existing trained action-family model, not a learned
lineup prediction. Only exact, confidence-bearing identities are evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path


IDENTITY_SOURCE = {
    "path": r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install\tasks\Chess\strategy\shikigami_catalog.py",
    "sha256": "730bfd356881123f68e47b8b4dd0e0fb2711fb2bf3b4cecd69d7ecd6a4a973d8",
    "scope": "literal romaji and chinese_name pairs only; no bonds or aliases",
}
# Literal identity data verified in the source above. No runtime OAS dependency.
TEMPLATE_NAMES = {
    "kaku": "觉", "kappa": "河童", "hakurou": "白狼", "kaoru": "薰",
    "kanihime": "蟹姬", "yuki_douji": "雪童子", "shiro_mujou": "鬼使白",
    "yamausagi": "山兔", "kuda_gitsune": "管狐", "korouka": "古笼火",
    "yamawaro": "山童", "onikiri": "鬼切", "zashiki_Warashi": "座敷童子",
    "youko": "妖狐", "ubume": "姑获鸟", "shiro_douji": "白童子",
    "hangan": "判官", "komatsumaru": "小松丸", "hotarugusa": "萤草",
    "umi_no_Chou": "灵海蝶", "yuki_onna": "雪女", "hououka": "凤凰火",
    "bakedanuki": "狸猫", "shouzu": "椒图", "kingyohime": "金鱼姬",
    "kachou_fuugetsu": "花鸟卷", "yasha": "夜叉", "kuro_douji": "黑童子",
    "yamakaze": "山风", "ichimoku_ren": "一目连", "bakekujira": "化鲸",
    "kujira": "久次良", "fuu_youkunn": "封阳君", "keisei_chihime": "鲸汐千姬",
    "hon_shin_sanbi_kitsune": "本真三尾狐", "miketsu": "御馔津",
    "ashura": "阿修罗", "omoikane": "思金神", "ibaraki_douji": "茨木童子",
    "umibouzu": "海坊主", "aoandon": "青行灯", "youtou_hime": "妖刀姬",
    "kuro_mujou": "鬼使黑", "suzuka_gozen": "铃鹿御前",
    "zenhyou_setsunajo": "禅冰雪女", "jinten_tamamonomae": "烬天玉藻前",
    "yume_san_byakuzou": "梦山白藏主", "kumon_fuken_gaku": "云间不见岳",
    "tenka_mei_suzu_hime": "天火命铃彦姬", "shuten_douji": "酒吞童子",
    "arakawa_no_nushi": "荒川之主", "enma": "阎魔",
    "hiromori_shikaotoko": "寻森小鹿男", "ootakemaru": "大岳丸",
    "yuki_gozen": "雪御前", "kuzu_no_ha": "葛叶", "taira_no_masakado": "平将门",
}

# Relative recommendation grades in the local corpus, never measured win rates.
TIER_PRIORITY = {name: index for index, name in enumerate(
    ('C', 'C+', 'B-', 'B', 'B+', 'A-', 'A', 'A+', 'S-', 'S', 'S+'), 1)}


def canonical_name(name):
    """Resolve verified template IDs; preserve literal Chinese without aliases.

    Returning a Chinese spelling is not a claim that it is a valid card: callers
    still require exact membership in the selected corpus member/core lists.
    In particular 黑童子 is not changed into 小小黑, nor 禅冰雪女 into SP雪女.
    """
    if not isinstance(name, str):
        return None
    name = name.strip()
    if name in TEMPLATE_NAMES:
        return TEMPLATE_NAMES[name]
    if name and any("\u4e00" <= c <= "\u9fff" for c in name) and not any(c.isspace() for c in name):
        return name
    return None


def _integer(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if int(value) != value or value < minimum:
        return None
    return int(value)


def _confidence(card):
    if not isinstance(card, dict):
        return None
    value = card.get("name_score", card.get("score", card.get("confidence")))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if 0.90 <= value <= 1.0 else None


def _cards(group):
    """Accept only explicit identity-bearing lists; counts are not identities."""
    if isinstance(group, list):
        return group
    if isinstance(group, dict):
        for key in ("cards", "units", "lineup"):
            if isinstance(group.get(key), list):
                return group[key]
    return []


def _unblocked(observation):
    return (observation.get("modal") in (None, False, "none")
            and observation.get("blocked") in (None, False, "none"))


class KnowledgeStrategy:
    """Episode-local, auditable selection using owned/core/member evidence.

    Scores compare distinct identities, in this order: owned cores, owned
    members, offered cores, offered members. At least one credible member is
    required. Equal identity evidence can use an explicit corpus grade; equal
    or missing grades do not force a choice. A chosen round is locked; a later round may switch
    only on a unique candidate stronger than the evidence at the last choice.
    The runner must call reset at game start; explicit game_id changes, round
    decreases and terminal/lobby/login pages also reset defensively here.
    """

    def __init__(self, corpus, corpus_sha256, allowed_lineups):
        if (isinstance(allowed_lineups, (str, bytes))
                or not isinstance(allowed_lineups, (list, tuple, set, frozenset))
                or not all(isinstance(x, str) and x for x in allowed_lineups)):
            raise ValueError("allowed_lineups must contain model-compatible keys")
        if not isinstance(corpus, dict) or not isinstance(corpus.get("synergies"), dict) or not isinstance(corpus.get("lineup_key_map"), dict):
            raise ValueError("corpus must contain synergies and lineup_key_map objects")
        self.corpus_sha256 = corpus_sha256
        self.lineups = {}
        for key in sorted(set(allowed_lineups)):
            label = corpus["lineup_key_map"].get(key)
            data = corpus["synergies"].get(label)
            if not isinstance(label, str) or not isinstance(data, dict):
                continue
            members, core = data.get("members"), data.get("core", [])
            if (not isinstance(members, list) or not isinstance(core, list)
                    or not all(isinstance(x, str) and x for x in members + core)):
                raise ValueError(f"invalid identity lists for lineup {key}")
            if members:
                tier_source = 's4_tier' if 's4_tier' in data else 'tier'
                tier = data.get(tier_source)
                self.lineups[key] = {"name": label, "members": frozenset(members),
                                     "core": frozenset(core).intersection(members),
                                     "tier": tier, "tier_source": tier_source,
                                     "tier_priority": TIER_PRIORITY.get(tier)}
        self.reset()

    @classmethod
    def from_path(cls, corpus_path, allowed_lineups):
        raw = Path(corpus_path).read_bytes()
        return cls(json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest(), allowed_lineups)

    def reset(self):
        self._selected_key = None
        self._selection_round = None
        self._selection_strength = None
        self._selected_matched = None
        self._last_round = None
        self._evaluated_round = None
        self._game_id = None

    @staticmethod
    def _evidence(observation):
        records = []
        if not _unblocked(observation) or observation.get("page") != "game":
            return records
        if observation.get("shop_open") is True:
            slots = _cards(observation.get("shop_slots"))
            indices = [_integer(card.get("index"), 1) for card in slots if isinstance(card, dict)]
            for card in slots:
                index = _integer(card.get("index"), 1) if isinstance(card, dict) else None
                if index not in (1, 2, 3, 4, 5) or indices.count(index) != 1:
                    continue
                if card.get("empty") is True:
                    continue
                name = canonical_name(card.get("name")) if _confidence(card) is not None else None
                if name is not None:
                    records.append({"name": name, "source": "shop", "index": index})
        for source in ("hand", "board"):
            for card in _cards(observation.get(source)):
                name = canonical_name(card.get("name")) if _confidence(card) is not None else None
                if name is not None:
                    records.append({"name": name, "source": source})
        return records

    def _ranks(self, records):
        owned = {x["name"] for x in records if x["source"] != "shop"}
        shop = {x["name"] for x in records if x["source"] == "shop"}
        ranks = []
        for key, data in self.lineups.items():
            matched = {"owned_core": sorted(owned & data["core"]),
                       "owned_members": sorted(owned & data["members"]),
                       "shop_core": sorted(shop & data["core"]),
                       "shop_members": sorted(shop & data["members"])}
            score = tuple(len(matched[k]) for k in ("owned_core", "owned_members", "shop_core", "shop_members"))
            sufficient = bool(score[1] or score[3])
            if sufficient:
                ranks.append((score, key, matched))
        return sorted(ranks, key=lambda item: item[0], reverse=True)

    def _summary(self, out):
        """Keep legacy price summary semantics and distinguish partial hits."""
        slots = out.get("shop_slots")
        slots = slots if isinstance(slots, list) else []
        priced = []
        known_hits = 0
        members = self.lineups[self._selected_key]["members"] if self._selected_key else frozenset()
        visible = _unblocked(out) and out.get("page") == "game"
        complete = visible and out.get("shop_open") is True and len(slots) == 5
        indices = []
        observed_indices = [_integer(card.get("index"), 1) for card in slots if isinstance(card, dict)]
        for card in slots:
            if not isinstance(card, dict):
                complete = False
                continue
            index = _integer(card.get("index"), 1)
            trusted = (visible and index in (1, 2, 3, 4, 5)
                       and observed_indices.count(index) == 1 and _confidence(card) is not None)
            name = canonical_name(card.get("name")) if trusted else None
            empty = card.get("empty") is True and trusted and name is None
            card["canonical_name"] = name if card.get("empty") is not True else None
            price = (_integer(card.get("price"), 1)
                     if _confidence({"score": card.get("score")}) is not None else None)
            indices.append(index)
            if card.get("empty") is True and name is not None:
                complete = False
                continue
            if not empty and (name is None or price is None):
                complete = False
            if name is not None and price is not None and not empty:
                priced.append(price)
                known_hits += int(name in members)
        complete = complete and set(indices) == {1, 2, 3, 4, 5}
        existing = out.get("shop")
        summary = copy.deepcopy(existing) if isinstance(existing, dict) else {
            "filled": len(priced) if out.get("shop_open") is True else None,
            "min_price": min(priced) if priced else None,
            "max_price": max(priced) if priced else None,
            "avg_price": sum(priced) / len(priced) if priced else None,
        }
        selected = self._selected_key is not None and out.get("shop_open") is True and visible
        summary["target_hits"] = known_hits if selected and complete else None
        summary["known_target_hits"] = known_hits if selected and (priced or complete) else None
        summary["target_hits_complete"] = bool(selected and complete)
        out["shop"] = summary

    def enrich(self, observation):
        if not isinstance(observation, dict):
            raise ValueError("observation must be a dictionary")
        out = copy.deepcopy(observation)
        page = out.get("page")
        game_id = out.get("game_id")
        round_no = _integer(out.get("round"), 1)
        if (page in ("lobby", "result", "login", "character", "courtyard", "town", "entertainment")
                or (game_id is not None and self._game_id is not None and game_id != self._game_id)
                or (round_no is not None and self._last_round is not None and round_no < self._last_round)):
            self.reset()
        if game_id is not None:
            self._game_id = game_id
        records = self._evidence(out)
        ranks = self._ranks(records)
        leader = ranks[0] if ranks else None
        tier_break = False
        if leader:
            tied = [item for item in ranks if item[0] == leader[0]]
            if len(tied) > 1:
                grades = [self.lineups[item[1]]['tier_priority'] for item in tied]
                if all(grade is not None for grade in grades) and grades.count(max(grades)) == 1:
                    leader = tied[grades.index(max(grades))]
                    tier_break = True
                else:
                    leader = None
        reason = "not_preparation" if _unblocked(out) else "blocking_modal"
        eligible = (page == "game" and out.get("phase") == "prep"
                    and round_no is not None and _unblocked(out))
        if eligible:
            if self._selected_key is not None and round_no == self._evaluated_round:
                reason = "same_round_locked"
            elif not ranks:
                reason = "insufficient_identity_evidence" if self.lineups else "no_compatible_member_lists"
            elif leader is None:
                reason = "ambiguous_top_evidence"
            else:
                score, key, matched = leader
                if self._selected_key is None or score > self._selection_strength:
                    reason = "unique_identity_evidence" if self._selected_key is None else (
                        "stronger_evidence_switch" if key != self._selected_key else "stronger_evidence_retained")
                    self._selected_key = key
                    self._selection_round = round_no
                    self._selection_strength = score
                    self._selected_matched = matched
                    if tier_break:
                        reason += '_with_corpus_tier_prior'
                else:
                    reason = "retain_prior_stronger_or_equal_evidence"
            self._last_round = round_no
            self._evaluated_round = round_no
        key = self._selected_key
        data = self.lineups[key] if key is not None else None
        members, core = sorted(data["members"]) if data else [], sorted(data["core"]) if data else []
        out["lineup"] = key
        out["strategy"] = {
            "source": "knowledge_prior", "corpus_sha256": self.corpus_sha256,
            "identity_source": copy.deepcopy(IDENTITY_SOURCE),
            "selection_state": "provisional" if key is not None else "unselected",
            "lineup_key": key, "lineup_name": data["name"] if data else None,
            "selection_round": self._selection_round, "reason": reason,
            "core_names": core, "member_names": members,
            "tier_prior": ({"grade": data['tier'], "field": data['tier_source'],
                             "meaning": "corpus_recommendation_not_win_rate"} if data else None),
            "matched": copy.deepcopy(self._selected_matched), "observed_identities": records,
            "evidence_strength": list(self._selection_strength) if key is not None else None,
            "current_candidates": [{"lineup_key": k, "strength": list(s), "matched": m,
                                    "tier_grade": self.lineups[k]['tier']} for s, k, m in ranks],
        }
        self._summary(out)
        return out
