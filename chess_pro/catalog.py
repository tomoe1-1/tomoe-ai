"""Complete 百鬼棋局 Shikigami, Soul, Grigri, Emblem & Multi-Lineup Playbook Catalog.

Covers:
- All 57 classic shikigami + S4 六道之门 new shikigami (言灵, 月读, 孔雀明王, 寻香行,
  季, 禅心云外镜, 荒骷髅) + dynamic recognition for any additional cards via OCR.
- All 20 souls with tactical role compatibility (main_dps, sub_dps, fire_support,
  front_tank, shield_support, counter_bruiser).
- Stage-aware Grigri (符咒) scoring for all 191+ classic & S4 augments.
- 9 distinct championship lineup playbooks + dynamic flex/recommended mode,
  each tuned with optimal front/back & left-to-right 12-slot positioning,
  early-game transition workers, star-up chase priorities, and economy curve.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import Optional


@dataclass(frozen=True)
class UnitDef:
    romaji: str
    name: str
    cost: int
    bonds: tuple[str, ...]
    role: str  # front_tank | front_bruiser | fire_support | shield_support | main_dps | sub_dps
    preferred_souls: tuple[str, ...] = ()
    early_worker_value: float = 0.0  # value as R1-R5 transition unit
    row: str = ""  # official/tactical row override: "front" | "back" ("" = infer from role)


# Complete Shikigami catalog (57 classic + S4 六道 units)
# v158: Front/back `row` verified directly across 539 live in-game specifics screenshots (300 DEF 前排 vs 200 DEF 后排)
# plus skill targeting (座敷童子 同排 -> back with carries; 平将门 dual-row -> back for 20% true damage).
UNITS: tuple[UnitDef, ...] = (
    # --- 1-cost ---
    UnitDef("kaku", "觉", 1, ("大江山", "易形"), "sub_dps", ("poshi", "wangqie", "yinmoluo", "fuyi"), 8.0, row="back"),
    UnitDef("kappa", "河童", 1, ("荒川", "回响"), "sub_dps", ("poshi", "wangqie", "fuyi"), 7.5),
    UnitDef("hakurou", "白狼", 1, ("七角山", "追击"), "main_dps", ("poshi", "wangqie", "yinmoluo", "kuanggu", "beichuifang"), 7.0),
    UnitDef("kaoru", "薰", 1, ("七角山", "鬼火"), "fire_support", ("zhaocaimao", "huoling", "bangjing", "beifu", "diaopinghuo", "wangliangzhixia"), 9.0, row="front"),
    UnitDef("kanihime", "蟹姬", 1, ("海国", "分裂"), "sub_dps", ("poshi", "wangqie", "yinmoluo", "fuyi"), 8.5, row="back"),
    UnitDef("yuki_douji", "雪童子", 1, ("寒霜", "锻刃"), "sub_dps", ("poshi", "wangqie", "fuyi", "beifu"), 6.5),
    UnitDef("shiro_mujou", "鬼使白", 1, ("冥府", "鬼火"), "fire_support", ("zhaocaimao", "huoling", "wangliangzhixia"), 8.0, row="back"),
    UnitDef("yamausagi", "山兔", 1, ("平安京", "嗜战"), "fire_support", ("zhaocaimao", "huoling", "bangjing"), 7.0, row="back"),
    UnitDef("kuda_gitsune", "管狐", 1, ("狐妖", "甲胄"), "front_tank", ("bangjing", "beifu", "niepanzhihuo"), 6.0),
    UnitDef("korouka", "古笼火", 1, ("流火", "遗念"), "front_tank", ("bangjing", "beifu", "dizangxiang", "niepanzhihuo"), 8.5),
    # --- 2-cost ---
    UnitDef("yamawaro", "山童", 1, ("大江山", "强体"), "front_tank", ("bangjing", "beifu", "dizangxiang", "niepanzhihuo"), 8.0),
    UnitDef("onikiri", "鬼切", 2, ("大江山", "追击", "源氏兵器"), "main_dps", ("poshi", "wangqie", "yingshengchong", "yinmoluo", "shanghunniao"), 9.0),
    # Official badge is 前排, but 祸福相生 feeds 同排 (same-row) allies -> place in BACK row alongside carries!
    UnitDef("zashiki_Warashi", "座敷童子", 2, ("荒川", "鬼火"), "fire_support", ("zhaocaimao", "huoling", "diaopinghuo", "mumei"), 9.5, row="back"),
    UnitDef("youko", "妖狐", 2, ("狐妖", "嗜战"), "sub_dps", ("poshi", "wangqie", "yinmoluo"), 6.5),
    UnitDef("ubume", "姑获鸟", 2, ("平安京", "追击"), "sub_dps", ("yingshengchong", "poshi", "wangqie", "fuyi", "yinmoluo"), 8.5),
    UnitDef("shiro_douji", "白童子", 2, ("冥府", "甲胄"), "front_tank", ("bangjing", "beifu", "dizangxiang", "niepanzhihuo"), 7.5),
    UnitDef("hangan", "判官", 2, ("冥府", "锻刃"), "sub_dps", ("poshi", "wangqie", "fuyi"), 7.0),
    UnitDef("komatsumaru", "小松丸", 2, ("七角山", "分裂"), "sub_dps", ("poshi", "wangqie", "fuyi"), 6.5),
    UnitDef("hotarugusa", "萤草", 2, ("七角山", "护佑"), "shield_support", ("diaopinghuo", "bangjing", "beifu", "dizangxiang", "zhaocaimao"), 7.5, row="front"),
    UnitDef("umi_no_Chou", "灵海蝶", 2, ("海国", "甲胄"), "front_tank", ("bangjing", "beifu", "dizangxiang"), 7.5),
    UnitDef("yuki_onna", "雪女", 2, ("寒霜", "强体"), "front_tank", ("zhaocaimao", "bangjing", "beifu", "dizangxiang"), 8.5),
    UnitDef("hououka", "凤凰火", 2, ("流火", "易形"), "sub_dps", ("wangliangzhixia", "poshi", "zhaocaimao"), 7.0),
    # --- 3-cost ---
    UnitDef("bakedanuki", "狸猫", 3, ("大江山", "强体"), "front_tank", ("bangjing", "dizangxiang", "beifu", "niepanzhihuo"), 7.5),
    UnitDef("shouzu", "椒图", 3, ("荒川", "护佑"), "shield_support", ("bangjing", "beifu", "niepanzhihuo", "diaopinghuo"), 8.0, row="front"),
    UnitDef("kingyohime", "金鱼姬", 3, ("荒川", "易形"), "main_dps", ("poshi", "wangqie", "yinmoluo", "kuanggu", "fuyi"), 8.5),
    UnitDef("kachou_fuugetsu", "花鸟卷", 3, ("平安京", "追击", "强体"), "shield_support", ("zhaocaimao", "diaopinghuo", "niepanzhihuo", "bangjing"), 8.5, row="front"),
    UnitDef("yasha", "夜叉", 3, ("平安京", "强体"), "front_bruiser", ("niepanzhihuo", "beifu", "zheng", "poshi"), 7.0),
    UnitDef("kuro_douji", "黑童子", 3, ("冥府", "甲胄"), "front_bruiser", ("zheng", "niepanzhihuo", "bangjing", "fuyi", "jingji", "beifu"), 8.5),
    UnitDef("yamakaze", "山风", 2, ("七角山", "追击"), "main_dps", ("poshi", "wangqie", "yingshengchong", "yinmoluo", "shanghunniao"), 7.5),
    UnitDef("ichimoku_ren", "一目连", 3, ("七角山", "护佑"), "front_tank", ("bangjing", "niepanzhihuo", "beifu", "dizangxiang"), 8.0),
    UnitDef("bakekujira", "化鲸", 3, ("海国", "甲胄"), "front_tank", ("bangjing", "beifu", "niepanzhihuo", "dizangxiang"), 8.0),
    UnitDef("kujira", "久次良", 2, ("海国", "回响", "护佑", "锻刃"), "main_dps", ("yingshengchong", "poshi", "wangqie", "yinmoluo"), 9.0),
    UnitDef("fuu_youkunn", "封阳君", 3, ("寒霜", "追击"), "main_dps", ("poshi", "wangqie", "yinmoluo", "kuanggu", "yingshengchong"), 7.5),
    UnitDef("keisei_chihime", "鲸汐千姬", 3, ("寒霜", "强体", "鬼火"), "fire_support", ("zhaocaimao", "bangjing", "huoling", "beifu", "dizangxiang"), 9.0, row="front"),
    UnitDef("hon_shin_sanbi_kitsune", "本真三尾狐", 3, ("狐妖", "分裂"), "front_bruiser", ("poshi", "wangqie", "fuyi", "zheng", "yinmoluo", "shanghunniao"), 7.5, row="front"),
    UnitDef("miketsu", "御馔津", 2, ("狐妖", "遗念"), "front_tank", ("bangjing", "beifu", "dizangxiang", "mumei"), 7.5),
    UnitDef("ashura", "阿修罗", 3, ("流火", "锻刃"), "main_dps", ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao"), 8.0),
    UnitDef("omoikane", "思金神", 3, ("流火", "鬼火"), "fire_support", ("zhaocaimao", "huoling", "wangliangzhixia", "mumei"), 9.0, row="front"),
    # --- 4-cost ---
    UnitDef("ibaraki_douji", "茨木童子", 4, ("大江山", "嗜战"), "main_dps", ("poshi", "kuanggu", "wangqie", "yinmoluo", "shanghunniao"), 6.0),
    UnitDef("umibouzu", "海坊主", 4, ("荒川", "护佑"), "front_tank", ("bangjing", "niepanzhihuo", "beifu", "diaopinghuo"), 6.0),
    UnitDef("aoandon", "青行灯", 4, ("平安京", "鬼火"), "fire_support", ("zhaocaimao", "huoling", "mumei", "qingnvfang"), 8.5, row="front"),
    UnitDef("youtou_hime", "妖刀姬", 4, ("平安京", "嗜战", "源氏兵器"), "main_dps", ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao", "beichuifang"), 7.0),
    UnitDef("kuro_mujou", "鬼使黑", 4, ("冥府", "锻刃"), "main_dps", ("shanghunniao", "poshi", "yinmoluo", "wangqie", "kuanggu"), 7.0),
    UnitDef("suzuka_gozen", "铃鹿御前", 4, ("海国", "易形"), "main_dps", ("poshi", "wangqie", "kuanggu", "yingshengchong", "yinmoluo", "beichuifang"), 7.0),
    UnitDef("zenhyou_setsunajo", "禅冰雪女", 4, ("寒霜", "易形"), "shield_support", ("zhaocaimao", "bangjing", "beifu", "niepanzhihuo"), 7.0, row="back"),
    UnitDef("jinten_tamamonomae", "烬天玉藻前", 4, ("狐妖", "分裂"), "main_dps", ("kuanggu", "poshi", "wangqie", "yinmoluo", "beichuifang"), 7.0),
    UnitDef("yume_san_byakuzou", "梦山白藏主", 4, ("狐妖", "鬼火", "遗念"), "front_tank", ("bangjing", "beifu", "dizangxiang", "zhaocaimao"), 8.0),
    UnitDef("kumon_fuken_gaku", "云间不见岳", 4, ("流火", "遗念"), "front_tank", ("bangjing", "beifu", "dizangxiang", "niepanzhihuo"), 7.0),
    UnitDef("tenka_mei_suzu_hime", "天火命铃彦姬", 4, ("流火", "锻刃"), "main_dps", ("poshi", "wangqie", "kuanggu", "yinmoluo", "shanghunniao", "fuyi"), 7.0),
    # --- 5-cost ---
    UnitDef("shuten_douji", "酒吞童子", 5, ("大江山", "追击", "鬼王"), "front_bruiser", ("zheng", "fuyi", "niepanzhihuo", "poshi", "shanghunniao"), 5.0),
    UnitDef("arakawa_no_nushi", "荒川之主", 5, ("荒川", "分裂", "荒川之主", "回响"), "main_dps", ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao", "fuyi"), 5.0),
    UnitDef("enma", "阎魔", 5, ("冥府", "分裂", "冥府之主"), "main_dps", ("shanghunniao", "poshi", "wangqie", "yinmoluo", "kuanggu", "beichuifang"), 5.0),
    UnitDef("hiromori_shikaotoko", "寻森小鹿男", 5, ("七角山", "森林王者"), "main_dps", ("yinmoluo", "poshi", "wangqie", "kuanggu", "shanghunniao", "beichuifang", "fuyi"), 5.0),
    UnitDef("ootakemaru", "大岳丸", 5, ("海国", "易形", "海国少主"), "main_dps", ("poshi", "wangqie", "kuanggu", "yingshengchong", "yinmoluo", "shanghunniao"), 5.0),
    UnitDef("yuki_gozen", "雪御前", 5, ("寒霜", "锻刃", "雪巫女"), "main_dps", ("poshi", "wangqie", "kuanggu", "yinmoluo", "shanghunniao", "beichuifang"), 5.0),
    UnitDef("kuzu_no_ha", "葛叶", 5, ("九尾妖狐", "狐妖", "嗜战"), "main_dps", ("poshi", "kuanggu", "wangqie", "yinmoluo", "shanghunniao", "beichuifang"), 5.0),
    # Dual-row skill (骄阳长明): front=row heal, back=20% true-damage nuke -> place in BACK row as protected 5g carry!
    UnitDef("taira_no_masakado", "平将门", 5, ("流火", "常世", "狩日将军"), "main_dps", ("kuanggu", "yinmoluo", "poshi", "wangqie", "shanghunniao", "fuyi"), 5.0, row="back"),
    # --- S4 六道之门 new shikigami (bonds verified from live tomoe1 screenshots!) ---
    UnitDef("kotodama", "言灵", 5, ("六道", "鬼火"), "main_dps", ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang", "shanghunniao"), 9.5),
    UnitDef("tsukuyomi", "月读", 5, ("六道", "遗念"), "main_dps", ("poshi", "wangqie", "kuanggu", "yinmoluo", "beichuifang"), 9.5),
    UnitDef("kujaku_myoo", "孔雀明王", 3, ("六道", "回响"), "main_dps", ("poshi", "wangqie", "fuyi"), 8.0),
    UnitDef("jinkougyou", "寻香行", 4, ("六道", "回响", "甲胄"), "front_bruiser", ("zhaocaimao", "wangliangzhixia", "bangjing", "mumei"), 9.0),
    UnitDef("shiki", "季", 3, ("六道", "分裂"), "sub_dps", ("poshi", "wangqie", "yinmoluo", "kuanggu", "fuyi"), 8.5, row="back"),
    UnitDef("zenga_ungaikyou", "禅心云外镜", 4, ("六道", "护佑"), "shield_support", ("bangjing", "zhaocaimao", "beifu"), 7.5, row="front"),
    UnitDef("gashadokuro", "荒骷髅", 3, ("常世", "冥府", "遗念"), "front_tank", ("bangjing", "beifu", "niepanzhihuo", "dizangxiang"), 8.5),
)

UNIT_BY_ROMAJI: dict[str, UnitDef] = {u.romaji: u for u in UNITS}
UNIT_BY_NAME: dict[str, UnitDef] = {u.name: u for u in UNITS}
KNOWN_BONDS: frozenset[str] = frozenset(b for u in UNITS for b in u.bonds)

# Exact S4 六道之门 bond activation thresholds (verified directly from live left-sidebar HUD)
BOND_TIERS: dict[str, tuple[int, ...]] = {
    "荒川": (2, 4, 6, 8),
    "冥府": (2, 4, 6, 9),
    "海国": (2, 4, 6, 9),
    "寒霜": (2, 4, 6, 8, 9),
    "大江山": (2, 4, 6, 9),
    "平安京": (2, 4, 6, 8),
    "狐妖": (2, 4, 6, 8),
    "流火": (2, 4, 6, 9),
    "七角山": (3, 5, 6, 8),
    "回响": (2, 4, 6, 8),
    "鬼火": (2, 4),
    "甲胄": (2, 4, 6),
    "锻刃": (2, 4, 6, 8),
    "护佑": (2, 4, 6),
    "强体": (2, 4, 6),
    "遗念": (2, 4, 6),
    "易形": (2, 4, 6, 9),
    "追击": (2, 4, 6),
    "嗜战": (2, 4, 6),
    "分裂": (2, 4, 6),
    "源氏兵器": (2,),
    "六道": (1,),
    "常世": (2,),
    "荒川之主": (1,),
    "冥府之主": (1,),
    "海国少主": (1,),
    "雪巫女": (1,),
    "鬼王": (1,),
    "九尾妖狐": (1,),
    "狩日将军": (1,),
    "森林王者": (1,),
}

# Alias OCR fixes for shikigami & bonds
BOND_OCR_FIX = {
    "暗战": "嗜战",
    "锻刀": "锻刃",
    "异形": "易形",
    "吴府": "冥府",
    "甲胃": "甲胄",
}

UNIT_OCR_ALIASES = {
    "SP雪女": "禅冰雪女",
    "SP蝉冰雪女": "禅冰雪女",
    "蝉冰雪女": "禅冰雪女",
    "SP千姬": "鲸汐千姬",
    "SP小鹿男": "寻森小鹿男",
    "小小黑": "黑童子",
    "小小白": "白童子",
    "酒吞": "酒吞童子",
    "茨木": "茨木童子",
    "座敷": "座敷童子",
    "大金鱼": "金鱼姬",
    "小金鱼": "金鱼姬",
    "烬天玉藻": "烬天玉藻前",
    "玉藻前": "烬天玉藻前",
    "梦山白藏": "梦山白藏主",
    "云间不见": "云间不见岳",
    "不见岳": "云间不见岳",
    "天火命铃": "天火命铃彦姬",
    "铃彦姬": "天火命铃彦姬",
    "本真三尾": "本真三尾狐",
    "三尾狐": "本真三尾狐",
    "寻森小鹿": "寻森小鹿男",
}


def resolve_unit_name(text: str) -> Optional[UnitDef]:
    """Resolve Chinese OCR text or romaji to a UnitDef with fuzzy fallback."""
    raw = re.sub(r"[\s·•・．.。:：,，_\-()（）\[\]【】]+", "", str(text or ""))
    if not raw:
        return None
    if raw in UNIT_BY_ROMAJI:
        return UNIT_BY_ROMAJI[raw]
    if raw in UNIT_BY_NAME:
        return UNIT_BY_NAME[raw]
    if raw in UNIT_OCR_ALIASES:
        return UNIT_BY_NAME.get(UNIT_OCR_ALIASES[raw])
    best: Optional[UnitDef] = None
    best_score = 0.0
    for u in UNITS:
        if len(raw) >= 2 and (raw in u.name or u.name in raw):
            score = min(len(raw), len(u.name)) / max(len(raw), len(u.name)) + 0.15
        else:
            score = SequenceMatcher(None, raw, u.name).ratio()
        if score > best_score:
            best_score = score
            best = u
    return best if best_score >= 0.72 else None


# ---------------------------------------------------------------------------
# Souls (20 souls + tactical role scores)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SoulDef:
    romaji: str
    name: str
    category: str  # attack | functional
    tier_score: float  # general utility score for Discover / Hyakki selection
    role_weights: dict[str, float]


SOULS: tuple[SoulDef, ...] = (
    # Attack souls (v154a: S4 online-guide calibrated — burst T0 破势/网切/狂骨/阴摩罗 > 伤魂鸟/贝吹坊/蝠翼;
    # 应声虫 shines on 追击/海国 normal-attack carries via preferred_souls, NOT pure skill mages;
    # 狰 is strictly front_bruiser counter-attack, NEVER outscoring real DPS souls on backline main_dps!)
    SoulDef("poshi", "破势", "attack", 96.0, {"main_dps": 100, "sub_dps": 88, "front_bruiser": 70, "fire_support": 25, "shield_support": 20, "front_tank": 20}),
    SoulDef("wangqie", "网切", "attack", 94.0, {"main_dps": 98, "sub_dps": 86, "front_bruiser": 68, "fire_support": 25, "shield_support": 20, "front_tank": 20}),
    SoulDef("kuanggu", "狂骨", "attack", 92.0, {"main_dps": 95, "sub_dps": 82, "front_bruiser": 62, "fire_support": 20, "shield_support": 15, "front_tank": 15}),
    SoulDef("yinmoluo", "阴摩罗", "attack", 92.0, {"main_dps": 95, "sub_dps": 82, "front_bruiser": 65, "fire_support": 40, "shield_support": 25, "front_tank": 20}),
    SoulDef("shanghunniao", "伤魂鸟", "attack", 88.0, {"main_dps": 89, "sub_dps": 80, "front_bruiser": 76, "fire_support": 25, "shield_support": 20, "front_tank": 25}),
    SoulDef("beichuifang", "贝吹坊", "attack", 85.0, {"main_dps": 86, "sub_dps": 78, "front_bruiser": 68, "fire_support": 25, "shield_support": 20, "front_tank": 20}),
    SoulDef("fuyi", "蝠翼", "attack", 84.0, {"main_dps": 85, "sub_dps": 80, "front_bruiser": 86, "fire_support": 25, "shield_support": 20, "front_tank": 35}),
    SoulDef("yingshengchong", "应声虫", "attack", 84.0, {"main_dps": 76, "sub_dps": 80, "front_bruiser": 74, "fire_support": 30, "shield_support": 25, "front_tank": 25}),
    # v146b/v154a/v159a: 狰 is a pure front-row counter-attack bruiser soul — NEVER fire_support/薰/座敷/青行灯,
    # and HARD-BLOCKED from 4/5-cost backline main_dps carries (大岳丸/月读/妖刀姬/小鹿男/雪御前/葛叶)!
    SoulDef("zheng", "狰", "attack", 74.0, {"front_bruiser": 96, "main_dps": 58, "sub_dps": 60, "front_tank": 35, "fire_support": 20, "shield_support": 20}),
    # Functional / fire / tank souls
    SoulDef("zhaocaimao", "招财猫", "functional", 96.0, {"fire_support": 100, "shield_support": 88, "main_dps": 40, "sub_dps": 50, "front_tank": 55, "front_bruiser": 50}),
    SoulDef("huoling", "火灵", "functional", 88.0, {"fire_support": 94, "shield_support": 84, "front_tank": 55, "sub_dps": 45, "main_dps": 35, "front_bruiser": 40}),
    SoulDef("bangjing", "蚌精", "functional", 93.0, {"front_tank": 100, "shield_support": 90, "front_bruiser": 82, "fire_support": 60, "sub_dps": 35, "main_dps": 30}),
    SoulDef("niepanzhihuo", "涅槃之火", "functional", 90.0, {"front_tank": 96, "front_bruiser": 94, "shield_support": 82, "fire_support": 55, "sub_dps": 40, "main_dps": 35}),
    SoulDef("beifu", "被服", "functional", 86.0, {"front_tank": 94, "front_bruiser": 86, "shield_support": 76, "fire_support": 50, "sub_dps": 35, "main_dps": 30}),
    SoulDef("dizangxiang", "地藏像", "functional", 87.0, {"front_tank": 95, "front_bruiser": 88, "shield_support": 78, "fire_support": 48, "sub_dps": 35, "main_dps": 30}),
    SoulDef("diaopinghuo", "钓瓶火", "functional", 84.0, {"shield_support": 92, "fire_support": 84, "front_tank": 82, "front_bruiser": 55, "sub_dps": 40, "main_dps": 30}),
    SoulDef("mumei", "木魅", "functional", 84.0, {"front_tank": 86, "shield_support": 84, "fire_support": 78, "front_bruiser": 72, "sub_dps": 50, "main_dps": 35}),
    SoulDef("wangliangzhixia", "魍魉之匣", "functional", 79.0, {"fire_support": 82, "sub_dps": 80, "shield_support": 76, "front_tank": 68, "front_bruiser": 60, "main_dps": 45}),
    SoulDef("jingji", "镜姬", "functional", 76.0, {"front_tank": 88, "front_bruiser": 84, "shield_support": 65, "fire_support": 45, "sub_dps": 30, "main_dps": 25}),
    SoulDef("qingnvfang", "青女房", "functional", 74.0, {"front_tank": 82, "front_bruiser": 80, "main_dps": 60, "sub_dps": 55, "shield_support": 55, "fire_support": 45}),
)

SOUL_BY_ROMAJI: dict[str, SoulDef] = {s.romaji: s for s in SOULS}
SOUL_BY_NAME: dict[str, SoulDef] = {s.name: s for s in SOULS}


def resolve_soul_name(text: str) -> Optional[SoulDef]:
    raw = re.sub(r"[\s·•・．.。:：,，_\-()（）\[\]【】]+", "", str(text or ""))
    if not raw:
        return None
    if raw in SOUL_BY_ROMAJI:
        return SOUL_BY_ROMAJI[raw]
    if raw in SOUL_BY_NAME:
        return SOUL_BY_NAME[raw]
    aliases = {"招财": "招财猫", "涅槃": "涅槃之火", "涅槃火": "涅槃之火", "青女": "青女房", "地藏": "地藏像", "魍魉": "魍魉之匣"}
    if raw in aliases:
        return SOUL_BY_NAME[aliases[raw]]
    for s in SOULS:
        if s.name in raw or (len(raw) >= 2 and raw in s.name):
            return s
    return None


# ---------------------------------------------------------------------------
# Championship Multi-Lineup Playbooks (9 distinct lineups + dynamic S4 flex)
# ---------------------------------------------------------------------------
# Board layout (1280x720) — Verified Alternating Action Order (1 -> 2 -> 3 -> 4 -> 5 -> 6 -> ... -> 10 -> 12):
#   Front row (odd,  y=398): [1]  [3]  [5]  [7]  [9]  [11]
#   Back  row (even, y=505): [2]  [4]  [6]  [8]  [10] [12]
#   Action order alternates Front-Left -> Back-Left -> Front-2 -> Back-2!
#   Put front-row fire/shield generators leftmost (1, 3) and back-row fire/speed supports at (2),
#   so all orbs/buffs/shields land BEFORE back-row main DPS carries act at protected (6, 8, 10, 12)!

@dataclass(frozen=True)
class LineupUnitPlan:
    romaji: str
    position: int  # 1..12
    priority: int  # 1 = must-have core, 2 = important synergy, 3 = flex/9th cap
    chase_3star: bool = False
    preferred_souls: tuple[str, ...] = ()


@dataclass(frozen=True)
class LineupPlaybook:
    key: str
    display_name: str
    primary_bond: str
    secondary_bonds: tuple[str, ...]
    archetype: str  # "fast8" | "fast9" | "reroll6" | "reroll7"
    target_roll_level: int  # level where we roll heavily for core 2*/3*
    final_level: int  # 8 or 9
    units: tuple[LineupUnitPlan, ...]
    flex_cap_units: tuple[str, ...] = ("kotodama", "tsukuyomi")
    early_workers: tuple[str, ...] = ("kanihime", "kaku", "kappa", "kaoru", "zashiki_Warashi", "korouka", "yamawaro")
    hakuzosu_protect_pos: Optional[int] = None
    arakawa_goldfish_pos: Optional[int] = None
    recommended_preset_name: str = ""  # exact name in game's 推荐阵容 panel if applicable
    preferred_realm: str = "铃鹿山"  # realm vote preference

    @property
    def unit_map(self) -> dict[str, LineupUnitPlan]:
        return {u.romaji: u for u in self.units}

    @property
    def all_bonds(self) -> frozenset[str]:
        return frozenset((self.primary_bond,) + self.secondary_bonds)


PLAYBOOKS: dict[str, LineupPlaybook] = {
    # 1. 荒川回响冲浪流 (S4 T0 fast8->Lv9: 6荒川 + 4回响 + 4护佑 + 2鬼火 + 2六道!
    #    100-seed ablated F3_fast8: Top2 48.0% (#1 of all variants!), Top4 72.0%, 1st 24.0%, Lv8+ 71% (+24%), Lv9 5%!
    #    Drops 2/3-cost 3* bench-clog so R17 hits Lv8 cleanly for 5-cost 荒川之主 + 言灵!)
    "arakawa": LineupPlaybook(
        key="arakawa",
        display_name="荒川",
        primary_bond="荒川",
        secondary_bonds=("回响", "护佑", "鬼火", "六道", "易形"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        arakawa_goldfish_pos=12,
        recommended_preset_name="荒川",
        units=(
            LineupUnitPlan("jinkougyou", 1, 1, False, ("bangjing", "niepanzhihuo", "zhaocaimao", "wangliangzhixia")),
            LineupUnitPlan("shouzu", 3, 1, False, ("bangjing", "niepanzhihuo", "beifu", "mumei")),
            LineupUnitPlan("umibouzu", 5, 1, False, ("bangjing", "niepanzhihuo", "beifu", "dizangxiang")),
            LineupUnitPlan("zenga_ungaikyou", 7, 2, False, ("bangjing", "dizangxiang", "beifu")),
            LineupUnitPlan("zashiki_Warashi", 2, 1, False, ("zhaocaimao", "huoling", "diaopinghuo", "mumei")),
            LineupUnitPlan("kappa", 4, 1, False, ("poshi", "wangqie", "fuyi", "yinmoluo")),
            LineupUnitPlan("kingyohime", 6, 1, False, ("poshi", "wangqie", "yinmoluo", "kuanggu", "fuyi")),
            LineupUnitPlan("arakawa_no_nushi", 8, 1, True, ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao", "fuyi")),
            LineupUnitPlan("kujira", 10, 1, False, ("yingshengchong", "poshi", "wangqie", "yinmoluo")),
            LineupUnitPlan("kotodama", 12, 2, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang")),
        ),
    ),
    # 2. 冥府伤魂鸟献祭流 (v158/v160b: 青行灯 1F + 鬼使白 2B + 思金神 3F act 1st/2nd/3rd before 判官6/鬼使黑8/阎魔10/言灵12!)
    "mingfu": LineupPlaybook(
        key="mingfu",
        display_name="冥府",
        primary_bond="冥府",
        secondary_bonds=("鬼火", "甲胄", "锻刃", "遗念", "常世", "六道"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        recommended_preset_name="冥府",
        units=(
            LineupUnitPlan("aoandon", 1, 1, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("omoikane", 3, 2, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("shiro_douji", 5, 1, False, ("bangjing", "niepanzhihuo", "beifu", "dizangxiang")),
            LineupUnitPlan("kuro_douji", 7, 1, True, ("zheng", "niepanzhihuo", "bangjing", "fuyi", "jingji")),
            LineupUnitPlan("gashadokuro", 9, 1, False, ("bangjing", "niepanzhihuo", "beifu", "dizangxiang")),
            LineupUnitPlan("shiro_mujou", 2, 1, False, ("zhaocaimao", "huoling", "wangliangzhixia")),
            LineupUnitPlan("hangan", 6, 1, False, ("poshi", "wangqie", "shanghunniao", "fuyi")),
            LineupUnitPlan("kuro_mujou", 8, 1, True, ("shanghunniao", "poshi", "yinmoluo", "wangqie", "kuanggu")),
            LineupUnitPlan("enma", 10, 1, True, ("shanghunniao", "poshi", "wangqie", "yinmoluo", "kuanggu", "beichuifang")),
            LineupUnitPlan("kotodama", 12, 3, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang")),
        ),
    ),
    # 3. S4 聚焦6海国2鬼火体系 (v158/v160b: 青行灯 1F + 座敷童子 2B act 1st/2nd feeding 蟹姬4/久次良6/铃鹿御前8/大岳丸10!)
    "haiguo": LineupPlaybook(
        key="haiguo",
        display_name="海国",
        primary_bond="海国",
        secondary_bonds=("鬼火", "甲胄", "护佑", "易形", "分裂", "回响", "荒川", "六道"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        recommended_preset_name="海国",
        units=(
            LineupUnitPlan("aoandon", 1, 2, False, ("zhaocaimao", "huoling", "mumei", "diaopinghuo")),
            LineupUnitPlan("bakekujira", 3, 1, False, ("bangjing", "niepanzhihuo", "beifu", "dizangxiang")),
            LineupUnitPlan("umi_no_Chou", 5, 1, False, ("bangjing", "beifu", "dizangxiang")),
            LineupUnitPlan("umibouzu", 7, 3, False, ("bangjing", "niepanzhihuo", "beifu", "dizangxiang", "diaopinghuo")),
            LineupUnitPlan("zashiki_Warashi", 2, 1, False, ("zhaocaimao", "huoling", "diaopinghuo", "mumei")),
            LineupUnitPlan("kanihime", 4, 1, False, ("poshi", "wangqie", "yinmoluo", "fuyi")),
            LineupUnitPlan("kujira", 6, 1, False, ("yingshengchong", "poshi", "wangqie", "yinmoluo")),
            LineupUnitPlan("suzuka_gozen", 8, 1, True, ("poshi", "wangqie", "kuanggu", "yingshengchong", "yinmoluo", "beichuifang")),
            LineupUnitPlan("ootakemaru", 10, 1, True, ("poshi", "wangqie", "kuanggu", "yingshengchong", "yinmoluo", "shanghunniao")),
            LineupUnitPlan("kotodama", 12, 2, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang")),
            LineupUnitPlan("arakawa_no_nushi", 12, 2, False, ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao", "fuyi")),
        ),
    ),
    # 4. S4 寒霜4鬼火六道 (v158/v160b: 鲸汐千姬 1F + 青行灯 3F act 1st/3rd feeding shields & orbs before 禅冰雪女6/言灵8/雪御前10/封阳君12!)
    "hanshuang": LineupPlaybook(
        key="hanshuang",
        display_name="寒霜",
        primary_bond="寒霜",
        secondary_bonds=("鬼火", "强体", "追击", "平安京", "锻刃", "六道"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        hakuzosu_protect_pos=10,  # 梦山白藏主 守护之印 protects 5-cost main carry 雪御前!
        recommended_preset_name="寒霜",
        units=(
            LineupUnitPlan("keisei_chihime", 1, 1, False, ("zhaocaimao", "bangjing", "huoling", "beifu", "dizangxiang")),
            LineupUnitPlan("aoandon", 3, 2, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("yuki_onna", 5, 1, False, ("bangjing", "beifu", "dizangxiang", "niepanzhihuo")),
            LineupUnitPlan("yume_san_byakuzou", 7, 2, False, ("dizangxiang", "bangjing", "beifu", "zhaocaimao")),
            LineupUnitPlan("kachou_fuugetsu", 9, 2, False, ("zhaocaimao", "bangjing", "beifu", "diaopinghuo")),
            LineupUnitPlan("yuki_douji", 2, 1, False, ("poshi", "wangqie", "fuyi")),
            LineupUnitPlan("zenhyou_setsunajo", 6, 1, True, ("zhaocaimao", "bangjing", "niepanzhihuo", "beifu")),
            LineupUnitPlan("kotodama", 8, 2, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang")),
            LineupUnitPlan("yuki_gozen", 10, 1, True, ("poshi", "wangqie", "kuanggu", "yinmoluo", "shanghunniao", "beichuifang")),
            LineupUnitPlan("fuu_youkunn", 12, 1, True, ("poshi", "wangqie", "yinmoluo", "kuanggu", "yingshengchong")),
        ),
    ),
    # 5. 大江山源氏兵器4强体2寒霜 (v158: 青行灯 1F + 鲸汐千姬 3F official FRONT ROW; 觉 2B official BACK ROW DPS!)
    "dajiangshan": LineupPlaybook(
        key="dajiangshan",
        display_name="大江山",
        primary_bond="大江山",
        secondary_bonds=("源氏兵器", "强体", "追击", "嗜战", "鬼火", "寒霜", "平安京"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        recommended_preset_name="大江山",
        units=(
            LineupUnitPlan("aoandon", 1, 1, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("keisei_chihime", 3, 1, False, ("zhaocaimao", "bangjing", "huoling", "beifu")),
            LineupUnitPlan("bakedanuki", 5, 1, True, ("bangjing", "dizangxiang", "beifu", "niepanzhihuo")),
            LineupUnitPlan("yamawaro", 7, 1, False, ("bangjing", "beifu", "dizangxiang")),
            LineupUnitPlan("shuten_douji", 9, 1, True, ("zheng", "fuyi", "niepanzhihuo", "poshi", "shanghunniao")),
            LineupUnitPlan("yuki_onna", 11, 2, False, ("bangjing", "beifu", "dizangxiang")),
            LineupUnitPlan("kaku", 2, 1, False, ("poshi", "wangqie", "yinmoluo", "fuyi")),
            LineupUnitPlan("onikiri", 6, 1, True, ("poshi", "wangqie", "yingshengchong", "yinmoluo", "shanghunniao")),
            LineupUnitPlan("ibaraki_douji", 8, 1, True, ("poshi", "kuanggu", "wangqie", "yinmoluo", "shanghunniao")),
            LineupUnitPlan("youtou_hime", 10, 1, True, ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao", "beichuifang")),
            LineupUnitPlan("kotodama", 12, 3, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang")),
        ),
    ),
    # 6. 平安京久姑伞剑 (v158: 青行灯 1F official FRONT ROW shield+orb feeder, zero slot collisions!)
    "pinganjing": LineupPlaybook(
        key="pinganjing",
        display_name="平安京",
        primary_bond="平安京",
        secondary_bonds=("追击", "回响", "甲胄", "鬼火", "嗜战"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        recommended_preset_name="平安京",
        units=(
            LineupUnitPlan("aoandon", 1, 1, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("yasha", 3, 1, False, ("niepanzhihuo", "bangjing", "beifu")),
            LineupUnitPlan("kuro_douji", 5, 2, False, ("zheng", "fuyi", "niepanzhihuo", "bangjing", "jingji")),
            LineupUnitPlan("kachou_fuugetsu", 7, 1, True, ("zhaocaimao", "diaopinghuo", "bangjing", "niepanzhihuo")),
            LineupUnitPlan("jinkougyou", 9, 2, False, ("zhaocaimao", "wangliangzhixia", "bangjing")),
            LineupUnitPlan("yamausagi", 2, 1, False, ("zhaocaimao", "huoling", "bangjing")),
            LineupUnitPlan("onikiri", 4, 2, False, ("poshi", "wangqie", "yingshengchong", "yinmoluo", "shanghunniao")),
            LineupUnitPlan("kujira", 6, 2, False, ("yingshengchong", "poshi", "wangqie", "yinmoluo")),
            LineupUnitPlan("ubume", 8, 1, True, ("yingshengchong", "poshi", "wangqie", "fuyi", "yinmoluo")),
            LineupUnitPlan("kotodama", 10, 2, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang")),
            LineupUnitPlan("youtou_hime", 12, 1, True, ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao", "beichuifang")),
        ),
    ),
    # 7. S4 聚焦6狐妖大妖流 (v157a/v158: 思金神 1F official FRONT ROW shield+buff+orb feeder & 本真三尾狐 5F official FRONT ROW counter-bruiser!)
    "huyao": LineupPlaybook(
        key="huyao",
        display_name="狐妖",
        primary_bond="狐妖",
        secondary_bonds=("鬼火", "分裂", "遗念", "嗜战", "流火", "六道", "九尾妖狐"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        hakuzosu_protect_pos=10,  # Protect main carry 葛叶 or 烬天玉藻前
        recommended_preset_name="狐妖",
        units=(
            LineupUnitPlan("omoikane", 1, 1, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("yume_san_byakuzou", 3, 1, False, ("dizangxiang", "bangjing", "beifu", "niepanzhihuo")),
            LineupUnitPlan("hon_shin_sanbi_kitsune", 5, 1, False, ("poshi", "wangqie", "fuyi", "zheng", "yinmoluo", "shanghunniao")),
            LineupUnitPlan("miketsu", 7, 1, False, ("bangjing", "beifu", "mumei", "dizangxiang")),
            LineupUnitPlan("kuda_gitsune", 9, 1, False, ("bangjing", "beifu", "dizangxiang")),
            LineupUnitPlan("kumon_fuken_gaku", 11, 2, False, ("bangjing", "dizangxiang", "beifu", "niepanzhihuo")),
            LineupUnitPlan("youko", 4, 1, False, ("poshi", "wangqie", "yinmoluo")),
            LineupUnitPlan("jinten_tamamonomae", 8, 1, True, ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao", "beichuifang")),
            LineupUnitPlan("kuzu_no_ha", 10, 1, True, ("poshi", "kuanggu", "wangqie", "yinmoluo", "shanghunniao", "beichuifang")),
            LineupUnitPlan("tsukuyomi", 12, 2, False, ("poshi", "wangqie", "kuanggu", "yinmoluo", "beichuifang")),
        ),
    ),
    # 8. 9阶荒平常世流火三5费 (v158: 思金神 1F official FRONT ROW 53% self-shield + backline carry buff/orb feeder!)
    "liuhuo": LineupPlaybook(
        key="liuhuo",
        display_name="流火",
        primary_bond="流火",
        secondary_bonds=("常世", "遗念", "鬼火", "锻刃", "易形", "六道"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        hakuzosu_protect_pos=10,
        recommended_preset_name="流火",
        units=(
            LineupUnitPlan("omoikane", 1, 1, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("gashadokuro", 3, 1, False, ("bangjing", "niepanzhihuo", "beifu", "dizangxiang")),
            LineupUnitPlan("kumon_fuken_gaku", 5, 1, False, ("bangjing", "dizangxiang", "beifu", "diaopinghuo", "niepanzhihuo")),
            LineupUnitPlan("yume_san_byakuzou", 7, 1, False, ("dizangxiang", "bangjing", "beifu")),
            LineupUnitPlan("korouka", 9, 1, False, ("beifu", "niepanzhihuo", "zhaocaimao")),
            LineupUnitPlan("hououka", 2, 1, False, ("zhaocaimao", "poshi", "wangqie")),
            LineupUnitPlan("tsukuyomi", 4, 2, False, ("poshi", "wangqie", "kuanggu", "yinmoluo", "beichuifang")),
            LineupUnitPlan("ashura", 6, 1, False, ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao")),
            LineupUnitPlan("tenka_mei_suzu_hime", 8, 1, False, ("poshi", "wangqie", "kuanggu", "yinmoluo", "shanghunniao", "fuyi")),
            LineupUnitPlan("taira_no_masakado", 10, 1, True, ("kuanggu", "yinmoluo", "poshi", "wangqie", "shanghunniao", "fuyi")),
            LineupUnitPlan("kotodama", 12, 2, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang")),
        ),
    ),
    # 9. S4 六道角山多核流 (User Directive v133/v158/v160b/v180b: 薰 1F + 思金神 7F 开2鬼火给后排供火;
    #    寻森小鹿男调至 4B 后排紧随 1:薰+3:一目连出手, 阴摩罗第1顺位兼顾爆发+回火!)
    "qijiaoshan": LineupPlaybook(
        key="qijiaoshan",
        display_name="七角山",
        primary_bond="七角山",
        secondary_bonds=("鬼火", "护佑", "追击", "分裂", "六道"),
        archetype="reroll6",
        target_roll_level=6,
        final_level=9,
        recommended_preset_name="七角山",
        units=(
            LineupUnitPlan("kaoru", 1, 1, True, ("zhaocaimao", "huoling", "bangjing", "beifu", "diaopinghuo")),
            LineupUnitPlan("ichimoku_ren", 3, 1, True, ("bangjing", "niepanzhihuo", "beifu", "dizangxiang", "diaopinghuo")),
            LineupUnitPlan("hotarugusa", 5, 1, True, ("diaopinghuo", "bangjing", "beifu", "dizangxiang", "zhaocaimao")),
            LineupUnitPlan("omoikane", 7, 2, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("zenga_ungaikyou", 9, 3, False, ("bangjing", "zhaocaimao", "beifu")),
            LineupUnitPlan("hakurou", 2, 1, True, ("poshi", "wangqie", "yinmoluo", "kuanggu", "beichuifang")),
            LineupUnitPlan("hiromori_shikaotoko", 4, 1, True, ("yinmoluo", "poshi", "wangqie", "kuanggu", "shanghunniao", "beichuifang", "fuyi")),
            LineupUnitPlan("yamakaze", 6, 1, True, ("poshi", "wangqie", "yingshengchong", "yinmoluo", "shanghunniao")),
            LineupUnitPlan("komatsumaru", 8, 1, True, ("poshi", "wangqie", "beichuifang", "fuyi")),
            LineupUnitPlan("shiki", 10, 2, False, ("poshi", "wangqie", "yinmoluo", "kuanggu", "fuyi")),
            LineupUnitPlan("kotodama", 12, 2, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang")),
        ),
    ),
    # 10. S4 六道鬼火遗念流 (v157c/v158: 思金神 1F official FRONT ROW shield+buff+orb feeder; 季 4B official BACK ROW DPS!)
    "liudao": LineupPlaybook(
        key="liudao",
        display_name="六道言灵",
        primary_bond="遗念",
        secondary_bonds=("鬼火", "六道", "流火", "常世", "狐妖"),
        archetype="fast8",
        target_roll_level=8,
        final_level=9,
        hakuzosu_protect_pos=10,  # Protect main carry 言灵!
        recommended_preset_name="六道",
        units=(
            LineupUnitPlan("omoikane", 1, 1, False, ("zhaocaimao", "huoling", "mumei")),
            LineupUnitPlan("korouka", 3, 1, False, ("bangjing", "beifu", "dizangxiang")),
            LineupUnitPlan("miketsu", 5, 1, False, ("bangjing", "beifu", "mumei", "dizangxiang")),
            LineupUnitPlan("kumon_fuken_gaku", 7, 1, False, ("bangjing", "dizangxiang", "beifu", "niepanzhihuo")),
            LineupUnitPlan("yume_san_byakuzou", 9, 1, False, ("dizangxiang", "bangjing", "beifu", "niepanzhihuo")),
            LineupUnitPlan("gashadokuro", 11, 2, False, ("bangjing", "niepanzhihuo", "beifu", "dizangxiang")),
            LineupUnitPlan("shiki", 4, 2, False, ("poshi", "wangqie", "yinmoluo", "kuanggu", "fuyi")),
            LineupUnitPlan("ashura", 6, 1, False, ("poshi", "wangqie", "yinmoluo", "kuanggu", "shanghunniao")),
            LineupUnitPlan("tsukuyomi", 8, 1, True, ("poshi", "wangqie", "kuanggu", "yinmoluo", "beichuifang")),
            LineupUnitPlan("kotodama", 10, 1, True, ("kuanggu", "yinmoluo", "poshi", "wangqie", "beichuifang", "shanghunniao")),
            LineupUnitPlan("taira_no_masakado", 12, 2, False, ("kuanggu", "yinmoluo", "poshi", "wangqie", "shanghunniao", "fuyi")),
        ),
    ),
}

# Aliases for user/CLI selection
PLAYBOOK_ALIASES: dict[str, str] = {
    "荒川": "arakawa",
    "冥府": "mingfu",
    "海国": "haiguo",
    "寒霜": "hanshuang",
    "hanfrost": "hanshuang",
    "大江山": "dajiangshan",
    "平安京": "pinganjing",
    "狐妖": "huyao",
    "流火": "liuhuo",
    "七角山": "qijiaoshan",
    "六角山": "qijiaoshan",
    "六道": "liudao",
    "六道言灵": "liudao",
    "言灵": "liudao",
}


def get_playbook(name: str) -> LineupPlaybook:
    raw = str(name or "arakawa").strip()
    key = PLAYBOOK_ALIASES.get(raw, raw.lower())
    if key in PLAYBOOKS:
        return PLAYBOOKS[key]
    return PLAYBOOKS["arakawa"]


def choose_opening_playbook(
    owned: list[str],
    affordable: list[str],
    exclude_lineups: Optional[set[str]] = None,
    recent_counts: Optional[dict[str, int]] = None,
) -> LineupPlaybook:
    """Favor owned units over shop offers, align with real opening deal, and prefer unwon T0 lineups.
    When multiple candidate lineups tie (e.g. 0-0 opening match), rotate by fewest recent games so
    remaining un-cleared lineups all get balanced live attempts!"""
    owned_counts = Counter(owned)
    shop_counts = Counter(affordable)
    excluded = exclude_lineups or set()
    rec = recent_counts or {}

    def score(playbook: LineupPlaybook) -> tuple[float, int, int]:
        raw = 0.0
        primary_hits = 0
        for unit in playbook.units:
            # Avoid random 1-cost korouka hijacking into liudao EXCEPT when liudao is starved (0 recent games)
            # while other unwon lineups already ran 2+ times and liuhuo is already cleared!
            if playbook.key == "liudao" and unit.romaji == "korouka":
                liudao_starved = bool(
                    rec
                    and int(rec.get("liudao", 0)) == 0
                    and "liuhuo" in excluded
                    and any(int(v) >= 2 for k, v in rec.items() if k not in excluded)
                )
                if not liudao_starved:
                    continue
            oc = owned_counts[unit.romaji]
            sc = shop_counts[unit.romaji]
            if oc + sc == 0:
                continue
            udef = UNIT_BY_ROMAJI.get(unit.romaji)
            is_prim = bool(udef and playbook.primary_bond in udef.bonds)
            if is_prim:
                primary_hits += oc + sc
            weight = (4 - unit.priority) * (1.20 if is_prim else 0.85)
            raw += (5.0 * oc + sc) * weight
            # Opening pair (2+ copies) is a strong real-game signal for that lineup!
            if oc + sc >= 2:
                raw += 3.5 * (1.2 if is_prim else 0.7)
        # Only grant liudao a synthetic early-fire bonus when we ACTUALLY opened a real 六道/座敷 piece,
        # so random 1-cost korouka/shiro_mujou workers never hijack huyao/hanshuang/pinganjing openers!
        if playbook.key == "liudao":
            has_real_liudao = any(
                (owned_counts[r] + shop_counts[r]) > 0
                for r in ("shiki", "jinkougyou", "zenga_ungaikyou", "kujaku_myoo", "tsukuyomi", "kotodama", "zashiki_Warashi")
            )
            if has_real_liudao:
                fire_hits = sum(
                    owned_counts[r] + shop_counts[r]
                    for r in ("zashiki_Warashi", "kaoru", "shiro_mujou", "korouka")
                )
                raw += min(3.0, fire_hits * 1.0)
        # Only commit to qijiaoshan when we actually open >= 2 七角山 units (never off 1 lone kaoru)!
        if (playbook.archetype == "reroll6" or playbook.key == "qijiaoshan") and primary_hits < 2:
            raw *= 0.12
        # Prefer lineups that have not yet achieved 1st place when multiple match the opening,
        # and apply a recency rotation nudge (v157d: up to -14.0 when played 5+ times in last 12 games) so
        # one lineup (e.g. huyao 5/12 in v156!) cannot hog all runs while strong unwon lineups sit idle!
        unwon_flag = 0 if playbook.key in excluded else 1
        rec_cnt = int(rec.get(playbook.key, 0))
        rec_pen = min(14.0, max(0, rec_cnt - 1) * 3.5) if (rec and unwon_flag) else 0.0
        return (raw + (4.0 if (unwon_flag and raw > 0) else 0.0) - rec_pen, unwon_flag, -rec_cnt)

    pool = [pb for pb in PLAYBOOKS.values() if pb.key not in excluded] or list(PLAYBOOKS.values())
    if not owned and not affordable:
        return min(pool, key=lambda pb: int(rec.get(pb.key, 0))) if rec else pool[0]
    return max(pool, key=score)


# ---------------------------------------------------------------------------
# Stage-Aware Grigri (符咒) Evaluator (Classic 191 + S4 new augments)
# ---------------------------------------------------------------------------

# Base value (gold-equivalent) by grigri name; adjusted dynamically by round & lineup!
GRIGRI_BASE_VALUE: dict[str, float] = {
    # S-tier Gold Economy / Reroll / Level (calibrated to Bilibili BV18B826ZEoM & BV1Kq4d6zEfy 夯->拉 tier list)
    "折上加折": 92.0,
    "返金符咒·贰": 90.0,
    "金运·大吉": 88.0,
    "卜卦·正吉": 86.0,
    "轮入之道·叁": 84.0,
    "捷径·贰": 84.0,
    "以伞为剑": 82.0,
    "鬼神助力·叁": 78.0,
    "返金符咒": 74.0,
    "赏金·贰": 66.0,
    "捷径": 64.0,
    "剥金符咒·叁": 42.0,  # Live 140-game audit: 0/6 Top-2 (avg=5.50) -> refresh into T0 econ/combat!
    "经验御守·叁": 40.0,  # Live 140-game audit: 0/4 Top-2 (avg=5.50, leaves paper 1* Lv8 board like d38e0d!)
    "赏金": 52.0,
    "卜卦·吉": 46.0,
    "修行·大": 38.0,  # v155d: Demoted below gold combat (勇气符咒·叁 52) — hoarding 80g caused 843dc0 -8 bleed!
    "多号机·贰": 50.0,
    "升贺之礼": 38.0,  # v155d: Low value vs combat/econ spikes (91602d #6 R19)
    "紫气东来": 48.0,
    # S4 individual unit power-up augments (very strong!)
    "螺螺螺锤": 68.0,
    "弹射炸弹": 66.0,
    # Gold combat buffs (A-tier 人上人 vs C-tier 拉 traps per BV18B826ZEoM!)
    "御火符咒": 60.0,
    "不息灵符·叁": 58.0,
    "气愈灵符·叁": 44.0,  # Live 60-game audit: 0/3 Top-4 (avg=6.00) -> below combat/econ T0!
    "赋能灵符·叁": 58.0,
    "大妖灵符·叁": 46.0,
    "神赐符咒·叁": 46.0,
    "勇气符咒·叁": 52.0,
    "小鬼灵符·叁": 40.0,
    "强躯灵符·叁": 54.0,
    "不屈灵符·叁": 54.0,
    "破军之势·叁": 38.0,  # C-tier trap in S4 -> refresh!
    "狂野符咒·叁": 36.0,  # C-tier trap in S4 -> refresh!
    "鲜血之拥·叁": 38.0,  # C-tier trap in S4 -> refresh!
    "鲜血之誓·叁": 38.0,
    # Silver Economy / Level / Roll (BV1Kq4d6zEfy: 鬼神助力·贰 / 遗念符咒 / 捷径·贰 are 夯!)
    "鬼神助力·贰": 68.0,
    "遗念符咒": 66.0,
    "百鬼夜行·贰": 50.0,
    "轮入之道·贰": 48.0,
    "洪福·大": 46.0,
    "经验御守·贰": 34.0,
    "金运·中吉": 44.0,
    "剥金符咒·贰": 42.0,
    "招福达摩·贰": 34.0,  # Live 60-game audit: 0/3 Top-4 (avg=6.33) -> refresh into stronger silver!
    "天降之鬼": 38.0,
    "吞金鬼咒·贰": 6.0,   # Economy-wiping trap (consumes all gold!) -> ALWAYS refresh/avoid!
    "多号机": 36.0,
    "招财吉鬼·叁": 44.0,
    "招财吉鬼·贰": 36.0,
    "修行·小": 30.0,
    "化厄为吉·贰": 34.0,
    "寻山问卦·贰": 32.0,
    "蓝调·贰": 30.0,
    "惊喜召唤": 32.0,
    "中坚之力": 28.0,
    "厚积薄发·贰": 28.0,
    "齐心协力": 18.0,   # 拉
    "利金符咒·贰": 8.0,  # 拉 / economy trap
    "吾常足矣·贰": 6.0,  # 拉完了
    "奉纳符·贰": 8.0,    # Economy trap -> ALWAYS refresh/avoid!
    # Silver Soul augments (v155d: keep 招财猫御祝 below main-carry attack soul & combat augments!)
    "招财猫御祝": 42.0,
    "破势御祝": 48.0,
    "网切御祝": 46.0,
    "应声虫御祝": 46.0,
    "阴摩罗御祝": 38.0,  # Live 60-game audit: 0/5 Top-4 (avg=6.60) -> below 破势/网切/涅槃御祝!
    "狰之御祝": 44.0,
    "涅槃御祝": 42.0,
    "蚌之御祝": 40.0,
    "被服御祝": 38.0,
    "伤魂鸟御祝": 38.0,
    "蝠之御祝": 38.0,
    "木魅御祝": 36.0,
    "青女房御祝": 32.0,
    "镜之御祝": 30.0,
    "优选御魂·贰": 38.0,
    # Silver combat buffs (v151b: restore Dec-16 ~40% combat Grigri mix over mediocre secondary seals/utility)
    "破军之势·贰": 50.0,
    "狂野符咒·贰": 44.0,
    "勇气符咒·贰": 46.0,
    "大妖灵符·贰": 48.0,
    "神赐符咒·贰": 48.0,
    "鲜血之拥·贰": 36.0,
    "强躯灵符·贰": 44.0,
    "不屈灵符·贰": 42.0,
    "气愈灵符·贰": 32.0,
    "小鬼灵符·贰": 26.0,
    # Copper
    "索签": 34.0,
    "经验御守": 24.0,  # Live audit: 0/3 Top-2 (avg=6.00)
    "鬼神助力": 32.0,
    "轮入之道": 32.0,
    "百鬼夜行": 30.0,
    "剥金符咒": 28.0,
    "切磋技艺": 28.0,
    "招财吉鬼": 28.0,
    "招福达摩": 26.0,
    "金运·小吉": 26.0,
    "吉运达摩": 26.0,
    "洪福·小": 20.0,     # Live 60-game audit: 0/3 Top-4 (avg=6.67) -> refreshable!
    "化厄为吉": 24.0,
    "寻山问卦": 24.0,
    "厚积薄发": 24.0,
    "吞金鬼咒": 6.0,     # Economy-wiping trap -> ALWAYS refresh/avoid!
    "不为所动": 22.0,
    "优选御魂": 24.0,
    "随机纹章": 26.0,
    "首领猎人": 22.0,
    "秘魂上宾": 24.0,
    "纵横急行": 18.0,
    "蓝调": 16.0,
    "奉纳符": 6.0,       # Economy trap -> ALWAYS refresh/avoid!
    "利金符咒": 8.0,     # Economy trap -> ALWAYS refresh/avoid!
    "祸福相依": 12.0,
    "破军之势": 26.0,
    "狂野符咒": 25.0,
    "勇气符咒": 24.0,
    "大妖灵符": 24.0,
    "神赐符咒": 24.0,
    "鲜血之拥": 22.0,
    "强躯灵符": 22.0,
    "不屈灵符": 22.0,
    "气愈灵符": 20.0,
    "小鬼灵符": 18.0,
}

ECON_GRIGRI_KEYWORDS = ("金运", "返金", "剥金", "吞金", "赏金", "厚积", "洪福", "奉纳", "折上加折", "轮入", "招财吉鬼", "卜卦", "修行", "捷径", "经验", "寻山", "招福", "切磋", "索签")
COMBAT_GRIGRI_KEYWORDS = ("破军", "狂野", "勇气", "大妖", "神赐", "鲜血", "强躯", "不屈", "气愈", "御火", "御祝", "螺螺", "炸弹", "以伞")


def extract_bond_from_badge(name: str) -> Optional[str]:
    """Extract canonical bond name from emblem/seal OCR text (handles missing dots, 甲胃->甲胄, trailing noise)."""
    if not name:
        return None
    raw = re.sub(r"[\s()（）\[\]【】]+", "", str(name))
    if not raw or raw in ("发现纹章", "随机纹章"):
        return None
    for bad, good in BOND_OCR_FIX.items():
        if bad in raw:
            raw = raw.replace(bad, good)
    # Match prefix right before 纹章 or 朱印 (tolerates trailing OCR bleed like '七角山纹章护佑' or '回响纹章贰')
    m = re.search(r"(.+?)(?:朱印|纹章)", raw)
    if not m:
        return None
    cand = m.group(1).strip("·•・")
    cand = BOND_OCR_FIX.get(cand, cand)
    if cand in KNOWN_BONDS:
        return cand
    # Suffix match in case leading noise crept in (e.g. '·七角山纹章')
    for b in sorted(KNOWN_BONDS, key=len, reverse=True):
        if cand.endswith(b):
            return b
    return cand or None


def score_grigri(
    name: str,
    quality: Optional[str],
    playbook: LineupPlaybook,
    round_no: int = 5,
    realm: Optional[str] = None,
) -> float:
    """Stage-aware, lineup-aware Grigri score for 1st-place optimization."""
    if not name:
        return 0.0
    clean = re.sub(r"[\s:：•\-]+", "", name.strip()).replace("参", "叁")
    if clean not in GRIGRI_BASE_VALUE and len(clean) >= 3 and clean[-1] in ("贰", "叁") and clean[-2] != "·":
        dotted = clean[:-1] + "·" + clean[-1]
        if dotted in GRIGRI_BASE_VALUE:
            clean = dotted
    q_mult = {"gold": 1.0, "silver": 0.72, "copper": 0.50}.get(quality or "", 0.7)

    # 1. Check Emblem / Seal (纹章 / 朱印) — huge ceiling multiplier when matching lineup!
    bond = extract_bond_from_badge(clean)
    if bond is not None and clean != "随机纹章":
        is_emblem = "纹章" in clean
        is_high = clean.endswith(("·贰", "·叁", "贰", "叁")) or quality == "gold"
        if bond == playbook.primary_bond or (playbook.key == "liudao" and bond == "六道"):
            # Primary bond emblem unlocks 6/9 max synergy tier — #1 priority!
            return (98.0 if is_emblem else 90.0) + (12.0 if is_high else 0.0)
        if bond == "六道":
            # 六道 is a 1-piece cap bond (already active from any single 六道 unit); live 140-game audit:
            # 六道朱印 on non-liudao lineups was 0/8 Top-2 (avg=5.50) — never beat silver econ/soul/combat augments!
            return (24.0 if is_emblem else 20.0) + (4.0 if is_high else 0.0)
        if bond in playbook.secondary_bonds:
            # v151b: Keep secondary emblems/seals below S-tier combat & economy spikes (live audit: 55% emblem mix crushed Top4%!)
            return (44.0 if is_emblem else 38.0) + (6.0 if is_high else 0.0)
        # Off-lineup emblem is low value
        return 14.0 if is_high else 10.0

    # 1b. Unit-specific Hero Augments: ONLY high-value when that exact carry is in our lineup!
    # Prevents picking 以伞为剑 (ubume) or 弹射炸弹 (komatsumaru) inside 寒霜 and immediately selling them!
    hero_aug_unit = {
        "以伞为剑": "ubume",
        "螺螺螺锤": "kanihime",
        "弹射炸弹": "komatsumaru",
    }
    for aug_key, req_rom in hero_aug_unit.items():
        if aug_key in clean:
            if req_rom not in playbook.unit_map:
                return 18.0
            # v153d: Hero Augments for non-3*-chase 1-cost tanks (e.g. 螺螺螺锤 kanihime in eb4495 R16 haiguo!)
            # are weak at R14+ -> demote so we refresh/pick real combat/econ augments (keep 以伞为剑/弹射炸弹 carries!).
            if round_no >= 14 and not playbook.unit_map[req_rom].chase_3star:
                return 24.0
            break

    # 2. Base value lookup (quality-aware tier recovery -> exact -> dot-insensitive -> stem prefix!)
    # If OCR drops '·叁'/'·贰' on a gold/silver card (e.g. gold '轮入之道' -> '轮入之道·叁' instead of copper '轮入之道'!),
    # prefer the matching quality tier before falling back to the tier-1 bare name!
    base = None
    if "·" not in clean and not clean.endswith(("壹", "贰", "叁")):
        if quality == "gold":
            base = GRIGRI_BASE_VALUE.get(f"{clean}·叁") or GRIGRI_BASE_VALUE.get(f"{clean}·贰")
        elif quality == "silver":
            base = GRIGRI_BASE_VALUE.get(f"{clean}·贰")
    if base is None:
        base = GRIGRI_BASE_VALUE.get(clean)
    if base is None:
        clean_nodot = clean.replace("·", "")
        for k, v in GRIGRI_BASE_VALUE.items():
            if k.replace("·", "") == clean_nodot:
                base = v
                break
    if base is None and len(clean) >= 2:
        stem_matches = [
            v for k, v in GRIGRI_BASE_VALUE.items() if k.split("·")[0] == clean.split("·")[0]
        ]
        if stem_matches:
            base = round(sum(stem_matches) / len(stem_matches) * 0.88, 2)
    if base is None:
        # Handle S4 / unknown grigris gracefully
        if "御祝" in clean:
            base = 40.0
        elif any(k in clean for k in COMBAT_GRIGRI_KEYWORDS):
            base = 52.0 * q_mult
        elif any(k in clean for k in ECON_GRIGRI_KEYWORDS):
            base = 48.0 * q_mult
        else:
            base = 34.0 * q_mult

    # 3. Round-phase adjustments (R5 econ shines; R17 combat shines!)
    is_econ = any(k in clean for k in ECON_GRIGRI_KEYWORDS)
    is_combat = any(k in clean for k in COMBAT_GRIGRI_KEYWORDS)
    if round_no <= 6:
        if is_econ:
            base *= 1.25
        elif is_combat:
            base *= 0.90
    elif round_no >= 16:
        if is_econ:
            # Late game: slow scaling econ like 厚积薄发/修行 is weak; instant gold/roll is still ok
            if any(k in clean for k in ("厚积", "修行", "奉纳", "吞金", "经验")):
                base *= 0.55
            else:
                base *= 0.85
        elif is_combat:
            base *= 1.35

    # Lineup-specific soul augment bonuses
    if "应声虫" in clean and playbook.key in ("haiguo", "pinganjing"):
        base += 18.0
    if "招财猫" in clean and "鬼火" in playbook.all_bonds:
        base += 6.0  # v155d: 42+6=48 (never beats 破势御祝 56 / 网切御祝 54 / 破军之势·贰 50 -> fixes aab891!)
    if "破势" in clean or "网切" in clean:
        base += 8.0
    if playbook.archetype == "reroll6" and any(k in clean for k in ("经验御守", "升贺之礼")):
        # v155d: Reroll-6 (七角山) stays Lv6/Lv7 chasing 3* — level-rush augments waste gold/slots (91602d)!
        base *= 0.70
    if realm == "善见城" and any(k in clean for k in ("厚积", "金运")):
        base *= 0.85

    return round(base, 2)


def should_refresh_grigri(
    score: float,
    quality: Optional[str],
    round_no: int = 5,
) -> bool:
    """Decide whether a grigri option is weak enough to use its free 1x refresh."""
    thresholds = {"gold": 56.0, "silver": 40.0, "copper": 27.0}
    cutoff = thresholds.get(quality or "silver", 38.0)
    if round_no >= 16:
        cutoff *= 0.95
    return score < cutoff


# ---------------------------------------------------------------------------
# Board positioning helper for dynamic / flex / unknown units
# ---------------------------------------------------------------------------

FRONT_SLOTS = (1, 3, 5, 7, 9, 11)
BACK_SLOTS = (2, 4, 6, 8, 10, 12)


def unit_wants_front_row(
    romaji: str,
    playbook: Optional[LineupPlaybook] = None,
) -> bool:
    """Single Source of Truth for whether a unit belongs on FRONT ROW (odd 1/3/5/7/9/11)
    vs BACK ROW (even 2/4/6/8/10/12), respecting playbook slot parity and live-verified UnitDef.row."""
    if playbook is not None:
        plan = playbook.unit_map.get(romaji)
        if plan is not None:
            return (plan.position % 2) == 1
    unit = UNIT_BY_ROMAJI.get(romaji)
    if unit is None:
        return False
    if unit.row == "front":
        return True
    if unit.row == "back":
        return False
    return unit.role in ("front_tank", "front_bruiser", "melee_dps")


def preferred_slot_for_unit(
    romaji: str,
    playbook: LineupPlaybook,
    occupied: set[int],
) -> Optional[int]:
    """Choose best open 1..12 board slot respecting official/tactical row & action order."""
    plan = playbook.unit_map.get(romaji)
    if plan is not None and plan.position not in occupied:
        return plan.position
    unit = UNIT_BY_ROMAJI.get(romaji)
    role = unit.role if unit else "sub_dps"
    if unit_wants_front_row(romaji, playbook):
        order = (1, 3, 5, 7, 9, 11, 2, 4, 6, 8, 10, 12)
    elif role == "fire_support":
        order = (2, 4, 6, 8, 10, 12, 1, 3, 5, 7, 9, 11)
    elif role == "shield_support":
        order = (6, 4, 8, 2, 10, 12, 1, 3, 5, 7, 9, 11)
    else:  # main_dps / sub_dps -> protected back row right-of-fire-support
        order = (6, 8, 10, 4, 12, 2, 5, 7, 9, 3, 11, 1)
    for slot in order:
        if slot not in occupied:
            return slot
    return None


# ---------------------------------------------------------------------------
# Zero-dependency runtime loader for saved ChessConfig (works in .playvenv!)
# ---------------------------------------------------------------------------

_RUNTIME_REALM_ALIASES: dict[str, str] = {
    "自动": "auto",
    "智能优选": "auto",
    "智能优选（自动投票）": "auto",
    "不投票": "none",
    "不投票（等待截止）": "none",
    "善见域": "善见城",
}

_RUNTIME_POLICY_ALIASES: dict[str, str] = {
    "混合小模型": "hybrid",
    "混合小模型（推荐）": "hybrid",
    "纯小模型": "neural",
    "纯小模型决策": "neural",
    "规则基线": "rule",
    "规则策略基线": "rule",
}

_RUNTIME_GOAL_ALIASES: dict[str, str] = {
    "打满设定局数": "none",
    "前二即停": "top2",
    "前二即停（冲分）": "top2",
    "吃鸡即停": "first",
    "吃鸡即停（冲第一）": "first",
    "target_top2": "top2",
    "target_1st": "first",
}


def _parse_hhmmss_seconds(raw: object) -> Optional[int]:
    if raw is None:
        return None
    s = str(raw).strip()
    m = re.match(r"^(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?$", s)
    if not m:
        return None
    hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
        return hh * 3600 + mm * 60 + ss
    return None


def resolve_chess_runtime_config(
    profile: str = "tomoe1",
    oas_repo=None,
    *,
    lineup_override: Optional[str] = None,
) -> dict:
    """Load ChessPro runtime config from config/{profile}.json with stdlib only.

    Works identically in `.playvenv` (no FastAPI/Pydantic) and `.stackvenv-313`.
    An explicit non-auto `lineup_override` takes precedence over the saved lineup;
    otherwise `chess_config.lineup` (or legacy `lineup_bond`) from disk is honored.
    """
    import json
    import os
    from pathlib import Path
    from chess_pro import AUTO_LINEUP, MATCH_TIME_LIMIT_S

    defaults: dict = {
        "policy_mode": "hybrid",
        "lineup": AUTO_LINEUP,
        "stop_goal": "none",
        "realm_vote": "auto",
        "auto_refresh_grigri": True,
        "use_recommended_badge": False,
        "run_count": 1,
        "matchmaking_timeout_seconds": 90,
        "limit_time_seconds": int(MATCH_TIME_LIMIT_S),
    }

    root = Path(__file__).resolve().parents[1]
    if oas_repo:
        repo = Path(oas_repo)
    else:
        env = os.environ.get("TOMOE_OAS_DIR", "").strip()
        repo = Path(env) if env else (root / "oas_embedded")

    clean_prof = str(profile or "tomoe1").strip() or "tomoe1"
    if clean_prof in (".", "..") or "/" in clean_prof or "\\" in clean_prof:
        clean_prof = "tomoe1"

    cfg_path = repo / "config" / f"{clean_prof}.json"
    if not cfg_path.is_file():
        cfg_path = repo / "config" / "template.json"

    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            cc = ((raw or {}).get("chess") or {}).get("chess_config")
            if isinstance(cc, dict):
                pm_raw = str(cc.get("policy_mode") or "").strip()
                pm = _RUNTIME_POLICY_ALIASES.get(pm_raw, pm_raw.lower())
                if pm in ("hybrid", "neural", "rule"):
                    defaults["policy_mode"] = pm

                lu_src = cc.get("lineup") if "lineup" in cc else cc.get("lineup_bond")
                if lu_src is not None:
                    lu_raw = str(lu_src).strip()
                    if lu_raw in ("auto", "自动", "AI自动选择", "AI 自动选择"):
                        defaults["lineup"] = AUTO_LINEUP
                    else:
                        lu = PLAYBOOK_ALIASES.get(lu_raw, lu_raw.lower())
                        if lu in PLAYBOOKS:
                            defaults["lineup"] = lu

                sg_raw = str(cc.get("stop_goal") or "").strip()
                sg = _RUNTIME_GOAL_ALIASES.get(sg_raw, sg_raw.lower())
                if sg in ("none", "top2", "first"):
                    defaults["stop_goal"] = sg

                rv_raw = str(cc.get("realm_vote") or "").strip()
                if rv_raw:
                    defaults["realm_vote"] = _RUNTIME_REALM_ALIASES.get(rv_raw, rv_raw)

                if "auto_refresh_grigri" in cc:
                    defaults["auto_refresh_grigri"] = bool(cc["auto_refresh_grigri"])
                if "use_recommended_badge" in cc:
                    defaults["use_recommended_badge"] = bool(cc["use_recommended_badge"])

                if "run_count" in cc:
                    try:
                        rc = int(cc["run_count"])
                        defaults["run_count"] = -1 if rc < 0 else max(1, rc)
                    except (TypeError, ValueError):
                        pass

                if "matchmaking_timeout_seconds" in cc:
                    try:
                        mt = int(cc["matchmaking_timeout_seconds"])
                        defaults["matchmaking_timeout_seconds"] = max(15, min(600, mt))
                    except (TypeError, ValueError):
                        pass

                lt_s = _parse_hhmmss_seconds(cc.get("limit_time"))
                if lt_s is not None and lt_s >= 60:
                    defaults["limit_time_seconds"] = lt_s
        except Exception:
            pass

    ov_raw = str(lineup_override or "").strip()
    if ov_raw:
        ov = PLAYBOOK_ALIASES.get(ov_raw, ov_raw.lower())
        if ov != AUTO_LINEUP and ov in PLAYBOOKS:
            defaults["lineup"] = ov
    return defaults
