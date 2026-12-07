# This Python file uses the following encoding: utf-8

from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from tasks.Component.config_base import ConfigBase, Time
from tasks.Component.config_scheduler import Scheduler


class ChessPolicyMode(str, Enum):
    HYBRID = 'hybrid'
    NEURAL = 'neural'
    RULE = 'rule'


class ChessLineup(str, Enum):
    AUTO = 'auto'
    ARAKAWA = 'arakawa'
    MINGFU = 'mingfu'
    HAIGUO = 'haiguo'
    HANSHUANG = 'hanshuang'
    DAJIANGSHAN = 'dajiangshan'
    PINGANJING = 'pinganjing'
    HUYAO = 'huyao'
    LIUHUO = 'liuhuo'
    QIJIAOSHAN = 'qijiaoshan'
    LIUDAO = 'liudao'


class ChessStopGoal(str, Enum):
    NONE = 'none'
    TOP2 = 'top2'
    FIRST = 'first'


class ChessRealmVote(str, Enum):
    AUTO = 'auto'
    NONE = 'none'
    KUJAKU = '孔雀国'
    TOKOYO = '常世之国'
    KOUKOU = '香行域'
    SUZUKA = '铃鹿山'
    TSUKINOUMI = '月之海'
    SHINGONTOU = '真言塔'
    JOUFUTSU = '净佛刹'
    SAKUKIMORI = '错季森'
    KUNKOU = '熏香域'
    EISEINOUMI = '永生之海'
    ZENKEN = '善见城'


_LEGACY_LINEUP_MAP: dict[str, str] = {
    'auto': 'auto',
    '自动': 'auto',
    'AI自动选择': 'auto',
    'AI 自动选择': 'auto',
    '荒川': 'arakawa',
    '冥府': 'mingfu',
    '海国': 'haiguo',
    '寒霜': 'hanshuang',
    'hanfrost': 'hanshuang',
    '大江山': 'dajiangshan',
    '平安京': 'pinganjing',
    '狐妖': 'huyao',
    '流火': 'liuhuo',
    '七角山': 'qijiaoshan',
    '六角山': 'qijiaoshan',
    '六道': 'liudao',
    '六道言灵': 'liudao',
    '言灵': 'liudao',
}

_LEGACY_REALM_MAP: dict[str, str] = {
    '自动': 'auto',
    '智能优选': 'auto',
    '智能优选（自动投票）': 'auto',
    '不投票': 'none',
    '不投票（等待截止）': 'none',
    '善见域': '善见城',
}

_LEGACY_POLICY_MAP: dict[str, str] = {
    '混合小模型': 'hybrid',
    '混合小模型（推荐）': 'hybrid',
    '纯小模型': 'neural',
    '纯小模型决策': 'neural',
    '规则基线': 'rule',
    '规则策略基线': 'rule',
}

_LEGACY_STOP_GOAL_MAP: dict[str, str] = {
    '打满设定局数': 'none',
    '前二即停': 'top2',
    '前二即停（冲分）': 'top2',
    '吃鸡即停': 'first',
    '吃鸡即停（冲第一）': 'first',
    'target_top2': 'top2',
    'target_1st': 'first',
}


def _normalize_enum_value(val: Any, alias_map: dict[str, str], valid_values: set[str], default: str) -> str:
    raw = getattr(val, 'value', val)
    text = str(raw or '').strip()
    if not text:
        return default
    if text in valid_values:
        return text
    low = text.lower()
    if low in valid_values:
        return low
    mapped = alias_map.get(text) or alias_map.get(low)
    if mapped in valid_values:
        return mapped
    return default


class ChessConfig(ConfigBase):
    """百鬼棋局（ChessPro 已训练小模型 + S4 十阵容）运行配置。"""

    policy_mode: ChessPolicyMode = Field(
        title='决策模型模式',
        default=ChessPolicyMode.HYBRID,
        description='混合小模型结合已训练的 chess_policy_v1 神经网络（经济/买卡/价值三头）与 S4 策略护栏；纯小模型完全由神经网络主导（保留残血兜底）；规则基线仅使用 S4 多阵容策略引擎。',
    )
    lineup: ChessLineup = Field(
        title='目标阵容',
        default=ChessLineup.AUTO,
        description='选择百鬼棋局 S4 已训练体系（共 10 套阵容）；AI 自动选择会根据开局发牌、商店与历史战绩动态切入最优阵容。',
    )
    stop_goal: ChessStopGoal = Field(
        title='对局达成目标',
        default=ChessStopGoal.NONE,
        description='控制多局连打的提前停止条件与自动选阵优先级：前二即停在达成前 2 名后提前结束（自动选阵优先未拿过前二的阵容）；吃鸡即停在达成第 1 名后提前结束（自动选阵优先未登顶的阵容）。',
    )
    realm_vote: ChessRealmVote = Field(
        title='开局幻境投票',
        default=ChessRealmVote.AUTO,
        description='智能优选按模型高上限优先级投票（孔雀国 > 常世之国 > 香行域 > 阵容偏好，自动规避无利息善见城）；指定幻境优先投该幻境，未出现时回退智能优选。',
    )
    auto_refresh_grigri: bool = Field(
        title='自动刷新低分符咒',
        default=True,
        description='开启后按 S4 阵容与阶段感知符咒评分（无 S 级且低于金 56 / 银 40 / 铜 27 阈值）自动消耗免费刷新换取高收益符咒。',
    )
    use_recommended_badge: bool = Field(
        title='参考局内「荐」标',
        default=False,
        description='开启后在商店识别游戏自带「荐」角标并给予额外买卡权重；默认关闭，完全按已训练模型与 10 套 S4 阵容策略执行。',
    )
    run_count: int = Field(
        title='执行局数',
        default=1,
        ge=-1,
        description='连续执行的对局数；1 表示单局，-1 表示在运行时间限制内持续连打直至达成停止目标。',
    )
    matchmaking_timeout_seconds: int = Field(
        title='匹配超时限制（秒）',
        default=90,
        ge=15,
        le=600,
        description='大厅匹配等待上限（单位：秒，15~600）；超时自动取消并重新匹配。',
    )
    limit_time: Time = Field(
        title='运行时间限制',
        default=Time(hour=1, minute=0, second=0),
        description='格式：时:分:秒（默认 01:00:00）；超出后完成收尾并安全返回庭院。',
    )

    @model_validator(mode='before')
    @classmethod
    def _migrate_legacy_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)

        policy_vals = {e.value for e in ChessPolicyMode}
        if 'policy_mode' in out:
            out['policy_mode'] = _normalize_enum_value(
                out['policy_mode'], _LEGACY_POLICY_MAP, policy_vals, ChessPolicyMode.HYBRID.value
            )

        lineup_vals = {e.value for e in ChessLineup}
        if 'lineup' in out:
            out['lineup'] = _normalize_enum_value(
                out['lineup'], _LEGACY_LINEUP_MAP, lineup_vals, ChessLineup.AUTO.value
            )
        elif 'lineup_bond' in out:
            out['lineup'] = _normalize_enum_value(
                out['lineup_bond'], _LEGACY_LINEUP_MAP, lineup_vals, ChessLineup.AUTO.value
            )

        goal_vals = {e.value for e in ChessStopGoal}
        if 'stop_goal' in out:
            out['stop_goal'] = _normalize_enum_value(
                out['stop_goal'], _LEGACY_STOP_GOAL_MAP, goal_vals, ChessStopGoal.NONE.value
            )

        realm_vals = {e.value for e in ChessRealmVote}
        if 'realm_vote' in out:
            out['realm_vote'] = _normalize_enum_value(
                out['realm_vote'], _LEGACY_REALM_MAP, realm_vals, ChessRealmVote.AUTO.value
            )

        if 'run_count' in out:
            try:
                rc = int(out['run_count'])
                if rc == 0:
                    out['run_count'] = 1
            except (TypeError, ValueError):
                pass

        return out


class Chess(ConfigBase):
    scheduler: Scheduler = Field(default_factory=Scheduler)
    chess_config: ChessConfig = Field(default_factory=ChessConfig)
