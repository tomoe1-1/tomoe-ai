# This Python file uses the following encoding: utf-8

from enum import Enum

from pydantic import Field

from tasks.Component.config_base import ConfigBase, Time
from tasks.Component.config_scheduler import Scheduler
from tasks.Chess.strategy.lineup import LineupBond


class ChessLineupMode(str, Enum):
    STRATEGY = '原策略'
    GAME_RECOMMENDED = '游戏推荐'


class ChessRealmVote(str, Enum):
    AUTO = '自动'
    SUZUKA = '铃鹿山'
    ZENKEN = '善见城'
    KOUKOU = '香行域'


class ChessConfig(ConfigBase):
    """百鬼棋局循环与结束条件。"""

    lineup_mode: ChessLineupMode = Field(
        title='阵容选择模式', default=ChessLineupMode.STRATEGY,
        description='原策略保持现有阵容规则；游戏推荐在局内应用推荐阵容，只买带荐标志的式神。',
    )
    recommended_lineup_name: str = Field(
        title='游戏推荐阵容名称', default='',
        description='需与游戏阵容列表中的名称完全相同；留空沿用下方阵容羁绊名称。',
    )
    realm_vote: ChessRealmVote = Field(
        title='开局幻境投票', default=ChessRealmVote.AUTO,
        description='自动不投票并等待截止；指定幻境只投一票，最终结果由8位玩家共同决定。',
    )

    lineup_bond: LineupBond = Field(
        title='选择阵容羁绊',
        default=LineupBond.ARAKAWA,
        description='选择阵容羁绊。',
    )

    rank_protection: bool = Field(
        title='保段位',
        default=False,
        description='勾选启用保段位。',
    )

    run_count: int = Field(
        title='执行次数',
        default=1,
        ge=-1,
        description='填写局数；-1表示不限次数。',
    )
    matchmaking_timeout_seconds: int = Field(
        title='匹配限制时间（秒）',
        default=60,
        ge=10,
        description='单位：秒，至少10秒。',
    )
    limit_time: Time = Field(
        title='运行时间限制',
        default=Time(minute=30),
        description='格式：时:分:秒，例如00:30:00。',
    )
    coin_full_exit: bool = Field(
        title='刷满鼬乐币',
        default=False,
        description='勾选后刷满鼬乐币即停止。',
    )
    continue_grigri_refresh_below_nine: bool = Field(
        title='刷新非前40%符咒',
        default=True,
        description='勾选刷新收益排名前40%以外的符咒。',
    )


class Chess(ConfigBase):
    scheduler: Scheduler = Field(default_factory=Scheduler)
    chess_config: ChessConfig = Field(default_factory=ChessConfig)
