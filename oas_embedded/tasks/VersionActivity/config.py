# This Python file uses the following encoding: utf-8
"""版本活动（倚梦飞行）任务配置：支持绮想之夜（探索）与安可合战（战斗）。"""
from __future__ import annotations

from datetime import time, timedelta
from enum import Enum

from pydantic import Field, validator

from module.config.multi_select import normalize_multi_select
from module.logger import logger
from tasks.Component.GeneralBattle.config_general_battle import GeneralBattleConfig
from tasks.Component.SwitchSoul.switch_soul_config import SwitchSoulConfig
from tasks.Component.config_base import ConfigBase, Time
from tasks.Component.config_scheduler import Scheduler


class VersionActivityMode(str, Enum):
    EXPLORE = "绮想之夜"
    BATTLE = "安可合战"


VERSION_ACTIVITY_MODE_ORDER: tuple[str, ...] = (
    VersionActivityMode.EXPLORE.value,
    VersionActivityMode.BATTLE.value,
)

_MODE_ALIASES: dict[str, str] = {
    "绮想之夜": VersionActivityMode.EXPLORE.value,
    "綺想之夜": VersionActivityMode.EXPLORE.value,
    "绮想之夜（探索）": VersionActivityMode.EXPLORE.value,
    "绮想之夜(探索)": VersionActivityMode.EXPLORE.value,
    "探索": VersionActivityMode.EXPLORE.value,
    "探索模式": VersionActivityMode.EXPLORE.value,
    "探索绮想之夜": VersionActivityMode.EXPLORE.value,
    "explore": VersionActivityMode.EXPLORE.value,
    # 兼容旧期配置平滑迁移
    "牌中幻境": VersionActivityMode.EXPLORE.value,
    "探索牌中幻境": VersionActivityMode.EXPLORE.value,
    "card_realm": VersionActivityMode.EXPLORE.value,
    "card": VersionActivityMode.EXPLORE.value,
    "安可合战": VersionActivityMode.BATTLE.value,
    "安可合战（战斗）": VersionActivityMode.BATTLE.value,
    "安可合战(战斗)": VersionActivityMode.BATTLE.value,
    "战斗": VersionActivityMode.BATTLE.value,
    "战斗模式": VersionActivityMode.BATTLE.value,
    "战斗安可合战": VersionActivityMode.BATTLE.value,
    "battle": VersionActivityMode.BATTLE.value,
    # 兼容旧期配置平滑迁移
    "罪狱试炼": VersionActivityMode.BATTLE.value,
    "战斗罪狱试炼": VersionActivityMode.BATTLE.value,
    "prison_trial": VersionActivityMode.BATTLE.value,
    "trial": VersionActivityMode.BATTLE.value,
}


class VersionActivityConfig(ConfigBase):
    play_modes: list[VersionActivityMode] = Field(
        default=[
            VersionActivityMode.EXPLORE,
            VersionActivityMode.BATTLE,
        ],
        title="玩法选择",
        description="version_activity_play_modes_help",
    )
    card_realm_limit: int = Field(
        default=100,
        ge=0,
        le=9999,
        title="绮想之夜（探索）挑战次数",
        description="version_activity_card_realm_limit_help",
    )
    prison_trial_limit: int = Field(
        default=50,
        ge=0,
        le=9999,
        title="安可合战（战斗）挑战次数",
        description="version_activity_prison_trial_limit_help",
    )
    limit_time: Time = Field(
        default=Time(hour=1, minute=30),
        title="最长运行时间",
        description="version_activity_limit_time_help",
    )
    active_souls_clean: bool = Field(
        default=False,
        title="自动整理御魂",
        description="active_souls_clean_help",
    )

    @validator("play_modes", pre=True, always=True)
    def parse_play_modes(cls, value):
        if value is None:
            return [VersionActivityMode.EXPLORE, VersionActivityMode.BATTLE]
        items = normalize_multi_select(value)
        out: list[str] = []
        for raw in items:
            if isinstance(raw, VersionActivityMode):
                val = raw.value
            else:
                key = str(raw).strip()
                if not key:
                    continue
                val = _MODE_ALIASES.get(key) or _MODE_ALIASES.get(key.lower())
                if val is None:
                    raise ValueError(
                        f"玩法选择仅支持 {'、'.join(VERSION_ACTIVITY_MODE_ORDER)}，当前为 {key}"
                    )
            if val not in out:
                out.append(val)
        return out

    @validator("limit_time", pre=True, always=True)
    def parse_limit_time(cls, value):
        if isinstance(value, str):
            raw = value.strip()
            if raw.isdigit():
                delta = timedelta(seconds=int(raw))
                return time(
                    hour=delta.seconds // 3600,
                    minute=delta.seconds // 60 % 60,
                    second=delta.seconds % 60,
                )
            try:
                return time.fromisoformat(raw)
            except ValueError:
                logger.warning("Invalid VersionActivity limit_time value. Expected HH:MM:SS")
                return time(hour=1, minute=30)
        return value

    @property
    def limit_time_seconds(self) -> float:
        if isinstance(self.limit_time, time):
            total = self.limit_time.hour * 3600 + self.limit_time.minute * 60 + self.limit_time.second
            return float(total) if total > 0 else 5400.0
        if isinstance(self.limit_time, timedelta):
            total = int(self.limit_time.total_seconds())
            return float(total) if total > 0 else 5400.0
        return 5400.0

    @property
    def ordered_modes(self) -> list[str]:
        selected = {
            item.value if isinstance(item, VersionActivityMode) else str(item)
            for item in (self.play_modes or [])
        }
        out: list[str] = []
        if VersionActivityMode.EXPLORE.value in selected and int(self.card_realm_limit or 0) > 0:
            out.append("card_realm")
        if VersionActivityMode.BATTLE.value in selected and int(self.prison_trial_limit or 0) > 0:
            out.append("prison_trial")
        return out


class VersionActivity(ConfigBase):
    scheduler: Scheduler = Field(default_factory=Scheduler)
    version_activity_config: VersionActivityConfig = Field(default_factory=VersionActivityConfig)
    switch_soul: SwitchSoulConfig = Field(default_factory=SwitchSoulConfig)
    card_realm_battle_conf: GeneralBattleConfig = Field(default_factory=GeneralBattleConfig)
    prison_trial_battle_conf: GeneralBattleConfig = Field(default_factory=GeneralBattleConfig)
