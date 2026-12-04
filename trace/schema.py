"""Tomoe AI — trace schema.

Typed events extracted from OAS run logs (``log/<date>_<instance>.txt``).
Stdlib-only: the pipeline must run without the OAS environment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Union


@dataclass
class LogLine:
    """One physical log line (continuation lines already folded in)."""
    ts: datetime
    source: str          # e.g. "control.py:0127"
    level: str           # INFO / WARNING / ERROR / DEBUG / CRITICAL
    message: str


@dataclass
class Click:
    ts: datetime
    target: str
    x: int
    y: int
    duration: float


@dataclass
class Swipe:
    ts: datetime
    x1: int
    y1: int
    x2: int
    y2: int
    duration: float
    target: Optional[str] = None


@dataclass
class ClickOutcome:
    ts: datetime
    target: str
    changed: bool
    verified: bool = False     # True = "verified before next input"


@dataclass
class PageSwitch:
    ts: datetime
    src: str
    dst: str


@dataclass
class PageArrived:
    ts: datetime
    page: str
    elapsed: Optional[float] = None


@dataclass
class Goto:
    ts: datetime
    dest: str


@dataclass
class NavPlan:
    ts: datetime
    current: str
    path: list = field(default_factory=list)


@dataclass
class OcrRead:
    ts: datetime
    rule: str
    value: str
    box: Optional[tuple] = None


@dataclass
class Recovery:
    ts: datetime
    kind: str          # esc / nav_fence / ...
    n: int
    reason: str


@dataclass
class PageDetectMiss:
    ts: datetime
    what: str
    scope: str


@dataclass
class TaskEvent:
    ts: datetime
    kind: str          # start / failed / checkpoint / pending
    task: str
    detail: str = ""


@dataclass
class UiVerify:
    """`UI next state verified in two fresh frames` — post-action verification."""
    ts: datetime


@dataclass
class Decision:
    """Explicit policy decision emitted by a task (e.g. Chess state_loop)."""
    ts: datetime
    source: str
    round: int
    mode: str
    phase: str
    prep_done: bool
    action: str


@dataclass
class OcrMiss:
    ts: datetime
    rule: str


@dataclass
class BattleStart:
    ts: datetime


@dataclass
class BattleStuck:
    ts: datetime
    kind: str          # guard / record
    detail: str = ""


@dataclass
class CountUpdate:
    ts: datetime
    count: int


@dataclass
class ChipRead:
    ts: datetime
    round: int
    text: str


@dataclass
class AreaStatus:
    """RyouToppa area scan result: `Area [N] is already broken` / futile."""
    ts: datetime
    index: int             # 1-based area number
    status: str            # broken / futile


Event = Union[
    Click, Swipe, ClickOutcome, PageSwitch, PageArrived, Goto, NavPlan,
    OcrRead, OcrMiss, Recovery, PageDetectMiss, TaskEvent, UiVerify,
    Decision, BattleStart, BattleStuck, CountUpdate, ChipRead, AreaStatus,
]
