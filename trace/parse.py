"""Parser: OAS log files -> typed trace events.

Line format (columns are space-padded)::

    YYYY-MM-DD HH:MM:SS.mmm |  source.py:NNNN |  LEVEL | message

Long messages wrap onto continuation lines (no timestamp); those are folded
back into the preceding LogLine. Banner/box-drawing lines (starting with a
box character) are neither events nor continuations and are skipped.

Usage::

    for ev in parse_file(path):
        ...
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from typing import Iterator, Optional

from .schema import (AreaStatus, BattleStart, BattleStuck, ChipRead, Click,
                     ClickOutcome, CountUpdate, Decision, Goto, LogLine,
                     NavPlan, OcrMiss, OcrRead, PageArrived, PageDetectMiss,
                     PageSwitch, Recovery, Swipe, TaskEvent, UiVerify)

LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})\s*\|\s*"
    r"(?P<source>[\w./]+\.py:\d+)\s*\|\s*"
    r"(?P<level>INFO|WARNING|ERROR|DEBUG|CRITICAL)\s*\|\s*"
    r"(?P<msg>.*?)\s*$"
)
_BANNER_CHARS = set("│└├─╭╮╰╯┌┐═║┄┅┈┉╔╗╚╝╠╣╦╩╬")


def _is_decoration(line: str) -> bool:
    """True for box-drawing banner lines.

    Task-start banners are three rows, and the middle row carries the task
    name (``──── MOMENTACTIVITY ────``), so an all-decoration test is not
    enough — use a decoration-ratio test instead. Legit wrapped messages
    (rule names, file paths) contain no box-drawing characters at all.
    """
    s = line.strip()
    if not s:
        return False
    deco = sum(1 for ch in s if ch in _BANNER_CHARS)
    return deco / len(s) >= 0.7

CLICK_RE = re.compile(
    r"^\[(?P<dur>\d+(?:\.\d+)?)s\] Click \(\s*(?P<x>\d+),\s*(?P<y>\d+)\) @ (?P<target>\S+)"
)
SWIPE_RE = re.compile(
    r"^\[(?P<dur>\d+(?:\.\d+)?)s\] Swipe \(\s*(?P<x1>\d+),\s*(?P<y1>\d+)\) -> "
    r"\(\s*(?P<x2>\d+),\s*(?P<y2>\d+)\)(?: @ (?P<target>\S+))?"
)
OUTCOME_CAPTURED_RE = re.compile(
    r"^Click result captured in two fresh frames: (?P<target>\S+); changed=(?P<changed>True|False)"
)
OUTCOME_VERIFIED_RE = re.compile(
    r"^Click response verified before next input: (?P<target>\S+)"
)
OUTCOME_BLOCKED_RE = re.compile(
    r"^ClickResponseUnchanged: .*repeat blocked: (?P<target>\S+)$"
)
UI_VERIFY_RE = re.compile(r"^UI next state verified in two fresh frames$")
DECISION_RE = re.compile(
    r"^Chess decision: round=(?P<round>\d+), mode='(?P<mode>[^']*)', "
    r"phase=(?P<phase>\w+), prep_done=(?P<prep>True|False), action=(?P<action>\w+)$"
)
CHIP_RE = re.compile(r"^Chess chip: r=(?P<r>\d+) \[(?P<text>[^\]]*)\]$")
OCR_MISS_RE = re.compile(r"^\[(?P<rule>\w+)\]: No text detected in ROI$")
OCR_BRACKET_RE = re.compile(r"^OCR \[(?P<rule>\S+)\] detected in \[(?P<val>[^\]]*)\]")
OCR_PAREN_RE = re.compile(r"^OCR \[(?P<rule>\S+)\] detected in \((?P<box>[^)]*)\)")
PAGE_SWITCH_RE = re.compile(r"^Page switch: (?P<src>\S+) -> (?P<dst>\S+)")
PAGE_ARRIVED_RE = re.compile(
    r"^(?:\[(?P<el>\d+(?:\.\d+)?)s\] )?Page arrived (?P<page>\S+)"
)
UI_PAGE_RE = re.compile(r"^\[UI\] (?P<page>page_\S+)")
GOTO_RE = re.compile(r"^<<< UI GOTO (?P<dest>\S+) >>>")
FOLLOWING_PATH_RE = re.compile(r"^Current page: (?P<cur>\S+)\. Following path:\s*$")
PATH_RE = re.compile(r"^(?P<path>\w+(?: -> \w+)+)$")
ESC_RECOVERY_RE = re.compile(r"^ESC recovery (?P<n>\d+)/\d+: (?P<reason>.*)$")
ESC_DISPATCH_RE = re.compile(
    r"^ESC recovery: Android BACK dispatched to configured device; awaiting page verification$"
)
NAV_FENCE_RE = re.compile(
    r"^Navigation click fenced; reidentify after Android BACK: (?P<reason>.*)$"
)
DETECT_MISS_RE = re.compile(
    r"^Page detect miss\[(?P<what>\w+)\]: scoped=\['?(?P<scope>\w+)'?\]"
)
BATTLE_START_RE = re.compile(r"^GENERAL BATTLE START$")
STUCK_GUARD_RE = re.compile(r"^Arm battle stuck guard$")
STUCK_RECORD_RE = re.compile(r"^Add stuck record: (?P<detail>\S+)$")
COUNT_RE = re.compile(r"^Current count: (?P<n>\d+)$")
AREA_BROKEN_RE = re.compile(r"^Area \[(?P<n>\d+)\] is already broken; select another target$")
AREA_FUTILE_RE = re.compile(r"^Area \[(?P<n>\d+)\] is futile attack, skip\.$")
TASK_START_RE = re.compile(r"^\[Task\] (?P<task>\S+) \((?P<detail>[^)]*)\)")
TASK_FAILED_RE = re.compile(r"^Task `(?P<task>\w+)` failed; retry at (?P<at>.*)$")
TASK_CHECKPOINT_RE = re.compile(r"^Task `(?P<task>\w+)` checkpoint retained(?P<detail>.*)$")
TASK_SCHED_START_RE = re.compile(r"^Scheduler: Start task `(?P<task>\w+)`$")
TASK_SCHED_END_RE = re.compile(r"^Scheduler: End task `(?P<task>\w+)`$")
TASK_SCHED_INCOMPLETE_RE = re.compile(
    r"^Scheduler: task `(?P<task>\w+)` incomplete; progress retained.*$"
)
TASK_UNFINISHED_WORK_RE = re.compile(
    r"^(?P<task>\w+) ended without completing its work; retain the task$"
)
PENDING_RE = re.compile(r"^Pending tasks: \[(?P<tasks>.*)\]")

# Known non-event lines: accounted for in coverage audits, never trained on.
NOISE_RES = [
    re.compile(p) for p in (
        r"^\[Package_name\] ",
        r"^Active main costume: ",
        r"^auto save config$",
        r"^Screenshot interval set to ",
        r"^\s*└── ",
        r"^\[Device Orientation\] ",
        r"^Recovery policy: Android BACK ",
        r"^Log cleanup finished$",
        r"^\d+\.\d+\.\d+\.\d+:\d+$",       # adb endpoints, e.g. 127.0.0.1:16384
        r"^already connected to ",
        r"^Start scheduler loop: ",
        r"^显示窗口: ",
        r"^DEVICE$",
        r"^\[AdbBinary\] ",
        r"^\[AdbClient\] ",
        r"^<<< DETECT DEVICE >>>$",
        r"^Here are the available devices",
        r"^emulator-\d+$",
        r"^module_path: ",
        r"^No task pending$",
        r"^Enable random main costume detection: ",
    )
]


def is_noise(line: LogLine) -> bool:
    return any(r.match(line.message) for r in NOISE_RES)


def iter_log_lines(path) -> Iterator[LogLine]:
    """Yield LogLines, folding wrapped continuation lines into the previous one."""
    pending: Optional[LogLine] = None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            m = LINE_RE.match(line)
            if m:
                if pending is not None:
                    yield pending
                pending = LogLine(
                    ts=datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S.%f"),
                    source=m.group("source"),
                    level=m.group("level"),
                    message=m.group("msg"),
                )
            elif pending is not None and line.strip():
                if _is_decoration(line):
                    continue  # box-drawing banner: neither event nor continuation
                pending.message += " " + line.strip()
    if pending is not None:
        yield pending


def classify(line: LogLine):
    """Map a LogLine to a typed event, or None if not a known pattern."""
    msg = line.message
    ts = line.ts

    m = CLICK_RE.match(msg)
    if m:
        return Click(ts, m["target"], int(m["x"]), int(m["y"]), float(m["dur"]))

    m = SWIPE_RE.match(msg)
    if m:
        return Swipe(ts, int(m["x1"]), int(m["y1"]), int(m["x2"]), int(m["y2"]),
                     float(m["dur"]), m["target"])

    m = OUTCOME_CAPTURED_RE.match(msg)
    if m:
        return ClickOutcome(ts, m["target"], m["changed"] == "True", verified=False)

    m = OUTCOME_VERIFIED_RE.match(msg)
    if m:
        return ClickOutcome(ts, m["target"], True, verified=True)

    m = OUTCOME_BLOCKED_RE.match(msg)
    if m:
        return ClickOutcome(ts, m["target"], False, verified=False)

    m = UI_VERIFY_RE.match(msg)
    if m:
        return UiVerify(ts)

    m = DECISION_RE.match(msg)
    if m:
        return Decision(ts, line.source, int(m["round"]), m["mode"], m["phase"],
                        m["prep"] == "True", m["action"])

    m = CHIP_RE.match(msg)
    if m:
        return ChipRead(ts, int(m["r"]), m["text"])

    m = OCR_MISS_RE.match(msg)
    if m:
        return OcrMiss(ts, m["rule"])

    m = OCR_BRACKET_RE.match(msg)
    if m:
        return OcrRead(ts, m["rule"], m["val"], None)

    m = OCR_PAREN_RE.match(msg)
    if m:
        return OcrRead(ts, m["rule"], "", tuple(m["box"].split(", ")))

    m = PAGE_SWITCH_RE.match(msg)
    if m:
        return PageSwitch(ts, m["src"], m["dst"])

    m = PAGE_ARRIVED_RE.match(msg)
    if m:
        return PageArrived(ts, m["page"], float(m["el"]) if m["el"] else None)

    m = UI_PAGE_RE.match(msg)
    if m:
        return PageArrived(ts, m["page"], None)

    m = GOTO_RE.match(msg)
    if m:
        return Goto(ts, m["dest"])

    m = ESC_RECOVERY_RE.match(msg)
    if m:
        return Recovery(ts, "esc", int(m["n"]), m["reason"])

    m = ESC_DISPATCH_RE.match(msg)
    if m:
        return Recovery(ts, "esc_dispatch", 0, "android back dispatched")

    m = NAV_FENCE_RE.match(msg)
    if m:
        return Recovery(ts, "nav_fence", 0, m["reason"])

    m = DETECT_MISS_RE.match(msg)
    if m:
        return PageDetectMiss(ts, m["what"], m["scope"])

    m = BATTLE_START_RE.match(msg)
    if m:
        return BattleStart(ts)

    m = STUCK_GUARD_RE.match(msg)
    if m:
        return BattleStuck(ts, "guard")

    m = STUCK_RECORD_RE.match(msg)
    if m:
        return BattleStuck(ts, "record", m["detail"])

    m = COUNT_RE.match(msg)
    if m:
        return CountUpdate(ts, int(m["n"]))

    m = AREA_BROKEN_RE.match(msg)
    if m:
        return AreaStatus(ts, int(m["n"]), "broken")

    m = AREA_FUTILE_RE.match(msg)
    if m:
        return AreaStatus(ts, int(m["n"]), "futile")

    m = TASK_START_RE.match(msg)
    if m:
        return TaskEvent(ts, "start", m["task"], m["detail"])

    m = TASK_SCHED_START_RE.match(msg)
    if m:
        return TaskEvent(ts, "sched_start", m["task"], "")

    m = TASK_SCHED_END_RE.match(msg)
    if m:
        return TaskEvent(ts, "end", m["task"], "")

    m = TASK_SCHED_INCOMPLETE_RE.match(msg)
    if m:
        return TaskEvent(ts, "incomplete", m["task"], "")

    m = TASK_UNFINISHED_WORK_RE.match(msg)
    if m:
        return TaskEvent(ts, "incomplete", m["task"], "")

    m = TASK_FAILED_RE.match(msg)
    if m:
        return TaskEvent(ts, "failed", m["task"], m["at"])

    m = TASK_CHECKPOINT_RE.match(msg)
    if m:
        return TaskEvent(ts, "checkpoint", m["task"], m["detail"].strip())

    m = PENDING_RE.match(msg)
    if m:
        return TaskEvent(ts, "pending", "", m["tasks"])

    return None


def parse_file(path):
    """Yield typed events in log order.

    Handles the two-line NavPlan pattern::

        Current page: page_x. Following path:
        page_a -> page_b -> page_c
    """
    pending_plan_cur: Optional[str] = None
    for line in iter_log_lines(path):
        if pending_plan_cur is not None:
            m = PATH_RE.match(line.message)
            if m:
                yield NavPlan(line.ts, pending_plan_cur, m["path"].split(" -> "))
                pending_plan_cur = None
                continue
            pending_plan_cur = None  # plan line did not follow; fall through

        m = FOLLOWING_PATH_RE.match(line.message)
        if m:
            pending_plan_cur = m["cur"]
            continue

        ev = classify(line)
        if ev is not None:
            yield ev


def audit_file(path) -> dict:
    """Three-way line audit: events / noise / unknown patterns.

    Returns {"total", "events", "noise", "plan_lines", "unknown": Counter}.
    `unknown` messages are the parser's iteration backlog — patterns that
    appear often are worth adding to classify().
    """
    total = events = noise = plan_lines = 0
    unknown: Counter = Counter()
    pending_plan = False
    for line in iter_log_lines(path):
        total += 1
        if pending_plan:
            pending_plan = False
            plan_lines += 1
            if PATH_RE.match(line.message):
                continue
        if FOLLOWING_PATH_RE.match(line.message):
            pending_plan = True
            plan_lines += 1
            continue
        if classify(line) is not None:
            events += 1
        elif is_noise(line):
            noise += 1
        else:
            unknown[line.message] += 1
    return {"total": total, "events": events, "noise": noise,
            "plan_lines": plan_lines, "unknown": unknown}
