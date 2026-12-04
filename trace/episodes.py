"""Episode segmentation: split the event stream into task episodes.

Boundaries (all confirmed against real logs):
- open  : ``Scheduler: Start task `X``` (script.py:900)
- close : ``Scheduler: End task `X```   (script.py:912, success)
          ``Task `X` failed; retry at ...``           (script.py:610)
          ``Scheduler: task `X` incomplete; ...``     (script.py:916)
          ``X ended without completing its work``     (script.py:955)
- an open episode cut short by the next start is "interrupted"
- a stream that ends mid-episode leaves it "open"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

from .schema import TaskEvent

_START_KINDS = {"sched_start"}
_OUTCOME_BY_KIND = {"end": "success", "failed": "failed", "incomplete": "incomplete"}


@dataclass
class Episode:
    task: str
    start: datetime
    end: Optional[datetime] = None
    outcome: str = "open"      # success / failed / incomplete / interrupted / open
    events: list = field(default_factory=list)

    @property
    def duration_s(self) -> Optional[float]:
        if self.end is None:
            return None
        return (self.end - self.start).total_seconds()

    def count(self, cls) -> int:
        return sum(1 for ev in self.events if isinstance(ev, cls))


def segment(events) -> List[Episode]:
    """Segment a time-ordered event stream into episodes."""
    episodes: List[Episode] = []
    cur: Optional[Episode] = None
    for ev in events:
        if isinstance(ev, TaskEvent):
            if ev.kind in _START_KINDS:
                if cur is not None:
                    cur.outcome = "interrupted"
                    episodes.append(cur)
                cur = Episode(task=ev.task, start=ev.ts)
                cur.events.append(ev)
                continue
            if ev.kind in _OUTCOME_BY_KIND:
                # close the matching open episode; ignore stray end events
                # (task failed during preparation, before it ever started)
                if cur is not None and ev.task in ("", cur.task):
                    cur.end = ev.ts
                    cur.outcome = _OUTCOME_BY_KIND[ev.kind]
                    cur.events.append(ev)
                    episodes.append(cur)
                    cur = None
                continue
        if cur is not None:
            cur.events.append(ev)
    if cur is not None:
        episodes.append(cur)
    return episodes
