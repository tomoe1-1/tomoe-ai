"""Explicit input receipts; dispatch and semantic verification are separate."""
from dataclasses import dataclass, replace
from enum import Enum
from time import monotonic
from uuid import uuid4


class ActionStatus(str, Enum):
    BLOCKED = 'blocked'
    DISPATCHED = 'dispatched'
    VERIFIED = 'verified'
    UNCERTAIN = 'uncertain'


@dataclass(frozen=True)
class Observation:
    """Metadata only: never retain a screenshot or a live device reference."""
    frame_id: str | int | None
    recovery: int
    invitation: int
    observed_at: float

    @classmethod
    def capture(cls, device):
        return cls(getattr(device, 'image_frame_id', None),
                   getattr(device, '_escape_generation', 0),
                   getattr(device, '_accepted_invitation_generation', 0), monotonic())

    def same_context(self, other):
        return (self.recovery, self.invitation) == (other.recovery, other.invitation)


@dataclass(frozen=True)
class ActionResult:
    attempt_id: str
    name: str
    status: ActionStatus
    before: Observation
    after: Observation
    point: tuple[int, int] | None = None
    reason: str = ''
    evidence: str = ''

    @classmethod
    def begin(cls, device, name):
        observation = Observation.capture(device)
        return cls(uuid4().hex, name, ActionStatus.BLOCKED, observation, observation,
                   reason='not_dispatched')

    @property
    def dispatched(self):
        return self.status in (ActionStatus.DISPATCHED, ActionStatus.VERIFIED)

    def __bool__(self):
        raise TypeError('Use ActionResult.status or .dispatched explicitly')

    def finish(self, device, status, *, reason='', point=None, evidence=''):
        return replace(self, status=status, after=Observation.capture(device),
                       point=self.point if point is None else point,
                       reason=reason, evidence=evidence)

    def as_dict(self):
        return {'attempt_id': self.attempt_id, 'name': self.name,
                'status': self.status.value, 'reason': self.reason,
                'point': self.point, 'before_frame': self.before.frame_id,
                'after_frame': self.after.frame_id, 'recovery': self.after.recovery,
                'invitation': self.after.invitation, 'evidence': self.evidence}
