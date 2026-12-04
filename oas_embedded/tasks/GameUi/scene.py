"""Frame-bound scene evidence and single-dispatch controls.

Resolvers receive a private image copy and must be pure. Layers are ordered
outermost first (the final layer is on top); an unknown covering layer therefore owns no actionable target.
No image or device is retained in a scene.
"""
from dataclasses import dataclass
from math import isfinite
from time import monotonic

from module.atom.click import RuleClick
from module.base.action_result import ActionResult, ActionStatus, Observation
from module.exception import TaskRecoveryFailed


@dataclass(frozen=True)
class SceneTarget:
    key: str
    owner: str
    bounds: tuple[int, int, int, int]
    name: str

    def __post_init__(self):
        if (not isinstance(self.bounds, tuple) or len(self.bounds) != 4
                or any(isinstance(n, bool) or not isinstance(n, int) for n in self.bounds)
                or any(not isinstance(s, str) for s in (self.key, self.owner, self.name))):
            raise TypeError('SceneTarget requires string identifiers and four integer bounds')


@dataclass(frozen=True)
class SceneRecognition:
    background: str | None
    layers: tuple[str, ...]
    phase: str
    targets: tuple[SceneTarget, ...]
    evidence: tuple[str, ...]
    ambiguous: bool = False

    def __post_init__(self):
        # Frozen dataclasses must not hide mutable collections.
        if (not isinstance(self.layers, tuple) or not isinstance(self.targets, tuple)
                or not isinstance(self.evidence, tuple)
                or any(not isinstance(t, SceneTarget) for t in self.targets)
                or any(not isinstance(s, str) for s in self.layers + self.evidence)
                or not isinstance(self.phase, str)
                or (self.background is not None and not isinstance(self.background, str))
                or not isinstance(self.ambiguous, bool)):
            raise TypeError('Scene collections and target bounds must be tuples')


@dataclass(frozen=True)
class UiScene:
    observation: Observation
    recognition: SceneRecognition


def _unchanged(before, after):
    return before.frame_id == after.frame_id and before.same_context(after)


def observe_scene(task, resolver):
    """Resolve one copied frame, rejecting concurrent capture or recovery."""
    before = Observation.capture(task.device)
    if before.frame_id is None:
        raise TaskRecoveryFailed('Scene observation requires an identified frame')
    image = task.device.image.copy()
    if not _unchanged(before, Observation.capture(task.device)):
        raise TaskRecoveryFailed('Frame changed while copying scene')
    receipt = getattr(task, "last_action_result", None)
    recognition = resolver(image)
    after = Observation.capture(task.device)
    if (not _unchanged(before, after)
            or getattr(task, "last_action_result", None) is not receipt):
        raise TaskRecoveryFailed('Frame or recovery changed during scene detection')
    if not isinstance(recognition, SceneRecognition):
        raise TypeError('Scene resolver must return SceneRecognition')
    return UiScene(before, recognition)


def _stable(a, b):
    x, y = a.recognition, b.recognition
    if (x.background, x.layers, x.phase, x.ambiguous) != (y.background, y.layers, y.phase, y.ambiguous):
        return False
    if len(x.targets) != len(y.targets):
        return False
    left = sorted(x.targets, key=lambda t: (t.key, t.owner, t.name))
    right = sorted(y.targets, key=lambda t: (t.key, t.owner, t.name))
    return all((u.key, u.owner, u.name) == (v.key, v.owner, v.name)
               and len(u.bounds) == len(v.bounds) == 4
               and all(abs(p-q) <= 2 for p, q in zip(u.bounds, v.bounds))
               for u, v in zip(left, right))


def stable_scene(task, resolver, predicate, timeout=12, max_frames=24):
    """Return the latest of two matching, distinct new semantic observations."""
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not isfinite(timeout) or timeout <= 0 or isinstance(max_frames, bool)
            or not isinstance(max_frames, int) or max_frames < 2):
        raise ValueError('Scene budgets must be finite and positive')
    initial = Observation.capture(task.device)
    deadline = monotonic() + task.device.performance.timeout(timeout)
    seen, previous = {initial.frame_id}, None
    for _ in range(max_frames):
        if monotonic() >= deadline:
            break
        task.screenshot()
        current = Observation.capture(task.device)
        if not initial.same_context(current):
            raise TaskRecoveryFailed('Scene wait interrupted by recovery or invitation')
        if current.frame_id is None or current.frame_id in seen:
            previous = None
            continue
        seen.add(current.frame_id)
        scene = observe_scene(task, resolver)
        receipt = getattr(task, "last_action_result", None)
        matched = bool(predicate(scene))
        if (not _unchanged(scene.observation, Observation.capture(task.device))
                or getattr(task, "last_action_result", None) is not receipt):
            raise TaskRecoveryFailed('Scene changed during predicate')
        if monotonic() >= deadline:
            break
        if not scene.recognition.ambiguous and matched:
            if previous is not None and _stable(previous, scene):
                return scene
            previous = scene
        else:
            previous = None
    raise TaskRecoveryFailed('Scene did not stabilize in two fresh frames')


def _target_inner(task, scene, key, max_age, *, same_frame=True):
    if (isinstance(max_age, bool) or not isinstance(max_age, (int, float))
            or not isfinite(max_age) or max_age <= 0):
        raise ValueError('Scene TTL must be positive and finite')
    current = Observation.capture(task.device)
    age = monotonic() - scene.observation.observed_at
    r = scene.recognition
    if (scene.observation.frame_id is None
            or not scene.observation.same_context(current)
            or (same_frame and scene.observation.frame_id != current.frame_id)
            or age < 0 or age > max_age or r.ambiguous or not r.background):
        raise TaskRecoveryFailed('Scene is stale, ambiguous or lacks a known background')
    keys = [target.key for target in r.targets]
    if len(set(keys)) != len(keys):
        raise TaskRecoveryFailed('Scene contains ambiguous duplicate target keys')
    matches = [target for target in r.targets if target.key == key]
    owner = r.layers[-1] if r.layers else r.background
    if len(matches) != 1 or matches[0].owner != owner:
        raise TaskRecoveryFailed('Target does not belong to the top scene layer')
    target = matches[0]
    bounds = target.bounds
    if (len(bounds) != 4 or any(isinstance(n, bool) or not isinstance(n, int) for n in bounds)
            or not target.name):
        raise TaskRecoveryFailed('Invalid scene target bounds or name')
    x, y, width, height = bounds
    image_height, image_width = task.device.image.shape[:2]
    if x < 0 or y < 0 or width < 5 or height < 5 or x+width > image_width or y+height > image_height:
        raise TaskRecoveryFailed('Scene target falls outside the current image')
    # Restrict human sampling to the central half, clear of rounded edges.
    dx, dy = max(1, width//4), max(1, height//4)
    return target, (x+dx, y+dy, width-2*dx, height-2*dy)


def dispatch_scene_target(task, scene, key, max_age=2, *, resolver=None, prepare_confirmation=True):
    """Send once, rechecking after optional checkbox preparation.

    A supplied pure resolver may rebind the same semantic target to a newer
    frame. Changed context, modal ownership or sampled-point safety aborts.
    This returns dispatch evidence only, never business completion.
    """
    target, inner = _target_inner(task, scene, key, max_age)
    rule = RuleClick(roi_front=inner, roi_back=inner, name=target.name)
    if not _unchanged(scene.observation, Observation.capture(task.device)):
        raise TaskRecoveryFailed('Scene changed before input')
    def before_dispatch(point):
        _target_inner(task, scene, key, max_age, same_frame=resolver is None)
        if resolver is None:
            latest = scene
        else:
            latest = observe_scene(task, resolver)
            old, new = scene.recognition, latest.recognition
            if (old.background, old.layers, old.phase) != (new.background, new.layers, new.phase):
                raise TaskRecoveryFailed('Scene semantics changed during input preparation')
        new_target, safe = _target_inner(task, latest, key, max_age)
        if ((target.key, target.owner, target.name) != (new_target.key, new_target.owner, new_target.name)
                or any(abs(a-b) > 2 for a, b in zip(target.bounds, new_target.bounds))):
            raise TaskRecoveryFailed('Scene target moved during input preparation')
        x, y, width, height = safe
        if not (x <= point[0] < x+width and y <= point[1] < y+height):
            raise TaskRecoveryFailed('Sampled point no longer lies in target safe bounds')
        return True

    result = task.click_result(rule, before_dispatch=before_dispatch,
                               prepare_confirmation=prepare_confirmation)
    if not isinstance(result, ActionResult):
        raise TypeError('click_result must return ActionResult')
    if result.status != ActionStatus.DISPATCHED:
        raise TaskRecoveryFailed(f'Scene input was not dispatched: {result.status.value}')
    return result
