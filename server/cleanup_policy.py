"""OFFLINE-ONLY deterministic cleanup guard, NOT an attached device executor.
The cached sources lack the worker, page mapper and legal navigation registry.
Callers must bind those existing layers before deployment. No coordinates, ADB,
OCR/model imports, background loop, task replay or actual input is present here.
Frames/actions in tests are explicitly MOCK contracts, not producer fields.
"""
from dataclasses import dataclass
import math

SERIAL = '127.0.0.1:16384'
KINDS = frozenset(('known_back', 'known_panel_close', 'known_courtyard_shortcut', 'known_cancel_exit'))


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True)
class CleanupFrame:
    run_id: str
    serial: str
    frame_id: str
    observed_at: float
    scene: str
    at_courtyard: bool
    in_battle: bool
    user_active: bool
    exit_dialog: bool = False


@dataclass(frozen=True)
class KnownNavigation:
    """Internal whitelist supplied by a real registry adapter, NOT model output."""
    action_id: str
    kind: str
    source_scene: str
    target_scene: str


class CleanupPolicy:
    def __init__(self, run_id, terminal_at, registry, *, max_actions=6, deadline_seconds=20, ttl=3):
        if (not isinstance(run_id, str) or not run_id or not number(terminal_at) or
                type(max_actions) is not int or not 0 <= max_actions <= 6 or
                not number(deadline_seconds) or not 0 < deadline_seconds <= 30 or
                not number(ttl) or not 0 < ttl <= 5):
            raise ValueError('invalid_cleanup_bound')
        self.run_id, self.terminal_at, self.registry = run_id, terminal_at, dict(registry)
        self.max_actions, self.deadline, self.ttl = max_actions, terminal_at+deadline_seconds, ttl
        self.actions, self.used_frames = 0, set()
        self.pending = None
        self.stop_latched = False
        self.ownership_lost = False
        self.closed = False
        self.expected_scene = None

    def result(self, state, reason, **extra):
        return dict(state=state, reason=reason, actions=self.actions,
                    live_executor_attached=False, live_input_authorized=False, **extra)

    def interrupt(self, stopped, owns_device):
        if stopped is not False:
            self.stop_latched = True
        if owns_device is not True:
            self.ownership_lost = True
        if self.stop_latched:
            self.pending = None
            return self.result('user_stop', '停止优先；未为退出庭院继续发送输入；不会自动恢复')
        if self.ownership_lost:
            self.pending = None
            return self.result('ownership_lost', '没有本次互斥所有权；不抢设备、不自动重获')
        return None

    def observe(self, frame, *, now, stopped=False, owns_device=False, action_id=None):
        interrupt = self.interrupt(stopped, owns_device)
        if interrupt:
            return interrupt
        if self.closed:
            return self.result('already_closed', '清理已收束；不重放动作')
        self.pending = None
        if (not isinstance(frame, CleanupFrame) or frame.run_id != self.run_id or frame.serial != SERIAL or
                not isinstance(frame.frame_id, str) or not frame.frame_id or not isinstance(frame.scene, str) or
                any(type(v) is not bool for v in (frame.at_courtyard,frame.in_battle,frame.user_active,frame.exit_dialog))):
            return self.result('invalid_observation', '缺少本次 tomoe1 明确页面/运行/帧身份')
        if not number(now) or not number(frame.observed_at) or not self.terminal_at <= frame.observed_at <= now or now-frame.observed_at > self.ttl:
            return self.result('needs_fresh_frame', '历史/陈旧/未来帧不能用于清理决策')
        if now > self.deadline:
            return self.result('deadline_reached', '安全退出有界截止；不无限导航')
        if frame.user_active:
            self.stop_latched = True
            return self.result('user_active', '检测到用户活动；立即让出，不接管')
        if frame.in_battle:
            return self.result('battle_no_exit', '战斗中禁止退出；需现有战斗收尾路径，不按返回')
        if frame.at_courtyard:
            self.closed = True
            return self.result('courtyard_observed', '新帧确认庭院，停止进一步输入', frame_id=frame.frame_id,
                               observed_at=frame.observed_at, run_id=self.run_id, serial=SERIAL)
        if frame.frame_id in self.used_frames:
            return self.result('needs_new_frame_after_action', '执行后必须重新看页；同帧不重复导航')
        if self.actions >= self.max_actions:
            return self.result('budget_reached', '清理动作预算已耗尽；无额外盲点')
        action = self.registry.get(action_id)
        if (not isinstance(action, KnownNavigation) or action.action_id != action_id or action.kind not in KINDS or
                action.source_scene != frame.scene or not action.target_scene):
            return self.result('navigation_definition_missing', '只能使用既有合法导航注册项；不猜坐标或系统返回')
        if frame.exit_dialog and action.kind != 'known_cancel_exit':
            return self.result('exit_dialog_cancel_only', '退出游戏确认框只允许已知取消，不确认退出')
        if self.expected_scene and frame.scene != self.expected_scene and not frame.exit_dialog:
            return self.result('unexpected_page', '导航未落到预期页；不追加猜测动作')
        token = (frame.frame_id, action_id, self.actions)
        self.pending = token, action.target_scene, frame.observed_at
        return self.result('known_navigation_proposed', '仅策略建议；生产导航适配器尚未接线', token=token, action_id=action_id)

    def reserve_mock_or_bound_action(self, token, *, now, stopped=False, owns_device=False):
        """Reserve once before a caller action; DOES NOT send/execute any input."""
        interrupt = self.interrupt(stopped, owns_device)
        if interrupt:
            return interrupt
        if self.closed or self.pending is None or token != self.pending[0]:
            return self.result('stale_proposal', '无当前待执行动作；不重放')
        if not number(now) or not self.pending[2] <= now <= self.deadline or now-self.pending[2] > self.ttl:
            self.pending = None
            return self.result('proposal_expired', '执行前帧/截止时间失效；必须重新观察')
        self.used_frames.add(token[0])
        self.expected_scene = self.pending[1]
        self.pending = None
        self.actions += 1
        return self.result('reserved_not_executed', '已一次性预留；本模块没有设备执行器')
