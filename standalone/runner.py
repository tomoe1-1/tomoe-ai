"""Run the trained chess policy directly against an emulator through ADB.

No OAS task, scheduler, Device, Config or strategy is imported. The first
version uses the trained action-family head and an explicit legal-target
adapter; that adapter is reported separately from learned decisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import uuid
from datetime import datetime
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as fh:
        json.dump(value, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(4):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(.03 * (attempt + 1))


class DeviceLease:
    """OS-owned lock: process termination releases it without a stale lock."""
    def __init__(self, path):
        self.path, self.file = Path(path), None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('a+b')
        try:
            self.file.seek(0)
            if self.file.read(1) == b'':
                self.file.write(b'0')
                self.file.flush()
            self.file.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            self.file.close()
            self.file = None
            raise RuntimeError('another standalone controller owns this emulator')
        return self

    def __exit__(self, *args):
        if self.file is not None:
            self.file.close()


def number(obs, key):
    value = obs.get(key)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def same_context(before, after):
    return (before.get('page') == after.get('page')
            and before.get('round') == after.get('round')
            and before.get('phase') == after.get('phase'))


def experience_state(obs):
    """Use real numeric HUD evidence, never infer experience from a payment."""
    values = [obs.get(k) for k in ('level', 'experience', 'experience_max')]
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or int(v) != v for v in values):
        return None
    level, progress, maximum = map(int, values)
    source = obs.get('experience_source')
    score = source.get('confidence') if isinstance(source, dict) else None
    if (not 1 <= level <= 20 or not 0 <= progress < maximum <= 999
            or not isinstance(source, dict) or source.get('kind') != 'ocr'
            or isinstance(score, bool) or not isinstance(score, (int, float))
            or not math.isfinite(score) or not .90 <= score <= 1):
        return None
    return level, progress, maximum


def action_effect(action, before, after):
    """Positive business evidence only; input delivery alone is insufficient."""
    family = action.get('action') or action.get('family')
    if family == 'start':
        return after.get('page') == 'game'
    if family == 'continue':
        return after.get('page') in ('lobby', 'game')
    if family == 'reconnect':
        return after.get('page') not in ('disconnected', 'unknown') and not after.get('blocked')
    transitions = {'enter_game': ('courtyard', 'character', 'game', 'lobby'),
                   'go_town': ('town',), 'go_entertainment': ('entertainment',),
                   'go_chess': ('lobby',), 'enter_character': ('courtyard', 'game', 'lobby')}
    if family in transitions:
        return after.get('page') in transitions[family] and not after.get('blocked')
    if family == 'close_scroll':
        return (after.get('page') == 'courtyard' and not after.get('blocked')
                and 'go_town' in after.get('buttons', {}))
    if family == 'open_shop':
        return same_context(before, after) and after.get('shop_open') is True
    if not same_context(before, after):
        return False
    bg, ag = number(before, 'gold'), number(after, 'gold')
    target = action.get('target') or {}
    price = target.get('expected_cost', target.get('price', target.get('cost')))
    paid = (bg is not None and ag is not None and isinstance(price, (int, float))
            and price > 0 and bg - ag == price)
    if family == 'buy':
        return paid
    if family == 'level_up':
        old, new = experience_state(before), experience_state(after)
        return bool(paid and old is not None and new is not None
                    and (new[0] > old[0] or
                         (new[0] == old[0] and new[2] == old[2] and new[1] > old[1])))
    if family == 'refresh':
        old = [(s.get('index'), s.get('name')) for s in before.get('shop_slots', [])]
        new = [(s.get('index'), s.get('name')) for s in after.get('shop_slots', [])]
        return paid and bool(old) and bool(new) and old != new
    # Drag and bean actions require their own explicit observable receipt.
    receipt = after.get('receipts', {}).get(action.get('action_id'))
    return bool(receipt and receipt.get('confirmed') is True)


def target_identity(action):
    t = action.get('target') or {}
    return (action.get('action'), t.get('name'), t.get('index'), t.get('source_id'),
            t.get('target_id'), t.get('expected_cost', t.get('price', t.get('cost'))))


class Runner:
    def __init__(self, adb, perception, policy, output, *, execute=False,
                 seconds=1800, max_actions=48, max_games=1, interval=1.0,
                 frame_ttl=5.0, receipt_timeout=12.0, device_journal=None,
                 ignore_stop_token=None, strategy=None, economy=None):
        self.adb, self.perception, self.policy = adb, perception, policy
        self.strategy, self.economy = strategy, economy
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        previous_status = self.output / 'status.json'
        self.device_journal = Path(device_journal) if device_journal else None
        if previous_status.exists():
            previous = json.loads(previous_status.read_text(encoding='utf-8'))
            if previous.get('pending'):
                raise RuntimeError('unresolved previous input: inspect the saved receipt before restarting')
        if self.device_journal and self.device_journal.exists():
            previous = json.loads(self.device_journal.read_text(encoding='utf-8'))
            if previous.get('pending'):
                raise RuntimeError('unresolved device input: changing output does not clear its receipt')
        self.execute, self.seconds = execute, seconds
        self.max_actions, self.max_games, self.interval = max_actions, max_games, interval
        self.frame_ttl, self.receipt_timeout = frame_ttl, receipt_timeout
        self.ignore_stop_token = ignore_stop_token
        self.session_id = f'standalone-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}'
        self.actions = self.games = 0
        self.game_id = None
        self.in_game = False
        self.started = time.monotonic()
        self.pending = None
        self.stop_reason = None
        self.last_observation = None
        self.last_frame = None

    def emit(self, event, **fields):
        row = {'schema': 1, 'source': 'standalone', 'run_id': self.session_id,
               'game_id': self.game_id, 'game': self.games + 1, 'task': 'Chess',
               'pid': os.getpid(), 'ts': datetime.now().isoformat(timespec='milliseconds'),
               'event': event, **fields}
        with (self.output / 'events.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        self.status(event=event, **fields)
        return row

    def status(self, **fields):
        atomic_json(self.output / 'status.json', {
            'session_id': self.session_id, 'pid': os.getpid(), 'execute': self.execute,
            'actions': self.actions, 'completed_games': self.games,
            'game_id': self.game_id, 'pending': self.pending,
            'stop_reason': self.stop_reason, 'updated_at': datetime.now().isoformat(),
            **fields})

    def stop_requested(self):
        path = self.output / 'STOP'
        if not path.exists():
            return False
        try:
            token = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return True
        return self.ignore_stop_token is None or token != self.ignore_stop_token

    def stopped(self):
        return (self.stop_requested()
                or time.monotonic() - self.started >= self.seconds
                or self.actions >= self.max_actions or self.games >= self.max_games)

    def observe(self):
        frame = self.adb.capture()
        obs = self.perception.observe(frame)
        obs['frame_id'] = frame.frame_id
        obs['captured_at'] = frame.captured_at
        obs['serial'] = frame.serial
        if self.strategy is not None:
            if obs.get('page') in ('lobby', 'result', 'login', 'character',
                                   'courtyard', 'town', 'entertainment'):
                self.strategy.reset()
            obs = self.strategy.enrich(obs)
        self.last_observation = obs
        self.last_frame = frame
        self.emit('observation', observation=obs)
        return frame, obs

    def choose(self, obs):
        # Navigation is an explicit environment adapter, never a learned claim.
        if obs.get('blocked') and obs.get('page') != 'disconnected':
            return {'action': 'abstain', 'reason': str(obs['blocked'])}
        name = {'lobby': 'start', 'result': 'continue',
                'disconnected': 'reconnect', 'login': 'enter_game',
                'character': 'enter_character', 'courtyard': 'go_town',
                'town': 'go_entertainment', 'entertainment': 'go_chess'}.get(obs.get('page'))
        if (obs.get('page') == 'courtyard' and name not in obs.get('buttons', {})
                and 'close_scroll' in obs.get('buttons', {})):
            name = 'close_scroll'
        if (obs.get('page') == 'game' and obs.get('phase') == 'prep'
                and obs.get('shop_open') is False):
            name = 'open_shop'
        if name:
            target = obs.get('buttons', {}).get(name)
            minimum = .90 if name == 'go_entertainment' else .95
            if target and target.get('score', 0) >= minimum:
                return {'action': name, 'target': target, 'source': 'lifecycle_adapter'}
            return {'action': 'abstain', 'reason': 'no_verified_lifecycle_target'}
        decision = self.policy.decide(obs)
        if self.economy is not None:
            decision = self.economy.apply(obs, decision)
        if decision.get('action') == 'level_up' and experience_state(obs) is None:
            return {**decision, 'action': 'abstain', 'reason': 'experience_receipt_unavailable'}
        if decision.get('action') in ('deploy', 'equip_soul', 'bean'):
            return {**decision, 'action': 'abstain', 'reason': 'receipt_adapter_not_yet_available'}
        return decision

    def dispatch(self, action):
        target = action['target']
        if 'start' in target and 'end' in target:
            a, b = target['start'], target['end']
            self.adb.swipe(a['x'], a['y'], b['x'], b['y'], target.get('duration_ms', 500))
        else:
            self.adb.tap(target['x'], target['y'])

    def execute_one(self, before, action):
        if self.stopped() or self.pending:
            return False
        # Reacquire and relocate, then rerun the SAME frozen model before input.
        _, fresh = self.observe()
        repeated = self.choose(fresh)
        age = time.monotonic() - fresh['captured_at']
        remaining = number(fresh, 'remaining')
        timed_game_action = fresh.get('page') == 'game'
        if action.get('action') == 'level_up' and (
                experience_state(before) is None
                or experience_state(before) != experience_state(fresh)
                or number(before, 'gold') != number(fresh, 'gold')):
            self.emit('refused', reason='experience_or_gold_changed_before_dispatch',
                      decision=action)
            return False
        if (not same_context(before, fresh)
                or target_identity(action) != target_identity(repeated)
                or repeated.get('action') == 'abstain'
                or age > self.frame_ttl
                or (timed_game_action and (fresh.get('phase') != 'prep'
                    or remaining is None or remaining - age < 2.0))
                or fresh['captured_at'] < before['captured_at']
                or fresh['frame_id'] == before['frame_id']
                or self.stopped()):
            self.emit('refused', reason='fresh_context_or_target_changed', decision=action)
            return False
        action = dict(repeated, action_id=uuid.uuid4().hex)
        self.emit('decision', decision=action, observation=fresh)
        if not self.execute:
            self.emit('dry_run', decision=action)
            return False
        self.pending = {'action_id': action['action_id'], 'decision': action}
        if self.device_journal:
            atomic_json(self.device_journal, {'pending': self.pending,
                                             'session_id': self.session_id,
                                             'serial': fresh['serial'], 'before': fresh})
        self.status(event='dispatch_pending')
        if (self.stopped() or (timed_game_action and
                remaining - (time.monotonic() - fresh['captured_at']) < 2.0)):
            self.pending = None
            if self.device_journal:
                atomic_json(self.device_journal, {'pending': None, 'input_not_sent': True})
            self.emit('refused', reason='deadline_expired_before_dispatch')
            return False
        # Persist the uncertain state BEFORE attempting the input. A transport
        # exception can occur after Android has already received the command.
        try:
            self.dispatch(action)
        except Exception as exc:
            self.stop_reason = 'input_outcome_unknown'
            self.emit('input_error', error=repr(exc), decision=action)
            return False
        self.actions += 1
        self.emit('input_sent', decision=action)
        timeout = max(self.receipt_timeout, 40) if action['action'] in ('enter_game', 'enter_character', 'start') else self.receipt_timeout
        deadline = time.monotonic() + timeout
        confirmations = 0
        while time.monotonic() < deadline and not self.stop_requested():
            time.sleep(self.interval)
            _, after = self.observe()
            confirmations = confirmations + 1 if action_effect(action, fresh, after) else 0
            if confirmations >= 2:
                self.pending = None
                if self.device_journal:
                    atomic_json(self.device_journal, {'pending': None,
                        'last_confirmed_action_id': action['action_id'],
                        'session_id': self.session_id, 'serial': fresh['serial']})
                self.emit('action_result', decision=action, took_effect=True,
                          before=fresh, after=after)
                return True
        self.stop_reason = 'receipt_unknown'
        self.emit('action_result', decision=action, took_effect=None,
                  reason='no_two_frame_business_receipt')
        return False

    def run(self):
        self.emit('session_start', model_version=getattr(self.policy, 'model_version', None),
                  model_sha256=getattr(self.policy, 'model_sha256', None),
                  economy_mode=getattr(self.economy, 'mode', None),
                  target_mode=getattr(self.policy, 'target_mode', None))
        unknown_since = None
        try:
            while not self.stopped() and not self.stop_reason:
                _, obs = self.observe()
                page = obs.get('page')
                if page == 'game' and not self.in_game:
                    self.game_id = self.session_id + f'-game{self.games + 1}'
                    self.in_game = True
                    self.emit('game_start')
                if page == 'result' and self.in_game:
                    _, confirm = self.observe()
                    rank = obs.get('rank')
                    if (confirm.get('page') == 'result' and confirm.get('rank') == rank
                            and confirm.get('certainty', 0) >= .95
                            and obs.get('certainty', 0) >= .95):
                        self.games += 1
                        self.in_game = False
                        self.emit('game_end' if rank is not None else 'game_end_unscored',
                                  game=self.games, rank=rank,
                                  top4=(rank <= 4 if rank is not None else None))
                        if self.games >= self.max_games:
                            break
                if page == 'unknown':
                    unknown_since = unknown_since or time.monotonic()
                    if time.monotonic() - unknown_since > 30:
                        self.stop_reason = 'unrecognized_page'
                        break
                else:
                    unknown_since = None
                decision = self.choose(obs)
                if decision.get('action') != 'abstain':
                    self.execute_one(obs, decision)
                else:
                    self.emit('abstain', decision=decision)
                time.sleep(self.interval)
        except KeyboardInterrupt:
            self.stop_reason = 'user_interrupt'
        except Exception as exc:
            self.stop_reason = 'runtime_error'
            self.emit('error', error=repr(exc))
        finally:
            self.stop_reason = self.stop_reason or ('game_limit' if self.games >= self.max_games
                                                   else 'session_limit_or_stop')
            self.emit('session_end')
            if self.last_frame is not None:
                import cv2
                ok, data = cv2.imencode('.png', self.last_frame.image)
                if ok:
                    (self.output / 'last-frame.png').write_bytes(data.tobytes())
        return self.stop_reason


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--adb', required=True)
    ap.add_argument('--serial', required=True)
    ap.add_argument('--assets', type=Path, default=Path(__file__).parent / 'assets')
    ap.add_argument('--model-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'models' / 'chess_brain')
    ap.add_argument('--version', type=int)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--seconds', type=int, default=1800)
    ap.add_argument('--max-actions', type=int, default=48)
    ap.add_argument('--max-games', type=int, default=1)
    ap.add_argument('--min-confidence', type=float, default=.85)
    ap.add_argument('--ocr-url', default=None, help='optional legacy local RPC; omitted uses local ONNX OCR')
    ap.add_argument('--ignore-stop-token', default=None)
    ap.add_argument('--corpus', type=Path, default=Path(__file__).resolve().parents[1] / 'knowledge' / 'bai_gui_qiju_corpus.json')
    ap.add_argument('--economy-mode', choices=('protect_refresh', 'observe'), default='protect_refresh')
    args = ap.parse_args(argv)
    if min(args.seconds, args.max_actions, args.max_games) <= 0:
        ap.error('limits must be positive')
    if args.ignore_stop_token is not None and (len(args.ignore_stop_token) != 64
            or any(c not in '0123456789abcdef' for c in args.ignore_stop_token)):
        ap.error('invalid previous stop token')
    from .adb import AdbClient
    from .perception import Perception
    from .policy import IndependentPolicy
    from .strategy import KnowledgeStrategy
    from .economy import EconomyPolicy
    adb = AdbClient(args.adb, args.serial, read_only=not args.execute)
    adb.check()
    policy = IndependentPolicy(args.model_dir, version=args.version,
                               min_confidence=args.min_confidence, target_mode='knowledge')
    strategy = KnowledgeStrategy.from_path(args.corpus, policy.lineups)
    economy = EconomyPolicy.from_path(args.corpus, mode=args.economy_mode)
    if strategy.corpus_sha256 != economy.corpus_sha256:
        raise RuntimeError('knowledge corpus changed while loading the session')
    if args.ocr_url:
        perception = Perception(args.assets, ocr_url=args.ocr_url)
    else:
        from .local_ocr import LocalOcrReader
        perception = Perception(args.assets, ocr_reader=LocalOcrReader())
    lease_id = hashlib.sha256(args.serial.encode()).hexdigest()[:16]
    lease_dir = Path(__file__).resolve().parents[1] / 'data' / 'standalone-locks'
    with DeviceLease(lease_dir / (lease_id + '.lock')):
        runner = Runner(adb, perception, policy, args.output, execute=args.execute,
                        seconds=args.seconds, max_actions=args.max_actions,
                        max_games=args.max_games,
                        device_journal=lease_dir / (lease_id + '.pending.json'),
                        ignore_stop_token=args.ignore_stop_token,
                        strategy=strategy, economy=economy)
        result = runner.run()
    print(result)
    return 0 if result in ('game_limit', 'session_limit_or_stop', 'user_interrupt') else 2


if __name__ == '__main__':
    raise SystemExit(main())
