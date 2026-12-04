"""Resolve a lifecycle receipt from two known fresh pages, without input.

There is deliberately no generic clear-pending command. Only the exact
persisted navigation action can be resolved by its observed postcondition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .runner import DeviceLease, action_effect, atomic_json


def resolve_reconnect(adb, perception, output, journal, *, allowed_action='reconnect'):
    output, journal = Path(output), Path(journal)
    status_path = output / 'status.json'
    journal_bytes = journal.read_bytes()
    status_bytes = status_path.read_bytes()
    saved, status = json.loads(journal_bytes), json.loads(status_bytes)
    pending = saved.get('pending')
    allowed = ('reconnect', 'enter_game', 'enter_character', 'go_town',
               'go_entertainment', 'go_chess', 'close_scroll', 'start')
    if (allowed_action not in allowed or not isinstance(pending, dict)
            or pending.get('decision', {}).get('action') != allowed_action):
        raise RuntimeError('only the explicitly selected lifecycle receipt can be resolved here')
    action_id = pending.get('action_id')
    if (not action_id or saved.get('serial') != adb.serial
            or (status.get('pending') or {}).get('action_id') != action_id):
        raise RuntimeError('device, output and pending action do not agree')
    before = saved.get('before', {})
    evidence = []
    for _ in range(2):
        frame = adb.capture()
        obs = perception.observe(frame)
        minimum = .90 if obs.get('page') == 'town' else .95
        if (obs.get('page') not in ('login', 'main', 'courtyard', 'town', 'entertainment', 'lobby', 'game', 'result')
                or obs.get('blocked') or obs.get('certainty', 0) < minimum
                or not action_effect(pending['decision'], before, obs)):
            raise RuntimeError('reconnect postcondition is still unknown')
        evidence.append({'frame_id': frame.frame_id, 'captured_at': frame.captured_at,
                         'serial': frame.serial, 'observation': obs})
    if (evidence[0]['frame_id'] == evidence[1]['frame_id']
            or evidence[1]['captured_at'] < evidence[0]['captured_at']
            or evidence[0]['observation']['page'] != evidence[1]['observation']['page']):
        raise RuntimeError('two consistent fresh acquisitions are required')
    if journal.read_bytes() != journal_bytes or status_path.read_bytes() != status_bytes:
        raise RuntimeError('receipt changed during verification')
    resolution = {'action_id': action_id, 'serial': adb.serial, 'took_effect': True,
                  'source': 'two_fresh_postcondition_frames', 'pending': pending,
                  'evidence': evidence}
    atomic_json(output / ('receipt-resolution-' + action_id + '.json'), resolution)
    atomic_json(status_path, {**status, 'pending': None, 'stop_reason': 'receipt_resolved',
                              'resolution': resolution})
    if journal.read_bytes() != journal_bytes:
        raise RuntimeError('device journal changed: preserving its lock')
    atomic_json(journal, {'pending': None, 'serial': adb.serial, 'resolution': resolution})
    return resolution


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--adb', required=True)
    ap.add_argument('--serial', required=True)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--action', default='reconnect', choices=('reconnect', 'enter_game',
        'enter_character', 'go_town', 'go_entertainment', 'go_chess', 'close_scroll', 'start'))
    ap.add_argument('--assets', type=Path, default=Path(__file__).parent / 'assets')
    ap.add_argument('--ocr-url', default=None)
    args = ap.parse_args(argv)
    from .adb import AdbClient
    from .perception import Perception
    if args.ocr_url:
        perception = Perception(args.assets, ocr_url=args.ocr_url)
    else:
        from .local_ocr import LocalOcrReader
        perception = Perception(args.assets, ocr_reader=LocalOcrReader())
    device_key = hashlib.sha256(args.serial.encode()).hexdigest()[:16]
    locks = Path(__file__).resolve().parents[1] / 'data' / 'standalone-locks'
    with DeviceLease(locks / (device_key + '.lock')):
        result = resolve_reconnect(AdbClient(args.adb, args.serial),
                                   perception,
                                   args.output, locks / (device_key + '.pending.json'),
                                   allowed_action=args.action)
    print(json.dumps({'action_id': result['action_id'], 'took_effect': True,
                      'page': result['evidence'][-1]['observation']['page']}))


if __name__ == '__main__':
    main()
