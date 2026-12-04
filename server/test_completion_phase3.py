"""Offline-only mocked receipts plus byte-preserved, explicitly historical fixtures.
No game imports, live HTTP, worker processes, ADB or execution permission changes.
"""
import copy
import importlib.util
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PACKAGE = 'completion_phase3_tests'
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(HERE)]
sys.modules[PACKAGE] = pkg


def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + '.' + name, HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


completion = load('completion')
mission = load('mission')
NOW = 1795269600.0  # Fixed mock time. NOT a live observation.


def mock_receipt(task='DailyTrifles', **changes):
    """Synthetic test data, never persisted as production game evidence."""
    stats = {'task_completed': True, 'courtyard_verified': True, 'page': 'page_main',
             'reason': 'explicit_mock_receipt', 'worker_exit_code': 0}
    rec = {'id': 'mock-run-1', 'task': task, 'config': 'tomoe1', 'mode': 'model',
           'status': 'finished', 'started': NOW - 10, 'finished': NOW - 1,
           'worker_alive': False, 'stats': stats,
           'events': [{'type': 'start', 'task': task, 'config': 'tomoe1', 'ts': NOW - 9},
                      {'type': 'done', 'task': task, 'ts': NOW - 2, 'stats': copy.deepcopy(stats)}]}
    rec.update(changes)
    return rec


def verify(rec, **kwargs):
    args = {'expected_id': 'mock-run-1', 'expected_task': 'DailyTrifles', 'now': NOW}
    args.update(kwargs)
    return completion.verify_record(rec, **args)


class EvidenceTests(unittest.TestCase):
    def test_explicit_consistent_mock_certificate(self):
        v = verify(mock_receipt())
        self.assertEqual(v['state'], 'completed')
        self.assertTrue(v['can_advance'])
        self.assertFalse(v['capability']['real_machine_verified'])

    def test_stats_flag_alone_is_not_proof(self):
        v = verify(mock_receipt(events=[]))
        self.assertFalse(v['can_advance'])
        self.assertIn('incomplete_event_chain', v['issues'])

    def test_exit_zero_is_not_completion(self):
        r = mock_receipt(stats={'worker_exit_code': 0})
        r['events'][-1]['stats'] = {}
        self.assertEqual(verify(r)['state'], 'unknown')

    def test_run_task_device_mode_and_started_binding(self):
        for field, value in [('id', 'other'), ('task', 'KekkaiUtilize'), ('config', 'other-device'),
                             ('mode', 'native'), ('started', NOW - 20)]:
            with self.subTest(field=field):
                self.assertFalse(verify(mock_receipt(**{field: value}), expected_started=NOW - 10)['can_advance'])

    def test_receipt_cannot_predate_confirmation(self):
        self.assertIn('predates_confirmation', verify(mock_receipt(), not_before=NOW)['issues'])

    def test_invalid_times_fail_closed(self):
        for field, value in [('started', None), ('started', float('nan')), ('started', NOW + 10),
                             ('started', True), ('finished', NOW - 20), ('finished', None),
                             ('finished', NOW + 10)]:
            with self.subTest(field=field, value=value):
                self.assertFalse(verify(mock_receipt(**{field: value}))['can_advance'])

    def test_stale_is_historical_never_current_completion(self):
        v = verify(mock_receipt(), now=NOW + completion.MAX_AGE_SECONDS + 1)
        self.assertTrue(v['stale'])
        self.assertTrue(v['historical'])
        self.assertFalse(v['can_advance'])

    def test_stale_does_not_hide_event_identity_conflict(self):
        r = mock_receipt()
        r['events'][-1]['run_id'] = 'other-run'
        v = verify(r, now=NOW + completion.MAX_AGE_SECONDS + 1)
        self.assertTrue(v['historical'])
        self.assertIn('stale_receipt', v['issues'])
        self.assertIn('event_identity_mismatch', v['issues'])
        self.assertFalse(v['can_advance'])

    def test_explicit_historical_scope_cannot_advance(self):
        v = verify(mock_receipt(), historical=True)
        self.assertIn('historical_only', v['issues'])
        self.assertFalse(v['can_advance'])

    def test_errors_and_nonzero_exit_outrank_flag(self):
        for stats in ({'task_completed': True, 'error': 'device_busy'},
                      {'task_completed': True, 'worker_exit_code': 7}):
            self.assertEqual(verify(mock_receipt(stats=stats))['state'], 'failed')

    def test_timeout_and_uncertain_termination_need_verification(self):
        for error in ('worker_timeout', 'receipt_unknown', 'worker_exited_without_result',
                      'worker_termination_unconfirmed'):
            v = verify(mock_receipt(status='error', stats={'error': error, 'task_completed': True}))
            self.assertEqual(v['state'], 'needs_verification')
            self.assertFalse(v['can_advance'])

    def test_live_worker_or_active_status_is_not_terminal(self):
        self.assertIn('worker_still_alive', verify(mock_receipt(worker_alive=True))['issues'])
        for status in ('running', 'stopping'):
            self.assertEqual(verify(mock_receipt(status=status, finished=None))['state'], 'unknown')

    def test_completion_without_confirmed_worker_exit_is_uncertain(self):
        self.assertIn('termination_unconfirmed', verify(mock_receipt(worker_alive=None))['issues'])

    def test_completed_string_or_number_not_boolean_true(self):
        for value in (1, 'true', False, None):
            self.assertFalse(verify(mock_receipt(stats={'task_completed': value}))['can_advance'])

    def test_old_done_or_other_run_events_are_rejected(self):
        for changes in ({'ts': NOW - 1000}, {'run_id': 'other'}, {'task': 'WantedQuests'},
                        {'config': 'wrong-device'}, {'ts': float('inf')}):
            r = mock_receipt()
            r['events'][-1].update(changes)
            self.assertFalse(verify(r)['can_advance'])

    def test_missing_done_timestamp_is_rejected(self):
        r = mock_receipt()
        r['events'][-1].pop('ts')
        self.assertIn('invalid_done', verify(r)['issues'])

    def test_missing_or_duplicate_start_is_rejected(self):
        for starts in ([], [mock_receipt()['events'][0]] * 2):
            r = mock_receipt()
            r['events'] = starts + r['events'][1:]
            self.assertFalse(verify(r)['can_advance'])

    def test_conflicting_done_flags_are_not_last_write_wins(self):
        r = mock_receipt()
        r['events'].insert(1, {'type': 'done', 'ts': NOW - 3, 'stats': {'task_completed': False}})
        self.assertIn('completion_conflict', verify(r)['issues'])

    def test_conflicting_terminal_reasons_are_rejected(self):
        r = mock_receipt()
        r['events'].insert(1, {'type': 'done', 'ts': NOW - 3,
                               'stats': {'task_completed': True, 'reason': 'different'}})
        self.assertIn('terminal_conflict', verify(r)['issues'])

    def test_abort_reasons_outrank_consistent_mock_success_flags(self):
        for reason in ('budget_exhausted', 'user_stop', 'abstain', 'fatal', 'worker_timeout'):
            r = mock_receipt()
            r['stats']['reason'] = reason
            r['events'][-1]['stats']['reason'] = reason
            self.assertFalse(verify(r)['can_advance'])
        r = mock_receipt()
        r['events'][-1]['reason'] = 'budget_exhausted'
        self.assertIn('terminal_conflict', verify(r)['issues'])

    def test_prior_error_cannot_be_overwritten_by_done(self):
        r = mock_receipt()
        r['events'].insert(1, {'type': 'error', 'error': 'lost_receipt', 'ts': NOW - 3})
        self.assertIn('event_error', verify(r)['issues'])

    def test_budget_and_stop_not_completion_even_with_flag(self):
        for state in ('stopped', 'budget_exhausted'):
            v = verify(mock_receipt(status=state))
            self.assertFalse(v['can_advance'])
            self.assertIn('bounded_attempt_ended', v['issues'])

    def test_stop_without_confirmed_worker_exit_is_uncertain(self):
        v = verify(mock_receipt(status='stopped', worker_alive=None))
        self.assertIn('termination_unconfirmed', v['issues'])

    def test_partial_mail_claim_is_not_delivery_proof(self):
        r = mock_receipt(stats={'dt_mail_claimed': 5, 'dt_done': 8, 'reason': 'budget_exhausted'},
                         status='budget_exhausted')
        v = verify(r)
        self.assertTrue(v['partial'])
        self.assertFalse(v['can_advance'])

    def test_already_labels_and_timers_never_manufacture_completed(self):
        for task, stats in [('WantedQuests', {'wq_seal_click': 1, 'backrow_stop': 'already_done'}),
                            ('KekkaiActivation', {'ka_harvested': 1, 'ku_stop': 'already_activated'}),
                            ('KekkaiUtilize', {'ku_res_time': '5:44:30', 'ku_stop': 'already_carded'}),
                            ('DailyTrifles', {'dt_mail_pass_done': 1, 'dt_mail_absent_latch': 1,
                                              'dt_courtyard_done': 1, 'dt_stop': 'courtyard_drained'})]:
            r = mock_receipt(task=task, stats=stats)
            r['events'][-1]['stats'] = copy.deepcopy(stats)
            v = verify(r, expected_task=task)
            self.assertFalse(v['can_advance'])
            self.assertEqual(v['state'], 'needs_verification')

    def test_malformed_objects_do_not_create_success(self):
        for changes in ({'stats': []}, {'events': {}}, {'events': [1]}):
            self.assertIn('malformed_receipt', verify(mock_receipt(**changes))['issues'])
        self.assertEqual(verify(None)['state'], 'unknown')

    def test_unknown_task_not_certified_by_a_page(self):
        r = mock_receipt(task='Unadapted', stats={'page': 'page_main'})
        r['events'][-1]['stats'] = {}
        self.assertEqual(verify(r, expected_task='Unadapted')['state'], 'unknown')

    def test_task_completed_without_courtyard_return_is_rejected(self):
        # 1. task_completed=True without courtyard_verified -> rejected (not_at_courtyard)
        r1 = mock_receipt()
        r1['stats'].pop('courtyard_verified', None)
        r1['events'][-1]['stats'].pop('courtyard_verified', None)
        v1 = verify(r1)
        self.assertEqual(v1['state'], 'needs_verification')
        self.assertFalse(v1['can_advance'])
        self.assertIn('not_at_courtyard', v1['issues'])

        # 2. Ended on inner page (page_guild) even if courtyard_verified=True -> rejected
        r2 = mock_receipt()
        r2['stats']['page'] = 'page_guild'
        r2['events'][-1]['stats']['page'] = 'page_guild'
        v2 = verify(r2)
        self.assertEqual(v2['state'], 'needs_verification')
        self.assertFalse(v2['can_advance'])
        self.assertIn('not_at_courtyard', v2['issues'])

        # 3. Post-run cleanup confirmed returning to page_main satisfies courtyard gate
        r3 = mock_receipt()
        r3['stats'].pop('courtyard_verified', None)
        r3['stats']['page'] = 'page_guild'
        r3['stats']['cleanup'] = {'state': 'courtyard_observed', 'at_courtyard': True, 'attempted': True}
        r3['events'][-1]['stats'] = copy.deepcopy(r3['stats'])
        v3 = verify(r3)
        self.assertEqual(v3['state'], 'completed')
        self.assertTrue(v3['can_advance'])
        self.assertTrue(v3['courtyard_verified'])


class HistoryTests(unittest.TestCase):
    def test_byte_preserved_real_samples_are_always_historical(self):
        base = HERE / 'testdata' / 'completion_history'
        for filename in ('dailytrifles_mail_final.json', 'dailytrifles_leave_proof_final.json',
                         'kekkai_activation2_final.json', 'kekkai_utilize_expire_final.json',
                         'wantedquests_final.json'):
            with self.subTest(filename=filename):
                rec = json.loads((base / filename).read_text(encoding='utf-8-sig'))
                v = completion.verify_record(rec, expected_id=rec['id'], expected_task=rec['task'],
                                             historical=True, now=NOW)
                self.assertTrue(v['historical'])
                self.assertTrue(v['stale'])
                self.assertFalse(v['can_advance'])
                # Also evaluate at the real recorded finish time, explicitly as
                # historical. This tests adapter semantics, not current state.
                v = completion.verify_record(rec, expected_id=rec['id'], expected_task=rec['task'],
                                             historical=True, now=rec['finished'] + 1)
                self.assertFalse(v['can_advance'])
                self.assertNotEqual(v['state'], 'completed')

    def test_real_mail_snapshot_is_partial_budget_not_completed(self):
        path = HERE / 'testdata/completion_history/dailytrifles_mail_final.json'
        rec = json.loads(path.read_text(encoding='utf-8-sig'))
        v = completion.verify_record(rec, expected_id=rec['id'], expected_task=rec['task'],
                                     historical=True, now=rec['finished'] + 1)
        self.assertTrue(v['partial'])
        self.assertEqual(v['signals']['dt_mail_claimed'], 5)
        # This old snapshot has no worker_alive field. Do not invent one.
        self.assertIn('termination_unconfirmed', v['issues'])

    def test_archive_parses_existing_jsonl_without_inventing_success(self):
        root = HERE / 'testdata/completion_history/model-runs'
        rid = 'chain_20261101-1500_tomoe1_WantedQuests'
        rec = completion.read_archive(root, rid)
        self.assertEqual(rec['status'], 'archived')
        self.assertEqual(rec['task'], 'WantedQuests')
        self.assertIsNone(rec['mode'])  # This field is absent from real old start events.
        self.assertTrue(rec['archive_mode_unrecorded'])
        self.assertNotIn('worker_alive', rec)
        self.assertEqual(rec['archive_identity_basis'], 'directory_name_not_embedded_run_id')
        v = completion.verify_record(rec, expected_id=rid, expected_task='WantedQuests',
                                     historical=True, now=rec['finished'] + 1)
        self.assertFalse(v['can_advance'])

    def test_unsafe_ids_or_other_device_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rid in ('../x', 'a/b', r'a\b', '', 'x' * 97, 'tomoe2_sample'):
                with self.subTest(rid=rid), self.assertRaises(ValueError):
                    completion.read_archive(tmp, rid)

    def test_truncated_or_invalid_archive_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'mock-run-1'
            p.mkdir()
            for text in ('{"type":"start"}', '{bad}\n', '[]\n'):
                (p / 'events.jsonl').write_text(text)
                with self.assertRaises(ValueError):
                    completion.read_archive(tmp, 'mock-run-1')

    def test_symlink_archive_does_not_escape_or_rebind_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'actual-run').mkdir()
            try:
                (root / 'mock-run-1').symlink_to(root / 'actual-run', target_is_directory=True)
            except OSError:
                self.skipTest('symlinks unavailable in this environment')
            with self.assertRaises(ValueError):
                completion.read_archive(root, 'mock-run-1')


class MockManager:
    def __init__(self):
        self.calls = []
        self.rec = None

    def start(self, task, mode, config, oas, **kwargs):
        self.calls.append((task, kwargs))
        r = mock_receipt(task)
        shift = time.time() - NOW
        r.update(started=time.time() - .01, finished=None, status='running')
        r['events'] = r['events'][:1]
        r['events'][0]['ts'] = r['started'] + .001
        self.rec = r
        return copy.deepcopy(r)

    def get(self, rid):
        return copy.deepcopy(self.rec) if self.rec and rid == self.rec['id'] else None

    def stop(self, rid):
        raise AssertionError('read-only tests must never stop a run')


class ReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'goal.json'
        self.manager = MockManager()
        self.rows = lambda: [{'task': 'DailyTrifles', 'verdict': 'PARTIAL'}]
        self.service = mission.Missions(self.manager, self.rows, 'mock-no-executor', self.path,
                                        archive_root=Path(self.tmp.name) / 'archives')
        self.goal = self.service.prepare(['DailyTrifles'])

    def mock_dispatch(self):
        self.service.resume(self.goal['id'], True, 'mock-confirmation-token')

    def test_no_run_reconcile_does_not_dispatch_or_persist(self):
        before = self.path.read_bytes()
        result = self.service.reconcile(self.goal['id'])
        self.assertTrue(result['read_only'])
        self.assertFalse(result['executed'])
        self.assertEqual(self.manager.calls, [])
        self.assertEqual(before, self.path.read_bytes())

    def test_complete_reconcile_does_not_mutate_goal_or_checkpoint(self):
        self.mock_dispatch()
        r = self.manager.rec
        r.update(status='finished', finished=time.time())
        r['events'].append({'type': 'done', 'task': r['task'], 'ts': r['finished'], 'stats': copy.deepcopy(r['stats'])})
        before, in_memory = self.path.read_bytes(), copy.deepcopy(self.service.data)
        result = self.service.reconcile(self.goal['id'])
        self.assertEqual(result['verification']['state'], 'completed')
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(in_memory, self.service.data)
        self.assertEqual(len(self.manager.calls), 1)

    def test_wrong_run_goal_binding_does_not_advance(self):
        self.mock_dispatch()
        self.manager.rec['task'] = 'WantedQuests'
        self.service.tick()
        self.assertEqual(self.service.snapshot()['state'], 'needs_verification')
        self.assertEqual(self.service.snapshot()['index'], 0)
        with self.assertRaises(ValueError):
            self.service.resume(self.goal['id'], True, 'mock-new-token')
        self.assertEqual(len(self.manager.calls), 1)

    def test_stats_only_shortcut_no_longer_completes(self):
        self.mock_dispatch()
        self.manager.rec.update(status='finished', finished=time.time())
        self.service.tick()
        g = self.service.snapshot()
        self.assertEqual(g['state'], 'needs_verification')
        self.assertFalse(g['last_verification']['can_advance'])

    def test_restart_reconcile_never_replays(self):
        self.mock_dispatch()
        self.manager.rec = None
        s = mission.Missions(self.manager, self.rows, 'mock', self.path,
                             archive_root=Path(self.tmp.name) / 'archives')
        before = self.path.read_bytes()
        self.assertEqual(s.snapshot()['state'], 'needs_verification')
        self.assertFalse(s.reconcile(self.goal['id'])['executed'])
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(len(self.manager.calls), 1)

    def test_terminal_finalization_race_waits_without_false_completion(self):
        self.mock_dispatch()
        self.manager.rec.update(status='finished', finished=None)
        self.service.tick()
        self.assertEqual(self.service.data['goal']['state'], 'running')
        self.manager.rec['finished'] = time.time()
        self.service.tick()
        self.assertEqual(self.service.snapshot()['state'], 'needs_verification')

    def test_historical_archive_fallback_is_read_only_and_not_certification(self):
        rid = 'chain_20261101-1500_tomoe1_WantedQuests'
        self.service.archive_root = HERE / 'testdata/completion_history/model-runs'
        archive = completion.read_archive(self.service.archive_root, rid)
        g = self.service.data['goal']
        g.update(state='needs_verification', steps=['WantedQuests'], run_id=rid,
                 history=[{'run_id':rid,'task':'WantedQuests','at':archive['started']}])
        self.service.save()
        before = self.path.read_bytes()
        result = self.service.reconcile(g['id'])
        self.assertEqual(result['source'], 'existing_jsonl_archive')
        self.assertTrue(result['verification']['historical'])
        self.assertFalse(result['verification']['can_advance'])
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(self.manager.calls, [])

    def test_old_goal_reconciliation_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.reconcile('old-goal')

    def test_catalog_does_not_turn_mock_pass_into_real_certification(self):
        row = self.service.catalog()[0]
        self.assertTrue(row['supported'])  # Existing explicitly confirmed path retained.
        self.assertTrue(row['completion_evidence']['evidence_read_supported'])
        self.assertFalse(row['completion_evidence']['real_machine_verified'])

    def test_real_inprocess_get_route_has_no_execution_or_state_change(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        s = mission.attach_routes(app, self.manager, self.rows, 'mock', Path(self.tmp.name) / 'api-goal.json')
        g = s.prepare(['DailyTrifles'])
        before = s.path.read_bytes()
        client = TestClient(app)  # In-process ASGI transport. No live service/network.
        with patch('subprocess.Popen', side_effect=AssertionError('No real workers')):
            response = client.get('/tomoe-ai/goals/' + g['id'] + '/reconcile')
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data['read_only'])
        self.assertTrue(data['state_unchanged'])
        self.assertFalse(data['executed'])
        self.assertEqual(before, s.path.read_bytes())
        self.assertEqual(self.manager.calls, [])
        self.assertEqual(client.post('/tomoe-ai/goals/' + g['id'] + '/reconcile', json={}).status_code, 405)
        client.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
