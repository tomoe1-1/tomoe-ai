"""Offline mock envelopes + explicitly transcribed HISTORICAL run observations.
No actual 570be1ab start/done/frame values are fabricated or written to live data.
Cleanup actions/pages are MOCK contracts derived from the report, not live IDs.
"""
import copy
import json
from dataclasses import replace
from pathlib import Path
import unittest
from test_completion_phase3 import completion, mock_receipt, NOW
from daily_outcome import assess_kekkai, timer_seconds
from cleanup_policy import CleanupPolicy,CleanupFrame,KnownNavigation,SERIAL

HERE=Path(__file__).resolve().parent
FIXTURE=json.loads((HERE/'testdata/completion_history/ku_570be1ab_report_projection.json').read_text())


def projected_mock(**stats_changes):
    stats={**FIXTURE['reported_stats'],**stats_changes}
    r=mock_receipt('KekkaiUtilize',stats=stats)
    r['events'][-1]['stats']=copy.deepcopy(stats)
    return r


def verify(r,**extra):
    return completion.verify_record(r,expected_id='mock-run-1',expected_task='KekkaiUtilize',now=NOW,**extra)


class KUSemanticsTests(unittest.TestCase):
    def test_fixture_honestly_marks_projection_missing_raw_receipt_and_manual_cleanup(self):
        self.assertTrue(FIXTURE['historical']);self.assertEqual(FIXTURE['run_id'],'570be1ab')
        self.assertIn('not_raw',FIXTURE['kind']);self.assertIn('exact_finished_timestamp',FIXTURE['not_available'])
        self.assertFalse(FIXTURE['manual_cleanup_historical']['automatic'])
        self.assertNotIn('AriesLu',json.dumps(FIXTURE))
        self.assertNotIn('events',FIXTURE)
    def test_actual_reported_fields_mean_old_foster_observed_not_new_hang(self):
        a=assess_kekkai(FIXTURE['reported_stats'],historical=True)
        self.assertEqual(a['outcome'],'existing_foster_observed');self.assertTrue(a['existing_foster_observed'])
        self.assertFalse(a['new_hang_proven']);self.assertFalse(a['current_skip_authorized'])
        self.assertFalse(a['cleanup_proven']);self.assertFalse(a['skip_certificate_supported'])
    def test_consistent_mock_envelope_does_not_turn_old_foster_into_completion(self):
        v=verify(projected_mock(task_completed=True))
        self.assertEqual(v['state'],'needs_verification');self.assertFalse(v['can_advance'])
        self.assertIn('preexisting_foster_not_new_hang',v['issues'])
        self.assertEqual(v['certificate']['kind'],'skip');self.assertFalse(v['certificate']['issued'])
        self.assertIn('无需重复蹭卡',v['reason']);self.assertFalse(v['partial'])
    def test_timer_validation_is_not_any_nonempty_string(self):
        for bad in ['',None,True,'00:00:00','00:77:00','yesterday','-1:20:00']:
            with self.subTest(bad=bad):
                a=assess_kekkai({'ku_hung_via':'foster_timer_preexist','ku_foster_timer':bad})
                self.assertEqual(a['outcome'],'preexisting_foster_unverified')
                self.assertFalse(a['existing_foster_observed'])
        self.assertEqual(timer_seconds('00:13:41'),821)
    def test_hung_alone_is_not_proof_even_with_true_flag(self):
        v=verify(projected_mock(ku_hung_via='',ku_foster_timer='',ku_enter_not_landed=0,task_completed=True))
        self.assertIn('ku_hung_is_not_completion',v['issues']);self.assertFalse(v['can_advance'])
    def test_enter_not_landed_is_not_success(self):
        v=verify(projected_mock(ku_hung_via='',ku_foster_timer='',task_completed=True))
        self.assertIn('ku_entry_not_landed',v['issues']);self.assertFalse(v['can_advance'])
    def test_do_not_invent_a_new_hang_producer_from_unknown_fields(self):
        r=projected_mock(reason='mock_success',ku_stop='',ku_hung_via='new_hang',ku_foster_timer='',ku_enter_not_landed=0,
                         task_completed=True,new_hang_success=True)
        v=verify(r);self.assertFalse(v['can_advance']);self.assertFalse(v['certificate']['issued'])
        self.assertIn('ku_new_hang_postcondition_missing',v['issues'])
    def test_old_preexisting_observation_cannot_be_erased_by_later_done(self):
        r=projected_mock(task_completed=True)
        r['stats']={'reason':'hung','ku_stop':'hung','task_completed':True}
        r['events'].append({'type':'done','ts':NOW-1,'stats':copy.deepcopy(r['stats'])})
        v=verify(r);self.assertTrue(v['domain_assessment']['existing_foster_observed']);self.assertFalse(v['can_advance'])
    def test_historical_never_grants_current_skip_or_advance(self):
        v=verify(projected_mock(),historical=True)
        self.assertTrue(v['domain_assessment']['historical']);self.assertFalse(v['can_advance'])
        self.assertFalse(v['domain_assessment']['current_skip_authorized'])
    def test_failure_certificate_is_only_execution_failure_not_game_success(self):
        r=projected_mock(error='mock_device_error',worker_exit_code=7);r['status']='error'
        v=verify(r);self.assertEqual(v['state'],'failed');self.assertTrue(v['certificate']['issued'])
        self.assertEqual(v['certificate']['kind'],'execution_failure');self.assertFalse(v['certificate']['new_hang_proven'])
        self.assertEqual(v['certificate']['run_id'],'mock-run-1');self.assertFalse(v['can_advance'])
    def test_unconfirmed_worker_cannot_issue_even_failure_certificate(self):
        r=projected_mock(error='mock_device_error');r['status']='error';r['worker_alive']=None
        self.assertFalse(verify(r)['certificate']['issued'])
    def test_identity_time_or_event_conflicts_do_not_get_success(self):
        for mutate in [lambda r:r.update(id='old-run'),lambda r:r.update(started=NOW+100),
                       lambda r:r['events'][-1].update(config='tomoe2'),lambda r:r.update(worker_alive=True)]:
            r=projected_mock(task_completed=True);mutate(r);v=verify(r)
            self.assertFalse(v['can_advance']);self.assertFalse(v['certificate']['issued'])
    def test_historical_mail_counters_still_do_not_create_success(self):
        r=mock_receipt(stats={'dt_mail_claimed':8,'dt_mail_pass_done':1,'reason':'budget_exhausted'},status='budget_exhausted')
        r['events'][-1]['stats']=copy.deepcopy(r['stats'])
        v=completion.verify_record(r,expected_id='mock-run-1',expected_task='DailyTrifles',now=NOW)
        self.assertFalse(v['can_advance'])
    def test_actual_api_projection_with_real_times_and_both_done_events_stays_unverified(self):
        r=json.loads((HERE/'testdata/completion_history/ku_570be1ab_api_projection.json').read_text())
        self.assertEqual(r['id'],'570be1ab');self.assertEqual(len(r['events']),45)
        self.assertEqual(sum(e.get('type')=='done' for e in r['events']),2)
        v=completion.verify_record(r,expected_id='570be1ab',expected_task='KekkaiUtilize',
            expected_started=r['started'],historical=True,now=r['finished']+3600)
        self.assertEqual(v['state'],'needs_verification');self.assertFalse(v['can_advance'])
        self.assertEqual(v['domain_assessment']['outcome'],'existing_foster_observed')
        self.assertFalse(v['certificate']['issued']);self.assertTrue(v['historical'])
    def test_synthetic_success_mutation_of_actual_record_still_cannot_certify_new_hang(self):
        r=json.loads((HERE/'testdata/completion_history/ku_570be1ab_api_projection.json').read_text())
        # Mutation is test memory only, not a replacement historical fixture.
        r['stats']['task_completed']=True
        for e in r['events']:
            if e.get('type')=='done':e['stats']['task_completed']=True
        v=completion.verify_record(r,expected_id='570be1ab',expected_task='KekkaiUtilize',
                                  historical=True,now=r['finished']+3600)
        self.assertFalse(v['can_advance']);self.assertFalse(v['certificate']['issued'])

    def test_readonly_evaluation_never_mutates_reported_fields(self):
        r=projected_mock();before=copy.deepcopy(r);verify(r);self.assertEqual(r,before)


class CleanupPolicyTests(unittest.TestCase):
    def setUp(self):
        # Human labels from historical manual path. NOT production classifier IDs.
        pages=['好友育成页','好友结界地图','自己结界地图','阴阳寮','庭院']
        self.registry={}
        for i in range(4):
            aid='MOCK_NAV_'+str(i)
            self.registry[aid]=KnownNavigation(aid,'known_back' if i<3 else 'known_courtyard_shortcut',pages[i],pages[i+1])
        self.registry['MOCK_CANCEL']=KnownNavigation('MOCK_CANCEL','known_cancel_exit','退出游戏确认框','阴阳寮')
        self.pages=pages
        self.g=CleanupPolicy('mock-run',1000,self.registry)
    def frame(self,i=0,**changes):
        f=CleanupFrame('mock-run',SERIAL,'MOCK_FRAME_'+str(i),1001+i,self.pages[min(i,4)],i==4,False,False)
        return replace(f,**changes)
    def propose(self,i=0,**changes):
        return self.g.observe(self.frame(i,**changes),now=1001+i,owns_device=True,action_id='MOCK_NAV_'+str(i))
    def test_historical_shape_simulated_with_fresh_mock_frames_then_stop(self):
        for i in range(4):
            p=self.propose(i);self.assertEqual(p['state'],'known_navigation_proposed')
            self.assertFalse(p['live_input_authorized'])
            self.assertEqual(self.g.reserve_mock_or_bound_action(p['token'],now=1001+i,owns_device=True)['state'],'reserved_not_executed')
        done=self.g.observe(self.frame(4),now=1005,owns_device=True)
        self.assertEqual(done['state'],'courtyard_observed');self.assertEqual(done['actions'],4)
        self.assertEqual(self.g.observe(self.frame(4),now=1005,owns_device=True)['state'],'already_closed')
    def test_user_stop_latches_before_navigation_and_never_auto_resumes(self):
        p=self.g.observe(self.frame(),now=1001,owns_device=True,stopped=True,action_id='MOCK_NAV_0')
        self.assertEqual(p['state'],'user_stop');self.assertEqual(self.propose()['state'],'user_stop');self.assertEqual(self.g.actions,0)
    def test_stop_race_between_observation_and_action_reservation(self):
        p=self.propose();v=self.g.reserve_mock_or_bound_action(p['token'],now=1001,owns_device=True,stopped=True)
        self.assertEqual(v['state'],'user_stop');self.assertEqual(self.g.actions,0)
    def test_ownership_loss_does_not_reacquire_or_take_over(self):
        p=self.g.observe(self.frame(),now=1001,owns_device=False)
        self.assertEqual(p['state'],'ownership_lost');self.assertEqual(self.propose()['state'],'ownership_lost')
    def test_user_activity_yields_device(self):
        self.assertEqual(self.propose(user_active=True)['state'],'user_active');self.assertEqual(self.g.actions,0)
    def test_no_exit_while_battle_even_if_conflicting_courtyard_flag(self):
        self.assertEqual(self.propose(in_battle=True,at_courtyard=True)['state'],'battle_no_exit')
        self.assertEqual(self.g.actions,0)
    def test_old_or_missing_frame_does_not_allow_input(self):
        for changes in [{'observed_at':999},{'frame_id':''},{'observed_at':1010}]:
            self.assertNotEqual(self.propose(**changes)['state'],'known_navigation_proposed')
        self.assertEqual(self.g.observe(self.frame(),now=1008,owns_device=True)['state'],'needs_fresh_frame')
    def test_wrong_run_or_device_is_rejected(self):
        for changes in [{'run_id':'old-run'},{'serial':'127.0.0.1:16448'}]:
            self.assertEqual(self.propose(**changes)['state'],'invalid_observation')
    def test_guild_system_back_is_not_synthesized(self):
        f=self.frame(3)
        self.assertEqual(self.g.observe(f,now=1004,owns_device=True,action_id='android_back')['state'],'navigation_definition_missing')
        self.assertEqual(self.g.actions,0)
    def test_exit_dialog_can_only_propose_registered_cancel(self):
        self.registry['MOCK_BAD']=KnownNavigation('MOCK_BAD','known_back','退出游戏确认框','unknown')
        g=CleanupPolicy('mock-run',1000,self.registry)
        f=self.frame(scene='退出游戏确认框',exit_dialog=True)
        self.assertEqual(g.observe(f,now=1001,owns_device=True,action_id='MOCK_BAD')['state'],'exit_dialog_cancel_only')
        self.assertEqual(g.observe(f,now=1001,owns_device=True,action_id='MOCK_CANCEL')['state'],'known_navigation_proposed')
    def test_same_frame_or_same_token_never_replays(self):
        p=self.propose();self.g.reserve_mock_or_bound_action(p['token'],now=1001,owns_device=True)
        self.assertEqual(self.propose()['state'],'needs_new_frame_after_action')
        self.assertEqual(self.g.reserve_mock_or_bound_action(p['token'],now=1001,owns_device=True)['state'],'stale_proposal')
    def test_action_budget_and_deadline_are_bounded(self):
        self.g=CleanupPolicy('mock-run',1000,self.registry,max_actions=0)
        self.assertEqual(self.propose()['state'],'budget_reached')
        self.g=CleanupPolicy('mock-run',1000,self.registry,deadline_seconds=1)
        self.assertEqual(self.g.observe(self.frame(3),now=1004,owns_device=True,action_id='MOCK_NAV_3')['state'],'deadline_reached')
    def test_expired_proposal_needs_new_observation(self):
        p=self.propose();self.assertEqual(self.g.reserve_mock_or_bound_action(p['token'],now=1008,owns_device=True)['state'],'proposal_expired')
        self.assertEqual(self.g.actions,0)
    def test_unknown_page_does_not_guess_any_click(self):
        self.assertEqual(self.propose(scene='MOCK_UNKNOWN')['state'],'navigation_definition_missing')
    def test_unexpected_landing_is_not_followed_by_guessed_actions(self):
        p=self.propose();self.g.reserve_mock_or_bound_action(p['token'],now=1001,owns_device=True)
        self.assertEqual(self.propose(3)['state'],'unexpected_page')
    def test_no_device_lease_is_claimed_by_the_guard(self):
        self.assertFalse(self.propose()['live_executor_attached'])

if __name__=='__main__':unittest.main(verbosity=2)
