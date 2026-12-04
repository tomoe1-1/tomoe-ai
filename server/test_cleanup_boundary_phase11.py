"""New OFFLINE/MOCK edge regressions, not repetitions of phase10 acceptance.
No SDK/ADB/worker/user input. Positive artifacts live only in TemporaryDirectory.
"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import time
import unittest

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
CONTEXT=HERE if (HERE/'test_bound_cleanup_phase10.py').is_file() else ROOT/'regression'
sys.path.insert(0,str(CONTEXT))
from test_bound_cleanup_phase10 import Base,Task,cleanup,evidence

class LateCallbackTests(Base):
    def test_zero_dispatched_input_never_recorded_as_executed_navigation(self):
        cached=[]
        def deferred(rule):
            cached.append((self.task.device.click,rule))
            self.task.page=self.task.destinations[rule.name] # MOCK independent page change
        self.task.click=deferred
        result=self.bound().run(time.time())
        self.assertEqual(result['state'],'registered_click_not_dispatched')
        self.assertFalse(result['certificate_issued']);self.assertEqual(result['actions'],[])
        self.assertEqual(self.task.device.calls,[])
    def test_deferred_callback_after_cleanup_cannot_reopen_input(self):
        cached=[]
        def deferred(rule):cached.append((self.task.device.click,rule))
        self.task.click=deferred;b=self.bound();result=b.run(time.time())
        self.assertTrue(b.closed)
        with self.assertRaisesRegex(cleanup.CleanupStopped,'stale_input_epoch'):
            cached[0][0](cached[0][1])
        self.assertEqual(self.task.device.calls,[])
    def test_previous_action_callback_cannot_bind_to_next_actions_epoch(self):
        saved=[];denials=[]
        def dispatch(rule):
            if saved:
                with self.assertRaisesRegex(cleanup.CleanupStopped,'stale_input_epoch'):
                    saved[0](self.blue)
                denials.append('old_callback_denied')
            else:saved.append(self.task.device.click)
            self.task.device.click(rule)
        self.task.click=dispatch
        result=self.bound().run(time.time())
        self.assertEqual(result['state'],'courtyard_observed');self.assertEqual(denials,['old_callback_denied'])
        self.assertEqual(self.task.device.calls,['I_UI_BACK_BLUE','I_UI_BACK_YELLOW'])
    def test_click_guard_is_restored_after_deferred_dispatch_failure(self):
        self.task.click=lambda rule:None
        self.bound().run(time.time())
        self.assertNotIn('click',self.task.device.__dict__)
    def test_closed_cleanup_rejects_fresh_looking_authority(self):
        b=self.bound();b.run(time.time())
        with self.assertRaisesRegex(cleanup.CleanupStopped,'cleanup_closed'):b.guard('click')

class PerInputProofTests(Base):
    def record(self):
        start=time.time();c=self.bound().run(start)
        return {'id':'mock-run-1','task':'KekkaiUtilize','config':'tomoe1','mode':'model','status':'finished',
                'started':start-1,'finished':time.time(),'worker_alive':False,
                'stats':{'reason':'hung','cleanup':c},'mock_only':True}
    def verify(self,r):return evidence.verify_cleanup(r,self.base.parent,expected_id='mock-run-1',expected_task='KekkaiUtilize')
    def test_each_real_mock_input_has_click_ack_and_time(self):
        r=self.record();c=r['stats']['cleanup']
        self.assertTrue(self.verify(r)['verified'])
        for action in c['actions']:
            ack=action['lease_ack'];self.assertEqual(ack['operation'],'click')
            self.assertLessEqual(ack['issued_at'],action['input_at']);self.assertLessEqual(action['input_at'],ack['expires_at'])
        self.assertEqual([o['lease_ack']['operation'] for o in c['observations']],['observe']*3)
    def test_click_ack_cannot_be_replaced_with_observe_ack(self):
        r=self.record();c=r['stats']['cleanup'];c['actions'][0]['lease_ack']=copy.deepcopy(c['observations'][0]['lease_ack'])
        self.assertFalse(self.verify(r)['verified'])
    def test_final_observe_ack_cannot_be_click_authority(self):
        r=self.record();r['stats']['cleanup']['final_lease_ack']['operation']='click'
        self.assertFalse(self.verify(r)['verified'])
    def test_missing_click_ack_in_v4_like_proof_stays_unverified(self):
        r=self.record();del r['stats']['cleanup']['actions'][0]['lease_ack']
        self.assertFalse(self.verify(r)['verified'])
    def test_missing_input_at_not_inferred_from_later_action_log(self):
        r=self.record();del r['stats']['cleanup']['actions'][0]['input_at']
        self.assertFalse(self.verify(r)['verified'])
    def test_expired_click_ack_does_not_certify_input(self):
        r=self.record();action=r['stats']['cleanup']['actions'][0]
        action['lease_ack']['expires_at']=action['input_at']-.01
        self.assertFalse(self.verify(r)['verified'])
    def test_ack_id_cannot_be_replayed_across_frames(self):
        r=self.record();obs=r['stats']['cleanup']['observations']
        obs[1]['lease_ack']['request_id']=obs[0]['lease_ack']['request_id']
        self.assertFalse(self.verify(r)['verified'])
    def test_capture_start_is_required_not_guessed_from_log_read_time(self):
        r=self.record();del r['stats']['cleanup']['observations'][0]['capture_started_at']
        self.assertFalse(self.verify(r)['verified'])
    def test_capture_ack_must_be_fresh_at_capture_start_not_at_end(self):
        r=self.record();obs=r['stats']['cleanup']['observations'][0]
        obs['lease_ack']['expires_at']=obs['capture_started_at']-.01
        self.assertFalse(self.verify(r)['verified'])
    def test_wrong_executor_mode_is_not_current_worker_evidence(self):
        r=self.record();r['mode']='native'
        self.assertFalse(self.verify(r)['verified'])
    def test_inconsistent_running_status_never_finalized_by_finished_timestamp(self):
        r=self.record();r['status']='running'
        self.assertFalse(self.verify(r)['verified'])
    def test_certificate_issued_false_not_overruled_by_courtyard_label(self):
        r=self.record();r['stats']['cleanup']['certificate_issued']=False
        self.assertFalse(self.verify(r)['verified'])
    def test_readonly_new_checks_do_not_mutate_receipt_or_pixels(self):
        r=self.record();before=copy.deepcopy(r)
        data={p.name:p.read_bytes() for p in (self.base/'cleanup').iterdir()}
        self.verify(r)
        self.assertEqual(r,before)
        self.assertEqual(data,{p.name:p.read_bytes() for p in (self.base/'cleanup').iterdir()})

if __name__=='__main__':unittest.main()
