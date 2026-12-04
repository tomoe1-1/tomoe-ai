"""Offline/mock regressions. No ADB, emulator, real worker or network use."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
PACKAGE='agent_phase2_tests'
pkg=types.ModuleType(PACKAGE);pkg.__path__=[str(HERE)];sys.modules[PACKAGE]=pkg

def load(name):
    spec=importlib.util.spec_from_file_location(PACKAGE+'.'+name,HERE/(name+'.py'))
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod

lc=load('loop_control');mission=load('mission');dg=load('device_guard');worker=load('isolated_model')

class MockManager:
    def __init__(self):self.calls=[];self.options=[];self.rec={};self.stops=[]
    def start(self,task,mode,config,oas,**kwargs):
        assert kwargs['confirmed'] is True
        assert mode=='model' and config=='tomoe1'
        self.calls.append(task)
        self.options.append(kwargs)
        started=time.time()
        self.rec={'id':str(len(self.calls)),'task':task,'config':config,'mode':mode,'started':started,
                  'finished':None,'worker_alive':False,'status':'running','stats':{},
                  'events':[{'type':'start','task':task,'config':config,'ts':started}]}
        return dict(self.rec)
    def get(self,rid):
        if self.rec and self.rec['id']==rid:
            if self.rec['status'] not in ('running','stopping') and self.rec.get('finished') is None:
                self.rec['finished']=time.time()
            return dict(self.rec)
        return None
    def finish_with_proof(self):
        st={'task_completed':True,'courtyard_verified':True,'page':'page_main'}
        self.rec.update(status='finished',finished=time.time(),stats=dict(st))
        self.rec['events'].append({'type':'done','task':self.rec['task'],'ts':self.rec['finished'],
                                   'stats':dict(st)})
    def stop(self,rid):self.stops.append(rid);self.rec['status']='stopping';return True

ROWS=lambda:[{'task':'A','name':'任务甲','verdict':'READY'},{'task':'B','name':'任务乙','verdict':'PARTIAL'},
             {'task':'Chess','name':'百鬼棋局','verdict':'PARTIAL'},
             {'task':'Thin','name':'少样本','verdict':'THIN'},{'task':'Hunt','name':'狩猎','verdict':'READY'},
             {'task':'SixRealms','name':'六道之门','verdict':'NO_DATA'},
             {'task':'GuildActivityMonitor','name':'寮活动监控','verdict':'NO_DATA'},
             {'task':'Moonlight','name':'月华流光','verdict':'NO_DATA'}]

class GoalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'goal.json';self.m=MockManager();self.s=mission.Missions(self.m,ROWS,'fake',self.path)
    def prep(self,steps=None):return self.s.prepare(steps or ['A'],20)
    def run_goal(self,g,token='unique-123'):return self.s.resume(g['id'],True,token)
    def test_prepare_never_executes(self):
        self.assertEqual(self.prep()['state'],'paused');self.assertEqual(self.m.calls,[])
    def test_thin_and_hunt_supported_via_teacher_while_policy_exclusions_blocked(self):
        for allowed in ('Thin','Hunt'):
            g=self.prep([allowed]);self.assertEqual(g['state'],'paused')
        for step in ('SixRealms','GuildActivityMonitor','Moonlight'):
            g=self.prep([step]);self.assertEqual(g['state'],'blocked')
            with self.assertRaises(ValueError):self.run_goal(g)
        self.assertEqual(self.m.calls,[])
    def test_confirmation_required(self):
        g=self.prep()
        with self.assertRaises(ValueError):self.s.resume(g['id'],False,'token-123')
        with self.assertRaises(ValueError):self.s.resume(g['id'],True,'')
        self.assertEqual(self.m.calls,[])
    def test_no_duplicate_dispatch_on_same_token(self):
        g=self.prep();self.run_goal(g);self.run_goal(g)
        self.assertEqual(len(self.m.calls),1)
    def test_chess_lineup_is_saved_and_dispatched_only_after_confirmation(self):
        chess = next(row for row in self.s.catalog() if row['task'] == 'Chess')
        options = chess['chess_options']
        self.assertEqual(options['lineups'][0]['id'], 'auto')
        self.assertEqual(len(options['lineups']), 11)
        self.assertEqual(self.s.prepare(['Chess'])['chess_lineup'], 'auto')
        g = self.s.prepare(['Chess'], options['max_actions'], chess_lineup='haiguo')
        self.assertEqual(g['chess_lineup_name'], '海国')
        self.assertFalse(self.m.calls)
        reloaded = mission.Missions(self.m, ROWS, 'fake', self.path)
        reloaded.resume(g['id'], True, 'manual-chess-token')
        self.assertEqual(self.m.calls, ['Chess'])
        self.assertEqual(self.m.options[0]['chess_lineup'], 'haiguo')
        self.assertEqual(self.m.options[0]['max_actions'], options['max_actions'])

    def test_chess_lineup_defaults_to_auto_in_queue_and_is_validated(self):
        with self.assertRaises(ValueError):
            self.s.prepare(['Chess'], chess_lineup='unknown')
        with self.assertRaises(ValueError):
            self.s.prepare(['A'], chess_lineup='auto')
        with self.assertRaises(ValueError):
            self.s.prepare(['Chess'], config='tomoe2', chess_lineup='haiguo')
        g = self.s.prepare(['A', 'Chess'], 20)
        self.run_goal(g)
        self.m.finish_with_proof()
        self.assertEqual(self.s.snapshot()['index'], 1)
        self.s.resume(g['id'], True, 'next-chess-token')
        self.assertNotIn('chess_lineup', self.m.options[0])
        self.assertEqual(self.m.options[1]['chess_lineup'], 'auto')
    def test_pause_is_pausing_until_exit(self):
        g=self.prep();self.run_goal(g)
        self.assertEqual(self.s.pause(g['id'])['state'],'pausing')
        self.assertEqual(self.s.snapshot()['state'],'pausing')
        self.m.rec.update(status='stopped',stats={'reason':'user_stop'})
        self.assertEqual(self.s.snapshot()['state'],'paused')
    def test_finished_without_proof_does_not_advance(self):
        g=self.prep(['A','B']);self.run_goal(g)
        self.m.rec.update(status='finished',stats={'reason':'returned'})
        snap=self.s.snapshot();self.assertEqual(snap['state'],'needs_verification');self.assertEqual(snap['index'],0)
        with self.assertRaises(ValueError):self.s.resume(g['id'],True,'new-token123')
        self.assertEqual(self.m.calls,['A'])
    def test_proof_advances_only_to_manual_checkpoint(self):
        g=self.prep(['A','B']);self.run_goal(g)
        self.m.finish_with_proof()
        snap=self.s.snapshot();self.assertEqual(snap['state'],'paused');self.assertEqual(snap['index'],1)
        self.assertEqual(self.m.calls,['A'])
        self.s.resume(g['id'],True,'next-token123')
        self.m.finish_with_proof()
        self.assertEqual(self.s.snapshot()['state'],'completed');self.assertEqual(self.m.calls,['A','B'])
    def test_error_not_completion_even_when_flag_true(self):
        g=self.prep();self.run_goal(g)
        self.m.rec.update(status='error',stats={'task_completed':True,'error':'device_busy'})
        snap=self.s.snapshot();self.assertEqual(snap['state'],'failed');self.assertIn('device_busy',snap['reason'])
    def test_unknown_exit_cannot_retry(self):
        g=self.prep();self.run_goal(g);self.m.rec={}
        self.assertEqual(self.s.snapshot()['state'],'needs_verification')
        with self.assertRaises(ValueError):self.s.resume(g['id'],True,'new-token123')
    def test_restart_never_replays(self):
        g=self.prep();self.run_goal(g)
        s=mission.Missions(self.m,ROWS,'fake',self.path)
        self.assertEqual(s.snapshot()['state'],'needs_verification');self.assertEqual(self.m.calls,['A'])
    def test_busy_error_is_reason_not_fake_running(self):
        g=self.prep()
        with patch.object(self.m,'start',side_effect=RuntimeError('device_busy')):
            snap=self.run_goal(g)
        self.assertEqual(snap['state'],'paused');self.assertIn('device_busy',snap['reason'])
    def test_old_goal_request_rejected(self):
        g=self.prep();self.prep(['B'])
        with self.assertRaises(ValueError):self.run_goal(g)
    def test_budget_is_not_completion(self):
        g=self.prep(['A','B']);self.run_goal(g);self.m.rec.update(status='budget_exhausted',stats={'reason':'budget_exhausted'})
        snap=self.s.snapshot();self.assertEqual(snap['state'],'paused');self.assertEqual(snap['index'],0)
    def test_timeout_while_pausing_stays_unknown(self):
        g=self.prep();self.run_goal(g);self.s.pause(g['id'])
        self.m.rec.update(status='error',stats={'error':'worker_timeout'})
        self.assertEqual(self.s.snapshot()['state'],'needs_verification')

    def test_clear_goal_removes_non_active_states_without_execution(self):
        # Paused goal
        g1 = self.prep(['A', 'B'])
        res1 = self.s.clear(goal_id=g1['id'])
        self.assertEqual(res1['cleared_goal_id'], g1['id'])
        self.assertEqual(res1['previous_state'], 'paused')
        self.assertIsNone(self.s.snapshot('tomoe1'))
        self.assertEqual(self.s.snapshots(), {})
        self.assertEqual(self.m.calls, [])

        # Abandoned goal (like user clearing an abandoned goal)
        g2 = self.s.prepare(['A'], 20, config='tomoe2')
        self.s.abandon(g2['id'])
        self.assertEqual(self.s.snapshot('tomoe2')['state'], 'abandoned')
        res2 = self.s.clear(goal_id=g2['id'])
        self.assertEqual(res2['cleared_goal_id'], g2['id'])
        self.assertEqual(res2['profile'], 'tomoe2')
        self.assertEqual(res2['previous_state'], 'abandoned')
        self.assertIsNone(self.s.snapshot('tomoe2'))
        self.assertIsNone(self.s.snapshot())
        reloaded = mission.Missions(self.m, ROWS, 'fake', self.path)
        self.assertIsNone(reloaded.snapshot('tomoe2'))
        self.assertEqual(reloaded.snapshots(), {})

        # Completed goal
        g3 = self.prep(['A'])
        self.run_goal(g3, token='clear-done-token')
        self.m.finish_with_proof()
        self.assertEqual(self.s.snapshot('tomoe1')['state'], 'completed')
        res3 = self.s.clear(goal_id=g3['id'])
        self.assertEqual(res3['previous_state'], 'completed')
        self.assertIsNone(self.s.snapshot('tomoe1'))

    def test_clear_goal_rejects_active_and_isolates_profiles(self):
        g1 = self.s.prepare(['A'], 20, config='tomoe1')
        g2 = self.s.prepare(['B'], 20, config='tomoe2')
        self.run_goal(g1, token='active-clear-token')
        with self.assertRaises(ValueError):
            self.s.clear(goal_id=g1['id'])
        with self.assertRaises(ValueError):
            self.s.clear(profile='tomoe1')
        # Clearing tomoe2 must not affect active tomoe1
        res2 = self.s.clear(goal_id=g2['id'])
        self.assertEqual(res2['profile'], 'tomoe2')
        self.assertIsNone(self.s.snapshot('tomoe2'))
        self.assertEqual(self.s.snapshot('tomoe1')['id'], g1['id'])
        self.assertEqual(self.s.snapshot('tomoe1')['state'], 'running')

    def test_clear_goal_http_routes(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        s = mission.attach_routes(app, self.m, ROWS, 'fake', Path(self.tmp.name) / 'clear-route.json')
        g = s.prepare(['A'], 20, config='tomoe2')
        s.abandon(g['id'])
        client = TestClient(app)
        resp = client.post(f"/tomoe-ai/goals/{g['id']}/clear", json={})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body['ok'])
        self.assertIsNone(body['goal'])
        self.assertEqual(body['goals'], {})
        self.assertEqual(body['cleared_goal_id'], g['id'])
        self.assertFalse(body['executed'])
        self.assertFalse(body['completed'])
        cur = client.get('/tomoe-ai/goals/current?profile=tomoe2').json()
        self.assertIsNone(cur['goal'])
        # Repeating by goal_id rejects stale id (409), while by profile is idempotent (200)
        self.assertEqual(client.post(f"/tomoe-ai/goals/{g['id']}/clear", json={}).status_code, 409)
        idem = client.post('/tomoe-ai/goals/clear', json={'profile': 'tomoe2'})
        self.assertEqual(idem.status_code, 200)
        self.assertIsNone(idem.json()['cleared_goal_id'])
        client.close()

class LoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        for name,file in [('EV',''),('CONTROL','control.json'),('HEART','heart.json'),('RESULT','result.json')]:
            p=patch.object(lc,name,root/file);p.start();self.addCleanup(p.stop)
        self.now=float(int(time.time()))
        self.write(lc.CONTROL,{'desired':'paused','updated':self.iso(self.now-1)})
    def iso(self,at):return datetime.fromtimestamp(at,timezone.utc).isoformat()
    def write(self,path,data):path.write_text(json.dumps(data),encoding='utf-8')
    def beat(self,**kw):
        h={'pid':42,'ts':self.iso(self.now),'kind':'map','page_observed_at':self.iso(self.now),'phase':'loop'};h.update(kw);self.write(lc.HEART,h)
    def snap(self,pids=None):return lc.snapshot(list_pids=lambda:pids or [],now=self.now)
    def test_old_heartbeat_is_not_current_page(self):
        self.beat(ts='2026-11-14T10:00:00+08:00',page_observed_at='2026-11-14T10:00:00+08:00')
        s=self.snap();self.assertIsNone(s['page']);self.assertTrue(s['page_stale']);self.assertEqual(s['actual'],'stopped')
    def test_desired_paused_does_not_prove_pause(self):
        self.beat();s=self.snap([42]);self.assertEqual(s['state'],'pausing');self.assertEqual(s['actual'],'unconfirmed')
    def test_ack_must_match_pid_and_request(self):
        self.beat(paused=True,phase='paused');self.assertEqual(self.snap([42])['state'],'paused')
        self.assertEqual(self.snap([99])['state'],'pausing')
        self.write(lc.CONTROL,{'desired':'paused','updated':self.iso(self.now+1)})
        self.assertEqual(self.snap([42])['state'],'pausing')
    def test_paused_pulse_does_not_refresh_old_screenshot(self):
        self.beat(paused=True,phase='paused',page_observed_at=self.iso(self.now-60))
        s=self.snap([42]);self.assertEqual(s['actual'],'paused');self.assertIsNone(s['page'])
    def test_running_requires_fresh_matching_pid(self):
        self.write(lc.CONTROL,{'desired':'running'});self.beat()
        self.assertEqual(self.snap([42])['state'],'running');self.assertEqual(self.snap([99])['state'],'unknown')
    def test_process_inspection_failure_is_unknown(self):
        def fail():raise RuntimeError('mock process offline')
        s=lc.snapshot(list_pids=fail,now=self.now)
        self.assertEqual(s['state'],'unknown');self.assertIsNone(s['alive']);self.assertIn('offline',s['process_error'])
    def test_exit_not_claiming_task_completion(self):
        self.write(lc.CONTROL,{'desired':'running'});self.beat()
        s=self.snap();self.assertEqual(s['state'],'idle');self.assertEqual(s['actual'],'stopped');self.assertIsNone(s['page'])

class LeaseTests(unittest.TestCase):
    def test_cross_process_mutual_exclusion_and_release(self):
        with tempfile.TemporaryDirectory() as d:
            lock=Path(d)/'device.lock'
            code="import sys;sys.path.insert(0,sys.argv[1]);from device_guard import DeviceLease;DeviceLease(sys.argv[2]).acquire()"
            with dg.DeviceLease(lock):
                out=subprocess.run([sys.executable,'-c',code,str(HERE),str(lock)],capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                self.assertNotEqual(out.returncode,0)
            out=subprocess.run([sys.executable,'-c',code,str(HERE),str(lock)],capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.assertEqual(out.returncode,0,out.stderr)

class ChatTests(unittest.TestCase):
    def test_history_not_dispatched_and_current_goal_only_prepared(self):
        chat=load('grounded_chat')
        class M(MockManager):
            def list(self):return []
        with tempfile.TemporaryDirectory() as d:
            m=M();s=chat.GroundedChat(m,ROWS,'fake',Path(d)/'chat.json',relay=lambda payload:{'reply':'只回答问题'})
            s.mission=mission.Missions(m,ROWS,'fake',Path(d)/'goal.json')
            s.reply('你好',history=[{'role':'user','text':'开始任务甲'}]);self.assertEqual(m.calls,[])
            s.reply('开始任务甲');self.assertEqual(m.calls,[]);self.assertEqual(s.mission.snapshot()['state'],'paused')

class WorkerExitTests(unittest.TestCase):
    def rec(self):
        class Rec:
            def __init__(self):self.stats={};self.status='running';self.events=[];self.stop_event=threading.Event()
            def sink(self,ev):self.events.append(ev)
        return Rec()
    def run_exit(self,rc,events,stopped=False):
        class Proc:
            returncode=rc
            def poll(self):return self.returncode
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'events.jsonl';path.write_text(''.join(json.dumps(e)+'\n' for e in events),encoding='utf-8')
            rec=self.rec()
            if stopped:rec.stop_event.set()
            worker._watch(Proc(),root,path,root/'STOP',rec)
            return rec
    def test_abnormal_exit_does_not_claim_done(self):
        rec=self.run_exit(7,[{'type':'done','stats':{'task_completed':True}}])
        self.assertEqual(rec.status,'error');self.assertEqual(rec.stats['worker_exit_code'],7)
    def test_missing_receipt_is_error(self):
        rec=self.run_exit(0,[])
        self.assertEqual(rec.status,'error');self.assertIn('without_result',rec.stats['error'])
    def test_graceful_stop_has_stopped_receipt(self):
        rec=self.run_exit(0,[{'type':'done','stats':{'reason':'user_stop'}}],True)
        self.assertEqual(rec.status,'stopped')
    def test_budget_is_explicit(self):
        rec=self.run_exit(0,[{'type':'done','stats':{'reason':'budget_exhausted'}}])
        self.assertEqual(rec.status,'budget_exhausted')

class AdmissionTests(unittest.TestCase):
    def setUp(self):
        # Isolate the existing manager's registry/names, never import game code.
        reg=types.ModuleType(PACKAGE+'.registry');reg.load_gate=lambda:{'tasks':{'A':{'verdict':'READY'}}}
        sys.modules[reg.__name__]=reg
        names=types.ModuleType('trace.task_names');names.task_name=lambda x:x
        self.patch=patch.dict(sys.modules,{'trace.task_names':names});self.patch.start();self.addCleanup(self.patch.stop)
        self.runs=load('runs')
    def test_legacy_or_non_tomoe1_call_cannot_dispatch(self):
        m=self.runs.RunManager()
        with self.assertRaises(PermissionError):m.start('A','model','tomoe1','fake')
        with self.assertRaises(ValueError):m.start('A','model','not_allowed','fake',confirmed=True)
        with self.assertRaises(ValueError):m.start('A','rule','tomoe1','fake',confirmed=True)
        self.assertEqual(m.list(),[])
    def test_external_worker_prevents_device_admission(self):
        m=self.runs.RunManager()
        with tempfile.TemporaryDirectory() as d,patch.object(dg,'PATH',Path(d)/'lock'),patch.object(lc,'device_owners',return_value=[{'pid':99,'kind':'model_run_worker.py'}]):
            with self.assertRaises(self.runs.BusyError):m.start('A','model','tomoe1','fake',confirmed=True)
            self.assertEqual(m.list(),[])
    def test_model_call_reuses_existing_runner_and_releases_lease(self):
        m=self.runs.RunManager();entered=[]
        def offline_runner(rec,oas,limit):
            entered.append((rec.task,limit));rec.status='finished';rec.stats={'task_completed':True}
        with tempfile.TemporaryDirectory() as d,patch.object(dg,'PATH',Path(d)/'lock'),patch.object(lc,'device_owners',return_value=[]),patch.object(lc,'read_control',return_value={'desired':'paused'}),patch.object(worker,'run_isolated',side_effect=offline_runner):
            result=m.start('A','model','tomoe1','fake',max_actions=10,confirmed=True)
            m._runs[result['id']].thread.join(timeout=2)
            self.assertEqual(entered,[('A',10)]);self.assertEqual(m.get(result['id'])['status'],'finished')
            with dg.DeviceLease(Path(d)/'lock'):pass

if __name__=='__main__':unittest.main(verbosity=2)
