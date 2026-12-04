"""MOCK/OFFLINE ONLY. RGB buffers, page graph, parent leases and idle are fakes.
No real device, game worker, user input, vision/model/OCR or network is invoked.
Positive cleanup proofs exist only under TemporaryDirectory, never live data.
"""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
import uuid
from unittest.mock import patch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
CODE=ROOT/'out' if (ROOT/'out/tools').is_dir() else ROOT
CONTEXT=HERE if (HERE/'test_completion_phase3.py').is_file() else ROOT/'regression'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

cleanup=load('phase10_bound_cleanup',CODE/'tools/worker_cleanup.py')
auth=load('phase10_cleanup_authority',CODE/'server/cleanup_authority.py')
evidence=load('phase10_cleanup_evidence',CODE/'server/cleanup_evidence.py')
terminal=load('phase10_worker_terminal',CODE/'tools/worker_terminal.py')

class ImageRule:
    def __init__(self,name):self.name=name
class Page:
    def __init__(self,key):self.key=key;self.name=key;self.transitions=[]
    def edge(self,dst,rule):
        self.transitions.append(types.SimpleNamespace(source=self,destination=dst,action=rule,key=self.key+'->'+dst.key))
class RGB:
    dtype='uint8';shape=(2,2,3)
    def tobytes(self):return bytes((10,20,30))*4
class Device:
    def __init__(self,task):self.task=task;self.image=RGB();self.calls=[];self.serial=cleanup.SERIAL
    def click(self,rule):
        self.calls.append(rule.name)
        self.task.page=self.task.destinations[rule.name]
class Task:
    def __init__(self,page,destinations):
        self.page=page;self.destinations=destinations;self.device=Device(self);self.shots=0;self.repeat=False
    def screenshot(self):self.shots+=1
    def get_current_page(self):return self.page
    def appear(self,rule):return rule is not None and rule.name in self.destinations
    def click(self,rule):
        self.device.click(rule)
        if self.repeat:self.device.click(rule)

class Base(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)/'mock-run-1';self.base.mkdir()
        self.args=types.SimpleNamespace(events=self.base/'events.jsonl',stop=self.base/'STOP',
          task='KekkaiUtilize',config='tomoe1',oas=str(self.base),preflight_only=False,max_actions=1,cleanup_token='MOCK-token')
        self.stop=threading.Event();self.events=[]
        self.growth=Page('page_guild_realm_growth');self.realm=Page('page_guild_realm');self.main=Page('page_main')
        self.blue=ImageRule('I_UI_BACK_BLUE');self.yellow=ImageRule('I_UI_BACK_YELLOW')
        self.growth.edge(self.realm,self.blue);self.realm.edge(self.main,self.yellow)
        self.task=Task(self.growth,{'I_UI_BACK_BLUE':self.realm,'I_UI_BACK_YELLOW':self.main})
        self.live=types.SimpleNamespace(runner=self.task,_resolve_rule=lambda n:{'I_UI_BACK_BLUE':self.blue,'I_UI_BACK_YELLOW':self.yellow}.get(n))
        self.rec=types.SimpleNamespace(id='mock-run-1',task='KekkaiUtilize',config='tomoe1',
            stop_event=self.stop,device_lease=types.SimpleNamespace(file=types.SimpleNamespace(closed=False)))
    def ack(self,operation):
        if self.stop.is_set():raise cleanup.CleanupStopped('user_stop')
        now=time.time()
        return {'request_id':uuid.uuid4().hex,'run_id':'mock-run-1','task':'KekkaiUtilize','config':'tomoe1',
            'serial':cleanup.SERIAL,'operation':operation,'allowed':True,'issued_at':now,'expires_at':now+.4,
            'source':'run_manager_held_device_lease','user_idle_seconds':60}
    def bound(self,**kw):
        return cleanup.BoundCleanup(self.live,self.args,self.stop.is_set,self.events.append,image_type=ImageRule,
            courtyard_check=kw.pop('courtyard_check',lambda task:task.page is self.main),
            authority=kw.pop('authority',self.ack),**kw)
    def request(self,**override):
        req={'request_id':'a'*32,'token':'MOCK-token','run_id':self.rec.id,'task':self.rec.task,
             'config':'tomoe1','serial':cleanup.SERIAL,'operation':'click','requested_at':100}
        req.update(override);(self.base/'cleanup_request.json').write_text(json.dumps(req))
        return req
    def serve(self,**kw):
        auth.serve_request(self.base,self.rec,'MOCK-token',now=100,idle_probe=kw.get('idle_probe',lambda:60))
        return json.loads((self.base/'cleanup_ack.json').read_text())

class BoundRouteTests(Base):
    def test_registered_graph_reaches_courtyard_and_stops_on_new_frame(self):
        start=time.time();b=self.bound();result=b.run(start)
        self.assertEqual(result['state'],'courtyard_observed');self.assertEqual(len(result['actions']),2)
        self.assertEqual(self.task.shots,3);self.assertEqual(len(result['observations']),3)
        self.assertEqual(self.task.device.calls,['I_UI_BACK_BLUE','I_UI_BACK_YELLOW'])
        self.assertFalse(result['task_completed']);self.assertNotIn('click',self.task.device.__dict__)
        self.assertEqual(b.run(start)['state'],'already_closed');self.assertEqual(self.task.shots,3)
    def test_actual_device_mismatch_never_observes_or_controls_it(self):
        self.task.device.serial='127.0.0.1:16448'
        self.assertEqual(self.bound().run(time.time())['state'],'device_identity_unavailable_or_mismatch')
        self.assertEqual(self.task.shots,0);self.assertEqual(self.task.device.calls,[])
    def test_unknown_device_serial_not_assumed_from_config(self):
        del self.task.device.serial
        self.assertEqual(self.bound().run(time.time())['state'],'device_identity_unavailable_or_mismatch')
        self.assertEqual(self.task.shots,0)
    def test_stop_before_observe_no_input_or_screenshot(self):
        self.stop.set();r=self.bound().run(time.time())
        self.assertEqual(r['state'],'user_stop');self.assertEqual(self.task.shots,0)
    def test_battle_page_never_exits(self):
        self.task.page=Page('page_battle')
        self.assertEqual(self.bound().run(time.time())['state'],'battle_no_exit')
        self.assertEqual(self.task.device.calls,[])
    def test_unknown_page_never_system_back_or_click(self):
        self.task.page=Page('page_unmapped')
        self.assertEqual(self.bound().run(time.time())['state'],'unknown_or_unsupported_page')
        self.assertEqual(self.task.device.calls,[])
    def test_unregistered_back_not_guessed(self):
        self.growth.transitions=[]
        self.assertEqual(self.bound().run(time.time())['state'],'registered_safe_route_missing')
        self.assertEqual(self.task.device.calls,[])
    def test_sequence_or_callable_edge_is_not_executed(self):
        self.growth.transitions[0].action=lambda:None
        self.assertEqual(self.bound().run(time.time())['state'],'registered_safe_route_missing')
    def test_reward_action_not_added_to_cleanup_scope(self):
        reward=ImageRule('I_UI_CONFIRM');self.growth.transitions[0].action=reward
        old=self.live._resolve_rule;self.live._resolve_rule=lambda n:reward if n=='I_UI_CONFIRM' else old(n)
        # Visible confirmation is treated as modal, never pressed.
        self.task.destinations['I_UI_CONFIRM']=self.realm
        self.assertEqual(self.bound().run(time.time())['state'],'exit_or_battle_dialog_no_input')
        self.assertEqual(self.task.device.calls,[])
    def test_no_internal_click_retry_without_new_frame(self):
        self.task.repeat=True;r=self.bound().run(time.time())
        self.assertEqual(r['state'],'no_repeat_without_fresh_frame')
        self.assertEqual(self.task.device.calls,['I_UI_BACK_BLUE'])
        self.assertNotIn('click',self.task.device.__dict__)
    def test_not_landed_stops_not_retries(self):
        self.task.destinations['I_UI_BACK_BLUE']=self.growth
        r=self.bound().run(time.time())
        self.assertEqual(r['state'],'navigation_not_landed_no_retry');self.assertEqual(len(self.task.device.calls),1)
    def test_courtyard_false_positive_not_certified(self):
        self.task.page=self.main
        r=self.bound(courtyard_check=lambda task:False).run(time.time())
        self.assertEqual(r['state'],'courtyard_not_confirmed');self.assertFalse(r['certificate_issued'])
    def test_ownership_loss_mid_click_prevents_device_input(self):
        calls=[]
        def authority(op):
            calls.append(op)
            if calls.count('click')==2:raise cleanup.CleanupStopped('ownership_lost')
            return self.ack(op)
        self.assertEqual(self.bound(authority=authority).run(time.time())['state'],'ownership_lost')
        self.assertEqual(self.task.device.calls,[])
    def test_clock_expiry_prevents_navigation(self):
        ticks=iter([0,0,0,21])
        r=self.bound(monotonic=lambda:next(ticks,21)).run(time.time())
        self.assertEqual(r['state'],'cleanup_deadline');self.assertEqual(self.task.device.calls,[])

class AuthorityTests(Base):
    def test_held_lease_idle_and_exact_identity_allow_once(self):
        self.request();ack=self.serve();self.assertTrue(ack['allowed'])
        auth.serve_request(self.base,self.rec,'MOCK-token',now=100.2,idle_probe=lambda:60)
        self.assertEqual(json.loads((self.base/'cleanup_ack.json').read_text())['issued_at'],100)
    def test_closed_or_missing_lease_does_not_acquire_it(self):
        self.request();self.rec.device_lease.file.closed=True
        self.assertEqual(self.serve()['reason'],'ownership_lost')
    def test_user_stop_takes_priority(self):
        self.request();self.stop.set();self.assertEqual(self.serve()['reason'],'user_stop')
    def test_windows_host_idle_does_not_deny_cleanup(self):
        for idle in [None,True,float('nan'),0,14.9]:
            with self.subTest(idle=idle):
                self.request(request_id=('%032x'%int(time.monotonic_ns()))[-32:])
                ack=self.serve(idle_probe=lambda:idle)
                self.assertTrue(ack['allowed'])
                self.assertEqual(ack['reason'],'lease_held')
                self.assertIsNone(ack.get('user_idle_seconds'))
    def test_other_device_or_task_not_authorized(self):
        self.request(serial='127.0.0.1:16448');self.assertFalse(self.serve()['allowed'])
    def test_old_request_not_replayed(self):
        self.request(requested_at=98);self.assertEqual(self.serve()['reason'],'stale_request')
    def test_wrong_token_not_accepted(self):
        self.request(token='wrong');self.assertFalse(self.serve()['allowed'])
    def test_real_ipc_request_ack_not_a_default_true_stub(self):
        client=cleanup.WatcherAuthority(self.args,self.stop.is_set,clock=lambda:100)
        with patch.object(cleanup.time,'sleep',side_effect=lambda s:self.serve(idle_probe=lambda:0)):ack=client('observe')
        self.assertEqual(ack['source'],'run_manager_held_device_lease')
        self.assertEqual(ack['run_id'],'mock-run-1')
        self.assertTrue(ack['allowed'])
        self.assertEqual(ack['reason'],'lease_held')

class EvidenceTests(Base):
    def record(self):
        start=time.time();c=self.bound().run(start)
        return {'id':'mock-run-1','task':'KekkaiUtilize','config':'tomoe1','started':start-1,
            'finished':time.time(),'worker_alive':False,'mode':'model','status':'finished','stats':{'reason':'hung','cleanup':c},'mock_only':True}
    def verify(self,rec):return evidence.verify_cleanup(rec,self.base.parent,expected_id='mock-run-1',expected_task='KekkaiUtilize')
    def test_real_png_hash_chain_cleanup_only_never_game_completed(self):
        r=self.record();before=copy.deepcopy(r);v=self.verify(r)
        self.assertTrue(v['verified']);self.assertFalse(v['can_advance']);self.assertFalse(v['task_completed'])
        self.assertEqual(r,before)
    def test_malformed_stats_and_ack_are_unknown_not_exceptions(self):
        r=self.record();r['stats']=None;self.assertFalse(self.verify(r)['verified'])
        r=self.record();r['stats']['cleanup']['final_lease_ack']=[]
        self.assertFalse(self.verify(r)['verified'])
    def test_real_readonly_reconcile_shows_cleanup_but_not_kekkai_completion(self):
        sys.path.insert(0,str(CONTEXT))
        from test_completion_phase3 import mission
        r=self.record();r.update(mode='model',status='finished')
        r['stats'].update(task_completed=True,ku_hung_via='foster_timer_preexist',ku_foster_timer='00:13:41',ku_enter_not_landed=1)
        r['events']=[{'type':'start','task':r['task'],'config':'tomoe1','ts':r['started']},
                     {'type':'done','terminal':True,'task':r['task'],'stats':copy.deepcopy(r['stats']),'ts':r['finished']}]
        class Manager:
            def get(inner,rid):return copy.deepcopy(r)
            def start(inner,*a,**kw):raise AssertionError('must not dispatch')
            def stop(inner,*a,**kw):raise AssertionError('must not stop')
        goal={'id':'MOCK-goal','state':'needs_verification','index':0,'steps':['KekkaiUtilize'],
              'run_id':r['id'],'history':[]}
        path=Path(self.temp.name)/'MOCK-goal.json';path.write_text(json.dumps({'goal':goal}))
        before=path.read_bytes()
        controller=mission.Missions(Manager(),lambda:[],self.base,path,archive_root=self.base.parent)
        response=controller.reconcile('MOCK-goal')
        self.assertTrue(response['verification']['cleanup_verification']['verified'])
        self.assertFalse(response['verification']['can_advance'])
        self.assertEqual(response['goal_state'],'needs_verification')
        self.assertTrue(response['read_only']);self.assertEqual(path.read_bytes(),before)
    def test_changed_pixels_or_deleted_frame_fail(self):
        r=self.record();p=self.base/'cleanup/frame_03.png';p.write_bytes(p.read_bytes()+b'MOCK tamper')
        self.assertFalse(self.verify(r)['verified']);p.unlink();self.assertFalse(self.verify(r)['verified'])
    def test_receipt_absolute_path_is_not_followed(self):
        r=self.record();r['stats']['cleanup']['observations'][0]['file']='Z:/untrusted/do-not-read'
        self.assertTrue(self.verify(r)['verified'])
    def test_old_run_or_wrong_target_not_certified(self):
        r=self.record();r['stats']['cleanup']['run_id']='old-run'
        self.assertFalse(self.verify(r)['verified'])
    def test_process_alive_cannot_be_final_cleanup_certificate(self):
        r=self.record();r['worker_alive']=True;self.assertFalse(self.verify(r)['verified'])
    def test_missing_frame_or_missing_landing_cannot_pass(self):
        r=self.record();r['stats']['cleanup']['observations'].pop(1)
        self.assertFalse(self.verify(r)['verified'])
    def test_historical_proof_stays_historical_and_no_advancement(self):
        r=self.record();v=evidence.verify_cleanup(r,self.base.parent,expected_id='mock-run-1',expected_task='KekkaiUtilize',historical=True)
        self.assertTrue(v['historical']);self.assertFalse(v['can_advance'])

class TerminalHookTests(Base):
    def test_cleanup_invoked_before_one_terminal_done_on_same_runner(self):
        order=[]
        def factory(*a,**kw):return self.live
        self.live.run=lambda **kw:{'reason':'hung','ku_hung_via':'foster_timer_preexist'}
        def finish(live,at,stopped):
            self.assertIs(live,self.live);order.append('cleanup');return self.bound().run(at)
        def sink(event):
            if event.get('terminal') is True:order.append('terminal')
        r=terminal.execute_worker(self.args,self.stop,sink,startup=lambda:None,runner_factory=factory,cleanup_factory=finish)
        self.assertEqual(order,['cleanup','terminal']);self.assertEqual(r['cleanup']['state'],'courtyard_observed')
        self.assertNotIn('task_completed',r)
    def test_existing_runner_interrupted_reason_does_not_trigger_cleanup(self):
        self.live.run=lambda **kw:{'reason':'interrupted'}
        r=terminal.execute_worker(self.args,self.stop,self.events.append,startup=lambda:None,
            runner_factory=lambda *a,**kw:self.live,cleanup_factory=lambda *a:self.fail('must not clean'))
        self.assertEqual(r['cleanup']['state'],'user_stop')
        self.assertEqual(self.task.device.calls,[])
    def test_stop_disables_even_a_supplied_cleanup_callback(self):
        self.stop.set()
        terminal.execute_worker(self.args,self.stop,self.events.append,startup=lambda:None,
            runner_factory=lambda *a,**kw:self.live,cleanup_factory=lambda *a:self.fail('must not clean'))
        self.assertEqual(self.task.device.calls,[])

class ActualSourceAndWatcherTests(Base):
    def test_uploaded_resolver_binds_existing_rule_objects_unchanged(self):
        uploaded=ROOT/'user_uploaded_live.py'
        if not uploaded.exists():self.skipTest('read-only user upload is not packaged for production')
        import hashlib
        self.assertEqual(hashlib.sha256(uploaded.read_bytes()).hexdigest(),
            '569aaecbd9c643f894d9283e0e1c9dcc824f67a73f96b0b121036ba25cf9416a')
        tree=ast.parse(uploaded.read_text(encoding='utf-8-sig'))
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='LiveRunner')
        body=[copy.deepcopy(x) for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in ('_resolve_rule','_model_resolve')]
        derived=ast.ClassDef(name='ActualResolver',bases=[],keywords=[],body=body,decorator_list=[])
        module=ast.fix_missing_locations(ast.Module(body=[derived],type_ignores=[]));space={}
        exec(compile(module,str(uploaded),'exec'),space)
        live=space['ActualResolver']();live.runner=self.task
        self.task.I_UI_BACK_BLUE=self.blue;self.task.I_UI_BACK_YELLOW=self.yellow
        self.assertIs(live._resolve_rule('I_UI_BACK_BLUE'),self.blue)
        self.live=live
        self.assertEqual(self.bound().run(time.time())['state'],'courtyard_observed')
        self.assertEqual(hashlib.sha256(uploaded.read_bytes()).hexdigest(),
            '569aaecbd9c643f894d9283e0e1c9dcc824f67a73f96b0b121036ba25cf9416a')
    def test_real_main_to_parent_watch_to_registered_click_to_final_proof(self):
        # All objects below are MOCK; the actual wrapper/watch/IPC/serializer run.
        worker=load('phase10_integration_worker',CODE/'tools/model_run_worker.py')
        pkg=types.ModuleType('phase10_watch_pkg');pkg.__path__=[str(CODE/'server'),str(CONTEXT)]
        sys.modules[pkg.__name__]=pkg
        sys.modules[pkg.__name__+'.cleanup_authority']=types.SimpleNamespace(
            serve_request=lambda *a,**kw:auth.serve_request(*a,**kw,idle_probe=lambda:60))
        isolated=load(pkg.__name__+'.isolated_model',CODE/'server/isolated_model.py')
        active=threading.Event();active.set();watch_errors=[]
        process=types.SimpleNamespace(poll=lambda:None if active.is_set() else 0,returncode=0)
        self.rec.stats={};self.rec.status='running';self.rec.sink=self.events.append
        def watch():
            try:isolated._watch(process,self.base,self.args.events,self.args.stop,self.rec,cleanup_token='MOCK-token')
            except Exception as exc:watch_errors.append(exc)
        def live_factory(*a,**kw):
            live=self.live
            def run(**budget):
                kw['sink']({'type':'start','task':'KekkaiUtilize','config':'tomoe1','ts':time.time()})
                return {'reason':'hung','ku_hung_via':'foster_timer_preexist','ku_foster_timer':'00:13:41'}
            live.run=run;return live
        rpc=types.ModuleType('module.image.rpc');rpc.ensure_image_server_ready=lambda:True
        image=types.ModuleType('module.atom.image');image.RuleImage=ImageRule
        courtyard=types.ModuleType('tasks.GameUi.courtyard');courtyard.courtyard_visible=lambda t:t.page is self.main
        live=types.ModuleType('trace.live');live.LiveRunner=live_factory
        modules={'module':types.ModuleType('module'),'module.image':types.ModuleType('module.image'),
                 'module.image.rpc':rpc,'module.atom':types.ModuleType('module.atom'),'module.atom.image':image,
                 'tasks':types.ModuleType('tasks'),'tasks.GameUi':types.ModuleType('tasks.GameUi'),
                 'tasks.GameUi.courtyard':courtyard,'trace':types.ModuleType('trace'),'trace.live':live,
                 'worker_terminal':terminal,'worker_cleanup':cleanup}
        argv=['worker','--task','KekkaiUtilize','--config','tomoe1','--oas',str(self.base),
              '--events',str(self.args.events),'--stop',str(self.args.stop),'--max-actions','1',
              '--cleanup-token','MOCK-token']
        import os
        cwd=os.getcwd();oldpath=list(sys.path);started=time.time()
        thread=threading.Thread(target=watch);thread.start()
        try:
            with patch.dict(sys.modules,modules),patch.object(sys,'argv',argv):worker.main()
        finally:
            active.clear();thread.join(timeout=3);os.chdir(cwd);sys.path[:]=oldpath
        self.assertFalse(thread.is_alive());self.assertEqual(watch_errors,[])
        self.assertEqual(self.rec.status,'finished')
        c=self.rec.stats['cleanup'];self.assertEqual(c['state'],'courtyard_observed')
        final=[x for x in self.events if x.get('terminal') is True]
        self.assertEqual(len(final),1);self.assertEqual(self.task.device.calls,['I_UI_BACK_BLUE','I_UI_BACK_YELLOW'])
        start=next(e for e in self.events if e.get('type')=='start')
        self.assertEqual(start['mode'],'model');self.assertEqual(start['run_id'],'mock-run-1')
        rec={'id':self.rec.id,'task':self.rec.task,'config':self.rec.config,'worker_alive':False,
             'started':started,'finished':time.time(),'mode':'model','status':'finished','stats':self.rec.stats,'mock_only':True}
        v=evidence.verify_cleanup(rec,self.base.parent,expected_id=self.rec.id,expected_task=self.rec.task)
        self.assertTrue(v['verified']);self.assertFalse(v['can_advance'])

if __name__=='__main__':unittest.main()
