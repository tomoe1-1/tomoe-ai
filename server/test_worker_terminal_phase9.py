"""Offline only: fake dependencies/runners, temp logs. No ADB/network/device."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CODE=ROOT/'out' if (ROOT/'out/tools').is_dir() else ROOT
CONTEXT=HERE if (HERE/'test_completion_phase3.py').is_file() else ROOT/'regression'

def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

terminal=load('phase9_terminal',CODE/'tools/worker_terminal.py')
isolated=load('phase9_isolated',CODE/'server/isolated_model.py')
worker=load('phase9_worker',CODE/'tools/model_run_worker.py')

class WorkerTerminalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)/'mock-run-phase9';self.base.mkdir()
        self.args=types.SimpleNamespace(events=self.base/'events.jsonl',stop=self.base/'STOP',
            task='KekkaiUtilize',config='tomoe1',oas=str(self.base),preflight_only=False,max_actions=3)
        self.events=[];self.stop=threading.Event();self.calls=[]
        self.original={'reason':'hung','ku_stop':'hung','ku_hung_via':'foster_timer_preexist',
                       'ku_foster_timer':'00:13:41','ku_enter_not_landed':1}
        self.stats=copy.deepcopy(self.original)
    def start(self):self.calls.append('dependency')
    def factory(self,*a,**kw):
        self.calls.append('construct')
        def run(**budget):self.calls.append('run');return self.stats
        return types.SimpleNamespace(run=run)
    def execute(self,**kw):
        return terminal.execute_worker(self.args,self.stop,self.events.append,
            startup=kw.pop('startup',self.start),runner_factory=kw.pop('runner_factory',self.factory),
            clock=lambda:100.0,**kw)
    def final(self):return [e for e in self.events if e.get('type')=='done' and e.get('terminal') is True]
    def test_real_historical_stats_not_promoted_or_mutated(self):
        result=self.execute()
        self.assertEqual(self.stats,self.original)
        for k,v in self.original.items():self.assertEqual(result[k],v)
        self.assertEqual(result['cleanup']['state'],'not_bound')
        self.assertIsNone(result['cleanup']['at_courtyard'])
        self.assertFalse(result['cleanup']['certificate_issued'])
        self.assertNotIn('task_completed',result)
        self.assertEqual(len(self.final()),1)
    def test_actual_run_identity_and_time_context_not_completion_certificate(self):
        c=self.execute()['worker_context']
        self.assertEqual(c['run_id'],'mock-run-phase9');self.assertEqual(c['task'],'KekkaiUtilize')
        self.assertEqual(c['config'],'tomoe1');self.assertEqual(c['started'],100)
        self.assertFalse(c['certificate_issued'])
    def test_runner_done_payload_preserved_as_nonterminal(self):
        event={'type':'done','terminal':True,'stats':copy.deepcopy(self.stats),'ts':98}
        before=copy.deepcopy(event)
        def factory(*a,**kw):
            def run(**budget):kw['sink'](event);return self.stats
            return types.SimpleNamespace(run=run)
        self.execute(runner_factory=factory)
        self.assertEqual(event,before)
        observed=[e for e in self.events if e.get('terminal') is False]
        self.assertEqual(observed[0]['stats'],self.original)
        self.assertEqual(observed[0]['ts'],98);self.assertEqual(len(self.final()),1)
    def test_run_exception_has_terminal_error_not_zero_action_claim(self):
        def factory(*a,**kw):
            def run(**budget):raise RuntimeError('MOCK runner failed after possible input')
            return types.SimpleNamespace(run=run)
        result=self.execute(runner_factory=factory)
        self.assertEqual(result['reason'],'worker_exception');self.assertNotIn('actions',result)
        self.assertIn('RuntimeError',result['error']);self.assertEqual(len(self.final()),1)
    def test_constructor_exception_still_has_one_final(self):
        def fail(*a,**k):raise ValueError('MOCK construct')
        result=self.execute(runner_factory=fail)
        self.assertEqual(result['reason'],'worker_exception');self.assertNotIn('actions',result)
        self.assertEqual(len(self.final()),1)
    def test_dependency_failure_never_constructs_runner(self):
        def fail():raise RuntimeError('MOCK image service unavailable')
        result=self.execute(startup=fail)
        self.assertEqual(result['reason'],'dependency_unavailable');self.assertEqual(result['actions'],0)
        self.assertEqual(self.calls,[])
    def test_preflight_never_constructs_runner(self):
        self.args.preflight_only=True
        self.assertEqual(self.execute()['reason'],'preflight_only');self.assertEqual(self.calls,['dependency'])
    def test_existing_stop_file_prevents_dependency_and_device(self):
        self.args.stop.write_text('user_stop')
        result=self.execute()
        self.assertEqual(self.calls,[]);self.assertEqual(result['reason'],'user_stop_before_start')
        self.assertEqual(result['cleanup']['state'],'user_stop')
    def test_stop_during_startup_prevents_constructor(self):
        def startup():self.args.stop.write_text('user_stop')
        result=self.execute(startup=startup)
        self.assertEqual(result['reason'],'user_stop_before_runner');self.assertEqual(self.calls,[])
    def test_stop_during_constructor_prevents_run(self):
        def factory(*a,**kw):
            self.stop.set()
            return types.SimpleNamespace(run=lambda **x:self.fail('must not run'))
        self.assertEqual(self.execute(runner_factory=factory)['reason'],'user_stop_before_run')
    def test_stop_during_run_has_priority_and_no_cleanup_claim(self):
        def factory(*a,**kw):
            def run(**x):self.stop.set();return self.stats
            return types.SimpleNamespace(run=run)
        result=self.execute(runner_factory=factory)
        self.assertTrue(result['worker_context']['user_stop_observed'])
        self.assertEqual(result['cleanup']['state'],'user_stop');self.assertFalse(result['cleanup']['attempted'])
    def test_bad_return_type_emits_error_not_completion(self):
        self.stats=None
        self.assertEqual(self.execute()['reason'],'worker_exception')
    def test_action_page_is_not_fresh_final_observation(self):
        def factory(*a,**kw):
            def run(**x):
                kw['sink']({'type':'action','page':'page_main','conf':.9,'ts':23})
                return self.stats
            return types.SimpleNamespace(run=run)
        result=self.execute(runner_factory=factory)
        self.assertEqual(result['page_observed_at'],23)
        self.assertEqual(result['page_provenance'],'last_action_not_terminal_observation')
        self.assertIsNone(result['cleanup']['at_courtyard'])
    def test_real_main_load_route_uses_mock_imports_and_preserves_final_protocol(self):
        rpc=types.ModuleType('module.image.rpc');rpc.ensure_image_server_ready=lambda:True
        live=types.ModuleType('trace.live');live.LiveRunner=self.factory
        modules={'module':types.ModuleType('module'),'module.image':types.ModuleType('module.image'),
                 'module.image.rpc':rpc,'trace':types.ModuleType('trace'),'trace.live':live,
                 'worker_terminal':terminal}
        argv=['worker','--task','KekkaiUtilize','--config','tomoe1','--oas',str(self.base),
              '--events',str(self.args.events),'--stop',str(self.args.stop),'--max-actions','3']
        cwd=os.getcwd();oldpath=list(sys.path)
        try:
            with patch.dict(sys.modules,modules),patch.object(sys,'argv',argv):worker.main()
        finally:os.chdir(cwd);sys.path[:]=oldpath
        events=[json.loads(x) for x in self.args.events.read_text().splitlines()]
        final=[x for x in events if x.get('terminal') is True]
        self.assertEqual(len(final),1);self.assertEqual(final[0]['stats']['ku_foster_timer'],'00:13:41')
        self.assertEqual(final[0]['stats']['cleanup']['state'],'not_bound')

class ReaderTests(unittest.TestCase):
    def read(self,events,initial=None):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'events.jsonl';p.write_text(''.join(json.dumps(e)+'\n' for e in events))
            rec=types.SimpleNamespace(stats=dict(initial or {}),sink=lambda e:None)
            count=isolated.read_events(p,0,rec)
            return count,rec.stats
    def test_intermediate_done_does_not_replace_live_stats(self):
        count,stats=self.read([{'type':'done','terminal':False,'stats':{'reason':'hung'}}],{'running':True})
        self.assertEqual(count,1);self.assertEqual(stats,{'running':True})
    def test_old_done_remains_backwards_compatible(self):
        self.assertEqual(self.read([{'type':'done','stats':{'reason':'hung'}}])[1],{'reason':'hung'})
    def test_final_done_is_consumed(self):
        self.assertEqual(self.read([{'type':'done','terminal':True,'stats':{'reason':'hung'}}])[1],{'reason':'hung'})
    def test_event_time_not_replaced_with_read_time(self):
        stats=self.read([{'type':'action','page':'page_main','ts':12}])[1]
        self.assertEqual(stats['page_observed_at'],12)
        self.assertIn('not_terminal',stats['page_provenance'])
    def test_invalid_or_missing_event_time_is_unknown_not_now(self):
        for value in [None,True,'12',float('inf'),float('nan')]:
            with self.subTest(value=value):
                self.assertIsNone(self.read([{'type':'action','ts':value}])[1]['page_observed_at'])

if __name__=='__main__':unittest.main()
