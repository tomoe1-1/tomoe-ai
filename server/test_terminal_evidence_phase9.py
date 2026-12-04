"""Offline terminal protocol regressions; positive examples are MOCK only."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CODE=ROOT/'out' if (ROOT/'out/tools').is_dir() else ROOT
CONTEXT=HERE if (HERE/'test_completion_phase3.py').is_file() else ROOT/'regression'
sys.path.insert(0,str(CONTEXT))
from test_completion_phase3 import mock_receipt,NOW
pkg=types.ModuleType('phase9_evidence');pkg.__path__=[str(CODE/'server'),str(CONTEXT)]
sys.modules[pkg.__name__]=pkg
spec=importlib.util.spec_from_file_location('phase9_evidence.completion',CODE/'server/completion.py')
completion=importlib.util.module_from_spec(spec);sys.modules[spec.name]=completion;spec.loader.exec_module(completion)

class TerminalEvidenceTests(unittest.TestCase):
    def verify(self,r):return completion.verify_record(r,expected_id='mock-run-1',expected_task=r['task'],now=NOW)
    def test_intermediate_success_flag_is_not_worker_terminal(self):
        r=mock_receipt();r['events'][-1]['terminal']=False
        v=self.verify(r)
        self.assertFalse(v['can_advance']);self.assertIn('worker_terminal_missing',v['issues'])
    def test_later_intermediate_cannot_follow_final_as_completion(self):
        r=mock_receipt();r['events'][-1]['terminal']=True
        later=copy.deepcopy(r['events'][-1]);later['terminal']=False;r['events'].append(later)
        self.assertIn('worker_terminal_missing',self.verify(r)['issues'])
    def test_malformed_terminal_marker_not_silently_truthy(self):
        for value in [None,'true',1,0,{},[]]:
            with self.subTest(value=value):
                r=mock_receipt();r['events'][-1]['terminal']=value
                self.assertIn('invalid_terminal_marker',self.verify(r)['issues'])
    def test_explicit_final_does_not_waive_existing_completion_gate(self):
        r=mock_receipt(task='KekkaiUtilize',stats={'reason':'hung','ku_hung_via':'foster_timer_preexist',
            'ku_foster_timer':'00:13:41','ku_enter_not_landed':1,'task_completed':True})
        r['events'][-1]['terminal']=True
        self.assertFalse(self.verify(r)['can_advance'])
    def test_error_in_intermediate_not_erased_by_later_final(self):
        r=mock_receipt();inner=copy.deepcopy(r['events'][-1]);inner['terminal']=False
        inner['stats']['error']='MOCK failed';r['events'].insert(-1,inner)
        r['events'][-1]['terminal']=True
        self.assertIn('event_error',self.verify(r)['issues'])
    def test_archive_does_not_derive_finish_from_nonterminal_event(self):
        r=mock_receipt();r['events'][-1]['terminal']=False
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/'mock-run-1';d.mkdir()
            (d/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in r['events']))
            # read_archive is read-only, including for this deliberately incomplete MOCK.
            before=(d/'events.jsonl').read_bytes()
            rec=completion.read_archive(Path(tmp),'mock-run-1')
            self.assertIsNone(rec['finished'])
            self.assertEqual((d/'events.jsonl').read_bytes(),before)
    def test_legacy_unmarked_receipt_protocol_unchanged(self):
        r=mock_receipt()
        issues=self.verify(r)['issues']
        self.assertNotIn('worker_terminal_missing',issues);self.assertNotIn('invalid_terminal_marker',issues)

if __name__=='__main__':unittest.main()
