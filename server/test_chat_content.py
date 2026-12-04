"""Offline only: normalize returned content, not hidden reasoning or live LLM calls."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

HERE=Path(__file__).resolve().parent
PACKAGE='chat_content_tests'
pkg=types.ModuleType(PACKAGE);pkg.__path__=[str(HERE)];sys.modules[PACKAGE]=pkg

def load(name):
    spec=importlib.util.spec_from_file_location(PACKAGE+'.'+name,HERE/(name+'.py'))
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod

content=load('chat_content');chat=load('grounded_chat')

class ContentTests(unittest.TestCase):
    def test_structured_final_wins_and_process_is_separate(self):
        p=content.normalize({'answer':'最终回答：使用 Flutter 3.47.5。','reasoning':'English returned process','reply':'legacy unused'})
        self.assertEqual(p['final'],'最终回答：使用 Flutter 3.47.5。')
        self.assertEqual(p['reasoning'],'English returned process')
    def test_empty_final_does_not_drop_answer_or_legacy_reply(self):
        self.assertEqual(content.normalize({'final':None,'answer':'真实回答 GPT-4'})['final'],'真实回答 GPT-4')
        self.assertEqual(content.normalize({'reply':'真实旧接口回答','message':'status metadata'})['final'],'真实旧接口回答')
    def test_choices_message_and_analysis_channel(self):
        p=content.normalize({'choices':[{'message':{'content':'你好','reasoning_content':'returned'}}]})
        self.assertEqual((p['final'],p['reasoning']),('你好','returned'))
        p=content.normalize({'output':[{'channel':'analysis','content':'process'},{'channel':'final','content':'答案'}]})
        self.assertEqual((p['final'],p['reasoning']),('答案','process'))
    def test_think_tags_and_unclosed_think(self):
        p=content.normalize({'reply':'<think>English process</think>中文回答，run pytest。'})
        self.assertEqual(p['final'],'中文回答，run pytest。')
        self.assertEqual(p['reasoning'],'English process')
        p=content.normalize({'reply':'<think>only returned process'})
        self.assertFalse(p['has_final']);self.assertEqual(p['final'],'')
        self.assertIn('未获得最终回答',p['reply'])
    def test_plain_mixed_and_english_are_not_filtered(self):
        for text in ('Hello world.', '模型 RTX 4090，运行 python -m unittest。', 'We need this literal command: git status'):
            p=content.normalize({'reply':text})
            self.assertEqual(p['final'] or p['original'],text)
            self.assertEqual(p['reasoning'],'')
    def test_only_process_never_becomes_a_final(self):
        for value in ({'reasoning':'only process'},{'analysis':'only process'},
                      {'final':'','reasoning':'only process','reply':'compatibility placeholder'}):
            p=content.normalize(value);self.assertFalse(p['has_final']);self.assertEqual(p['final'],'')
    def test_code_fences_and_inline_tags_are_preserved(self):
        for text in ('使用 `<think>` 标签。','```xml\n<think>literal</think>\n```'):
            p=content.normalize({'reply':text});self.assertEqual(p['final'],text);self.assertEqual(p['reasoning'],'')
    def test_streamed_deltas_and_partial_tags(self):
        events=[{'choices':[{'delta':{'reasoning_content':'English process'}}]},
                {'choices':[{'delta':{'content':'<thi'}}]},
                {'choices':[{'delta':{'content':'nk>tagged process</think>最终'}}]},
                {'choices':[{'delta':{'content':'回答 GPT-4'}}]}]
        body=''.join('data: '+json.dumps(e,ensure_ascii=False)+'\n\n' for e in events)+'data: [DONE]\n\n'
        p=content.parse_sse(body)
        self.assertEqual(p['final'],'最终回答 GPT-4');self.assertIn('English process',p['reasoning']);self.assertIn('tagged process',p['reasoning'])
        self.assertTrue(p['stream_complete'])
    def test_stream_only_process_has_no_fake_final(self):
        body='data: {"type":"response.reasoning_text.delta","delta":"returned process"}\n\ndata: [DONE]\n\n'
        p=content.parse_sse(body);self.assertEqual(p['final'],'');self.assertFalse(p['has_final'])
    def test_stream_final_snapshot_does_not_duplicate_deltas(self):
        events=[{'choices':[{'delta':{'content':'答'}}]}, {'choices':[{'message':{'content':'答案'}}]}]
        p=content.parse_sse(''.join('data: '+json.dumps(e,ensure_ascii=False)+'\n\n' for e in events))
        self.assertEqual(p['final'],'答案')

class RelayTests(unittest.TestCase):
    class Manager:
        def list(self):return []
        def get(self,rid):return None
        def start(self,*a,**k):raise AssertionError('No execution')
        def stop(self,*a,**k):raise AssertionError('No execution')
    def test_chinese_final_policy_and_one_call_only(self):
        calls=[]
        def relay(payload):
            calls.append(payload)
            return {'answer':'使用 Python 3.13。','analysis':'English returned process'}
        with tempfile.TemporaryDirectory() as d:
            s=chat.GroundedChat(self.Manager(),lambda:[],'mock',Path(d)/'state.json',relay=relay)
            p=s.reply('你好')
        self.assertEqual(len(calls),1);self.assertFalse(calls[0]['execute_commands'])
        self.assertIn('简体中文',calls[0]['messages'][0]['content'])
        self.assertEqual(p['final'],'使用 Python 3.13。');self.assertEqual(p['reasoning'],'English returned process')
    def test_actual_unmarked_provider_reply_and_legacy_context_are_safe(self):
        record=json.loads((HERE/'testdata/legacy_unmarked_fixture.json').read_text(encoding='utf-8-sig'))['message']
        calls=[]
        def relay(payload):
            calls.append(payload);return {'reply':record['text']}
        with tempfile.TemporaryDirectory() as d:
            s=chat.GroundedChat(self.Manager(),lambda:[],'mock',Path(d)/'state.json',relay=relay)
            p=s.reply('当地对话模型是什么',history=[{'role':'user','text':'当地对话模型是什么'},record])
        self.assertEqual(len(calls),1)
        self.assertNotIn('Better to answer directly:',calls[0]['messages'][0]['content'])
        self.assertEqual(p['original'],record['text'])
        self.assertFalse(p['has_final']);self.assertEqual(p['final'],'')
        self.assertIn('未获得可确认的中文最终回答',p['reply'])

    def test_operation_claim_in_excerpt_still_hits_existing_grounding_guard(self):
        raw='Process returned.\n\n最终回答：\n任务已完成。'
        with tempfile.TemporaryDirectory() as d:
            s=chat.GroundedChat(self.Manager(),lambda:[],'mock',Path(d)/'state.json',relay=lambda payload:{'reply':raw})
            p=s.reply('请给中文结果')
        self.assertEqual(p['kind'],'grounding_guard');self.assertIn('缺少运行证据',p['reply'])
        self.assertIn(raw,p['reasoning'])

    def test_only_process_reply_kept_but_not_promoted(self):
        with tempfile.TemporaryDirectory() as d:
            s=chat.GroundedChat(self.Manager(),lambda:[],'mock',Path(d)/'state.json',relay=lambda p:{'reasoning':'returned only'})
            p=s.reply('你好')
        self.assertFalse(p['has_final']);self.assertEqual(p['final'],'');self.assertEqual(p['reasoning'],'returned only')
        self.assertIn('未获得最终回答',p['reply'])

if __name__=='__main__':unittest.main(verbosity=2)
