"""Actual sanitized app history, not screenshot text or a fabricated live run."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

current=module(HERE/'chat_content.py','unmarked_current')
FIXTURE=json.loads((HERE/'testdata/legacy_unmarked_fixture.json').read_text(encoding='utf-8-sig'))
RAW=FIXTURE['message']['text']

class ActualHistoryTests(unittest.TestCase):
    def test_exact_app_record_not_synthetic_tagged_mock(self):
        import hashlib
        self.assertEqual(len(RAW),1992)
        self.assertEqual(hashlib.sha256(RAW.encode()).hexdigest(),FIXTURE['raw_text_sha256'])
        self.assertEqual(FIXTURE['message']['source'],'model')
        self.assertEqual(FIXTURE['message']['final'],RAW)
        self.assertEqual(FIXTURE['message']['process'],'')
        self.assertEqual(FIXTURE['message']['has_final'],'true')
        self.assertIn('Now the user asks about local dialogue model',RAW)
        self.assertIn('Given constraints, I should not fabricate game results',RAW)
        self.assertIn('Better to answer directly:',RAW)
        self.assertNotIn('<think>',RAW)
    def test_v19_synthetic_final_flag_does_not_certify_old_record(self):
        record=copy.deepcopy(FIXTURE['message']);before=copy.deepcopy(record)
        result=current.normalize(record,historical=True)
        self.assertEqual(result['final'],'')
        self.assertFalse(result['has_final'])
        self.assertEqual(result['reply'],result['answer_excerpt'])
        self.assertEqual(result['excerpt_label'],current.APPROVED_EXCERPT_LABEL)
        self.assertEqual(result['original'],RAW)
        self.assertEqual(result['reasoning'],'')
        self.assertEqual(result['final_status'],'legacy_unconfirmed_process')
        self.assertEqual(record,before)
    def test_legacy_false_candidate_and_forwarded_history_are_not_trusted(self):
        record={**FIXTURE['message'],'final':'我是一个基于大型语言模型的对话助手。'}
        result=current.normalize_history_record(record,user_text='当地对话模型是什么')
        self.assertEqual(result['final'],'');self.assertEqual(result['original'],RAW)
        turns=current.history_turns([{'role':'user','text':'当地对话模型是什么'},record])
        self.assertEqual(turns,[{'role':'user','text':'当地对话模型是什么'}])

    def test_user_identified_choices_are_visible_excerpts_not_verified_final(self):
        result=current.normalize(FIXTURE['message'],historical=True)
        self.assertIn('NVIDIA',result['answer_excerpt'])
        self.assertIn('或',result['answer_excerpt'])
        self.assertIn('身份未核实',result['excerpt_label'])
        self.assertNotIn('我是一个',result['final'])
        self.assertIn('我是一个',result['original'])
    def test_same_unmarked_new_reply_not_promoted_to_final(self):
        result=current.normalize({'reply':RAW},user_text='当地对话模型是什么')
        self.assertFalse(result['has_final'])
        self.assertEqual(result['original'],RAW)
        self.assertEqual(result['reply'],current.UNCONFIRMED_NOTICE)
    def test_sse_unmarked_real_sample_stays_collapsed_raw(self):
        pieces=[RAW[:31],RAW[31:333],RAW[333:]]
        stream=''.join('data: '+json.dumps({'choices':[{'delta':{'content':p}}]})+'\n\n' for p in pieces)+'data: [DONE]\n\n'
        transport=current.parse_sse(stream)
        result=current.normalize(transport)
        result['stream_complete']=transport['stream_complete']
        self.assertEqual(result['final'],'')
        self.assertEqual(result['original'],RAW)
        self.assertTrue(result['stream_complete'])
    def test_structured_actual_process_is_not_called_a_final(self):
        result=current.normalize({'reasoning':RAW})
        self.assertEqual(result['final'],'');self.assertEqual(result['reasoning'],RAW)
    def test_chinese_and_necessary_mixed_identifiers_preserved(self):
        for answer in ('我是本地对话助手。','使用 RTX 4090，执行 `python -m unittest`。','GPT-4','git status','```sh\nflutter test\n```'):
            with self.subTest(answer=answer):
                result=current.normalize({'reply':answer})
                self.assertEqual(result['final'],answer)
                self.assertEqual(result['original'],'')
    def test_ordinary_english_is_not_mislabeled_reasoning(self):
        answer='This is a normal final response with no self-directed planning.'
        result=current.normalize({'reply':answer})
        self.assertEqual(result['final_status'],'non_chinese_original')
        self.assertEqual(result['reasoning'],'')
        self.assertEqual(result['original'],answer)
        self.assertIn('简体中文',result['reply'])
    def test_quoted_text_and_code_not_process(self):
        for answer in ('引用原文：\n'+RAW,'> '+RAW.replace('\n','\n> '),'```text\n'+RAW+'\n```','"Hello world."','正常引用：“English quotation.”，说明如上。'):
            with self.subTest(answer=answer[:25]):
                result=current.normalize({'reply':answer})
                self.assertEqual(result['final'],answer)
                self.assertEqual(result['reasoning'],'')
    def test_explicit_quote_request_and_runtime_are_not_quarantined(self):
        self.assertEqual(current.normalize({'reply':RAW},user_text='请原样引用这段原文')['final'],RAW)
        self.assertEqual(current.normalize({'reply':RAW},source='runtime')['final'],RAW)
    def test_one_planning_phrase_does_not_mean_process(self):
        text='The user asked for documentation. This is a normal explanation, not private deliberation.'
        result=current.normalize({'reply':text})
        self.assertNotIn('process',result['final_status'])
    def test_negative_quote_request_does_not_exempt_process(self):
        self.assertFalse(current.normalize({'reply':RAW},user_text='不要引用过程，只给中文结果')['has_final'])

    def test_repeated_normalization_preserves_raw_notice(self):
        result=current.normalize({'reply':RAW})
        repeated=current.normalize(result)
        self.assertEqual(repeated['original'],RAW)
        self.assertEqual(repeated['reply'],result['reply'])
        self.assertEqual(repeated['final'],'')


class AnswerExcerptTests(unittest.TestCase):
    def test_actual_pair_verbatim_and_no_question_or_english_process_in_display(self):
        p=current.normalize_history_record(FIXTURE['message'],user_text='当地对话模型是什么')
        expected='“我是由 NVIDIA 的研究人员训练的语言模型。”\n或\n“我是一个基于大型语言模型的对话助手。”'
        self.assertEqual(p['answer_excerpt'],expected)
        self.assertEqual(p['reply'],expected);self.assertEqual(p['original'],RAW)
        self.assertNotIn('Better to answer',p['reply']);self.assertNotIn('当地对话模型是什么',p['reply'])
        self.assertEqual(p['final'],'');self.assertFalse(p['has_final'])
    def test_only_approved_carrier_not_arbitrary_planning_quotes(self):
        p=current.normalize({'reply':RAW.replace('Now the user','Yet the user',1)},historical=True)
        self.assertEqual(p['answer_excerpt'],'')
    def test_quoted_question_not_mined(self):
        for value in ['The user is asking "本地对话模型是什么". I should think carefully.',
                      '最终回答：\n“本地对话模型是什么？”',
                      '最终回答：\n“本地对话模型是什么”']:
            with self.subTest(value=value):
                self.assertEqual(current.normalize({'reply':value},historical=True,user_text='本地对话模型是什么')['answer_excerpt'],'')
    def test_explicit_answer_section_separates_short_process(self):
        raw='I need to consider the context first.\n\n最终回答：\n我是本地对话助手，型号为 Qwen3.5-32B。'
        p=current.normalize({'reply':raw})
        self.assertEqual(p['answer_excerpt'],'我是本地对话助手，型号为 Qwen3.5-32B。')
        self.assertEqual(p['original'],raw);self.assertEqual(p['reply'],p['answer_excerpt']);self.assertFalse(p['has_final'])
    def test_explicit_heading_in_code_or_quote_is_not_an_answer_boundary(self):
        for text in ['```text\n最终回答：\n这里是一个示例。\n```','> 最终回答：\n> 这里是引用。','“最终回答：这里是引用。”']:
            self.assertEqual(current.normalize({'reply':text})['answer_excerpt'],'')
    def test_multiple_answer_sections_remain_uncertain(self):
        p=current.normalize({'analysis':'最终回答：甲。\n\n最终回答：乙。'})
        self.assertEqual(p['answer_excerpt'],'');self.assertFalse(p['has_final'])
    def test_structured_final_wins_over_process_and_old_original(self):
        p=current.normalize({'final':'这是服务返回的中文回答。','analysis':RAW,'original':RAW,'content_version':2})
        self.assertEqual(p['final'],'这是服务返回的中文回答。');self.assertEqual(p['answer_excerpt'],'')
    def test_process_section_can_be_visible_without_becoming_provider_final(self):
        p=current.normalize({'analysis':'Returned process.\n\n最终答复：\n已经整理好，可查看清单。'})
        self.assertEqual(p['reply'],'已经整理好，可查看清单。');self.assertFalse(p['has_final'])
        self.assertIn('Returned process',p['reasoning'])
    def test_excerpt_is_never_forwarded_as_certified_assistant_history(self):
        m={**current.normalize({'reply':'analysis text\n\n最终回答：\n这是摘录。'}),'role':'assistant'}
        self.assertEqual(current.history_turns([m]),[])
    def test_code_and_identifiers_remain_visible(self):
        for text in ['Qwen3.5-32B','GeForce RTX 4090','Windows SDK','```python\nprint("hello")\n```','普通引用：“Hello world.”，这是一条正常回答。']:
            with self.subTest(text=text):self.assertEqual(current.normalize({'reply':text})['final'],text)
    def test_explicit_section_keeps_chinese_plus_code_and_normal_quote(self):
        text='Thinking about formatting.\n\n最终回答：\n运行下面的代码，引用“Hello world.”：\n```python\nprint("hello")\n```'
        p=current.normalize({'reply':text})
        self.assertIn('print("hello")',p['answer_excerpt']);self.assertNotIn('Thinking about',p['reply'])

if __name__=='__main__':unittest.main(verbosity=2)
