"""Offline tests for natural Chinese task intents, exclusions, and OAS+LLM teacher policy."""
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = 'grounded_intent_tests'
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(HERE)]
sys.modules[PACKAGE] = pkg


def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + '.' + name, HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mission = load('mission')
chat = load('grounded_chat')

ROWS = lambda: [
    {'task': 'AreaBoss', 'name': '地域鬼王', 'verdict': 'READY'},
    {'task': 'KekkaiUtilize', 'name': '结界蹭卡', 'verdict': 'READY'},
    {'task': 'RyouToppa', 'name': '寮突', 'verdict': 'PARTIAL'},
    {'task': 'DemonEncounter', 'name': '逢魔之时', 'verdict': 'READY'},
    {'task': 'DailyTrifles', 'name': '每日琐事', 'verdict': 'NO_DATA'},
    {'task': 'Exploration', 'name': '探索', 'verdict': 'THIN'},
    {'task': 'SixRealms', 'name': '六道之门', 'verdict': 'NO_DATA'},
    {'task': 'GuildActivityMonitor', 'name': '寮活动监控', 'verdict': 'NO_DATA'},
    {'task': 'MetaDemon', 'name': '超鬼王', 'verdict': 'NO_DATA'},
]


class DummyManager:
    def __init__(self):
        self.calls = []

    def list(self):
        return []

    def get(self, rid):
        return None

    def start(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError('Chat must never dispatch device input directly')

    def stop(self, *args, **kwargs):
        return False


class GroundedTaskIntentTests(unittest.TestCase):
    def _make_service(self, d, relay=None):
        m = DummyManager()
        s = chat.GroundedChat(m, ROWS, 'fake', Path(d) / 'chat.json', relay=relay or (lambda p: {'reply': '这是中文答复。'}))
        s.mission = mission.Missions(m, ROWS, 'fake', Path(d) / 'goal.json')
        return s, m

    def test_run_all_tasks_includes_regular_and_skips_policy_exclusions(self):
        with tempfile.TemporaryDirectory() as d:
            s, m = self._make_service(d)
            res = s.reply('将所有阴阳师任务都跑一次')
            self.assertEqual(res['kind'], 'goal_prepared')
            self.assertEqual(m.calls, [])
            goal = s.mission.snapshot()
            self.assertEqual(goal['state'], 'paused')
            self.assertEqual(
                set(goal['steps']),
                {'DailyTrifles', 'KekkaiUtilize', 'AreaBoss', 'DemonEncounter', 'RyouToppa', 'Exploration'},
            )
            self.assertNotIn('SixRealms', goal['steps'])
            self.assertNotIn('GuildActivityMonitor', goal['steps'])
            self.assertNotIn('MetaDemon', goal['steps'])
            self.assertIn('OAS+大模型带教', res['reply'])
            self.assertIn('前往任务中心确认执行', res['reply'])

    def test_user_exclusion_sentence_runs_all_other_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            s, m = self._make_service(d)
            res = s.reply('限时活动的任务不跑，六道之门，寮活动监控任务不跑，其他的都可以跑')
            self.assertEqual(res['kind'], 'goal_prepared')
            self.assertEqual(res['goal']['state'], 'paused')
            self.assertNotIn('SixRealms', res['goal']['steps'])
            self.assertNotIn('GuildActivityMonitor', res['goal']['steps'])
            self.assertIn('DailyTrifles', res['goal']['steps'])
            self.assertIn('DemonEncounter', res['goal']['steps'])
            self.assertEqual(m.calls, [])

    def test_natural_chinese_single_and_multi_task_commands(self):
        with tempfile.TemporaryDirectory() as d:
            s, m = self._make_service(d)
            res1 = s.reply('帮我去完成地域鬼王')
            self.assertEqual(res1['kind'], 'goal_prepared')
            self.assertEqual(res1['goal']['steps'], ['AreaBoss'])
            self.assertEqual(res1['goal']['state'], 'paused')

            res2 = s.reply('把地鬼和结界蹭卡跑一次')
            self.assertEqual(res2['kind'], 'goal_prepared')
            self.assertEqual(res2['goal']['steps'], ['AreaBoss', 'KekkaiUtilize'])
            self.assertEqual(m.calls, [])

    def test_blocked_excluded_task_explains_reason_and_lists_supported(self):
        with tempfile.TemporaryDirectory() as d:
            s, m = self._make_service(d)
            for txt in ('去跑一次六道之门', '开始寮活动监控', '去打超鬼王'):
                res = s.reply(txt)
                self.assertEqual(res['kind'], 'goal_prepared')
                self.assertEqual(res['goal']['state'], 'blocked')
                self.assertIn('按策略排除', res['reply'])
                self.assertEqual(m.calls, [])

    def test_question_about_all_tasks_lists_tasks_without_preparing(self):
        with tempfile.TemporaryDirectory() as d:
            s, m = self._make_service(d)
            res = s.reply('现在支持哪些任务？')
            self.assertEqual(res['kind'], 'tasks')
            self.assertIsNone(s.mission.snapshot())
            self.assertIn('当前可确认派发', res['reply'])
            self.assertIn('地域鬼王', res['reply'])

    def test_now_run_exploration_is_paused_not_hijacked_as_page_correction(self):
        with tempfile.TemporaryDirectory() as d:
            s, _ = self._make_service(d)
            res = s.reply('现在去跑探索')
            self.assertEqual(res['kind'], 'goal_prepared')
            self.assertEqual(res['goal']['steps'], ['Exploration'])
            self.assertEqual(res['goal']['state'], 'paused')

    def test_compact_llm_payload_passes_real_user_message_without_bloated_skills(self):
        calls = []

        class BigSkills:
            def list(self):
                return [{'id': f's{i}', 'blob': 'x' * 5000} for i in range(10)]

        def relay(payload):
            calls.append(payload)
            return {'reply': '你好，我可以帮你查看任务状态并准备可执行目标。'}

        with tempfile.TemporaryDirectory() as d:
            s, _ = self._make_service(d, relay=relay)
            s.skills = BigSkills()
            res = s.reply('你好，简单介绍一下你自己')
            self.assertEqual(res['kind'], 'model')
            self.assertEqual(len(calls), 1)
            payload = calls[0]
            self.assertFalse(payload['execute_commands'])
            self.assertEqual(payload['max_tokens'], 1024)
            sys_msg = payload['messages'][0]['content']
            user_parts = payload['messages'][1]['content']
            self.assertLess(len(sys_msg), 5000)
            self.assertNotIn('x' * 500, sys_msg)
            self.assertNotIn('current_user_message', sys_msg)
            self.assertEqual(user_parts[-1]['text'], '你好，简单介绍一下你自己')


if __name__ == '__main__':
    unittest.main(verbosity=2)
