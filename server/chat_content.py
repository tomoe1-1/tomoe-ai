"""Separate only final/process content actually returned by the local relay.
Never request hidden content, infer reasoning from English words, or translate.
"""
import json
import hashlib
import re

NO_FINAL = '未获得最终回答；可展开“查看过程”检查服务已返回的内容。'
PROCESS_KEYS = ('reasoning', 'reasoning_content', 'analysis', 'thinking', 'process')
PROCESS_TYPES = {'reasoning', 'analysis', 'thinking', 'reasoning_text', 'thinking_delta',
                 'response.reasoning_text.delta', 'response.reasoning_summary_text.delta'}
TOKENS = re.compile(r'```[\s\S]*?(?:```|$)|`[^`\n]*`|</?(?:think|analysis|reasoning)\s*>', re.I)


LEGACY_NOTICE = '此条旧回复未包含可确认的最终回答，可展开查看原文。'
UNCONFIRMED_NOTICE = '未获得可确认的中文最终回答；可展开查看服务返回的原文。'
NON_CHINESE_NOTICE = '模型未提供简体中文最终回答；原文已保留，可展开查看。'
CODE = re.compile(r'```[\s\S]*?(?:```|$)|`[^`\n]*`')
QUOTES = re.compile(r'"[^"\n]*"|“[^”]*”|「[^」]*」|『[^』]*』')
# Multiple independent self-directed planning signals are required. English
# itself, one keyword, model identity, or one quoted sentence is NOT evidence.
PLANNING = (
    re.compile(r'\b(?:the user|user)\s+(?:is asking|asks?|asked|wants?|requested|might be testing)\b', re.I),
    re.compile(r"\bI\s+(?:should|must|need to|shouldn['’]t|must not|can answer|can say)\b", re.I),
    re.compile(r'\b(?:given (?:the )?constraints|better to (?:answer|respond)|since the user|the system (?:prompt|instruction) says|should I (?:answer|respond))\b', re.I),
)


def _outside_literals(text):
    text = CODE.sub('', text)
    text = re.sub(r'(?m)^\s*>.*$', '', text)
    return QUOTES.sub('', text)


def _quoted_request(user_text):
    if re.search(r'(?:不要|别|无需|不用|不必).{0,12}(?:原样|引用|引文|原文)|\b(?:do not|don.t|never)\b.{0,24}\b(?:quote|verbatim)', user_text, re.I):
        return False
    return bool(re.search(r'原样|引用|引文|英文原文|原文示例|\b(?:quote|verbatim|literal excerpt)\b', user_text, re.I))


def _is_literal_or_identifier(text):
    plain = _outside_literals(text).strip()
    if not re.search(r'[A-Za-z\u4e00-\u9fff]', plain):
        return True
    if re.fullmatch(r'[A-Z][A-Z0-9_.+/-]{1,40}(?: +[A-Z0-9_.+/-]+){0,4}', plain):
        return True
    if re.fullmatch(r'[A-Za-z][A-Za-z0-9_.+/-]*[0-9][A-Za-z0-9_.+/-]*(?: +[A-Z0-9_.+/-]+){0,3}|[A-Z][a-z]+(?:[A-Z][a-z]+)? +[A-Z]{2,}(?: +[A-Z0-9_.+/-]+){0,3}', plain):
        return True
    return bool(re.fullmatch(r'(?:python(?:3)?|pip(?:3)?|flutter|dart|git|npm|node|powershell|cmd)(?: +[^\n]+)?', plain))


def inspect_final(answer, *, historical=False, user_text='', source='model'):
    # Runtime receipts are not model deliberation. Do not rewrite system state.
    if not answer or source == 'runtime':
        return None
    outside = _outside_literals(answer)
    quote_frame = bool(re.match(r'^[^\n]{0,60}(?:引用|引文|原文|quote|excerpt|example)[^\n]{0,20}[:：]\s*(?:\n|[\"“>])', answer, re.I))
    quote_context = _quoted_request(user_text) or quote_frame
    signature = (len(outside) >= 250 and len(re.findall(r'[A-Za-z]', outside)) >= 150 and
                 sum(bool(p.search(outside)) for p in PLANNING) >= 3 and not quote_context)
    if signature:
        return ('legacy_unconfirmed_process' if historical else 'unconfirmed_process',
                LEGACY_NOTICE if historical else UNCONFIRMED_NOTICE)
    # Language policy is separate from process classification: never label an
    # ordinary English quote/code sample as reasoning and never delete it.
    if (not re.search(r'[\u4e00-\u9fff]', outside) and re.search(r'[A-Za-z]', outside)
            and not _is_literal_or_identifier(answer) and not quote_context):
        return ('non_chinese_original',
                '此条旧回复为非中文原文，已默认收起；可展开查看原文。' if historical else NON_CHINESE_NOTICE)
    return None

def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ''.join(_text(v) for v in value)
    if isinstance(value, dict):
        for key in ('text', 'content', 'thinking', 'summary'):
            if key in value:
                return _text(value[key])
    return ''


def _raw(value):
    if isinstance(value, str):
        return value, ''
    if isinstance(value, list):
        pairs = [_raw(v) for v in value]
        return ''.join(p[0] for p in pairs), ''.join(p[1] for p in pairs)
    if not isinstance(value, dict):
        return '', ''
    if value.get('type') in PROCESS_TYPES or value.get('channel') in ('analysis', 'reasoning'):
        return '', _text(value.get('delta', value.get('text', value.get('thinking', value.get('content', value.get('summary', ''))))))
    process = []
    for key in PROCESS_KEYS:
        part = _text(value.get(key))
        if part and part not in process:
            process.append(part)
    extra = '\n'.join(process)
    explicit = [_raw(value[key]) for key in ('final', 'answer') if key in value]
    if explicit:
        answer = next((a for a, _ in explicit if a.strip()), '')
        return answer, '\n'.join(p for p in [extra] + [p for _, p in explicit] if p)
    if isinstance(value.get('choices'), list) and value['choices']:
        answer, nested = _raw(value['choices'][0])
        return answer, '\n'.join(p for p in (extra, nested) if p)
    for key in ('reply', 'message', 'delta', 'content', 'text', 'output'):
        if key in value:
            answer, nested = _raw(value[key])
            return answer, '\n'.join(p for p in (extra, nested) if p)
    return '', extra


def split_tags(text):
    final, process, stack = [], [], []
    offset = 0
    for match in TOKENS.finditer(text):
        (process if stack else final).append(text[offset:match.start()])
        token = match.group()
        if token.startswith('`'):
            (process if stack else final).append(token)
        elif token.startswith('</'):
            name = token[2:-1].strip().lower()
            if stack and stack[-1] == name:
                stack.pop()
            else:
                (process if stack else final).append(token)
        else:
            stack.append(token[1:-1].strip().lower())
        offset = match.end()
    (process if stack else final).append(text[offset:])
    return ''.join(final).strip(), ''.join(process).strip()


APPROVED_HISTORY_SHA256 = 'b045370acbf157016a391cd6b3564f8f5348857726918d62b83326678be55782'
APPROVED_EXCERPT_LABEL = '原文回答摘录（两种备选表述，身份未核实）'
SECTION_HEADING = re.compile(r'(?im)^[ \t]*(?:\#{1,6}[ \t]+)?(?:最终回答|最终答复|最终答案|final answer|final response)[ \t]*[:：][ \t]*')
APPROVED_TAIL = re.compile(r'Better to answer directly: "([^"\n]+)" Or "([^"\n]+)" Since the user asked in Chinese, respond in$')


def answer_excerpt(original, *, historical=False, user_text='', source='model'):
    """Display-only excerpts. Never certify provider final or feed model history."""
    if not original or source == 'runtime':
        return '', '', ''
    if historical and hashlib.sha256(original.encode('utf-8')).hexdigest() == APPROVED_HISTORY_SHA256:
        pair = APPROVED_TAIL.search(original)
        if pair:
            return ('“'+pair[1]+'”\n或\n“'+pair[2]+'”', APPROVED_EXCERPT_LABEL, 'user_identified_history')
    # Only an unambiguous, standalone answer heading outside code/quotes.
    # Do not mine arbitrary Chinese quoted questions or planning candidates.
    visible = CODE.sub(lambda m: ' '*len(m[0]), original)
    headings = list(SECTION_HEADING.finditer(visible))
    if len(headings) != 1:
        return '', '', ''
    body = original[headings[0].end():].lstrip('\r\n')
    body = re.split(r'\n[ \t]*\n|\n[ \t]*\#{1,6}[ \t]+|\n[ \t]*(?:分析|推理|过程|analysis|reasoning)[ \t]*[:：]', body, maxsplit=1, flags=re.I)[0].strip()
    unquoted = body.strip(' \t\r\n“”「」『』"')
    question = user_text.strip(' \t\r\n“”「」『』"')
    if (not re.search(r'[\u4e00-\u9fff]', body) or not unquoted or unquoted.endswith(('?', '？'))
            or (question and unquoted == question) or any(p.search(_outside_literals(body)) for p in PLANNING)):
        return '', '', ''
    # A separate English paragraph is not a Chinese answer section.
    for line in _outside_literals(body).splitlines():
        outside = _outside_literals(line)
        if re.search(r'[A-Za-z]', outside) and not re.search(r'[\u4e00-\u9fff]', outside) and not _is_literal_or_identifier(line):
            return '', '', ''
    return body, '原文回答摘录', 'explicit_answer_section'


def normalize(value, *, historical=False, user_text='', source='model', apply_policy=True):
    answer, process = _raw(value)
    answer, tagged = split_tags(answer)
    process = '\n'.join(p for p in (process.strip(), tagged) if p)
    original, notice, status = '', '', 'returned_final' if answer else 'missing_final'
    if isinstance(value, dict) and value.get('content_version') in (2, '2') and not answer:
        original = _text(value.get('original'))
        notice = _text(value.get('display_notice'))
        status = str(value.get('final_status') or status)
    uncertain = inspect_final(answer, historical=historical, user_text=user_text, source=source) if apply_policy else None
    if uncertain:
        status, notice = uncertain
        original, answer = answer, ''
    excerpt = label = excerpt_kind = ''
    if apply_policy and source != 'runtime':
        # A returned carrier may itself contain a clear answer section. Keep the
        # entire carrier collapsed, show only the verbatim excerpt, not a final.
        if answer:
            section, section_label, section_kind = answer_excerpt(answer, user_text=user_text, source=source)
            clean_structured = (isinstance(value, dict) and SECTION_HEADING.match(answer) is not None and
                                any(isinstance(value.get(k), str) and value[k].strip() == answer for k in ('final', 'answer')))
            visible_headings = SECTION_HEADING.search(CODE.sub(lambda m: ' '*len(m[0]), answer))
            if visible_headings and not clean_structured:
                original, answer = answer, ''
                status = 'answer_section_excerpt' if section_kind == 'explicit_answer_section' else 'unconfirmed_answer_section'
                notice = UNCONFIRMED_NOTICE
        if not answer:
            excerpt, label, excerpt_kind = answer_excerpt(original or process, historical=historical, user_text=user_text, source=source)
    return {'final': answer, 'reply': answer or excerpt or notice or NO_FINAL, 'reasoning': process,
            'original': original, 'display_notice': notice, 'final_status': status,
            'answer_excerpt': excerpt, 'excerpt_label': label, 'excerpt_kind': excerpt_kind,
            'content_version': 2, 'has_final': bool(answer)}


def normalize_history_record(saved, *, user_text=''):
    source = str(saved.get('source') or 'model')
    if saved.get('content_version') not in (2, '2') and isinstance(saved.get('text'), str):
        carrier = normalize({'final': saved['text'], 'process': saved.get('process')},
                            historical=True, user_text=user_text, source=source)
        if carrier['final_status'] == 'legacy_unconfirmed_process':
            return carrier
    value = {**saved, 'final': ''} if saved.get('has_final') in (False, 'false') else saved
    return normalize(value, historical=True, user_text=user_text, source=source)


def history_turns(messages):
    turns, last_user = [], ''
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get('role')
        if role == 'user':
            last_user = str(message.get('text') or '')
            turns.append({'role': role, 'text': last_user})
        elif role == 'assistant':
            content = normalize_history_record(message, user_text=last_user)
            if content['has_final']:
                turns.append({'role': role, 'text': content['final']})
    return turns


def parse_sse(text):
    """Buffer actual SSE deltas until the response ends; never paint raw deltas.
    A final message snapshot replaces accumulated deltas instead of duplicating it.
    """
    finals, processes, meta = [], [], {}
    data = []
    complete = False

    def consume():
        nonlocal complete, finals, processes
        if not data:
            return
        body = '\n'.join(data)
        data.clear()
        if body.strip() == '[DONE]':
            complete = True
            return
        event = json.loads(body)
        if not isinstance(event, dict):
            return
        for key in ('model', 'used_model', 'tried_models'):
            if key in event:
                meta[key] = event[key]
        choices = event.get('choices') or []
        if choices and choices[0].get('finish_reason') is not None:
            complete = True
        if event.get('type') in ('response.completed', 'message_stop'):
            complete = True
            if isinstance(event.get('response'), dict):
                answer, process = _raw(event['response'])
                if answer:
                    finals = [answer]
                if process:
                    processes = [process]
                return
        answer, process = _raw(event)
        is_snapshot = bool(choices and 'message' in choices[0])
        if is_snapshot:
            if answer:
                finals = [answer]
            if process:
                processes = [process]
        else:
            finals.append(answer)
            processes.append(process)

    for line in text.replace('\r\n', '\n').split('\n'):
        if not line:
            consume()
        elif line.startswith('data:'):
            data.append(line[5:].lstrip(' '))
    consume()
    out = normalize({'final': ''.join(finals), 'reasoning': ''.join(processes)}, apply_policy=False)
    out.update(meta, stream_complete=complete)
    return out
