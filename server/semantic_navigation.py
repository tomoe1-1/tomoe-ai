"""Local-model intent parsing. A proposal never grants execution permission."""
import json
import re
import urllib.request

PAGES=['page_main','page_exploration','page_main']


def eligible(text):
    if not isinstance(text,str) or not 1<=len(text)<=1000:return False
    if re.search(r'[?？吗]|是否|能不能|为什么|不要|别|禁止|不许|不能|不去|不点|不返回',text):return False
    if re.search(r'购买|升级|充值|抽卡|领奖|挑战|战斗|地域鬼王|副本|体力|执行代码|翻译|解释|举例|引用|假设|假如|如果|日志|如何|怎么|告诉我',text):return False
    if not re.match(r'^(?:请|帮我|去|打开|点|先|进入|把|探索|你先|用|教|记住|从庭院|从主界面)',text.strip()):return False
    return '探索' in text and bool(re.search(r'回|往返|退出.*探索',text))


def validate(reply):
    if not isinstance(reply,str) or len(reply)>3000:raise ValueError('模型理解结果格式无效')
    text=reply.strip()
    fenced=re.fullmatch(r'```(?:json)?\s*(\{.*\})\s*```',text,re.S)
    if fenced:text=fenced.group(1)
    try:data=json.loads(text)
    except (ValueError,TypeError) as exc:raise ValueError('模型没有返回可核对的操作意图') from exc
    if not isinstance(data,dict) or set(data)-{'intent','pages'}:raise ValueError('模型提议含未知字段')
    if data.get('intent')=='unsupported':raise ValueError('这句话未被可靠理解为已支持的庭院探索往返')
    if data.get('intent')!='navigation_roundtrip' or data.get('pages')!=PAGES:
        raise ValueError('模型提议超出已批准的两步导航范围')
    return {'intent':'navigation_roundtrip','pages':list(PAGES),'source':'local_model'}


def relay(payload):
    req=urllib.request.Request('http://127.0.0.1:22300/chat',data=json.dumps(payload,ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=45) as response:return json.load(response)['reply']


def understand(text,send=relay):
    if not eligible(text):return None
    instruction=('你是导航意图分类器，只输出JSON。可支持的唯一目标是从庭院进入探索，然后回到庭院。'
                 '把“主界面、主页、家”理解为庭院。“先点探索，再点左上角回来”也是同一目标。'
                 '若用户明确要求这一往返，输出 {"intent":"navigation_roundtrip","pages":["page_main","page_exploration","page_main"]}。'
                 '若是问题、否定、引用别人指令、不确定或其他目标，输出 {"intent":"unsupported"}。'
                 '不要解释，不要输出已经点击或已经完成，不要生成代码。')
    payload={'messages':[{'role':'system','content':instruction},{'role':'user','content':text}],
             'execute_commands':False,'purpose':'navigation_intent','max_tokens':96}
    return validate(send(payload))
