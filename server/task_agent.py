"""Conversation owns goals, attempts, help, taught recovery and reuse."""
import copy
import hashlib
import json
import re
import threading
import time
import uuid
from pathlib import Path

ACTIVE=('running','stopping')
WAITING=('needs_teaching','needs_environment','needs_verification')


class TaskAgent:
    def __init__(self,path,manager,skills,rows,oas,preflight=None):
        self.path,self.manager,self.skills,self.rows,self.oas=Path(path),manager,skills,rows,oas
        self.lock=threading.RLock();self.closed=threading.Event()
        self.preflight=preflight or self.check_pending
        self.default_preflight=preflight is None
        self.data=json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'session':None,'recoveries':{}}
        session=self.data.get('session')
        if session and session['status'] in ('attempting','dispatching','recovering','stopping'):
            session['status']='needs_verification'
            self.note('控制服务曾重启，上次尝试的结果尚未确认。没有自动重放操作。')
            self.save()
    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(self.path)
    @staticmethod
    def check_pending(navigation=False):
        key=hashlib.sha256(b'127.0.0.1:16448').hexdigest()[:16]
        locks_dir = Path(__file__).resolve().parents[1] / 'data' / 'standalone-locks'
        for suffix in ('.pending.json','.skill-pending.json'):
            path=locks_dir/(key+suffix)
            if path.exists() and json.loads(path.read_text(encoding='utf-8')).get('pending'):
                record=json.loads(path.read_text(encoding='utf-8'))['pending']
                if navigation and suffix=='.pending.json' and record.get('decision',{}).get('action') in ('buy','level_up'):continue
                raise RuntimeError('unresolved_device_input：tomoe1历史操作结果尚未对账，未发送新输入')
    def note(self,text):
        s=self.data['session'];s.setdefault('messages',[]).append({'id':uuid.uuid4().hex,'text':text,'at':time.time()})
        s['messages']=s['messages'][-50:]
    def snapshot(self):
        with self.lock:return copy.deepcopy(self.data.get('session'))
    def result(self):
        s=self.snapshot()
        return {'reply':s['messages'][-1]['text'],'source':'runtime','kind':'task_agent','agent_session':s}
    def dispatch(self,skill=None,resume_from=None):
        s=self.data['session'];s['status']='dispatching';s['run_id']=None;self.save()
        try:
            if resume_from and skill:
                pass  # The child must prove the exact pending destination before any new input.
            elif self.default_preflight:
                from .operation_skills import navigation_only
                self.check_pending(navigation=bool(skill and navigation_only(skill)))
            else:self.preflight()
            if skill:
                rec=self.skills.resume(skill['id'],resume_from) if resume_from else self.skills.run(skill['id']);s['phase']='recovery';s['skill_id']=skill['id']
            else:
                rec=self.manager.start(s['task'],'model','tomoe1',Path(self.oas),allow_experimental=True,max_actions=s['budget'])
                s['phase']='task';s['attempts']+=1
            s['run_id']=rec['id'];s['status']='recovering' if skill else 'attempting'
            s.setdefault('runs',[]).append(rec['id'])
            self.note(('正在按你教过的方法操作，随后继续原任务。' if skill else '正在尝试'+s['name']+'，会根据实际结果继续或说明具体卡点。')+' 记录 '+rec['id'])
        except Exception as exc:
            s['status']='needs_environment';self.note('暂时未能派发操作：'+str(exc)+'。原目标已保留。')
        self.save()
    def start(self,task,name,budget):
        with self.lock:
            current=self.data.get('session')
            if current and current['status'] in ('attempting','recovering','dispatching','stopping'):
                self.note('当前目标仍在执行，请先停止它或等待结果。');self.save();return self.result()
            self.data['session']={'id':uuid.uuid4().hex[:12],'task':task,'name':name,'budget':budget,'attempts':0,'messages':[],'status':'new','created':time.time()}
            remembered=self.data['recoveries'].get(task)
            skill=next((x for x in self.skills.list() if x['id']==remembered and x['status'] in ('verified','trial_passed')),None)
            self.dispatch(skill);return self.result()
    def start_navigation(self,budget,instruction=None,understanding=None):
        with self.lock:
            current=self.data.get('session')
            if current and current['status'] in ('attempting','recovering','dispatching','stopping'):
                self.note('已有目标在运行，请先等待或停止。');self.save();return self.result()
            task='NavigateRoundTrip'
            self.data['session']={'id':uuid.uuid4().hex[:12],'task':task,'name':'庭院探索往返','goal_kind':'navigation','budget':budget,'attempts':0,'messages':[],'status':'new','created':time.time()}
            self.data['session']['user_instruction']=instruction
            self.data['session']['understanding']=understanding
            remembered=self.data['recoveries'].get(task)
            skill=next((x for x in self.skills.list() if x['id']==remembered and x['status'] in ('trial_passed','verified')),None)
            if skill is None:skill=self.skills.teach('从庭院点击探索，再返回庭院')
            self.dispatch(skill);return self.result()

    def stop(self):
        with self.lock:
            s=self.data.get('session')
            if not s:return None
            if s.get('run_id'):
                rec=self.manager.get(s['run_id'])
                if rec and rec['status'] in ACTIVE:self.manager.stop(s['run_id']);s['status']='stopping'
                else:s['status']='stopped'
            else:s['status']='stopped'
            self.note('已停止继续推进原目标；已派发操作仍以回执为准。');self.save();return self.result()
    def tick(self):
        with self.lock:
            s=self.data.get('session')
            if not s or s['status'] not in ('attempting','recovering','stopping'):return
            rec=self.manager.get(s.get('run_id'))
            if rec and rec['status'] in ACTIVE:return
            if not rec:
                s['status']='needs_verification';self.note('运行记录缺失，不能判断上次输入结果，已停止推进。');self.save();return
            stats=rec.get('stats') or {};s['last_result']=rec
            if s['status']=='stopping' or rec['status']=='stopped':
                s['status']='stopped';self.note('原目标已暂停。');self.save();return
            if s['phase']=='recovery' and stats.get('skill_completed') is True and rec['status'] not in ('error','blocked'):
                if s.get('goal_kind')!='navigation':
                    self.data['recoveries'][s['task']]=s['skill_id']
                    self.note('教学操作已由截图核验，已关联到原任务，正在继续。')
                if s.get('goal_kind')=='navigation':
                    learned=next((x for x in self.skills.list() if x['id']==s['skill_id']),{})
                    sequence=[(x['source'],x['after']) for x in learned.get('steps',[])]
                    if sequence!=[('page_main','page_exploration'),('page_exploration','page_main')]:
                        s['status']='needs_verification';self.note('教学动作已执行，但原往返目标的完整回执尚未齐备，不宣称完成。');self.save();return
                    self.data['recoveries'][s['task']]=s['skill_id']
                    s['status']='completed';self.note('庭院探索往返已由两步截图回执确认，已记住这次教学。');self.save();return
                self.dispatch();return
            if s['phase']=='task' and stats.get('task_completed') is True and rec['status'] not in ('error','blocked'):
                cleanup = stats.get('cleanup') if isinstance(stats.get('cleanup'), dict) else {}
                at_courtyard = (
                    stats.get('courtyard_verified') is True
                    or stats.get('ab_courtyard_verified') is True
                    or (cleanup.get('state') == 'courtyard_observed' and cleanup.get('at_courtyard') is True)
                )
                if at_courtyard:
                    s['status']='completed';self.note(s['name']+'已确认回到游戏庭院并获得任务完成证据。');self.save();return
                s['status']='needs_verification';self.note(s['name']+'尚未确认回到游戏庭院（page_main），回到庭院后才算完成。');self.save();return
            error=str(stats.get('error','')).split('Traceback')[0][:500]
            if 'receipt_unknown' in error and s.get('goal_kind')=='navigation' and not s.get('reconciliation_attempted'):
                skill=next((x for x in self.skills.list() if x['id']==s.get('skill_id')),None)
                if skill:
                    s['reconciliation_attempted']=True
                    self.note('操作后回执超时，先用新截图核实已派发的那一步；确认前不重复点击。')
                    self.dispatch(skill,resume_from=rec['id']);return
            environmental=any(k in error for k in ('unresolved','receipt_unknown','连接','connection','timeout','knowledge_changed','OAS','ADB','not online'))
            if environmental:
                s['status']='needs_environment'
                self.note('当前卡在运行环境：'+error+'。任务目标保留；环境恢复后在这里说“继续”。不会把环境错误当成已学会或重放未知输入。')
            elif rec['status']=='budget_exhausted':
                s['status']='needs_verification';self.note('本次动作预算已用完，尚无任务完成证据。请检查画面；说“继续”可再进行一次有界尝试。')
            else:
                s['status']='needs_teaching'
                self.note('我卡在'+str(stats.get('page') or '尚未可靠识别的页面')+'，'+(error or '现有策略没有提供可确认的下一步或完成证据')+'。请直接告诉我下一步怎么走；能定位并核验的教学会自动执行，再继续'+s['name']+'。')
            self.save()
    def handle(self,text,budget):
        clean=text.strip().rstrip('。！!')
        if re.search(r'[?？吗]|能不能|是否|为什么',clean):return None
        if clean in ('完成庭院探索往返','去探索再返回庭院','从庭院点击探索再返回庭院'):
            return self.start_navigation(budget)
        from .semantic_navigation import eligible,understand
        if eligible(clean) and not clean.startswith('用当前画面学习探索按钮'):
            with self.lock:
                current=self.data.get('session')
                if current and current['status'] in ('attempting','recovering','dispatching','stopping'):
                    return self.result()
            try:proposal=understand(clean)
            except Exception as exc:
                return {'reply':'这句操作指导暂时没有被可靠理解：'+str(exc)+'。没有发送游戏输入。','source':'runtime','kind':'understanding_failed'}
            if proposal:
                with self.lock:
                    current=self.data.get('session')
                    if current and current['status'] in ('attempting','recovering','dispatching','stopping'):
                        return self.result()
                    if current and current['status']=='needs_environment':
                        self.note('已理解你的导航说明，但当前仍有运行环境或未知输入结果阻碍，未发送新操作。');self.save();return self.result()
                    if current and current['status']=='needs_verification':
                        self.note('已理解说明，但上次结果尚待核实，不用新教学覆盖未知操作。');self.save();return self.result()
                    if current and current['status']=='needs_teaching':
                        try:
                            skill=self.skills.teach('用当前画面学习探索按钮，从庭院点击探索，再返回庭院',goal=current.get('goal_kind'))
                            current['teaching_instruction']=clean;current['understanding']=proposal
                            self.dispatch(skill);return self.result()
                        except Exception as exc:
                            self.note('已理解指导，但当前画面尚不能生成可核验样例：'+str(exc));self.save();return self.result()
                return self.start_navigation(budget,instruction=clean,understanding=proposal)
        rows=self.rows()
        request=re.fullmatch(r'(?:请|帮我|现在|去|然后|让后)*(?:去完成|完成|开始|启动|运行|玩)(.+)',clean)
        if request:
            name=request.group(1).strip()
            row=next((r for r in rows if name in (r['task'],r['name'])),None)
            if row:return self.start(row['task'],row['name'],budget)
        with self.lock:
            s=self.data.get('session')
            if s and clean in ('状态','运行状态','任务状态','任务进度','进度'):
                result=self.result()
                result['reply']='当前目标：'+s['name']+'。'+result['reply']+' 原目标记录：'+str(s.get('run_id') or '尚未派发')
                return result
            if clean in ('停止','暂停','停止任务','暂停任务') and s:return self.stop()
            if not s:return None
            if clean in ('继续','继续任务','继续原任务'):
                if s['status'] in WAITING:
                    last=s.get('last_result') or {}
                    if s.get('goal_kind')=='navigation' and 'receipt_unknown' in (last.get('stats') or {}).get('error',''):
                        skill=next((x for x in self.skills.list() if x['id']==s.get('skill_id')),None)
                        if skill:
                            s['reconciliation_attempted']=True
                            self.dispatch(skill,resume_from=last['id']);return self.result()
                    if s['status']=='needs_verification' and s.get('run_id') and self.manager.get(s['run_id']) is None:
                        self.note('上次运行记录缺失，尚不能确认旧操作结果；不会因“继续”重复派发。');self.save();return self.result()
                    if s.get('goal_kind')=='navigation':
                        skill=next((x for x in self.skills.list() if x['id']==s.get('skill_id')),None)
                        if not skill:self.note('原导航技能缺失，未重新派发。');self.save();return self.result()
                        self.dispatch(skill)
                    else:self.dispatch()
                    return self.result()
                return None
            if s['status'] not in WAITING:return None
            # Status/questions/corrections remain observations, not implicit input.
            if not re.search(r'点|进入|前往|返回|回到|先|然后|教你|记住',clean):return None
            if s['status']=='needs_environment':
                self.note('你的说明已收到，但当前阻碍是运行环境或未知输入记录，不能用页面教学替代对账。原目标仍保留。');self.save();return self.result()
            try:
                instruction=re.sub(r'^(?:教你|记住|请|你要|应该)+','',clean)
                skill=self.skills.teach(instruction,goal='navigation') if s.get('goal_kind')=='navigation' else self.skills.teach(instruction)
                self.dispatch(skill)
                return self.result()
            except ValueError as exc:
                self.note('这条教学尚不能可靠定位和核验：'+str(exc)+' 原目标没有丢失，也没有自动点击。');self.save();return self.result()
    def run(self):
        while not self.closed.wait(.5):
            try:self.tick()
            except Exception as exc:
                with self.lock:
                    if self.data.get('session'):
                        self.data['session']['status']='needs_verification';self.note('代理内部错误，已停止推进：'+str(exc));self.save()


def attach_routes(app,manager,skills,rows,oas,path):
    agent=TaskAgent(path,manager,skills,rows,oas)
    @app.post('/tomoe-ai/agent/understand')
    def understand_only(body:dict):
        from fastapi import HTTPException
        from .semantic_navigation import understand
        try:
            proposal=understand(body.get('text'))
            return {'proposal':proposal,'executed':False}
        except Exception as exc:raise HTTPException(422,str(exc))
    @app.get('/tomoe-ai/agent')
    def state():return {'session':agent.snapshot()}
    @app.on_event('startup')
    def start():pass  # legacy session is read-only; mission controller owns explicit checkpoints
    @app.on_event('shutdown')
    def close():agent.closed.set()
    return agent
