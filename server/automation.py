"""Persistent task workflows and local schedules; no free-text click replay."""
import json
import re
import threading
import uuid
from datetime import datetime,timedelta,timezone
from pathlib import Path

TZ=timezone(timedelta(hours=8))
class Automation:
    def __init__(self,manager,rows,oas,path):
        self.manager,self.rows,self.oas=manager,rows,oas
        self.path=Path(path);self.lock=threading.RLock()
        self.data=json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'workflows':[],'schedules':[]}
        for job in self.data['schedules']:
            if job['status']=='dispatching':job['status']='dispatch_unknown'
        self.closed=threading.Event()
    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(self.path)
    def learn(self,text):
        with self.lock:
            hits=sorted([(m.start(),-len(r['name']),r['task'],r['name']) for r in self.rows() for m in re.finditer(re.escape(r['name']),text)])
            steps=[];end=-1;remaining=text
            for pos,negative,task,name in hits:
                if pos<end:continue
                steps.append(task);end=pos-negative;remaining=remaining.replace(name,'')
            remaining=re.sub(r'记住|以后|下次|首先|然后|最后|先|再|请|执行|完成|做完|按这个流程|流程|保存|任务|每天|按|来|做|的|[\s，。,:：;；！!]','',remaining)
            supported=bool(steps) and not remaining
            flow={'id':uuid.uuid4().hex[:8],'name':text[:32],'instruction':text,'steps':steps,
                  'status':'executable_tasks' if supported else 'guidance_only','created':datetime.now(TZ).isoformat()}
            self.data['workflows'].append(flow);self.save()
            try:
                from .play_progress_io import note_learn
                note_learn(kind='workflow', item_id=flow['id'], status=flow['status'],
                           detail=flow.get('instruction','') + ' | steps=' + ','.join(flow.get('steps') or []))
            except Exception:
                pass
            return flow
    def schedule(self,body):
        with self.lock:
            tasks={r['task'] for r in self.rows()}
            steps=[body['task']] if body.get('task') in tasks else None
            if body.get('workflow'):
                flow=next((f for f in self.data['workflows'] if f['id']==body['workflow']),None)
                if not flow or flow['status']!='executable_tasks':raise ValueError('流程含未支持步骤，不能自动执行')
                steps=flow['steps']
            if not steps:raise ValueError('请选择有效任务或可执行流程')
            when=datetime.fromisoformat(body['at'])
            if when.tzinfo is None:raise ValueError('时间需要时区')
            when=when.astimezone(TZ)
            if when<=datetime.now(TZ):raise ValueError('请选择未来时间')
            repeat=body.get('repeat','once')
            if repeat not in ('once','daily'):raise ValueError('重复方式仅支持once/daily')
            limit=body.get('max_actions',20)
            if type(limit) is not int or not 1<=limit<=100:raise ValueError('动作上限1至100')
            job={'id':uuid.uuid4().hex[:8],'steps':steps,'index':0,'at':when.isoformat(),
                 'repeat':repeat,'max_actions':limit,'status':'scheduled','run_id':None}
            self.data['schedules'].append(job);self.save();return job
    def tick(self,now=None):
        # Persisted schedules are not an authorization to execute after restart.
        # This stage supports explicit goal checkpoints only, not timed dispatch.
        return
        now=now or datetime.now(TZ)
        with self.lock:
            for job in self.data['schedules']:
                if job['status']=='running':
                    rec=self.manager.get(job['run_id'])
                    if rec is None:job['status']='dispatch_unknown';self.save();continue
                    if rec['status'] in ('running','stopping'):continue
                    job['last_result']=rec
                    if len(job['steps'])>job['index']+1:
                        if (rec.get('stats') or {}).get('task_completed') is not True:
                            job['status']='needs_verification';self.save();continue
                        job['index']+=1;job['status']='scheduled'
                    elif job['repeat']=='daily' and rec['status'] not in ('error','blocked'):
                        nxt=datetime.fromisoformat(job['at'])+timedelta(days=1)
                        while nxt<=now:nxt+=timedelta(days=1)
                        job.update(at=nxt.isoformat(),status='scheduled',index=0,run_id=None)
                    else:job['status']='run_ended' if rec['status'] not in ('error','blocked') else rec['status']
                    self.save()
                if job['status']!='scheduled' or datetime.fromisoformat(job['at'])>now:continue
                if any(r['status'] in ('running','stopping') for r in self.manager.list()):continue
                job['status']='dispatching';self.save()
                try:
                    rec=self.manager.start(job['steps'][job['index']],'model','tomoe1',self.oas,
                        allow_experimental=True,max_actions=job['max_actions'])
                    job.update(status='running',run_id=rec['id'])
                except Exception as exc:job.update(status='error',error=f'{type(exc).__name__}: {exc}')
                self.save()
    def start(self):
        def loop():
            while not self.closed.wait(2):
                try:self.tick()
                except Exception as exc:
                    with self.lock:self.data['scheduler_error']=f'{type(exc).__name__}: {exc}';self.save()
        threading.Thread(target=loop,daemon=True).start()

def attach_routes(app,manager,rows,oas,path):
    from fastapi import HTTPException
    service=Automation(manager,rows,oas,path)
    @app.get('/tomoe-ai/automation')
    def read():
        with service.lock:return {**json.loads(json.dumps(service.data)), 'execution_enabled':False, 'note':'定时实机派发暂停；已保存计划不代表当前授权'}
    @app.post('/tomoe-ai/workflows')
    def learn(body:dict):
        text=body.get('instruction','')
        if not isinstance(text,str) or not text.strip():raise HTTPException(400,'请输入流程说明')
        return service.learn(text[:8000])
    @app.post('/tomoe-ai/schedules')
    def schedule(body:dict):
        try:return service.schedule(body)
        except (ValueError,KeyError) as exc:raise HTTPException(400,str(exc))
    @app.post('/tomoe-ai/schedules/{job_id}/pause')
    def pause(job_id:str):
        with service.lock:
            job=next((j for j in service.data['schedules'] if j['id']==job_id),None)
            if not job:raise HTTPException(404,'任务不存在')
            if job['status']=='running':raise HTTPException(409,'请先停止正在执行的任务')
            job['status']='paused';service.save();return job
    @app.on_event('startup')
    def start():service.start()
    @app.on_event('shutdown')
    def close():service.closed.set()
    return service
