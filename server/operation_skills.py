"""Persisted, taught navigation skills. No execution of generated code."""
import ast
import copy
import hashlib
import json
import re
import threading
import time
import uuid
from pathlib import Path

EDGES = {
 'page_main->page_exploration': ('GameUi', 'I_MAIN_GOTO_EXPLORATION'),
 'page_exploration->page_main': ('GlobalGame', 'I_UI_BACK_YELLOW'),
}


def catalog(oas):
    oas=Path(oas)
    graph=oas/'tasks/GameUi/default_pages.py'
    if not graph.is_file():
        # Zero-source compiled build: load verified edges & RuleImage specs from pre-baked OAS bundle.
        try:
            from .oas_knowledge import load_page_graph, parse_task_assets
        except ImportError:
            from oas_knowledge import load_page_graph, parse_task_assets
        pg=load_page_graph(str(oas))
        found={}
        for src,edge_list in (pg or {}).items():
            for e in edge_list or ():
                key=f"{src}->{e.get('dst')}"
                if key in EDGES and (e.get('owner'),e.get('asset'))==(EDGES[key][0]+'Assets',EDGES[key][1]):
                    found[key]=EDGES[key]
        if set(found)!=set(EDGES):raise ValueError('OAS导航关系已改变，请重新审核')
        specs={};sources={}
        bundle_path=Path(__file__).resolve().parents[1]/'models'/'oas_knowledge_bundle.json'
        if bundle_path.is_file():
            sources[str(bundle_path)]=hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        for module in ('GameUi','GlobalGame'):
            parsed=parse_task_assets(str(oas),module)
            for aid in ('I_MAIN_GOTO_EXPLORATION','I_CHECK_EXPLORATION','I_MAIN_GOTO_TOWN','I_UI_BACK_YELLOW'):
                meta=parsed.get(aid)
                if not meta or not meta.get('file'):continue
                image=(oas/meta['file']).resolve()
                if not image.is_relative_to(oas.resolve()):raise ValueError('素材越界')
                sources[str(image)]=hashlib.sha256(image.read_bytes()).hexdigest()
                specs[aid]={
                    'roi_front':tuple(meta['roi_front']) if isinstance(meta.get('roi_front'),list) else meta.get('roi_front'),
                    'roi_back':tuple(meta['roi_back']) if isinstance(meta.get('roi_back'),list) else meta.get('roi_back'),
                    'threshold':meta.get('threshold',0.8),
                    'method':'Template matching',
                    'file':meta['file'],
                }
        if len(specs)!=4:raise ValueError('缺少已审核导航素材')
        return {'edges':{key:{'source':key.split('->')[0],'after':key.split('->')[1],'asset':value[1]} for key,value in found.items()},'assets':specs,'sources':sources}
    tree=ast.parse(graph.read_text(encoding='utf-8'))
    found={}
    for n in ast.walk(tree):
        if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Attribute) or n.func.attr!='connect':continue
        if not isinstance(n.func.value,ast.Name) or len(n.args)<2:continue
        dst,action=n.args[:2]
        if not isinstance(dst,ast.Name) or not isinstance(action,ast.Attribute) or not isinstance(action.value,ast.Name):continue
        key=n.func.value.id+'->'+dst.id
        if key in EDGES and (action.value.id,action.attr)==(EDGES[key][0]+'Assets',EDGES[key][1]):found[key]=EDGES[key]
    if set(found)!=set(EDGES):raise ValueError('OAS导航关系已改变，请重新审核')
    specs={};sources={str(graph):hashlib.sha256(graph.read_bytes()).hexdigest()}
    for module in ('GameUi','GlobalGame'):
        p=oas/f'tasks/{module}/assets.py';sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        for n in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
            if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='RuleImage':
                for target in n.targets:
                    if isinstance(target,ast.Name) and target.id in ('I_MAIN_GOTO_EXPLORATION','I_CHECK_EXPLORATION','I_MAIN_GOTO_TOWN','I_UI_BACK_YELLOW'):
                        fields={k.arg:ast.literal_eval(k.value) for k in n.value.keywords}
                        image=(oas/fields['file']).resolve()
                        if not image.is_relative_to(oas.resolve()):raise ValueError('素材越界')
                        sources[str(image)]=hashlib.sha256(image.read_bytes()).hexdigest()
                        specs[target.id]=fields
    if len(specs)!=4:raise ValueError('缺少已审核导航素材')
    return {'edges':{key:{'source':key.split('->')[0],'after':key.split('->')[1],'asset':value[1]} for key,value in found.items()},'assets':specs,'sources':sources}


def compile_instruction(text, knowledge):
    if not isinstance(text,str) or not 1<=len(text)<=2000:raise ValueError('教学文字长度1至2000')
    # Narrow, explainable first vocabulary: unknown words never become clicks.
    normalized=re.sub(r'主界面|主页面','庭院',text)
    normalized=re.sub(r'返回|回到|回','返回',normalized)
    normalized=re.sub(r'记住|以后|下次|请|从|开始|点击|点|进入|前往|然后|再|最后|先|页面|页|按钮|按这个流程|操作|流程|[\s，。,:：;；！!→-]','',normalized)
    forms={'庭院探索返回庭院':['page_main','page_exploration','page_main'],
           '庭院探索':['page_main','page_exploration'],
           '探索返回庭院':['page_exploration','page_main']}
    pages=forms.get(normalized)
    if not pages:raise ValueError('首版支持：从庭院点击探索，再返回庭院。其他操作尚未编译，未保存为可执行技能。')
    return [copy.deepcopy(knowledge['edges'][a+'->'+b]) for a,b in zip(pages,pages[1:])]

def navigation_only(skill):
    steps=skill.get('steps',[])
    if not isinstance(steps,list) or not 1<=len(steps)<=2:return False
    for step in steps:
        if not isinstance(step,dict):return False
        key=f"{step.get('source')}->{step.get('after')}"
        if key not in EDGES or step.get('asset')!=EDGES[key][1]:return False
    return all(a['after']==b['source'] for a,b in zip(steps,steps[1:]))


class Skills:
    def __init__(self,path,oas,manager):
        self.path,self.oas,self.manager=Path(path),Path(oas),manager
        self.lock=threading.RLock()
        self.data=json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'skills':[]}
    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(self.path)
    def teach(self,text,goal=None):
        calibrate=isinstance(text,str) and text.startswith('用当前画面学习探索按钮，')
        original=text
        if calibrate:text=text[len('用当前画面学习探索按钮，'):]
        knowledge=catalog(self.oas);steps=compile_instruction(text,knowledge)
        if goal=='navigation' and len(steps)==1 and steps[0]['source']=='page_main' and steps[0]['after']=='page_exploration':
            steps.append(copy.deepcopy(knowledge['edges']['page_exploration->page_main']))
        if calibrate:
            from standalone.adb import AdbClient
            from standalone.profiles import profile as _load_profile
            import cv2
            import numpy as np
            _p2 = _load_profile('tomoe2')
            adb=AdbClient(_p2['adb'],_p2['serial'],read_only=True)
            first=adb.capture();fresh=adb.capture()
            if first.frame_id==fresh.frame_id or fresh.captured_at<=first.captured_at or time.monotonic()-fresh.captured_at>3:raise ValueError('教学截图不是有效新帧')
            if fresh.image.shape!=(720,1280,3):raise ValueError('教学样本分辨率不支持')
            spec=knowledge['assets']['I_MAIN_GOTO_EXPLORATION']
            tpl=cv2.imdecode(np.frombuffer((self.oas/spec['file']).read_bytes(),np.uint8),1)
            x,y,w,h=spec['roi_back'];th,tw=tpl.shape[:2]
            positions=[]
            for frame in (first,fresh):
                town=knowledge['assets']['I_MAIN_GOTO_TOWN'];tx,ty,twidth,theight=town['roi_back']
                town_tpl=cv2.imdecode(np.frombuffer((self.oas/town['file']).read_bytes(),np.uint8),1)
                if cv2.minMaxLoc(cv2.matchTemplate(frame.image[ty:ty+theight,tx:tx+twidth],town_tpl,cv2.TM_CCOEFF_NORMED))[1]<.95:
                    raise ValueError('教学前未确认庭院第二锚点')
                scores=cv2.matchTemplate(frame.image[y:y+h,x:x+w],tpl,cv2.TM_CCOEFF_NORMED)
                _,score,_,point=cv2.minMaxLoc(scores)
                if score<max(.80,spec['threshold']):raise ValueError('探索按钮候选不足，不能生成教学样本')
                px,py=point;scores[max(0,py-th):py+th,max(0,px-tw):px+tw]=-1
                if scores.max()>=.80:raise ValueError('探索按钮候选不唯一')
                positions.append((x+px,y+py))
            if abs(positions[0][0]-positions[1][0])+abs(positions[0][1]-positions[1][1])>5:raise ValueError('教学目标移动，请重试观察')
            px,py=positions[-1]
            examples=self.path.parent/'operation-examples';examples.mkdir(parents=True,exist_ok=True)
            sample=examples/(uuid.uuid4().hex+'.png')
            sample.write_bytes(cv2.imencode('.png',fresh.image[py:py+th,px:px+tw])[1].tobytes())
            source=sample.with_name(sample.stem+'-source.png')
            source.write_bytes(cv2.imencode('.png',fresh.image)[1].tobytes())
            knowledge['assets']['I_MAIN_GOTO_EXPLORATION']={**spec,'file':str(sample)}
            knowledge['sources'][str(sample)]=hashlib.sha256(sample.read_bytes()).hexdigest()
            variants=[str(sample)]
            for index in range(32):
                time.sleep(.12)
                frame=adb.capture()
                town=knowledge['assets']['I_MAIN_GOTO_TOWN'];tx,ty,twidth,theight=town['roi_back']
                if cv2.minMaxLoc(cv2.matchTemplate(frame.image[ty:ty+theight,tx:tx+twidth],town_tpl,cv2.TM_CCOEFF_NORMED))[1]<.95:continue
                arr=cv2.matchTemplate(frame.image[y:y+h,x:x+w],tpl,cv2.TM_CCOEFF_NORMED)
                _,value,_,point=cv2.minMaxLoc(arr);cx,cy=point
                if value<max(.80,spec['threshold']):continue
                arr[max(0,cy-th):cy+th,max(0,cx-tw):cx+tw]=-1
                if arr.max()>=.80 or abs(x+cx-px)+abs(y+cy-py)>8:continue
                variant=sample.with_name(sample.stem+'-'+str(index)+'.png')
                variant.write_bytes(cv2.imencode('.png',frame.image[y+cy:y+cy+th,x+cx:x+cx+tw])[1].tobytes())
                variants.append(str(variant));knowledge['sources'][str(variant)]=hashlib.sha256(variant.read_bytes()).hexdigest()
            if len(variants)<12:raise ValueError('动态按钮有效样本不足，未保存可执行教学')
            knowledge['assets']['I_MAIN_GOTO_EXPLORATION']['alternatives']=variants
            knowledge['teaching_evidence']={'instruction':original,'serial':'127.0.0.1:16448','frame':fresh.frame_id,'source_image':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'roi':[px,py,tw,th],'kind':'user_requested_template_example'}
        with self.lock:
            skill={'id':uuid.uuid4().hex[:12],'instruction':original,'version':1,'steps':steps,
                   'knowledge':knowledge,'status':'draft','successes':0,'created':time.time(),
                   'learning_kind':'taught_navigation_memory'}
            self.data['skills'].append(skill);self.save()
            try:
                from .play_progress_io import note_learn
                note_learn(kind='skill', item_id=skill['id'], status=skill['status'],
                           detail=str(skill.get('instruction',''))[:200])
            except Exception:
                pass
            return copy.deepcopy(skill)
    def list(self):
        with self.lock:return copy.deepcopy(self.data['skills'])
    def run(self,skill_id):
        with self.lock:
            skill=next((s for s in self.data['skills'] if s['id']==skill_id),None)
            if not skill:raise ValueError('技能不存在')
            for name,digest in skill['knowledge']['sources'].items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
                    skill['status']='needs_review';self.save();raise ValueError('OAS知识已更新，请重新教学')
            snapshot=copy.deepcopy(skill)
        return self.manager.start_skill(snapshot,self.oas,self.finish)
    def resume(self,skill_id,failed_run):
        if not re.fullmatch(r'[a-f0-9]{8}',failed_run):raise ValueError('无效运行标识')
        with self.lock:
            skill=next((x for x in self.data['skills'] if x['id']==skill_id),None)
            if not skill or not navigation_only(skill):raise ValueError('只核实已批准的非消费导航')
            root=Path(__file__).resolve().parents[1]
            previous=root/'data/skill-runs'/failed_run
            result=json.loads((previous/'result.json').read_text(encoding='utf-8'))
            if result.get('skill_id')!=skill_id or result.get('skill_completed') is not False or 'receipt_unknown' not in result.get('error',''):
                raise ValueError('旧运行不是可核实的未确认导航')
            key=hashlib.sha256(b'127.0.0.1:16448').hexdigest()[:16]
            path=root/'data/standalone-locks'/(key+'.skill-pending.json')
            journal=json.loads(path.read_text(encoding='utf-8'));transaction=journal.get('pending')
            if not transaction or transaction.get('skill')!=skill_id:raise ValueError('旧事务不匹配')
            index=transaction.get('step')
            if type(index) is not int or not 0<=index<len(skill['steps']):raise ValueError('旧步骤不匹配')
            if result.get('actions')!=index+1:raise ValueError('旧输入次数与步骤不匹配')
            source=transaction.get('source','')
            if not re.fullmatch(r'[a-f0-9]{64}\.png',source) or not (previous/source).is_file():raise ValueError('缺少该运行的原始源帧')
            if transaction.get('expected')!=skill['steps'][index]['after']:raise ValueError('旧目标不匹配')
            if index:
                prior=[json.loads(line) for line in (previous/'events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
                for earlier in range(index):
                    proof=next((ev for ev in prior if ev.get('type')=='skill_step_verified' and ev.get('step')==earlier),None)
                    frames=proof.get('receipt_frames',[]) if proof else []
                    if len(frames)!=2 or frames[0]==frames[1] or not all(re.fullmatch(r'[a-f0-9]{64}\.png',name) and (previous/name).is_file() for name in frames):
                        raise ValueError('缺少此前步骤的真实回执')
            snapshot=copy.deepcopy(skill)
            snapshot['receipt_resume']={'failed_run':failed_run,'transaction':transaction,'journal_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'previous_actions':result['actions']}
        return self.manager.start_skill(snapshot,self.oas,self.finish)

    def finish(self,skill_id,rec):
        with self.lock:
            skill=next(s for s in self.data['skills'] if s['id']==skill_id)
            skill['last_run']=rec.to_dict()
            if rec.stats.get('skill_completed') is True:
                skill['successes']+=1
                skill['status']='verified' if skill['successes']>=2 else 'trial_passed'
            else:skill['status']='needs_review'
            self.save()
            try:
                from .play_progress_io import note_learn
                note_learn(kind='skill_run', item_id=skill_id, status=skill['status'],
                           detail='successes=%s' % skill.get('successes'))
            except Exception:
                pass


def attach_routes(app,manager,oas,path):
    from fastapi import HTTPException
    service=Skills(path,oas,manager)
    @app.get('/tomoe-ai/skills')
    def read():return {'skills':service.list()}
    @app.post('/tomoe-ai/skills')
    def teach(body:dict):
        try:return service.teach(body.get('instruction'))
        except (ValueError,OSError) as exc:raise HTTPException(400,str(exc))
    @app.post('/tomoe-ai/skills/{skill_id}/run')
    def run(skill_id:str):
        from .runs import BusyError
        try:return service.run(skill_id)
        except BusyError as exc:raise HTTPException(409,str(exc))
        except (ValueError,OSError) as exc:raise HTTPException(400,str(exc))
    return service
