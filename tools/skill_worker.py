"""Execute a saved teaching with frame receipts; no OAS task execution."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from standalone.adb import AdbClient
    from standalone.runner import DeviceLease,atomic_json
    import cv2
    import numpy as np
    ap=argparse.ArgumentParser();ap.add_argument('--skill',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();skill=json.loads(args.skill.read_text(encoding='utf-8'));out=args.output
    events=out/'events.jsonl';stop=out/'STOP';locks=ROOT/'data/standalone-locks'
    serial='127.0.0.1:16384';device_id=hashlib.sha256(serial.encode()).hexdigest()[:16]
    pending=locks/(device_id+'.skill-pending.json');stats={'actions':0,'skill_completed':False,'skill_id':skill['id']}
    def emit(ev):
        ev['ts']=time.time()
        with events.open('a',encoding='utf-8') as f:f.write(json.dumps(ev,ensure_ascii=False)+'\n')
    from server.operation_skills import navigation_only
    pure_navigation=navigation_only(skill)
    if not pure_navigation:raise ValueError('Only approved non-spending navigation skills are supported')
    def guard(verify_resume=False):
        if stop.exists():raise RuntimeError('user_stopped')
        for path in (locks/(device_id+'.pending.json'),pending):
            if path.exists() and json.loads(path.read_text(encoding='utf-8')).get('pending'):
                record=json.loads(path.read_text(encoding='utf-8'))['pending']
                if path!=pending and pure_navigation and record.get('decision',{}).get('action') in ('buy','level_up'):
                    stats['legacy_financial_pending_retained']=True
                    continue
                if verify_resume and path==pending and skill.get('receipt_resume'):continue
                raise RuntimeError('unresolved_device_input: 历史操作结果未知，未发送新输入')
    async def owner():
        import websockets
        async with websockets.connect('ws://127.0.0.1:22288/ws/tomoe1',open_timeout=3) as ws:
            state=json.loads(await asyncio.wait_for(ws.recv(),3))
            if state.get('state')!=0:raise RuntimeError('OAS tomoe1未确认空闲')
    try:
        with DeviceLease(locks/(device_id+'.lock')):
            guard(verify_resume=True)
            asyncio.run(owner())
            for name,digest in skill['knowledge']['sources'].items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise RuntimeError('knowledge_changed')
            from standalone.profiles import profile as _load_profile
            _p1 = _load_profile('tomoe1')
            adb=AdbClient(_p1['adb'],serial,timeout=8,read_only=False)
            templates={}
            for name,spec in skill['knowledge']['assets'].items():
                templates[name]=[cv2.imdecode(np.frombuffer((Path(skill['oas'])/file).read_bytes(),np.uint8),1) for file in spec.get('alternatives',[spec['file']])]
            def capture():
                if stop.exists():raise RuntimeError('user_stopped')
                f=adb.capture()
                if f.image.shape!=(720,1280,3):raise RuntimeError('unsupported_resolution')
                name=hashlib.sha256(f.frame_id.encode()).hexdigest()+'.png'
                (out/name).write_bytes(cv2.imencode('.png',f.image)[1].tobytes())
                return f,name
            def match(f,name):
                x,y,w,h=skill['knowledge']['assets'][name]['roi_back'];tpl=templates[name][0]
                score=np.maximum.reduce([cv2.matchTemplate(f.image[y:y+h,x:x+w],item,cv2.TM_CCOEFF_NORMED) for item in templates[name]])
                _,value,_,pos=cv2.minMaxLoc(score)
                if value<.95:return None
                px,py=pos;th,tw=tpl.shape[:2]
                score[max(0,py-th):py+th,max(0,px-tw):px+tw]=-1
                if score.size and score.max()>=.90:return None
                return x+px+tw//2,y+py+th//2
            def page(f):
                main=bool(match(f,'I_MAIN_GOTO_TOWN') and match(f,'I_MAIN_GOTO_EXPLORATION'))
                explore=bool(match(f,'I_CHECK_EXPLORATION') and match(f,'I_UI_BACK_YELLOW'))
                return 'page_main' if main and not explore else 'page_exploration' if explore and not main else None
            start_index=0
            resume=skill.get('receipt_resume')
            if resume:
                # Verify the exact old transaction and fresh destination before acknowledging it.
                if not pending.exists() or hashlib.sha256(pending.read_bytes()).hexdigest()!=resume['journal_sha256']:
                    raise RuntimeError('receipt_journal_changed')
                journal=json.loads(pending.read_text(encoding='utf-8'));transaction=journal.get('pending')
                if transaction!=resume['transaction']:raise RuntimeError('receipt_transaction_changed')
                index=transaction['step'];step=skill['steps'][index]
                if transaction['skill']!=skill['id'] or transaction['expected']!=step['after']:
                    raise RuntimeError('receipt_target_mismatch')
                receipts=[];deadline=time.monotonic()+20
                while time.monotonic()<deadline:
                    f,name=capture()
                    if page(f)==step['after']:receipts.append(name)
                    else:receipts=[]
                    if len(receipts)==2:break
                    time.sleep(.3)
                if len(receipts)!=2:raise RuntimeError('receipt_reconciliation_not_confirmed')
                asyncio.run(owner())
                if hashlib.sha256(pending.read_bytes()).hexdigest()!=resume['journal_sha256']:raise RuntimeError('receipt_journal_changed')
                atomic_json(pending,{'pending':None,'receipt':{**transaction,'frames':receipts,'reconciled_from':resume['failed_run']}})
                emit({'type':'skill_step_verified','step':index,'source_frame':transaction['source'],'receipt_frames':receipts,'reconciled_from':resume['failed_run']})
                stats.update(previous_actions=resume['previous_actions'],resumed_from=resume['failed_run'])
                start_index=index+1
            for index,step in enumerate(skill['steps']):
                if index<start_index:continue
                guard();asyncio.run(owner())
                first,_=capture();fresh,source=capture()
                if first.frame_id==fresh.frame_id or page(first)!=step['source'] or page(fresh)!=step['source']:raise RuntimeError('source_page_not_verified')
                point=match(fresh,step['asset'])
                if point is None:raise RuntimeError('target_missing_or_ambiguous')
                guard()
                if time.monotonic()-fresh.captured_at>3:raise RuntimeError('stale_source')
                transaction={'skill':skill['id'],'step':index,'source':source,'expected':step['after'],'point':point}
                atomic_json(pending,{'pending':transaction})
                if stop.exists():
                    atomic_json(pending,{'pending':None,'cancelled_before_input':transaction});raise RuntimeError('user_stopped')
                stats['actions']+=1
                adb.tap(*point)
                receipts=[];deadline=time.monotonic()+16
                while time.monotonic()<deadline:
                    time.sleep(.3);f,name=capture()
                    if f.captured_at<=fresh.capture_completed:raise RuntimeError('receipt_not_fresh')
                    if page(f)==step['after']:receipts.append(name)
                    else:receipts=[]
                    if len(receipts)>=2:break
                if len(receipts)<2:raise RuntimeError('receipt_unknown')
                atomic_json(pending,{'pending':None,'receipt':{**transaction,'frames':receipts}})
                emit({'type':'skill_step_verified','step':index,'source_frame':source,'receipt_frames':receipts})
            stats.update(skill_completed=True,reason='skill_verified')
    except Exception as exc:
        stats.update(error=f'{type(exc).__name__}: {exc}',reason='skill_blocked')
    atomic_json(out/'result.json',stats);emit({'type':'done','stats':stats})


if __name__=='__main__':main()
