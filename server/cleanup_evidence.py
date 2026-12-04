"""Read-only integrity of cleanup-only proof; NEVER promotes game completion."""
import hashlib
import math
from pathlib import Path
import re

PAGES=frozenset((
 'page_main','page_guild','page_guild_realm','page_guild_realm_growth',
 'page_guild_realm_utilize','page_guild_card','page_guild_store','page_guild_wish',
 'page_friend_realm','page_friend_utilize','page_gr_ap_box','page_gr_exp_jug',
 'page_courtyard_affairs','page_daily','page_exploration','page_area_boss',
 'page_town','page_pet','page_shikigami_records','page_shikigami_collection',
 'page_shikigami_share','page_soul_zones','page_awake_zones','page_orochi',
 'page_goryou_realm','page_bondling_fairyland','page_delegation','page_demon_encounter',
 'page_rwt','page_owt','page_hunt','page_hunt_kirin','page_duel','page_draft_duel',
 'page_chess','page_entertainment','page_hyakkiyakou','page_realm_raid',
 'page_kekkai_toppa','page_hero_test','page_secret_zones','page_secret_chapter',
 'page_shirin','page_collective_missions','page_dokan','page_dokan_map',
 'page_abyss','page_abyss_map','page_banquet_shikigami','page_banquet_switch_shikigami',
 'page_touch_fish','page_summon','page_team','page_mall','page_mall_recommend',
 'page_friends','page_friends_luck','page_exp_entrance','page_exp_main','page_exp_exit',
 'page_relax','page_collection','page_onmyodo','page_travel',
))
ASSETS=frozenset((
 'I_UI_BACK_BLUE','UI_UI_BACK_BLUE','UI_BACK_BLUE','I_BACK_BLUE',
 'I_UI_BACK_YELLOW','UI_UI_BACK_YELLOW','I_DT_COURTYARD_BACK','I_GR_BACK_YELLOW',
 'GI_BACK_YELLOW_SEA','I_UI_BACK_RED','UI_UI_BACK_RED','I_UI_BACK_CIRCLE',
 'I_BACK_BROWN','I_TOWN_GOTO_MAIN','I_WT_TF_GOTO_MAIN','I_EXPLORATION_TO_MAIN',
 'I_CM_CLOSE','I_CLOSE_LUCK_RED','I_E_EXIT_CONFIRM','I_U_ENTER_REALM',
 'I_ABYSS_SHIKI','I_RYOU_DOKAN_SHIKIGAMI','I_BATTLE_BOSS_TO_RECORDS',
))
PROFILE_SERIALS={'tomoe1':'127.0.0.1:16384','tomoe2':'127.0.0.1:16448'}
def number(v):return type(v) in (int,float) and math.isfinite(v)


def _resolve_expected_serial(config: str, rec=None) -> str | None:
    clean = str(config or '').strip()
    if not clean:
        return None
    if isinstance(rec, dict):
        rs = str(rec.get('serial') or '').strip()
        if rs and rs.lower() != 'auto':
            return rs
    if clean in PROFILE_SERIALS:
        return PROFILE_SERIALS[clean]
    try:
        from standalone.profiles import resolve_serial
        s = resolve_serial(clean, allow_discovery=False)
        if s:
            return s
    except Exception:
        pass
    oas_cfg = Path(__file__).resolve().parents[1] / 'oas_embedded' / 'config' / f'{clean}.json'
    if oas_cfg.is_file():
        try:
            import json
            raw = json.loads(oas_cfg.read_text(encoding='utf-8-sig'))
            s = str((((raw or {}).get('script') or {}).get('device') or {}).get('serial') or '').strip()
            if s and s.lower() != 'auto':
                return s
        except Exception:
            pass
    return None


def verify_cleanup(rec,root,*,expected_id,expected_task,expected_config=None,historical=False):
    out={'verified':False,'historical':bool(historical),'can_advance':False,'task_completed':False,
         'scope':'automatic_cleanup_only','reason':'没有自动退出证明'}
    def fail(reason):return dict(out,reason=reason)
    if not isinstance(expected_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,120}',expected_id):return fail('运行id不合法')
    exp_cfg=str(expected_config or (rec.get('config') if isinstance(rec,dict) else '') or 'tomoe1').strip()
    exp_serial=_resolve_expected_serial(exp_cfg, rec)
    if not exp_serial or not isinstance(rec,dict) or rec.get('id')!=expected_id or rec.get('task')!=expected_task or rec.get('config')!=exp_cfg:return fail('回执身份不符')
    if rec.get('mode')!='model' or rec.get('status') not in ('finished','done','error','stopped','budget_exhausted','blocked','archived'):return fail('执行器或终态身份未确认')
    stats=rec.get('stats')
    if not isinstance(stats,dict):return fail('回执统计不合法')
    c=stats.get('cleanup')
    if not isinstance(c,dict):return fail('没有自动退出回执')
    out['reported_state']=c.get('state')
    if c.get('state')!='courtyard_observed' or c.get('certificate_type')!='cleanup_only' or c.get('certificate_issued') is not True:return fail('未确认回到庭院')
    if (c.get('run_id')!=expected_id or c.get('task')!=expected_task or c.get('config')!=exp_cfg or
        c.get('serial')!=exp_serial or c.get('at_courtyard') is not True or c.get('task_completed') is not False):return fail('清理回执身份/范围不符')
    start,finish=rec.get('started'),rec.get('finished');terminal,verified=c.get('terminal_at'),c.get('verified_at')
    if not all(number(x) for x in (start,finish,terminal,verified)) or not start<=terminal<=verified<=finish or verified-terminal>25:return fail('清理时序不合法')
    ack_ids=set()
    def ack_valid(ack,operation,at):
        if not isinstance(ack,dict) or not number(at):return False
        rid=ack.get('request_id');issued=ack.get('issued_at');expires=ack.get('expires_at')
        if (not isinstance(rid,str) or not re.fullmatch(r'[a-f0-9]{32}',rid) or rid in ack_ids or
            ack.get('operation')!=operation or ack.get('allowed') is not True or
            ack.get('run_id')!=expected_id or ack.get('task')!=expected_task or ack.get('config')!=exp_cfg or
            ack.get('serial')!=exp_serial or ack.get('source')!='run_manager_held_device_lease' or
            not number(issued) or not number(expires) or
            not terminal<=issued<=at<=expires or not 0<expires-issued<=.401):return False
        ack_ids.add(rid);return True
    observations=c.get('observations');actions=c.get('actions')
    if not isinstance(observations,list) or not 1<=len(observations)<=7 or not isinstance(actions,list) or len(actions)>6:return fail('清理预算或帧链不完整')
    base=Path(root).resolve();run=(base/expected_id).resolve();directory=(run/'cleanup').resolve()
    if run.parent!=base or directory.parent!=run:return fail('证据根越界')
    seen=set();previous=terminal
    for obs in observations:
        if not isinstance(obs,dict):return fail('清理帧不合法')
        fid=obs.get('frame_id');at=obs.get('observed_at');sha=obs.get('sha256');capture=obs.get('capture_started_at')
        if (not isinstance(fid,str) or not re.fullmatch(r'frame_\d{2}',fid) or fid in seen or
            obs.get('run_id')!=expected_id or obs.get('source')!='oas_screenshot_registered_page' or obs.get('page') not in PAGES or
            not number(at) or not previous<=at<=verified or not number(capture) or not previous<=capture<=at or
            not isinstance(sha,str) or not re.fullmatch(r'[a-f0-9]{64}',sha)):return fail('帧身份/时间/hash缺失')
        if not ack_valid(obs.get('lease_ack'),'observe',capture):return fail('截图缺少独立有效的observe授权')
        seen.add(fid);previous=at
        # Ignore receipt-provided absolute file names. Only canonical trusted root.
        path=(directory/(fid+'.png')).resolve()
        if path.parent!=directory:return fail('帧证据越界')
        try:
            if path.stat().st_size>8*1024*1024:return fail('帧证据过大')
            with path.open('rb') as stream:raw=stream.read(8*1024*1024+1)
            if len(raw)>8*1024*1024:return fail('帧证据过大')
        except OSError:return fail('帧证据不存在')
        if not raw.startswith(b'\x89PNG\r\n\x1a\n') or hashlib.sha256(raw).hexdigest()!=sha:return fail('帧证据hash不符')
    if verified-observations[-1]['observed_at']>3:return fail('最后庭院帧陈旧')
    if observations[-1].get('page')!='page_main':return fail('最后帧不是庭院')
    for i,action in enumerate(actions):
        if (not isinstance(action,dict) or action.get('registry_source')!='oas_page_transition' or
            action.get('asset') not in ASSETS or action.get('input_kind')!='existing_device_click_entry' or
            action.get('input_delivery')!='not_independently_proven' or not isinstance(action.get('registered_edge'),str) or
            not action['registered_edge'] or i>=len(observations)-1 or action.get('frame_id')!=observations[i]['frame_id'] or
            action.get('source')!=observations[i].get('page') or action.get('destination')!=observations[i+1].get('page') or
            not number(action.get('at')) or not number(action.get('input_at')) or
            not observations[i]['observed_at']<=action['input_at']<=action['at']<=observations[i+1]['observed_at']):return fail('动作与逐帧落地链不符')
        if not ack_valid(action.get('lease_ack'),'click',action['input_at']):return fail('实际点击缺少独立有效的click授权')
    if len(observations)!=len(actions)+1:return fail('动作/新帧数量不符')
    if not ack_valid(c.get('final_lease_ack'),'observe',verified):return fail('缺少独立有效的最终庭院确认')
    if rec.get('worker_alive') is not False:return fail('进程退出尚未确认；仅保留庭院观察')
    return dict(out,verified=True,reason='已核本次注册导航/逐次授权/逐帧庭院退出证据；不是日常完成证明',
                run_id=expected_id,last_frame=observations[-1]['frame_id'],verified_at=verified)
