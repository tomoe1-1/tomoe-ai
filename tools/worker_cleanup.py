"""Bound OAS cleanup, after LiveRunner.run and before worker terminal done.
Uses the SAME task/device + real Page.transitions, appear and click only.
No goto_page/recovery, coordinates, key/back, CfC/model, OCR/vision or new worker.
"""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import uuid
import zlib

SERIAL='127.0.0.1:16384'
PROFILE_SERIALS={'tomoe1':'127.0.0.1:16384','tomoe2':'127.0.0.1:16448'}


def expected_serial(config, oas_root=None):
    clean = str(config or '').strip()
    if not clean:
        return None
    if clean in PROFILE_SERIALS:
        return PROFILE_SERIALS[clean]
    try:
        from standalone.profiles import resolve_serial
        s = resolve_serial(clean, allow_discovery=False)
        if s:
            return s
    except Exception:
        pass
    candidates = []
    if oas_root:
        candidates.append(Path(oas_root) / 'config' / f'{clean}.json')
    candidates.append(Path(__file__).resolve().parents[1] / 'oas_embedded' / 'config' / f'{clean}.json')
    for oas_cfg in candidates:
        if oas_cfg.is_file():
            try:
                raw = json.loads(oas_cfg.read_text(encoding='utf-8-sig'))
                s = str((((raw or {}).get('script') or {}).get('device') or {}).get('serial') or '').strip()
                if s and s.lower() != 'auto':
                    return s
            except Exception:
                continue
    return None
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
ASSETS=(
 'I_UI_BACK_BLUE','UI_UI_BACK_BLUE','UI_BACK_BLUE','I_BACK_BLUE',
 'I_UI_BACK_YELLOW','UI_UI_BACK_YELLOW','I_DT_COURTYARD_BACK','I_GR_BACK_YELLOW',
 'GI_BACK_YELLOW_SEA','I_UI_BACK_RED','UI_UI_BACK_RED','I_UI_BACK_CIRCLE',
 'I_BACK_BROWN','I_TOWN_GOTO_MAIN','I_WT_TF_GOTO_MAIN','I_EXPLORATION_TO_MAIN',
 'I_CM_CLOSE','I_CLOSE_LUCK_RED','I_E_EXIT_CONFIRM','I_U_ENTER_REALM',
 'I_ABYSS_SHIKI','I_RYOU_DOKAN_SHIKIGAMI','I_BATTLE_BOSS_TO_RECORDS',
)
TASKS=frozenset((
 'Orochi','Sougenbi','FallenSun','EternitySea','OtherWorldTwilight','DailyTrifles',
 'AreaBoss','GoldYoukai','ExperienceYoukai','Nian','TalismanPass','DemonEncounter',
 'Pets','SoulsTidy','Delegation','WantedQuests','Tako','BondlingFairyland',
 'EvoZone','GoryouRealm','Exploration','Hyakkiyakou','HeroTest','FindJade',
 'MemoryScrolls','KekkaiUtilize','KekkaiActivation','RealmRaid','RyouToppa','Dokan',
 'CollectiveMissions','Hunt','AbyssShadows','GuildBanquet','DemonRetreat','TrueOrochi',
 'WeeklyPurchase','Secret','WeeklyTrifles','MysteryShop','Duel','Chess','DraftDuel',
))

class CleanupStopped(RuntimeError):pass

def key(page):return getattr(page,'key',None) or getattr(page,'name',None)

def write_rgb_png(image,path):
    # Store the ACTUAL supplied device RGB uint8 buffer; never generate a scene.
    if str(getattr(image,'dtype',None))!='uint8':raise ValueError('unsupported_screenshot_dtype')
    shape=getattr(image,'shape',())
    if len(shape)!=3 or shape[2]!=3 or shape[0]<1 or shape[1]<1:raise ValueError('unsupported_screenshot_shape')
    h,w,_=shape;raw=image.tobytes()
    if len(raw)!=h*w*3:raise ValueError('invalid_screenshot_buffer')
    rows=b''.join(b'\0'+raw[y*w*3:(y+1)*w*3] for y in range(h))
    def chunk(t,data):return struct.pack('!I',len(data))+t+data+struct.pack('!I',zlib.crc32(t+data)&0xffffffff)
    data=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(rows))+chunk(b'IEND',b'')
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()

class WatcherAuthority:
    def __init__(self,args,stopped,*,clock=time.time,monotonic=time.monotonic):
        self.args,self.stopped,self.clock,self.monotonic=args,stopped,clock,monotonic
    def __call__(self,operation):
        if self.stopped():raise CleanupStopped('user_stop')
        token=getattr(self.args,'cleanup_token',None)
        if not token:raise CleanupStopped('authority_unavailable')
        exp_serial=expected_serial(self.args.config, oas_root=getattr(self.args, 'oas', None))
        if not exp_serial:raise CleanupStopped('unsupported_config')
        root=self.args.events.parent;rid=uuid.uuid4().hex
        req={'request_id':rid,'token':token,'run_id':root.name,'task':self.args.task,
             'config':self.args.config,'serial':exp_serial,'operation':operation,'requested_at':self.clock()}
        path=root/'cleanup_request.json';tmp=path.with_suffix('.tmp')
        payload=json.dumps(req)
        for _attempt in range(12):
            try:
                tmp.write_text(payload,encoding='utf-8');tmp.replace(path)
                break
            except PermissionError:
                if _attempt==11:raise
                time.sleep(.015)
        deadline=self.monotonic()+.8
        while self.monotonic()<deadline:
            if self.stopped():raise CleanupStopped('user_stop')
            try:ack=json.loads((root/'cleanup_ack.json').read_text(encoding='utf-8'))
            except (OSError,ValueError):ack={}
            if isinstance(ack,dict) and ack.get('request_id')==rid:
                now=self.clock();issued=ack.get('issued_at');expires=ack.get('expires_at')
                if (ack.get('run_id')!=root.name or ack.get('task')!=self.args.task or
                    ack.get('config')!=self.args.config or ack.get('serial')!=exp_serial or
                    ack.get('source')!='run_manager_held_device_lease' or ack.get('operation')!=operation or
                    type(issued) not in (int,float) or type(expires) not in (int,float) or
                    not math.isfinite(issued) or not math.isfinite(expires) or
                    not issued<=now<=expires or expires-issued>.401):
                    raise CleanupStopped('invalid_or_expired_authority')
                if ack.get('allowed') is not True:raise CleanupStopped(str(ack.get('reason') or 'authority_denied'))
                # Host GetLastInputInfo / whole-machine idle must not skip emulator cleanup.
                return ack
            time.sleep(.02)
        raise CleanupStopped('authority_timeout')

class BoundCleanup:
    def __init__(self,live,args,stopped,sink,*,image_type,courtyard_check,authority,
                 clock=time.time,monotonic=time.monotonic,save_frame=write_rgb_png):
        self.live,self.args,self.stopped,self.sink=live,args,stopped,sink
        self.task=live.runner;self.image_type=image_type;self.courtyard_check=courtyard_check
        self.authority,self.clock,self.monotonic,self.save_frame=authority,clock,monotonic,save_frame
        self.actions=[];self.observations=[];self.closed=False;self.active_input_epoch=None
        # Read-only capability probe on the SAME existing device. Never select
        # another device. Absence/mismatch is unsupported, not presumed 16384.
        self.observed_serial=getattr(getattr(self.task,'device',None),'serial',None)
    def guard(self,operation):
        if self.closed:raise CleanupStopped('cleanup_closed')
        if self.stopped():raise CleanupStopped('user_stop')
        if self.monotonic()>self.deadline:raise CleanupStopped('cleanup_deadline')
        ack=self.authority(operation)
        if self.stopped():raise CleanupStopped('user_stop')
        if self.monotonic()>self.deadline:raise CleanupStopped('cleanup_deadline')
        return ack
    def result(self,state,**extra):
        return {'state':state,'run_id':self.args.events.parent.name,'task':self.args.task,
                'config':self.args.config,'serial':expected_serial(self.args.config, oas_root=getattr(self.args, 'oas', None)) or SERIAL,'attempted':bool(self.observations),
                'actions':list(self.actions),'observations':list(self.observations),
                'at_courtyard':True if state=='courtyard_observed' else None,
                'certificate_issued':state=='courtyard_observed','certificate_type':'cleanup_only',
                'task_completed':False,**extra}
    def observe(self):
        ack=self.guard('observe')
        capture_started=self.clock()
        self.task.screenshot() # actual, current task device; no screenshot cache reuse
        page=self.task.get_current_page()
        observed=self.clock() # get_current_page may take its own stable second frame
        k=key(page)
        # These are EXISTING read-only template probes; no coordinate cancel helper.
        if k and k.startswith('page_battle'):raise CleanupStopped('battle_no_exit')
        for name in ('I_EXIT_ENSURE','I_EXIT_ENSURE_NEW','I_EXIT_DIALOG_NEW','I_FALSE',
                     'I_UI_CANCEL','UI_UI_CANCEL','I_E_EXIT_CANCEL','I_UI_CONFIRM','I_UI_CONFIRM_YES'):
            rule=self.live._resolve_rule(name)
            if isinstance(rule,self.image_type) and self.task.appear(rule):
                raise CleanupStopped('exit_or_battle_dialog_no_input')
        root=self.args.events.parent/'cleanup';root.mkdir(exist_ok=True)
        fid=f'frame_{len(self.observations)+1:02d}'
        path=root/(fid+'.png');digest=self.save_frame(self.task.device.image,path)
        obs={'run_id':self.args.events.parent.name,'frame_id':fid,'observed_at':observed,
             'page':k,'sha256':digest,'file':str(path),'lease_ack':ack,
             'capture_started_at':capture_started,
             'source':'oas_screenshot_registered_page'}
        self.observations.append(obs);self.sink({'type':'cleanup_observation',**obs,'ts':self.clock()})
        if not 0<=self.clock()-observed<=3:raise CleanupStopped('observation_expired')
        if k not in PAGES:raise CleanupStopped('unknown_or_unsupported_page')
        return page,obs
    def edges(self,page):
        out=[]
        for edge in getattr(page,'transitions',()):
            if key(getattr(edge,'source',None))!=key(page) or key(getattr(edge,'destination',None)) not in PAGES:continue
            if not isinstance(getattr(edge,'key',None),str) or not edge.key:continue
            action=getattr(edge,'action',None)
            if not isinstance(action,self.image_type):continue # no Conditional/Sequence/RuleClick/hooks
            for name in ASSETS:
                if self.live._resolve_rule(name) is action:
                    out.append((edge,name));break
        return out
    def next_edge(self,page):
        # Only paths actually registered on the current OAS objects, never invented pairs.
        queue=deque([(page,[])]);seen={key(page)}
        while queue:
            node,path=queue.popleft()
            if key(node)=='page_main':return path[0] if path else None
            if len(path)>=6-len(self.actions):continue
            for edge,name in self.edges(node):
                dst=key(edge.destination)
                if dst not in seen:seen.add(dst);queue.append((edge.destination,path+[(edge,name)]))
        raise CleanupStopped('registered_safe_route_missing')
    def bind_click(self,original,epoch,obs):
        # A separate call frame per navigation: loop closures must not rebind
        # old callbacks to a later action's epoch/frame/original device method.
        dispatch={'sent':False,'input_proof':None}
        def guarded_click(*a,**kw):
            if self.closed or self.active_input_epoch!=epoch:
                raise CleanupStopped('stale_input_epoch')
            if dispatch['sent']:raise CleanupStopped('no_repeat_without_fresh_frame')
            ack=self.guard('click');at=self.clock()
            if not ack['issued_at']<=at<=ack['expires_at']:
                raise CleanupStopped('input_authority_expired')
            if not 0<=self.clock()-obs['observed_at']<=3:raise CleanupStopped('observation_expired')
            dispatch['sent']=True
            dispatch['input_proof']={'input_at':at,'lease_ack':dict(ack),
                                     'input_kind':'existing_device_click_entry',
                                     'input_delivery':'not_independently_proven'}
            return original(*a,**kw)
        return guarded_click,dispatch
    def run(self,terminal_at):
        if self.closed:return self.result('already_closed')
        exp_serial=expected_serial(self.args.config, oas_root=getattr(self.args, 'oas', None))
        if not exp_serial or self.observed_serial!=exp_serial:
            self.closed=True
            return self.result('device_identity_unavailable_or_mismatch')
        self.deadline=self.monotonic()+20
        self.terminal_at=terminal_at
        expected=None
        try:
            while len(self.actions)<=6:
                page,obs=self.observe();k=key(page)
                if expected is not None and k!=expected:raise CleanupStopped('navigation_not_landed_no_retry')
                if k=='page_main':
                    if not self.courtyard_check(self.task):raise CleanupStopped('courtyard_not_confirmed')
                    ack=self.guard('observe') # stop/ownership/user still current after recognition
                    return self.result('courtyard_observed',terminal_at=terminal_at,verified_at=self.clock(),final_lease_ack=ack)
                if len(self.actions)>=6:raise CleanupStopped('cleanup_budget')
                edge,name=self.next_edge(page)
                if not self.task.appear(edge.action):raise CleanupStopped('registered_control_not_visible')
                self.guard('click')
                if not 0<=self.clock()-obs['observed_at']<=3:raise CleanupStopped('observation_expired')
                # Guard each existing device.click ENTRY. Its transport/internal retry
                # implementation is an SDK dependency, not separately proven here.
                device=self.task.device;original=device.click
                epoch=uuid.uuid4().hex;self.active_input_epoch=epoch
                guarded_click,dispatch=self.bind_click(original,epoch,obs)
                had_instance='click' in getattr(device,'__dict__',{})
                try:
                    device.click=guarded_click
                    self.task.click(edge.action)
                finally:
                    self.active_input_epoch=None
                    if had_instance:device.click=original
                    else:delattr(device,'click')
                if not dispatch['sent']:raise CleanupStopped('registered_click_not_dispatched')
                entry={'frame_id':obs['frame_id'],'source':k,'destination':key(edge.destination),
                       'asset':name,'registry_source':'oas_page_transition','registered_edge':getattr(edge,'key',None),'at':self.clock(),**dispatch['input_proof']}
                self.actions.append(entry);self.sink({'type':'cleanup_action',**entry,'ts':self.clock()})
                expected=key(edge.destination)
        except CleanupStopped as exc:return self.result(str(exc),terminal_at=terminal_at)
        except Exception as exc:return self.result('cleanup_error',error=f'{type(exc).__name__}: {exc}',terminal_at=terminal_at)
        finally:
            self.active_input_epoch=None
            self.closed=True

def cleanup_after_run(live,args,stopped,sink,terminal_at):
    if args.config not in PROFILE_SERIALS or args.task not in TASKS:
        return {'state':'unsupported_task','certificate_issued':False,'at_courtyard':None}
    if getattr(live,'runner',None) is None:
        return {'state':'navigation_not_ready','certificate_issued':False,'at_courtyard':None}
    try:
        from module.atom.image import RuleImage
        from tasks.GameUi.courtyard import courtyard_visible
        bound=BoundCleanup(live,args,stopped,sink,image_type=RuleImage,courtyard_check=courtyard_visible,
                           authority=WatcherAuthority(args,stopped))
        return bound.run(terminal_at)
    except Exception as exc:
        return {'state':'cleanup_binding_error','certificate_issued':False,'at_courtyard':None,'error':str(exc)}
