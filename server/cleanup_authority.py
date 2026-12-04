"""Per-request authorization inside the EXISTING worker watcher, no new loop.
Only a still-held RunManager lease and no stop can ACK.
Windows GetLastInputInfo / whole-machine keyboard-mouse idle is not used to
skip cleanup auto-return: OAS and execution only operate the tomoe1 emulator.
No game/device imports, no lease acquisition, no model/vision or dispatch here.
"""
import json
import math
import time
from pathlib import Path

PROFILE_SERIALS={'tomoe1':'127.0.0.1:16384','tomoe2':'127.0.0.1:16448'}


def resolve_expected_serial(config: str, *, bound_serial: str | None = None) -> str | None:
    clean = str(config or '').strip()
    if not clean:
        return None
    if bound_serial and str(bound_serial).strip() and str(bound_serial).strip().lower() != 'auto':
        return str(bound_serial).strip()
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
            raw = json.loads(oas_cfg.read_text(encoding='utf-8-sig'))
            s = str((((raw or {}).get('script') or {}).get('device') or {}).get('serial') or '').strip()
            if s and s.lower() != 'auto':
                return s
        except Exception:
            pass
    return None


TASKS=frozenset((
 'Orochi','Sougenbi','FallenSun','EternitySea','OtherWorldTwilight','DailyTrifles',
 'AreaBoss','GoldYoukai','ExperienceYoukai','Nian','TalismanPass','DemonEncounter',
 'Pets','SoulsTidy','Delegation','WantedQuests','Tako','BondlingFairyland',
 'EvoZone','GoryouRealm','Exploration','Hyakkiyakou','HeroTest','FindJade',
 'MemoryScrolls','KekkaiUtilize','KekkaiActivation','RealmRaid','RyouToppa','Dokan',
 'CollectiveMissions','Hunt','AbyssShadows','GuildBanquet','DemonRetreat','TrueOrochi',
 'WeeklyPurchase','Secret','WeeklyTrifles','MysteryShop','Duel','Chess','DraftDuel',
))

def serve_request(directory,rec,token,*,now=None,idle_probe=None):
    """Serve at most one request on a normal _watch iteration. Never dispatches.

    idle_probe is accepted for compatibility and ignored. Host idle must not
    skip tomoe1 cleanup auto-return to the courtyard.
    """
    path=Path(directory)/'cleanup_request.json'
    if not token:return
    try:
        if not path.is_file() or path.stat().st_size>4096:return
        req=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return
    if not isinstance(req,dict):return
    rid=req.get('request_id')
    if not isinstance(rid,str) or len(rid)!=32:return
    ack_path=Path(directory)/'cleanup_ack.json'
    if ack_path.exists():
        try:
            if json.loads(ack_path.read_text(encoding='utf-8')).get('request_id')==rid:return
        except (OSError,ValueError,AttributeError):pass
    now=time.time() if now is None else now
    reason=None
    exp_serial=resolve_expected_serial(str(rec.config or '').strip(), bound_serial=getattr(rec,'serial',None))
    if (req.get('token')!=token or req.get('run_id')!=rec.id or req.get('task')!=rec.task or
        req.get('config')!=rec.config or not exp_serial or rec.task not in TASKS or
        req.get('serial')!=exp_serial or req.get('operation') not in ('observe','click')):
        reason='identity_or_scope_mismatch'
    requested=req.get('requested_at')
    if (type(requested) not in (int,float) or not math.isfinite(requested) or
        not 0<=now-requested<=1):reason='stale_request'
    lease=getattr(getattr(rec,'device_lease',None),'file',None)
    if lease is None or lease.closed:reason='ownership_lost'
    if rec.stop_event.is_set():reason='user_stop'
    ack={'request_id':rid,'run_id':rec.id,'task':rec.task,'config':rec.config,
         'serial':exp_serial or '','operation':req.get('operation'),'allowed':reason is None,'reason':reason or 'lease_held',
         'issued_at':now,'expires_at':now+.4,'source':'run_manager_held_device_lease',
         'user_idle_seconds':None}
    temp=ack_path.with_suffix('.tmp')
    payload=json.dumps(ack)
    for _attempt in range(6):
        try:
            temp.write_text(payload,encoding='utf-8');temp.replace(ack_path)
            return
        except PermissionError:
            if _attempt==5:return
            time.sleep(.01)
        except OSError:
            return # no ACK => worker times out without input; never kill it for IPC contention
