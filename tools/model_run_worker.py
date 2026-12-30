"""Dedicated OAS-compatible process. Uses HybridTeacherPolicy (small model + OAS-guided LLM teacher)."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
# Pre-import `server.teacher_student` while `ROOT` precedes `args.oas` on `sys.path`,
# preventing `args.oas/server.py` from shadowing the `F:\tomoe-ai\server` package.
from server.teacher_student import HybridTeacherPolicy

def _detect_engine_update_skip_point(img, ocr_results=None) -> tuple[int, int] | None:
    """Detect NetEase '发现全新的引擎版本' login popup and return center of '暂不更新'.

    Requires both update-modal context text and a safe skip button so it never
    false-triggers on normal gameplay screens or clicks '后台下载'/'立即更新'.
    """
    if img is None and ocr_results is None:
        return None
    roi = (380, 200, 520, 320)
    if ocr_results is None:
        try:
            from module.atom.ocr import RuleOcr
            ocr = RuleOcr(
                roi=roi, area=roi,
                mode='Full', method='Default', keyword='',
                name='login_engine_update_guard',
            )
            ocr_results = ocr.detect_and_ocr(img) or []
        except Exception:
            return None
    if not ocr_results:
        return None
    context_kws = ('引擎版本', '更新包', '后台下载', '版本更新', '建议更新')
    skip_kws = ('暂不更新', '稍后更新', '取消更新', '下次再说')
    has_context = False
    skip_box = None
    for item in ocr_results:
        text = str(getattr(item, 'ocr_text', '') or getattr(item, 'text', '') or '').strip()
        if not text:
            continue
        if any(kw in text for kw in context_kws):
            has_context = True
        if skip_box is None and any(kw in text for kw in skip_kws):
            skip_box = getattr(item, 'box', None)
    if not (has_context and skip_box is not None):
        return None
    try:
        import numpy as np
        arr = np.asarray(skip_box, dtype=float)
        if arr.ndim == 2 and arr.shape[0] >= 4:
            cx = float(arr[:, 0].min() + arr[:, 0].max()) / 2.0
            cy = float(arr[:, 1].min() + arr[:, 1].max()) / 2.0
        elif arr.ndim == 1 and arr.size >= 4:
            cx = float(arr[0] + arr[2] / 2.0)
            cy = float(arr[1] + arr[3] / 2.0)
        else:
            return None
        return (int(round(roi[0] + cx)), int(round(roi[1] + cy)))
    except Exception:
        return None


def _is_server_disconnect_modal(img) -> bool:
    """Detect Onmyoji '已断开游戏服务器，需要重新连接' + '确定' modal via OAS two-template verification."""
    if img is None:
        return False
    try:
        from tasks.Component.server_disconnect import matches as _sd_matches
        return bool(_sd_matches(img, 'question') and _sd_matches(img, 'confirm'))
    except Exception:
        return False


def _server_disconnect_confirm_xy() -> tuple[int, int]:
    """Center of the verified '确定' button inside the server-disconnect modal."""
    try:
        from tasks.Component.server_disconnect import REGIONS as _sd_regions
        x, y, w, h = _sd_regions['confirm']
        return (int(x + w // 2), int(y + h // 2))
    except Exception:
        return (643, 405)


def _is_connecting_banner(img) -> bool:
    """Fast local RGB detector for the centered sakura '正在连接......' scroll overlay."""
    if img is None or getattr(img, 'ndim', 0) != 3:
        return False
    h, w = img.shape[:2]
    if h < 180 or w < 320:
        return False
    try:
        import cv2
        sx, sy = w / 1280.0, h / 720.0
        scroll = img[int(326 * sy):int(394 * sy), int(560 * sx):int(795 * sx)]
        sakura = img[int(315 * sy):int(410 * sy), int(488 * sx):int(598 * sx)]
        if scroll.size == 0 or sakura.size == 0:
            return False
        hsv_scroll = cv2.cvtColor(scroll, cv2.COLOR_RGB2HSV)
        beige_ratio = float(((hsv_scroll[:, :, 1] < 65) & (hsv_scroll[:, :, 2] > 165)).mean())
        r = sakura[:, :, 0].astype(int)
        g = sakura[:, :, 1].astype(int)
        b = sakura[:, :, 2].astype(int)
        pink_ratio = float(((r > 190) & ((r - g) > 35) & (b > 130)).mean())
        return beige_ratio >= 0.45 and pink_ratio >= 0.22
    except Exception:
        return False


def _auto_enter_courtyard_if_login(inst, args, stop_event, sink, *, game_launched: bool = False):
    """If the game was just launched or is sitting on splash/login screen, automatically enter courtyard.

    Never touches account switching, password login, QR login, or character creation.
    Skips silently when running under mock/unit-test LiveRunner doubles.
    """
    if args.preflight_only or os.environ.get('TOMOE_AUTO_LOGIN_GAME', '1').strip().lower() in ('0', 'false', 'no'):
        return
    task = getattr(inst, 'runner', None)
    dev = getattr(task, 'device', None)
    cfg = getattr(task, 'config', None)
    if task is None or dev is None or cfg is None or not hasattr(cfg, 'restart'):
        return
    if not callable(getattr(task, 'screenshot', None)) or not callable(getattr(task, 'get_current_page', None)):
        return
    try:
        from tasks.GameUi.courtyard import courtyard_visible, expand_courtyard_scroll
        from tasks.Component.Login.service import LoginService
        from tasks.Component.GeneralInvite.assets import GeneralInviteAssets as gia
        from module.atom.ocr import RuleOcr
        from module.base.timer import Timer
    except Exception:
        return

    # Fast check: if already inside courtyard or any known in-game page (not login), do nothing!
    server_disconnected = False
    try:
        task.screenshot()
        if courtyard_visible(task):
            return
        cur_page = task.get_current_page()
        cur_key = getattr(cur_page, 'key', None) or getattr(cur_page, 'name', None)
        if cur_key and cur_key not in ('page_login', 'page_unknown'):
            return
        # When the game was NOT freshly launched, also check rule-based in-game pages
        # (e.g. page_guild_realm_growth / page_guild_realm / page_wanted where get_current_page()
        # returns None) so we never mistake an in-game subpage for the login screen (dbe26904 / 5c059e07).
        if not game_launched:
            latch_fn = getattr(inst, '_rule_page_latch', None)
            if callable(latch_fn):
                latched = latch_fn()
                if latched and latched not in ('page_login', 'page_unknown'):
                    return
            for back_attr in ('I_UI_BACK_RED', 'I_UI_BACK_BLUE', 'I_UI_BACK_YELLOW'):
                b_rule = getattr(task, back_attr, None)
                if b_rule is not None and callable(getattr(task, 'appear', None)) and task.appear(b_rule):
                    return
    except Exception:
        # When the game is sitting on 「已断开游戏服务器，需要重新连接 -> 确定」, BaseTask.screenshot()
        # raises TaskRecoveryFailed via reject_server_disconnect(). Do NOT silently bail out here —
        # enter the bounded reconnect + auto-login recovery flow below (regression: 2026-12-16 22267116).
        if _is_server_disconnect_modal(getattr(dev, 'image', None)):
            server_disconnected = True
        elif not game_launched:
            return

    # Instantiate LoginService and, when game was NOT freshly launched, verify a real login/popup indicator
    # is actually on screen before taking over (never hijack in-game cutscenes or NPC dialogues).
    login = LoginService(cfg, dev)
    login._login_enter_game_retry_used = False

    expired_ocr = RuleOcr(
        roi=(340, 220, 600, 320), area=(340, 220, 600, 320),
        mode='Single', method='Default', keyword='', name='login_expired_guard',
    )
    expired_keywords = ('用户登录失效', '重新登录', '登录失效', '请重新登录', '扫码登录', '账号密码')

    if not game_launched and not server_disconnected:
        has_login_signal = False
        try:
            for attr in ('I_LOGIN_8', 'I_LOGIN_SPECIFIC_SERVE', 'I_CREATE_ACCOUNT'):
                if login.appear(getattr(login, attr)):
                    has_login_signal = True
                    break
            if not has_login_signal:
                for ocr_attr in ('O_LOGIN_ENTER_GAME', 'O_LOGIN_ENTER_GAME_OLD'):
                    if login.ocr_appear(getattr(login, ocr_attr)):
                        has_login_signal = True
                        break
            if not has_login_signal:
                if _detect_engine_update_skip_point(login.device.image) is not None:
                    has_login_signal = True
            if not has_login_signal:
                ct = str(expired_ocr.ocr(login.device.image) or '')
                if any(kw in ct for kw in expired_keywords):
                    has_login_signal = True
        except Exception:
            has_login_signal = False
        if not has_login_signal:
            return

    dev.stuck_record_clear()
    dev.click_record_clear()

    confirm_timer = Timer(1.2, count=2).start()
    last_engine_update_click = 0.0
    disconnect_clicks = 0
    last_disconnect_click = 0.0
    max_disconnect_clicks = int(os.environ.get('TOMOE_SERVER_DISCONNECT_MAX_RETRIES', '2') or '2')
    disconnect_cooldown_s = float(os.environ.get('TOMOE_SERVER_DISCONNECT_COOLDOWN_S', '4.0') or '4.0')
    disconnect_wait_s = float(os.environ.get('TOMOE_SERVER_DISCONNECT_WAIT_S', '2.5') or '2.5')
    enter_game_clicks = 0
    last_enter_game_click = 0.0
    app_restarted = False
    max_enter_game_clicks = int(os.environ.get('TOMOE_LOGIN_ENTER_GAME_MAX_RETRIES', '2') or '2')
    enter_game_interval_s = float(os.environ.get('TOMOE_LOGIN_ENTER_GAME_INTERVAL_S', '7.0') or '7.0')
    allow_stale_relaunch = os.environ.get('TOMOE_LOGIN_STALE_RELAUNCH', '1').strip().lower() not in ('0', 'false', 'no')
    deadline = time.monotonic() + float(os.environ.get('TOMOE_AUTO_LOGIN_TIMEOUT_S', '90'))
    skip_login_animation = not server_disconnected
    started_at = time.time()
    entered = False
    sink({
        'type': 'game_login_started',
        'game_launched': bool(game_launched),
        'server_disconnected': bool(server_disconnected),
        'ts': started_at,
    })

    while time.monotonic() < deadline:
        if stop_event.is_set():
            return
        try:
            login.screenshot()
        except Exception as _sc_exc:
            if _is_server_disconnect_modal(getattr(dev, 'image', None)):
                confirm_timer.reset()
                now_mono = time.monotonic()
                if disconnect_clicks < max_disconnect_clicks:
                    if disconnect_clicks == 0 or (now_mono - last_disconnect_click) >= disconnect_cooldown_s:
                        disconnect_clicks += 1
                        last_disconnect_click = now_mono
                        cx, cy = _server_disconnect_confirm_xy()
                        try:
                            dev.click_record_clear()
                            if hasattr(dev, '_verified_click'):
                                dev._verified_click = None
                            dev.click(x=cx, y=cy, control_name='SERVER_DISCONNECT_RECONNECT')
                        except Exception:
                            dev.click_record_clear()
                            if hasattr(dev, '_verified_click'):
                                dev._verified_click = None
                        sink({
                            'type': 'server_disconnect_reconnect_click',
                            'attempt': disconnect_clicks,
                            'max_attempts': max_disconnect_clicks,
                            'xy': [cx, cy],
                            'ts': time.time(),
                        })
                        if disconnect_wait_s > 0:
                            time.sleep(disconnect_wait_s)
                    else:
                        time.sleep(0.4)
                    continue
                if (now_mono - last_disconnect_click) < disconnect_cooldown_s:
                    time.sleep(0.4)
                    continue
                sink({
                    'type': 'server_disconnect_still_offline',
                    'attempts': disconnect_clicks,
                    'ts': time.time(),
                })
                raise RuntimeError(
                    f'服务器持续断开连接（可能在停服维护或网络中断），已自动尝试重连 {disconnect_clicks} 次仍未恢复'
                )
            if (
                disconnect_clicks > 0
                and 'server disconnect' in str(_sc_exc).lower()
                and (time.monotonic() - last_disconnect_click) < 8.0
            ):
                # Mid-dismiss transition after clicking 确定 (e.g. confirm vanished before question faded; 2c8817d6).
                confirm_timer.reset()
                time.sleep(0.8)
                continue
            raise

        # If the centered sakura 「正在连接......」 banner is still spinning right after clicking reconnect,
        # wait patiently instead of mistaking the dimmed background behind it for a ready courtyard.
        if _is_connecting_banner(getattr(dev, 'image', None)):
            confirm_timer.reset()
            time.sleep(0.8)
            continue

        # 1. Already in courtyard?
        if disconnect_clicks > 0 and disconnect_wait_s > 0 and (time.monotonic() - last_disconnect_click) < min(2.0, disconnect_wait_s):
            confirm_timer.reset()
            time.sleep(0.4)
            continue
        if courtyard_visible(login) and not login.appear(login.I_MAIN_GOTO_SHIKIGAMI_RECORDS):
            if expand_courtyard_scroll(login):
                continue
        if login.appear(login.I_MAIN_GOTO_SHIKIGAMI_RECORDS, interval=0.2) or courtyard_visible(login):
            if confirm_timer.reached():
                entered = True
                break
            time.sleep(0.35)
            continue
        else:
            confirm_timer.reset()

        # Also stop if we landed on an active in-game page (e.g. exploration/guild/chess)
        try:
            pg = task.get_current_page()
            pk = getattr(pg, 'key', None) or getattr(pg, 'name', None)
            if pk and pk not in ('page_login', 'page_unknown'):
                entered = True
                break
        except Exception:
            pass

        # 2. Hard safety guards: NEVER create account or touch expired-session / credential login
        if login.appear(login.I_CREATE_ACCOUNT):
            raise RuntimeError('检测到创建角色界面，已停止自动进入以防误建号')
        try:
            center_text = str(expired_ocr.ocr(login.device.image) or '')
            if any(kw in center_text for kw in expired_keywords):
                raise RuntimeError(f'账号登录态已失效（检测到「{center_text.strip()[:40]}」），请在模拟器中重新登录后重试')
        except RuntimeError:
            raise
        except Exception:
            pass

        # 3. Safe popup dismissals & enter-game flow (mirrors OAS LoginService without account switching)
        try:
            if (time.monotonic() - last_engine_update_click) >= 2.0:
                skip_pt = _detect_engine_update_skip_point(login.device.image)
                if skip_pt is not None:
                    last_engine_update_click = time.monotonic()
                    login.device.click(x=skip_pt[0], y=skip_pt[1], control_name='LOGIN_SKIP_ENGINE_UPDATE')
                    sink({
                        'type': 'login_popup_dismissed',
                        'popup': 'engine_update',
                        'button': '暂不更新',
                        'xy': [skip_pt[0], skip_pt[1]],
                        'ts': time.time(),
                    })
                    time.sleep(1.0)
                    continue
            if login.appear_then_click(login.I_RETURN_CHESS_CANCEL, interval=0.8):
                continue
            if login.appear_then_click(login.I_CANCEL_BATTLE, interval=0.8):
                continue
            if login.appear(login.I_HARVEST_ZIDU, interval=1):
                login.I_HARVEST_ZIDU.roi_front[0] -= 200
                login.I_HARVEST_ZIDU.roi_front[1] -= 200
                login.click(login.I_HARVEST_ZIDU, interval=2)
                continue
            if login.appear_then_click(login.I_UI_CONFIRM_SAMLL, interval=2.5):
                continue
            if login.appear_then_click(login.I_LOGIN_LOAD_DOWN, interval=1):
                continue
            if login.appear_then_click(login.I_WATCH_VIDEO_CANCEL, interval=0.6):
                continue
            if login.appear_then_click(login.I_LOGIN_RED_CLOSE, interval=0.6):
                continue
            if login.appear_then_click(login.I_LOGIN_YELLOW_CLOSE, interval=0.6):
                continue
            if login.appear_then_click(login.I_LOGIN_LOGIN_GOTO_BIND_PHONE):
                for _ in range(10):
                    if stop_event.is_set():
                        return
                    login.screenshot()
                    if login.appear_then_click(login.I_LOGIN_LOGIN_CANCEL_BIND_PHONE):
                        break
                    time.sleep(0.3)
                continue
            if login.appear_then_click(gia.I_I_REJECT, interval=0.8):
                continue
            if login.appear_then_click(login.I_LOGIN_LOGIN_ONMYOJI_GENIE):
                continue
            if login._login_default_character():
                continue
            if login.character and login.appear(login.I_LOGIN_SPECIFIC_SERVE, interval=0.6) and login.ocr_appear_click(login.O_LOGIN_SPECIFIC_SERVE, interval=0.6):
                for _ in range(8):
                    if stop_event.is_set():
                        return
                    login.screenshot()
                    if login.appear(login.I_LOGIN_SPECIFIC_SERVE):
                        login.click(login.C_LOGIN_ENSURE_LOGIN_CHARACTER_IN_SAME_SVR, interval=2)
                    else:
                        break
                    time.sleep(0.4)
                continue
            if login.appear(login.I_CHARACTARS, interval=1):
                login.device.click(x=106, y=535)
                continue
            if login.appear(login.I_EARLY_SERVER) and login.appear_then_click(login.I_EARLY_SERVER_CANCEL):
                continue
        except Exception:
            dev.click_record_clear()
            if hasattr(dev, '_verified_click'):
                dev._verified_click = None

        if login.appear(login.I_LOGIN_8, interval=0.6):
            skip_login_animation = False
        if skip_login_animation:
            try:
                if login.ocr_appear_click(login.O_LOGIN_ANIMATION_SKIP, interval=2.5):
                    continue
                login.click(login.C_LOGIN_ANIMATION_CENTER, interval=4)
            except Exception:
                dev.click_record_clear()
                if hasattr(dev, '_verified_click'):
                    dev._verified_click = None
        try:
            now_mono = time.monotonic()
            if enter_game_clicks >= max_enter_game_clicks and (now_mono - last_enter_game_click) >= enter_game_interval_s:
                if login.ocr_appear(login.O_LOGIN_ENTER_GAME) or login.ocr_appear(login.O_LOGIN_ENTER_GAME_OLD):
                    # After a server disconnect/kick, an already-running Onmyoji process can hold a stale
                    # UniSDK/hotfix session where clicking 「进入游戏」 spins the loading circle then silently
                    # returns to the title screen forever (regression: 2026-12-16 b4f5ae68).
                    # Perform at most ONE clean app force-stop + relaunch so boot-time hotfix & auto-login run fresh.
                    if allow_stale_relaunch and (not game_launched) and (not app_restarted):
                        pkg = str(getattr(dev, 'package', '') or '').strip()
                        relaunch_ok = False
                        if pkg and callable(getattr(dev, 'adb_shell', None)):
                            try:
                                dev.adb_shell(['am', 'force-stop', pkg])
                                time.sleep(1.5)
                                start_out = str(
                                    dev.adb_shell(['am', 'start', '-W', '-n', f'{pkg}/com.netease.onmyoji.Client']) or ''
                                )
                                if 'Error' in start_out or 'Exception' in start_out:
                                    dev.adb_shell(['monkey', '-p', pkg, '-c', 'android.intent.category.LAUNCHER', '1'])
                                relaunch_ok = True
                            except Exception:
                                relaunch_ok = False
                        if relaunch_ok:
                            app_restarted = True
                            enter_game_clicks = 0
                            last_enter_game_click = 0.0
                            skip_login_animation = True
                            confirm_timer.reset()
                            dev.stuck_record_clear()
                            dev.click_record_clear()
                            if hasattr(dev, '_verified_click'):
                                dev._verified_click = None
                            deadline = max(deadline, time.monotonic() + 75.0)
                            sink({
                                'type': 'game_login_stale_relaunch',
                                'package': pkg,
                                'ts': time.time(),
                            })
                            time.sleep(5.0)
                            continue
                    diag_text = ''
                    try:
                        diag_ocr = RuleOcr(
                            roi=(120, 120, 1040, 480), area=(120, 120, 1040, 480),
                            mode='Single', method='Default', keyword='', name='login_blocked_diag',
                        )
                        diag_text = str(diag_ocr.ocr(login.device.image) or '').strip()[:120]
                    except Exception:
                        pass
                    sink({
                        'type': 'game_login_maintenance_or_blocked',
                        'enter_game_clicks': enter_game_clicks,
                        'app_restarted': bool(app_restarted),
                        'diag_text': diag_text,
                        'ts': time.time(),
                    })
                    raise RuntimeError(
                        f'连续点击「进入游戏」{enter_game_clicks} 次后仍停留在登录页（app_restarted={app_restarted}），已安全退出等待重试'
                    )
            if enter_game_clicks < max_enter_game_clicks and (
                enter_game_clicks == 0 or (now_mono - last_enter_game_click) >= enter_game_interval_s
            ):
                dev.click_record_clear()
                if login._login_enter_game_click(login.O_LOGIN_ENTER_GAME, interval=2.5) or login._login_enter_game_click(login.O_LOGIN_ENTER_GAME_OLD, interval=2.5):
                    enter_game_clicks += 1
                    last_enter_game_click = time.monotonic()
                    skip_login_animation = False
                    if enter_game_clicks == 1 and getattr(args, 'events', None):
                        # Capture one diagnostic frame ~1.5s after first Enter-Game click to reveal transient toasts/popups.
                        time.sleep(1.5)
                        try:
                            import cv2
                            dev.screenshot()
                            img_dbg = getattr(dev, 'image', None)
                            if img_dbg is not None and getattr(img_dbg, 'ndim', 0) == 3:
                                dbg_path = Path(args.events).parent / ('login_after_enter_relaunch.png' if app_restarted else 'login_after_enter_1.png')
                                cv2.imwrite(str(dbg_path), cv2.cvtColor(img_dbg, cv2.COLOR_RGB2BGR))
                        except Exception:
                            pass
                    else:
                        time.sleep(1.5)
                    continue
        except RuntimeError:
            raise
        except Exception:
            dev.click_record_clear()
            if hasattr(dev, '_verified_click'):
                dev._verified_click = None
        time.sleep(0.4)

    if not entered and not stop_event.is_set():
        raise RuntimeError('游戏已启动但未能在超时内进入庭院，请检查模拟器画面（可能需要重新登录或更新资源）')
    sink({'type': 'game_login_ready', 'entered_courtyard': entered, 'elapsed_s': round(time.time() - started_at, 2), 'ts': time.time()})


def _apply_pre_task_switch_soul(inst, args, stop_event, sink):
    """Apply all OAS pre-task SwitchSoul presets enabled in config/{profile}.json.

    Supports single-team, two-team (EternitySea), per-layer (Orochi), weekday
    (DemonEncounter / Hunt), BondlingFairyland, Dokan, and OCR by-name presets.
    Safe no-op when preflight_only, disabled, unconfigured, or under mock test runners.
    """
    if args.preflight_only or stop_event.is_set():
        return
    if os.environ.get('TOMOE_AUTO_SWITCH_SOUL', '1').strip().lower() in ('0', 'false', 'no'):
        return
    task_runner = getattr(inst, 'runner', None)
    dev = getattr(task_runner, 'device', None)
    cfg = getattr(task_runner, 'config', None)
    if task_runner is None or dev is None or cfg is None:
        return
    goto_fn = getattr(task_runner, 'goto_page', None) or getattr(task_runner, 'ui_goto', None)
    if not callable(goto_fn):
        return
    try:
        from server.oas_task_config import resolve_task_switch_soul_plans
        plans = resolve_task_switch_soul_plans(args.task, cfg)
    except Exception:
        return
    plans = [p for p in (plans or []) if isinstance(p, dict) and p.get('enabled')]
    if not plans:
        return

    started_at = time.time()
    first = plans[0]
    sink({
        'type': 'switch_soul_started',
        'task': args.task,
        'count': len(plans),
        'mode': first.get('mode'),
        'group': first.get('group'),
        'team': first.get('team'),
        'group_key': first.get('group_key'),
        'reason': first.get('reason'),
        'plans': [
            {
                'mode': p.get('mode'),
                'group': p.get('group'),
                'team': p.get('team'),
                'group_key': p.get('group_key'),
                'reason': p.get('reason'),
            }
            for p in plans
        ],
        'ts': started_at,
    })
    try:
        from tasks.Component.SwitchSoul.switch_soul import SwitchSoul
        from tasks.GameUi.page import page_main, page_shikigami_records

        goto_fn(page_shikigami_records)
        if stop_event.is_set():
            return
        sw = SwitchSoul(cfg, dev)
        applied_plans = []
        for plan in plans:
            if stop_event.is_set():
                return
            if plan.get('mode') == 'by_name':
                sw.run_switch_soul_by_name(str(plan['group']), str(plan['team']))
            else:
                sw.run_switch_soul((int(plan['group']), int(plan['team'])))
            applied_plans.append({
                'mode': plan.get('mode'),
                'group': plan.get('group'),
                'team': plan.get('team'),
                'reason': plan.get('reason'),
            })
        try:
            sw.exit_shikigami_records()
        except Exception:
            goto_fn(page_main)
        sink({
            'type': 'switch_soul_applied',
            'ok': True,
            'task': args.task,
            'count': len(applied_plans),
            'mode': first.get('mode'),
            'group': first.get('group'),
            'team': first.get('team'),
            'plans': applied_plans,
            'elapsed_s': round(time.time() - started_at, 2),
            'ts': time.time(),
        })
    except Exception as exc:
        sink({
            'type': 'switch_soul_applied',
            'ok': False,
            'task': args.task,
            'count': len(plans),
            'mode': first.get('mode'),
            'group': first.get('group'),
            'team': first.get('team'),
            'error': f'{type(exc).__name__}: {exc}',
            'elapsed_s': round(time.time() - started_at, 2),
            'ts': time.time(),
        })


def _apply_pre_task_buffs(inst, args, stop_event, sink, buff_state, teacher=None):
    """Open configured OAS GeneralBuff switches on courtyard before starting the task."""
    if args.preflight_only or stop_event.is_set():
        return
    if os.environ.get('TOMOE_AUTO_BUFF', '1').strip().lower() in ('0', 'false', 'no'):
        return
    task_runner = getattr(inst, 'runner', None)
    dev = getattr(task_runner, 'device', None)
    cfg = getattr(task_runner, 'config', None)
    if task_runner is None or dev is None or cfg is None:
        return
    goto_fn = getattr(task_runner, 'goto_page', None) or getattr(task_runner, 'ui_goto', None)
    has_buff_iface = callable(getattr(task_runner, 'open_buff', None)) and callable(getattr(task_runner, 'close_buff', None))
    if not callable(goto_fn) and not has_buff_iface:
        return
    try:
        from server.oas_task_config import resolve_task_buff_plan, apply_task_buffs
        buffs = resolve_task_buff_plan(args.task, cfg)
    except Exception:
        return
    if not buffs:
        return

    started_at = time.time()
    sink({
        'type': 'buff_apply_started',
        'action': 'open',
        'task': args.task,
        'buffs': list(buffs),
        'ts': started_at,
    })
    res = apply_task_buffs(task_runner, buffs, is_open=True, goto_main=True)
    buff_state['configured'] = list(buffs)
    buff_state['opened'] = list(res.get('applied') or [])
    if teacher is not None:
        try:
            teacher._pre_task_buffs_handled = True
            teacher._exp_buffs_opened = list(res.get('applied') or [])
        except Exception:
            pass
    sink({
        'type': 'buff_applied',
        'action': 'open',
        'ok': bool(res.get('ok')),
        'task': args.task,
        'buffs': list(buffs),
        'applied': list(res.get('applied') or []),
        'failed': list(res.get('failed') or []),
        'error': res.get('error'),
        'elapsed_s': round(time.time() - started_at, 2),
        'ts': time.time(),
    })


def _apply_post_task_close_buffs(inst, args, stop_event, sink, buff_state, teacher=None):
    """Close OAS GeneralBuff switches on courtyard after the task finishes."""
    if args.preflight_only or stop_event.is_set():
        return
    if os.environ.get('TOMOE_AUTO_BUFF', '1').strip().lower() in ('0', 'false', 'no'):
        return
    if teacher is not None and getattr(teacher, '_post_task_buffs_closed', False):
        return
    buffs = list(buff_state.get('opened') or [])
    if not buffs:
        return
    task_runner = getattr(inst, 'runner', None)
    if task_runner is None:
        return
    try:
        from server.oas_task_config import apply_task_buffs
    except Exception:
        return
    started_at = time.time()
    res = apply_task_buffs(task_runner, buffs, is_open=False, goto_main=True)
    if teacher is not None:
        try:
            teacher._post_task_buffs_closed = True
        except Exception:
            pass
    sink({
        'type': 'buff_applied',
        'action': 'close',
        'ok': bool(res.get('ok')),
        'task': args.task,
        'buffs': buffs,
        'applied': list(res.get('applied') or []),
        'failed': list(res.get('failed') or []),
        'error': res.get('error'),
        'elapsed_s': round(time.time() - started_at, 2),
        'ts': time.time(),
    })


def _resolve_exploration_action_budget(inst, args, req_budget: int) -> int:
    """Scale Exploration max_actions with configured minions_cnt (~5-8 actions/monster + chapter/reward overhead)."""
    minions_cnt = 30
    found = False
    try:
        runner_obj = getattr(inst, 'runner', None)
        cfg_obj = getattr(runner_obj, 'config', None)
        exp_root = getattr(cfg_obj, 'exploration', None) or getattr(getattr(cfg_obj, 'model', None), 'exploration', None)
        exp_cfg = getattr(exp_root, 'exploration_config', None)
        raw_cnt = getattr(exp_cfg, 'minions_cnt', None)
        if raw_cnt is not None:
            minions_cnt = max(0, int(raw_cnt))
            found = True
    except Exception:
        pass
    if not found:
        try:
            cfg_path = Path(args.oas) / 'config' / f'{args.config}.json'
            if cfg_path.is_file():
                raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
                raw_cnt = ((raw_cfg.get('exploration') or {}).get('exploration_config') or {}).get('minions_cnt')
                if raw_cnt is not None:
                    minions_cnt = max(0, int(raw_cnt))
        except Exception:
            pass
    # 实测 1 只探索怪平均消耗 4~6 步（点怪+胜利结算+领奖+选章/翻页/小纸人/宝箱/退章），
    # 按 8 步/怪 + 40 步缓冲动态放大，避免 60 只怪在 180 步上限处提前截断。
    needed = min(2400, max(180, minions_cnt * 8 + 40))
    return max(int(req_budget), needed)


def _resolve_version_activity_action_budget(inst, args, req_budget: int) -> int:
    """Scale VersionActivity max_actions with configured card_realm_limit + prison_trial_limit."""
    total_battles = 150
    found = False
    try:
        runner_obj = getattr(inst, 'runner', None)
        cfg_obj = getattr(runner_obj, 'config', None)
        va_root = getattr(cfg_obj, 'version_activity', None) or getattr(getattr(cfg_obj, 'model', None), 'version_activity', None)
        va_cfg = getattr(va_root, 'version_activity_config', None)
        if va_cfg is not None:
            modes = list(getattr(va_cfg, 'ordered_modes', []) or [])
            total = 0
            if 'card_realm' in modes:
                total += max(0, int(getattr(va_cfg, 'card_realm_limit', 0) or 0))
            if 'prison_trial' in modes:
                total += max(0, int(getattr(va_cfg, 'prison_trial_limit', 0) or 0))
            total_battles = total
            found = True
    except Exception:
        pass
    if not found:
        try:
            cfg_path = Path(args.oas) / 'config' / f'{args.config}.json'
            if cfg_path.is_file():
                raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
                vac = (raw_cfg.get('version_activity') or {}).get('version_activity_config') or {}
                modes = vac.get('play_modes') or ['绮想之夜', '安可合战']
                mode_set = {str(m) for m in modes}
                total = 0
                if mode_set & {'绮想之夜', '綺想之夜', '探索', '牌中幻境', 'card_realm'}:
                    total += max(0, int(vac.get('card_realm_limit', 100) or 0))
                if mode_set & {'安可合战', '战斗', '罪狱试炼', 'prison_trial'}:
                    total += max(0, int(vac.get('prison_trial_limit', 50) or 0))
                total_battles = total
        except Exception:
            pass
    # 每场版本活动战斗约 4~6 步（地图 >> + 挑战 + 准备/结算/奖励），按 7 步/场 + 60 步导航缓冲放大。
    needed = min(3000, max(120, total_battles * 7 + 60))
    return max(int(req_budget), needed)


def _resolve_goryou_action_budget(inst, args, req_budget: int) -> int:
    """Scale GoryouRealm max_actions with configured goryou_config.limit_count (~4-6 actions/battle)."""
    limit_count = 30
    found = False
    try:
        runner_obj = getattr(inst, 'runner', None)
        cfg_obj = getattr(runner_obj, 'config', None)
        gr_root = getattr(cfg_obj, 'goryou_realm', None) or getattr(
            getattr(cfg_obj, 'model', None), 'goryou_realm', None
        )
        gr_cfg = getattr(gr_root, 'goryou_config', None)
        raw_cnt = getattr(gr_cfg, 'limit_count', None)
        if raw_cnt is not None:
            limit_count = max(1, int(raw_cnt))
            found = True
    except Exception:
        pass
    if not found:
        try:
            cfg_path = Path(args.oas) / 'config' / f'{args.config}.json'
            if cfg_path.is_file():
                raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
                raw_cnt = ((raw_cfg.get('goryou_realm') or {}).get('goryou_config') or {}).get('limit_count')
                if raw_cnt is not None:
                    limit_count = max(1, int(raw_cnt))
        except Exception:
            pass
    # 每场御灵实测约 4~5 步（I_GR_FIRE + 可选准备 + 2~3 次结算），按 6 步/场 + 30 步导航/返庭院缓冲放大。
    needed = min(2400, max(90, limit_count * 6 + 30))
    return max(int(req_budget), needed)


def _resolve_hero_test_action_budget(inst, args, req_budget: int) -> int:
    """Scale HeroTest max_actions with configured herotest.limit_count (~5-8 actions/battle)."""
    limit_count = 100
    found = False
    try:
        runner_obj = getattr(inst, 'runner', None)
        cfg_obj = getattr(runner_obj, 'config', None)
        ht_root = getattr(cfg_obj, 'hero_test', None) or getattr(
            getattr(cfg_obj, 'model', None), 'hero_test', None
        )
        ht_cfg = getattr(ht_root, 'herotest', None)
        raw_cnt = getattr(ht_cfg, 'limit_count', None)
        if raw_cnt is not None:
            limit_count = max(1, int(raw_cnt))
            found = True
    except Exception:
        pass
    if not found:
        try:
            cfg_path = Path(args.oas) / 'config' / f'{args.config}.json'
            if cfg_path.is_file():
                raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
                raw_cnt = ((raw_cfg.get('hero_test') or {}).get('herotest') or {}).get('limit_count')
                if raw_cnt is not None:
                    limit_count = max(1, int(raw_cnt))
        except Exception:
            pass
    # 每场英杰试炼实测约 5~8 步（挑战 + 可选满级确认/准备 + 2 次结算 + 可选战后祝福 2 步），按 8 步/场 + 40 步导航/返庭院缓冲放大。
    needed = min(2400, max(120, limit_count * 8 + 40))
    return max(int(req_budget), needed)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task',required=True);ap.add_argument('--config',required=True)
    ap.add_argument('--oas',required=True);ap.add_argument('--events',type=Path,required=True)
    ap.add_argument('--stop',type=Path,required=True);ap.add_argument('--max-actions',type=int,required=True)
    ap.add_argument('--preflight-only',action='store_true')
    ap.add_argument('--cleanup-token',default=None)
    ap.add_argument('--chess-lineup')
    args=ap.parse_args()
    stop_event=threading.Event()
    def monitor():
        while not stop_event.wait(.2):
            if args.stop.exists():stop_event.set()
    monitor_thread=threading.Thread(target=monitor,daemon=True)
    monitor_thread.start()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    try:
        with args.events.open('a',encoding='utf-8',buffering=1) as output:
            def sink(ev):
                ev=dict(ev)
                for key,value in {'run_id':args.events.parent.name,'task':args.task,
                                  'config':args.config,'mode':'model'}.items():
                    ev.setdefault(key,value) # only NEW current-process events, never history
                output.write(json.dumps(ev,ensure_ascii=False)+'\n');output.flush()
            if args.chess_lineup is not None:
                from worker_chess import run_chess_worker
                run_chess_worker(args, stop_event, sink)
                return
            launch_state = {'game_launched': False}
            def startup():
                # Original OAS startup; not a replacement device/input path.
                # Keep tomoe-ai ROOT ahead of args.oas on sys.path so OAS's
                # top-level server.py never shadows tomoe-ai's server/ package.
                os.chdir(args.oas)
                # Allow full battle lifecycle (click 准备 -> wait combat -> settlement -> return courtyard)
                # instead of breaking immediately on page_battle_prepare, even if parent env set 1.
                os.environ['TOMOE_STOP_ON_BATTLE'] = os.environ.get('TOMOE_WORKER_STOP_ON_BATTLE', '0')
                # Surface real OAS config/device initialization errors instead of swallowing them into exit(1).
                os.environ.setdefault('TOMOE_WORKER_RAISE_INIT_ERROR', '1')
                root_dir = str(ROOT.resolve())
                oas_dir = str(Path(args.oas).resolve())
                if oas_dir in sys.path:
                    sys.path.remove(oas_dir)
                if root_dir in sys.path:
                    sys.path.remove(root_dir)
                sys.path.insert(0, root_dir)
                sys.path.insert(1, oas_dir)
                existing_server = sys.modules.get('server')
                if existing_server is not None and not hasattr(existing_server, '__path__'):
                    sys.modules.pop('server', None)
                if not args.preflight_only and os.environ.get('TOMOE_AUTO_LAUNCH_GAME', '1').strip().lower() not in ('0', 'false', 'no'):
                    from server.emulator_manager import ensure_ready as ensure_emulator_and_game
                    ens = ensure_emulator_and_game(
                        args.config,
                        launch_emulator=True,
                        launch_game=True,
                    )
                    first_res = (ens.get('results') or [{}])[0] if isinstance(ens, dict) else {}
                    launch_state['game_launched'] = bool(first_res.get('game_launched')) or bool(first_res.get('emulator_launched'))
                    sink({
                        'type': 'emulator_game_ready',
                        'config': args.config,
                        'ok': bool(ens.get('ok')),
                        'serial': first_res.get('serial'),
                        'vm_index': first_res.get('vm_index'),
                        'emulator_launched': bool(first_res.get('emulator_launched')),
                        'game_launched': bool(first_res.get('game_launched')),
                        'game_package': first_res.get('game_package'),
                        'game_state': first_res.get('game_state'),
                        'error': ens.get('error'),
                        'ts': time.time(),
                    })
                    if not ens.get('ok'):
                        raise RuntimeError(f"模拟器或阴阳师游戏未就绪（{args.config}）：{ens.get('error') or '未知错误'}")
                from module.image.rpc import ensure_image_server_ready
                if not ensure_image_server_ready():
                    raise RuntimeError('图像服务未就绪')
                # 集成 Tomoe AI 本地 ONNX OCR + OpenCV 服务（:22271 HTTP + 本地回退），彻底脱离 OAS 22268
                from vision.ocr_bridge import install_tomoe_ocr_bridge
                ocr_bridge_info = install_tomoe_ocr_bridge()
                sink({
                    'type': 'dependency_ready',
                    'service': 'tomoe_ocr',
                    'uses_oas_22268': False,
                    'mode': ocr_bridge_info.get('mode'),
                    'server_url': ocr_bridge_info.get('server_url'),
                    'ts': time.time(),
                })
            def runner_factory(*pos, **kw):
                from trace.live import LiveRunner
                teacher = None
                try:
                    existing_server = sys.modules.get('server')
                    if existing_server is not None and not hasattr(existing_server, '__path__'):
                        sys.modules.pop('server', None)
                    from server.teacher_student import HybridTeacherPolicy
                    _LONG_BUDGET_TASKS = {
                        'Secret', 'WantedQuests', 'Duel', 'RyouToppa', 'RealmRaid', 'HeroTest',
                        'GoryouRealm', 'DraftDuel', 'OtherWorldTwilight', 'TrueOrochi', 'Nian',
                        'Exploration', 'DemonEncounter', 'Hunt', 'VersionActivity',
                    }
                    extended_budget = (
                        440.0
                        if (int(args.max_actions) >= 35 and args.task not in _LONG_BUDGET_TASKS)
                        else None
                    )
                    teacher = HybridTeacherPolicy(
                        args.task,
                        config_name=args.config,
                        oas_repo=args.oas,
                        sink=kw.get('sink'),
                        time_budget_s=extended_budget,
                    )
                    inst = LiveRunner(*pos, model=teacher, **kw)
                    teacher.bind_live_runner(inst)
                except TypeError:
                    # Fallback when test doubles mock LiveRunner(*pos, **kw) without model kwarg
                    inst = LiveRunner(*pos, **kw)
                    teacher = None
                buff_state = {'configured': [], 'opened': []}
                if hasattr(inst, '_setup') and callable(inst._setup):
                    orig_setup = inst._setup
                    def wrapped_setup(*s_pos, **s_kw):
                        res = orig_setup(*s_pos, **s_kw)
                        try:
                            if getattr(inst, 'runner', None) is not None:
                                setattr(inst.runner, '_tomoe_stop_event', stop_event)
                        except Exception:
                            pass
                        _auto_enter_courtyard_if_login(
                            inst, args, stop_event, sink,
                            game_launched=launch_state['game_launched'],
                        )
                        _apply_pre_task_switch_soul(inst, args, stop_event, sink)
                        _apply_pre_task_buffs(inst, args, stop_event, sink, buff_state, teacher=teacher)
                        return res
                    inst._setup = wrapped_setup
                if hasattr(inst, 'run'):
                    orig_run = inst.run
                    def wrapped_run(*r_pos, **r_kw):
                        if teacher is not None and 'max_actions' in r_kw:
                            try:
                                req_budget = int(r_kw['max_actions'])
                                if args.task == 'AreaBoss' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 45))
                                elif args.task == 'WantedQuests' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 120))
                                elif args.task == 'RyouToppa' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 80))
                                elif args.task == 'RealmRaid' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 260))
                                elif args.task == 'HeroTest' and req_budget >= 15:
                                    r_kw = dict(
                                        r_kw,
                                        max_actions=_resolve_hero_test_action_budget(inst, args, req_budget),
                                    )
                                elif args.task == 'DraftDuel' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 120))
                                elif args.task == 'Nian' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 45))
                                elif args.task == 'DemonEncounter' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 45))
                                elif args.task == 'KekkaiUtilize' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 48))
                                elif args.task == 'KekkaiActivation' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 36))
                                elif args.task == 'SoulsTidy' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 48))
                                elif args.task == 'Hunt' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 35))
                                elif args.task == 'Secret' and req_budget >= 15:
                                    r_kw = dict(r_kw, max_actions=max(req_budget, 70))
                                elif args.task == 'Exploration' and req_budget >= 15:
                                    r_kw = dict(
                                        r_kw,
                                        max_actions=_resolve_exploration_action_budget(inst, args, req_budget),
                                    )
                                elif args.task == 'VersionActivity' and req_budget >= 15:
                                    r_kw = dict(
                                        r_kw,
                                        max_actions=_resolve_version_activity_action_budget(inst, args, req_budget),
                                    )
                                elif args.task == 'GoryouRealm' and req_budget >= 15:
                                    r_kw = dict(
                                        r_kw,
                                        max_actions=_resolve_goryou_action_budget(inst, args, req_budget),
                                    )
                                elif req_budget >= 15:
                                    # Reserve up to 6 actions for returning cleanly to game courtyard (page_main)
                                    r_kw = dict(r_kw, max_actions=req_budget + 6)
                                teacher._run_max_actions = int(r_kw['max_actions'])
                            except (TypeError, ValueError):
                                pass
                        try:
                            res = orig_run(*r_pos, **r_kw)
                        finally:
                            _apply_post_task_close_buffs(inst, args, stop_event, sink, buff_state, teacher=teacher)
                        if teacher is not None and isinstance(res, dict) and teacher.teacher_calls > 0:
                            try:
                                distill = teacher.finalize_episode(res)
                                res = deepcopy(res)
                                res['teacher_distill'] = distill
                            except Exception as exc:
                                res = deepcopy(res)
                                res['teacher_distill_error'] = f'{type(exc).__name__}: {exc}'
                        return res
                    inst.run = wrapped_run
                return inst
            from worker_terminal import execute_worker
            cleanup_factory=None
            if args.cleanup_token:
                from worker_cleanup import cleanup_after_run
                cleanup_factory=lambda live,at,stopped: cleanup_after_run(live,args,stopped,sink,at)
            execute_worker(args, stop_event, sink, startup=startup,
                           runner_factory=runner_factory, cleanup_factory=cleanup_factory)
    finally:
        stop_event.set()
        monitor_thread.join(timeout=.5)

if __name__=='__main__': main()
