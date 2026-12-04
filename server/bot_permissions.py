"""Bot 实时截图识图、直接安全操作与遇卡自愈权限管理（User-Authorized Self-Healing）。

安全原则：
1. 默认关闭（fail-closed）；必须由用户在对话空间或工作台显式授予后才持久化开启
   （`data/bot_permissions.json`）；
2. 即使已授予直接操作权限，仍永久受 `server.action_policy` 硬围栏约束：
   严禁充值、购买、商店、抽卡、分解、切换账号/登出及限时活动/六道之门入口；
3. 所有直接操作均受 `DeviceLease` 单设备锁保护，绝不与正在运行的 `RunManager` 冲突，
   且每次自愈均限定最大点击次数（默认 <= 2 次）并在点击前后对比截图确认变化。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

from . import action_policy
from .device_guard import DeviceBusy, DeviceLease
from .oas_knowledge import EXCLUDED_PORTAL_ASSETS, candidate_labels_for_page

WORKSPACE = Path(__file__).resolve().parents[1]
PERM_PATH = WORKSPACE / "data" / "bot_permissions.json"
CAPTURE_DIR = WORKSPACE / "data" / "bot_captures"

DEFAULT_PERMISSIONS = {
    "screenshot_vision": False,
    "direct_game_op": False,
    "auto_self_heal": False,
    "granted_at": None,
    "granted_by": None,
    "safety_boundary": "action_policy fail-closed (永久禁止充值/购买/抽卡/分解/切号及限时活动/六道之门)",
}

# 用于无 OAS ScriptTask 场景下的轻量画面锚点识别（按画面特征与优先级排列）
SCREEN_ANCHORS: tuple[tuple[str, str], ...] = (
    ("I_CHECK_MAIN", "page_main"),
    ("I_MAIN_GOTO_EXPLORATION", "page_main"),
    ("I_EXPLORATION_GOTO_SOUL_ZONE", "page_exploration"),
    ("I_EXPLORATION_GOTO_AWAKE_ZONE", "page_exploration"),
    ("I_FALLEN_SUN_FIRE", "page_soul_zones"),
    ("I_EVOZONE_FIRE", "page_awake_zones"),
    ("I_OROCHI_FIRE", "page_orochi"),
    ("I_PREPARE_HIGHLIGHT", "page_battle_prepare"),
    ("I_PREPARE_DARK", "page_battle_prepare"),
    ("I_WIN", "page_battle_result"),
    ("I_REWARD", "page_reward"),
    ("I_CHECK_GUILD", "page_guild"),
)

SAFE_RECOVERY_ASSETS: tuple[str, ...] = (
    "I_G_ACCEPT",
    "I_UI_BACK_YELLOW",
    "I_UI_BACK_BLUE",
    "I_UI_BACK_RED",
    "I_BACK_BROWN",
    "I_BACK_DAILY",
    "I_UI_CONFIRM",
    "I_UI_CANCEL",
    "I_WIN",
    "I_REWARD",
    "I_PREPARE_HIGHLIGHT",
)


def get_permissions(path: Optional[Path] = None) -> dict:
    p = path or PERM_PATH
    base = dict(DEFAULT_PERMISSIONS)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k in ("screenshot_vision", "direct_game_op", "auto_self_heal", "granted_at", "granted_by"):
                    if k in raw:
                        base[k] = raw[k]
        except Exception:
            pass
    return base


def set_permissions(
    *,
    screenshot_vision: Optional[bool] = None,
    direct_game_op: Optional[bool] = None,
    auto_self_heal: Optional[bool] = None,
    granted_by: str = "user",
    path: Optional[Path] = None,
) -> dict:
    p = path or PERM_PATH
    cur = get_permissions(p)
    if screenshot_vision is not None:
        cur["screenshot_vision"] = bool(screenshot_vision)
    if direct_game_op is not None:
        cur["direct_game_op"] = bool(direct_game_op)
    if auto_self_heal is not None:
        cur["auto_self_heal"] = bool(auto_self_heal)
    cur["granted_at"] = time.time()
    cur["granted_by"] = granted_by
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
    return cur


def _default_device_factory(profile: str = "tomoe1", read_only: bool = True):
    from standalone.device import StandaloneDevice
    return StandaloneDevice.from_profile(profile, read_only=read_only)


def _default_matcher(image, asset_id: str) -> dict:
    from standalone.match import match_asset
    return match_asset(image, asset_id)


def capture_and_recognize(
    profile: str = "tomoe1",
    *,
    perm_path: Optional[Path] = None,
    device_factory: Optional[Callable] = None,
    matcher: Optional[Callable] = None,
    run_ocr: bool = True,
) -> dict:
    """在已授予 screenshot_vision 权限时，截取当前真机画面并用 OpenCV + 本地 OCR 联合识别界面与安全按钮。"""
    perms = get_permissions(perm_path)
    if not perms.get("screenshot_vision"):
        return {
            "ok": False,
            "error": "permission_denied: 尚未授予截图与画面识别权限",
            "permissions": perms,
        }

    dev_fn = device_factory or _default_device_factory

    try:
        dev = dev_fn(profile, read_only=True)
        img = dev.screenshot()
    except Exception as exc:
        return {"ok": False, "error": f"screenshot_failed: {type(exc).__name__}: {exc}"}

    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    shot_path = CAPTURE_DIR / f"latest_{profile}.png"
    try:
        import cv2
        cv2.imwrite(str(shot_path), img)
    except Exception:
        shot_path = None

    try:
        from vision.cv_ocr_fusion import recognize_screen
        fused = recognize_screen(
            img,
            anchors=SCREEN_ANCHORS,
            safe_buttons=SAFE_RECOVERY_ASSETS,
            run_ocr=run_ocr,
            matcher=matcher,
        )
        return {
            "ok": True,
            "profile": profile,
            "page_guess": fused.get("page_guess") or "unknown",
            "confidence": fused.get("confidence"),
            "fusion_mode": fused.get("fusion_mode"),
            "ocr_backend": fused.get("ocr_backend"),
            "uses_oas_22268": False,
            "shape": list(getattr(img, "shape", [])),
            "screenshot_path": str(shot_path) if shot_path else None,
            "matched_anchors": fused.get("matched_anchors") or [],
            "visible_safe_buttons": fused.get("visible_safe_buttons") or [],
            "ocr_items": fused.get("ocr_items") or [],
            "ocr_text_summary": fused.get("ocr_text_summary") or "",
            "ocr_signals": fused.get("ocr_signals") or {},
            "ocr_clickable_elements": fused.get("ocr_clickable_elements") or [],
            "cv_diagnostics": fused.get("cv_diagnostics") or {},
            "wanted_invite": fused.get("wanted_invite") or {"present": False},
            "elapsed_ms": fused.get("elapsed_ms"),
            "ts": time.time(),
        }
    except Exception:
        pass

    match_fn = matcher or _default_matcher
    page_guess = "unknown"
    matched_anchors: list[dict] = []
    for asset_id, pg in SCREEN_ANCHORS:
        try:
            hit = match_fn(img, asset_id)
        except Exception:
            continue
        if hit and hit.get("ok"):
            matched_anchors.append({
                "asset": asset_id,
                "page": pg,
                "score": round(float(hit.get("score") or 0.0), 4),
            })
            if page_guess == "unknown":
                page_guess = pg

    visible_safe: list[dict] = []
    for asset_id in SAFE_RECOVERY_ASSETS:
        if action_policy.classify(asset_id) == "deny" or asset_id in EXCLUDED_PORTAL_ASSETS:
            continue
        try:
            hit = match_fn(img, asset_id)
        except Exception:
            continue
        if hit and hit.get("ok") and hit.get("center"):
            visible_safe.append({
                "label": f"click:{asset_id}",
                "center": [int(hit["center"][0]), int(hit["center"][1])],
                "score": round(float(hit.get("score") or 0.0), 4),
            })

    return {
        "ok": True,
        "profile": profile,
        "page_guess": page_guess,
        "uses_oas_22268": False,
        "shape": list(getattr(img, "shape", [])),
        "screenshot_path": str(shot_path) if shot_path else None,
        "matched_anchors": matched_anchors,
        "visible_safe_buttons": visible_safe,
        "ts": time.time(),
    }


def self_heal_screen(
    profile: str = "tomoe1",
    *,
    task: Optional[str] = None,
    max_clicks: int = 2,
    perm_path: Optional[Path] = None,
    device_factory: Optional[Callable] = None,
    matcher: Optional[Callable] = None,
    use_lease: bool = True,
    use_llm: bool = False,
    llm: Optional[Callable] = None,
    user_goal: Optional[str] = None,
) -> dict:
    """在已授予截图识图 + 直接操作权限时，对当前卡点界面执行最多 `max_clicks` 次安全恢复点击。

    开启 `use_llm=True`（或传入 `llm`）且画面有多个可见安全按钮时，优先交由配置好的大模型 API
    结合当前页面、OCR 文字摘要与 OAS 指南在可见安全候选中选出最合适的一步（绝不给坐标，仍严格受
    `action_policy` fail-closed 硬围栏约束）。
    """
    perms = get_permissions(perm_path)
    if not perms.get("screenshot_vision") or not perms.get("direct_game_op"):
        return {
            "ok": False,
            "error": "permission_denied: 需要同时授予截图识图与直接操作游戏权限",
            "permissions": perms,
            "actions_taken": [],
        }

    dev_fn = device_factory or _default_device_factory
    match_fn = matcher or _default_matcher

    def _run_once() -> dict:
        actions_taken: list[dict] = []
        dev = dev_fn(profile, read_only=False)
        llm_fn = llm
        if llm_fn is None and use_llm:
            try:
                from .llm_provider_chain import build_default_chain
                llm_fn = build_default_chain(role="teacher").as_callable()
            except Exception:
                llm_fn = None

        for step in range(max(1, min(3, int(max_clicks)))):
            raw_shot = getattr(dev, "_raw_screenshot", None) or dev.screenshot
            img_before = raw_shot()

            # 优先处理「协助悬赏封印」浮窗：按策略（默认接受）接取并处理连续排队邀请
            try:
                from standalone.wanted_invite import detect_wanted_invite, handle_wanted_invite
                wi_info = detect_wanted_invite(img_before, input_color="bgr", profile=profile)
                if wi_info.get("present"):
                    wi_res = handle_wanted_invite(
                        screenshot_fn=raw_shot,
                        tap_fn=dev.tap,
                        initial_image=img_before,
                        input_color="bgr",
                        profile=profile,
                    )
                    if wi_res.get("handled"):
                        for row in wi_res.get("actions") or []:
                            act = row.get("action") or "accept"
                            target_lbl = "click:I_G_ACCEPT" if act == "accept" else f"click:I_G_{act.upper()}"
                            actions_taken.append({
                                "step": len(actions_taken) + 1,
                                "page": "dialog_wanted_invite",
                                "target": target_lbl,
                                "center": row.get("xy"),
                                "score": round(float((row.get("scores") or {}).get(act) or 0.98), 4),
                                "changed": bool(row.get("vanished") or row.get("replaced")),
                                "decision_source": "wanted_invite_auto_accept",
                                "reward_kind": row.get("reward_kind"),
                                "policy": row.get("policy"),
                            })
                        continue
            except Exception:
                pass

            rec = capture_and_recognize(
                profile,
                perm_path=perm_path,
                device_factory=lambda p, read_only=True: dev,
                matcher=match_fn,
            )
            page_now = rec.get("page_guess") or "unknown"
            if page_now == "page_main" and step > 0:
                break

            # 按任务阶段或通用安全恢复按钮扫描所有真实可见且允许点击的安全按钮
            probe_order: list[str] = []
            if task:
                for lab in candidate_labels_for_page(task, page_now):
                    aid = lab.split(":", 1)[-1]
                    if aid not in probe_order:
                        probe_order.append(aid)
            for ra in SAFE_RECOVERY_ASSETS:
                if ra not in probe_order:
                    probe_order.append(ra)

            visible_hits: list[tuple[str, list[int], float]] = []
            for aid in probe_order:
                if action_policy.classify(aid) == "deny" or aid in EXCLUDED_PORTAL_ASSETS:
                    continue
                try:
                    hit = match_fn(img_before, aid)
                except Exception:
                    continue
                if hit and hit.get("ok") and hit.get("center"):
                    visible_hits.append((aid, [int(hit["center"][0]), int(hit["center"][1])], float(hit.get("score") or 0.0)))

            if not visible_hits:
                return {
                    "ok": len(actions_taken) > 0,
                    "page_before": page_now,
                    "page_after": page_now,
                    "actions_taken": actions_taken,
                    "note": "未检测到可安全点击的恢复按钮",
                }

            chosen = visible_hits[0]
            decision_source = "safe_recovery_order"
            used_model = None
            if llm_fn is not None and len(visible_hits) >= 1:
                try:
                    from .hybrid_router import route as hybrid_route
                    cands = [f"click:{aid}" for aid, _, _ in visible_hits]
                    ocr_hint = (rec.get("ocr_text_summary") or "").strip()
                    goal_text = user_goal or (
                        f"解除卡点或推进任务({task or '返回庭院'})；画面OCR摘要：{ocr_hint[:160]}"
                        if ocr_hint else f"解除卡点或安全推进({task or '返回庭院'})"
                    )
                    dec = hybrid_route(
                        {"page": page_now, "task": task},
                        task=task,
                        user_goal=goal_text,
                        llm=llm_fn,
                        legal_fn=lambda s, **k: cands,
                        recent_actions=[a["target"] for a in actions_taken],
                    )
                    if dec.action and dec.action in cands:
                        picked_aid = dec.action.split(":", 1)[-1]
                        matched = next((h for h in visible_hits if h[0] == picked_aid), None)
                        if matched is not None:
                            chosen = matched
                            decision_source = "llm_guided_self_heal"
                            used_model = dec.used_model
                except Exception:
                    pass

            aid, (cx, cy), score = chosen
            dev.tap(cx, cy)
            time.sleep(0.8)
            img_after = dev.screenshot()
            changed = None
            try:
                import numpy as np
                if img_before is not None and img_after is not None and img_before.shape == img_after.shape:
                    diff = np.abs(img_after.astype("int16") - img_before.astype("int16"))
                    changed = bool((diff.max(axis=2) > 20).mean() >= 0.002)
            except Exception:
                pass
            action_row = {
                "step": step + 1,
                "page": page_now,
                "target": f"click:{aid}",
                "center": [cx, cy],
                "score": round(score, 4),
                "changed": changed,
                "decision_source": decision_source,
            }
            if used_model:
                action_row["used_model"] = used_model
            actions_taken.append(action_row)

        after_rec = capture_and_recognize(
            profile,
            perm_path=perm_path,
            device_factory=lambda p, read_only=True: dev,
            matcher=match_fn,
        )
        return {
            "ok": True,
            "page_after": after_rec.get("page_guess"),
            "actions_taken": actions_taken,
            "screenshot_path": after_rec.get("screenshot_path"),
        }

    if use_lease:
        serial = None
        try:
            from standalone.profiles import resolve_serial
            serial = resolve_serial(profile, allow_discovery=False)
        except Exception:
            serial = None
        try:
            with DeviceLease(profile=profile, serial=serial):
                return _run_once()
        except DeviceBusy as exc:
            return {"ok": False, "error": str(exc), "actions_taken": []}
    return _run_once()


def preview_screen(profile: str = "tomoe1", *, fresh: bool = False, max_width: int = 480) -> dict:
    """Return a lightweight base64 JPEG preview of the latest (or fresh read-only) screen for `profile`."""
    import base64
    import re

    clean = str(profile or "tomoe1").strip() or "tomoe1"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", clean)
    shot_path = CAPTURE_DIR / f"latest_{safe}.png"
    page_guess = None

    if fresh:
        rec = capture_and_recognize(clean, run_ocr=False)
        if not rec.get("ok"):
            return {"ok": False, "profile": clean, "error": rec.get("error") or "capture_failed"}
        page_guess = rec.get("page_guess")
        if rec.get("screenshot_path"):
            shot_path = Path(rec["screenshot_path"])

    if not shot_path.is_file():
        return {"ok": False, "profile": clean, "has_preview": False, "error": "no_cached_preview"}

    try:
        import cv2
        img = cv2.imread(str(shot_path))
        if img is None:
            return {"ok": False, "profile": clean, "has_preview": False, "error": "preview_decode_failed"}
        h, w = img.shape[:2]
        mw = max(160, min(960, int(max_width or 480)))
        if w > mw:
            nh = max(1, int(round(h * (mw / float(w)))))
            img = cv2.resize(img, (mw, nh), interpolation=cv2.INTER_AREA)
        ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok_enc:
            return {"ok": False, "profile": clean, "has_preview": False, "error": "preview_encode_failed"}
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        st = shot_path.stat()
        return {
            "ok": True,
            "profile": clean,
            "has_preview": True,
            "page_guess": page_guess,
            "mime": "image/jpeg",
            "image_base64": b64,
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "updated_at": st.st_mtime,
        }
    except Exception as exc:
        return {"ok": False, "profile": clean, "has_preview": False, "error": f"{type(exc).__name__}: {exc}"}


def check_and_accept_wanted_invite(
    profile: str = "tomoe1",
    *,
    policy: Optional[str] = None,
    perm_path: Optional[Path] = None,
    device_factory: Optional[Callable] = None,
    use_lease: bool = True,
) -> dict:
    """检查指定模拟器当前画面是否弹出「协助悬赏封印」，按策略（默认接受）立即处理。"""
    perms = get_permissions(perm_path)
    if not perms.get("screenshot_vision") or not perms.get("direct_game_op"):
        return {
            "ok": False,
            "handled": False,
            "error": "permission_denied: 需要同时授予截图识图与直接操作游戏权限",
            "permissions": perms,
        }

    dev_fn = device_factory or _default_device_factory

    def _run_once() -> dict:
        from standalone.wanted_invite import handle_wanted_invite
        dev = dev_fn(profile, read_only=False)
        raw_shot = getattr(dev, "_raw_screenshot", None) or dev.screenshot
        res = handle_wanted_invite(
            screenshot_fn=raw_shot,
            tap_fn=dev.tap,
            input_color="bgr",
            profile=profile,
            policy=policy,
        )
        return {
            "ok": True,
            "profile": profile,
            "handled": bool(res.get("handled")),
            "count": int(res.get("count") or 0),
            "accepted": int(res.get("accepted") or 0),
            "actions": res.get("actions") or [],
            "ts": time.time(),
        }

    if use_lease:
        serial = None
        try:
            from standalone.profiles import resolve_serial
            serial = resolve_serial(profile, allow_discovery=False)
        except Exception:
            serial = None
        try:
            with DeviceLease(profile=profile, serial=serial):
                return _run_once()
        except DeviceBusy as exc:
            return {"ok": False, "handled": False, "error": str(exc), "profile": profile}
    return _run_once()


def attach_routes(app) -> None:
    """挂载 Bot 权限管理、实时截图识图与安全自愈恢复接口。"""
    import asyncio
    from fastapi import Body, Query

    @app.get("/tomoe-ai/bot/permissions")
    def bot_permissions_get():
        return {"ok": True, **get_permissions()}

    @app.post("/tomoe-ai/bot/permissions")
    def bot_permissions_set(body: dict = Body(...)):
        perms = set_permissions(
            screenshot_vision=body.get("screenshot_vision"),
            direct_game_op=body.get("direct_game_op"),
            auto_self_heal=body.get("auto_self_heal"),
            granted_by=str(body.get("granted_by") or "ui_or_api"),
        )
        return {"ok": True, **perms}

    @app.get("/tomoe-ai/bot/screen")
    async def bot_screen(profile: str = Query(default="tomoe1")):
        return await asyncio.to_thread(capture_and_recognize, profile)

    @app.get("/tomoe-ai/bot/preview")
    async def bot_preview(
        profile: str = Query(default="tomoe1"),
        fresh: bool = Query(default=False),
        max_width: int = Query(default=480),
    ):
        return await asyncio.to_thread(preview_screen, profile, fresh=fresh, max_width=max_width)

    @app.post("/tomoe-ai/bot/self-heal")
    async def bot_self_heal(body: dict = Body(default={})):
        body = body or {}
        return await asyncio.to_thread(
            self_heal_screen,
            profile=str(body.get("profile") or "tomoe1"),
            task=body.get("task"),
            max_clicks=int(body.get("max_clicks") or 2),
            use_llm=bool(body.get("use_llm", True)),
            user_goal=body.get("user_goal"),
        )

    @app.get("/tomoe-ai/wanted-invite/policy")
    def wanted_invite_policy_get(profile: str = Query(default="tomoe1")):
        from standalone.wanted_invite import get_wanted_invite_policy, load_policy_config, VALID_POLICIES
        cfg = load_policy_config()
        return {
            "ok": True,
            "profile": profile,
            "effective_policy": get_wanted_invite_policy(profile),
            "valid_policies": list(VALID_POLICIES),
            "config": cfg,
        }

    @app.post("/tomoe-ai/wanted-invite/policy")
    def wanted_invite_policy_set(body: dict = Body(...)):
        from standalone.wanted_invite import save_policy_config
        cfg = save_policy_config(
            friend_invitation=body.get("friend_invitation"),
            profile=body.get("profile"),
            auto_watch=body.get("auto_watch"),
            poll_interval_s=body.get("poll_interval_s"),
        )
        return {"ok": True, "config": cfg}

    @app.post("/tomoe-ai/wanted-invite/check")
    async def wanted_invite_check(body: dict = Body(default={})):
        body = body or {}
        return await asyncio.to_thread(
            check_and_accept_wanted_invite,
            profile=str(body.get("profile") or "tomoe1"),
            policy=body.get("policy"),
        )
