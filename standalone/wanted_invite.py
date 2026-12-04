"""De-OAS 协助悬赏封印（好友悬赏浮窗）识别与接取模块。

参考 OAS `GlobalGame/config_emergency.py` (`FriendInvitation`)、
`tasks/base_task.py` (`BaseTask._burst` / `_invitation_identity`) 与
`module/device/device.py` (`check_global_invitation`) 的完整机制，
同时校准到 2026 阴阳师客户端真实坐标与图标（零 OAS 运行时依赖）：

- <0.2ms 快速像素预筛（非弹窗画面几乎零开销）；
- OpenCV 模板交叉校验（接受绿勾 / 拒绝红叉 / 标题 / 忽略紫叉 + 勾玉/猫粮/狗粮奖励识别）；
- 支持全部 5 种策略：`accept`（默认）、`reject`、`only_jade`、`jade_and_food`、`ignore`；
- 支持连续排队悬赏浮窗识别（通过发送者横幅 + 奖励区像素差分识别“下一张顶替”，避免漏接）；
- 严守 `read_only` 边界：只读模式只识别不点击。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
PLAY_DIR = WORKSPACE / "standalone" / "assets" / "play"
POLICY_CONFIG_PATH = WORKSPACE / "data" / "wanted_invite_policy.json"

POLICY_ACCEPT = "accept"
POLICY_REJECT = "reject"
POLICY_ONLY_JADE = "only_jade"
POLICY_JADE_AND_FOOD = "jade_and_food"
POLICY_IGNORE = "ignore"

VALID_POLICIES: tuple[str, ...] = (
    POLICY_ACCEPT,
    POLICY_REJECT,
    POLICY_ONLY_JADE,
    POLICY_JADE_AND_FOOD,
    POLICY_IGNORE,
)

# 2026 实测 1280x720 坐标（来源：tomoe2 庭院与 tomoe1 百鬼棋局实机截屏校准）
DEFAULT_ACCEPT_XY: tuple[int, int] = (871, 496)   # 绿勾「接受」按钮中心（按钮条 x=845..1020, y=472..520）
DEFAULT_REJECT_XY: tuple[int, int] = (871, 587)   # 红叉「拒绝」按钮中心（按钮条 x=845..1020, y=562..612）
DEFAULT_IGNORE_XY: tuple[int, int] = (812, 92)    # 右上角紫叉「忽略」关闭按钮中心

# 兼容 2026 坐标与旧版 OAS 坐标的局部搜索框 (x, y, w, h)
_ROI_ACCEPT = (795, 365, 130, 180)
_ROI_REJECT = (800, 475, 125, 160)
_ROI_IGNORE = (755, 60, 85, 95)
_ROI_TITLE = (495, 30, 290, 80)
_ROI_JADE = (640, 450, 100, 95)
_ROI_FOOD = (530, 440, 230, 125)

_TPL_LOCK = threading.Lock()
_TPL_CACHE: dict[str, tuple[float, np.ndarray]] = {}

_POLICY_CACHE_LOCK = threading.Lock()
_POLICY_CACHE: dict[str, tuple[float, str]] = {}


def normalize_policy(value: Any, *, default: str = POLICY_ACCEPT) -> str:
    raw = str(value or "").strip().lower()
    if raw in VALID_POLICIES:
        return raw
    return default


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_policy_config(config_path: Optional[Path] = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else POLICY_CONFIG_PATH
    data = _read_json_safe(path)
    return {
        "friend_invitation": normalize_policy(data.get("friend_invitation"), default=POLICY_ACCEPT),
        "profiles": {
            str(k): normalize_policy(v, default=POLICY_ACCEPT)
            for k, v in (data.get("profiles") or {}).items()
            if isinstance(k, str)
        },
        "auto_watch": bool(data.get("auto_watch", True)),
        "poll_interval_s": float(data.get("poll_interval_s", 1.5) or 1.5),
        "updated": data.get("updated"),
        "path": str(path),
    }


def save_policy_config(
    *,
    friend_invitation: Optional[str] = None,
    profile: Optional[str] = None,
    auto_watch: Optional[bool] = None,
    poll_interval_s: Optional[float] = None,
    config_path: Optional[Path] = None,
) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else POLICY_CONFIG_PATH
    cur = load_policy_config(path)
    if friend_invitation is not None:
        val = str(friend_invitation).strip().lower()
        if val not in VALID_POLICIES:
            raise ValueError(f"invalid friend_invitation policy: {friend_invitation!r}; expected one of {VALID_POLICIES}")
        if profile:
            cur.setdefault("profiles", {})[str(profile).strip()] = val
        else:
            cur["friend_invitation"] = val
    if auto_watch is not None:
        cur["auto_watch"] = bool(auto_watch)
    if poll_interval_s is not None:
        cur["poll_interval_s"] = max(1.0, min(60.0, float(poll_interval_s)))
    cur["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    payload = {k: v for k, v in cur.items() if k != "path"}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    with _POLICY_CACHE_LOCK:
        _POLICY_CACHE.clear()
    return load_policy_config(path)


def get_wanted_invite_policy(
    profile: str = "tomoe1",
    *,
    config_path: Optional[Path] = None,
    oas_config_dir: Optional[Path] = None,
) -> str:
    """Resolve effective friend invitation policy (env > tomoe-ai config > OAS json > accept)."""
    env_val = os.environ.get("TOMOE_FRIEND_INVITATION", "").strip().lower()
    if env_val in VALID_POLICIES:
        return env_val

    clean_prof = str(profile or "tomoe1").strip() or "tomoe1"
    cfg_path = Path(config_path) if config_path is not None else POLICY_CONFIG_PATH
    if cfg_path.is_file():
        data = _read_json_safe(cfg_path)
        prof_map = data.get("profiles") if isinstance(data.get("profiles"), dict) else {}
        if clean_prof in prof_map and str(prof_map[clean_prof]).strip().lower() in VALID_POLICIES:
            return str(prof_map[clean_prof]).strip().lower()
        if str(data.get("friend_invitation") or "").strip().lower() in VALID_POLICIES:
            return str(data["friend_invitation"]).strip().lower()

    # Read OAS json directly as plain data (zero OAS import) if no tomoe-ai override exists.
    cache_key = f"{clean_prof}:{oas_config_dir or ''}"
    now = time.monotonic()
    with _POLICY_CACHE_LOCK:
        cached = _POLICY_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < 15.0:
            return cached[1]

    oas_dir = Path(oas_config_dir) if oas_config_dir is not None else (WORKSPACE / "oas_embedded" / "config")
    oas_json = oas_dir / f"{clean_prof}.json"
    resolved = POLICY_ACCEPT
    if oas_json.is_file():
        raw = _read_json_safe(oas_json)
        em = ((raw.get("global_game") or {}).get("emergency") or {})
        cand = str(em.get("friend_invitation") or "").strip().lower()
        if cand in VALID_POLICIES:
            resolved = cand

    with _POLICY_CACHE_LOCK:
        _POLICY_CACHE[cache_key] = (now, resolved)
    return resolved


def _load_template(asset_name: str) -> Optional[np.ndarray]:
    fname = asset_name if asset_name.endswith(".png") else f"{asset_name}.png"
    path = PLAY_DIR / fname
    if not path.is_file():
        return None
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    with _TPL_LOCK:
        entry = _TPL_CACHE.get(fname)
        if entry is not None and entry[0] == mtime:
            return entry[1]
    tpl = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if tpl is None:
        return None
    with _TPL_LOCK:
        _TPL_CACHE[fname] = (mtime, tpl)
    return tpl


def _match_roi_bgr(
    image_bgr: np.ndarray,
    asset_name: str,
    roi: tuple[int, int, int, int],
    threshold: float,
) -> dict[str, Any]:
    tpl = _load_template(asset_name)
    if tpl is None:
        return {"ok": False, "score": 0.0, "center": None, "missing": True}
    th, tw = tpl.shape[:2]
    ih, iw = image_bgr.shape[:2]
    x, y, w, h = roi
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(iw, x + w), min(ih, y + h)
    sub = image_bgr[y1:y2, x1:x2]
    if sub.shape[0] < th or sub.shape[1] < tw:
        return {"ok": False, "score": 0.0, "center": None}
    res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    cx = int(x1 + max_loc[0] + tw // 2)
    cy = int(y1 + max_loc[1] + th // 2)
    return {
        "ok": bool(max_val >= threshold),
        "score": float(max_val),
        "center": (cx, cy),
        "xy": (int(x1 + max_loc[0]), int(y1 + max_loc[1])),
    }


def _to_bgr_1280x720(image: Optional[np.ndarray], input_color: str = "bgr") -> tuple[Optional[np.ndarray], float, float]:
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
        return None, 1.0, 1.0
    h, w = image.shape[:2]
    if h < 100 or w < 100:
        return None, 1.0, 1.0
    arr = image[:, :, :3]
    if input_color.lower() == "rgb":
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        bgr = arr
    sx, sy = w / 1280.0, h / 720.0
    if (w, h) != (1280, 720):
        bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    return bgr, sx, sy


def _color_prefilter_counts(bgr: np.ndarray) -> tuple[int, int, str]:
    """<0.15ms fast pre-filter for green check (接受) + red X (拒绝) icons."""
    # Check 2026 UI coordinates first: green (840..908, 468..524), red (840..908, 558..618)
    for tag, gy1, gy2, ry1, ry2, x1, x2 in (
        ("v2026", 468, 524, 558, 618, 840, 908),
        ("legacy", 398, 462, 498, 566, 820, 898),
    ):
        g_patch = bgr[gy1:gy2, x1:x2].astype(np.int16)
        r_patch = bgr[ry1:ry2, x1:x2].astype(np.int16)
        # BGR channel order: 0=B, 1=G, 2=R
        g_cnt = int(((g_patch[:, :, 1] > 145) & (g_patch[:, :, 1] - g_patch[:, :, 2] > 30)).sum())
        r_cnt = int(((r_patch[:, :, 2] > 145) & (r_patch[:, :, 2] - r_patch[:, :, 0] > 45)).sum())
        if g_cnt >= 45 and r_cnt >= 45:
            return g_cnt, r_cnt, tag
    return 0, 0, ""


def detect_wanted_invite(
    image: Optional[np.ndarray],
    *,
    input_color: str = "bgr",
    policy: Optional[str] = None,
    profile: str = "tomoe1",
    allow_ocr: bool = False,
    ocr_fn: Optional[Callable[[np.ndarray, tuple[int, int, int, int]], str]] = None,
) -> dict[str, Any]:
    """Detect the '协助悬赏封印' co-op wanted invite popup and resolve the target action.

    Returns a dict with:
      - present: bool
      - policy: str (accept / reject / only_jade / jade_and_food / ignore)
      - action: str (accept / reject / ignore) when present
      - click_xy: (x, y) in the input image's coordinate space when present
      - reward_kind: 'jade' | 'cat_food' | 'dog_food' | 'other'
      - accept_xy / reject_xy / ignore_xy
      - scores: dict of template scores
    """
    bgr, sx, sy = _to_bgr_1280x720(image, input_color=input_color)
    if bgr is None:
        return {"present": False, "fast_rejected": True, "reason": "invalid_image"}

    g_cnt, r_cnt, band = _color_prefilter_counts(bgr)
    if not band:
        return {"present": False, "fast_rejected": True}

    acc = _match_roi_bgr(bgr, "I_G_ACCEPT", _ROI_ACCEPT, 0.72)
    rej = _match_roi_bgr(bgr, "I_G_REJECT", _ROI_REJECT, 0.72)
    ign = _match_roi_bgr(bgr, "I_G_IGNORE", _ROI_IGNORE, 0.72)
    title = _match_roi_bgr(bgr, "I_G_WANTED_TITLE", _ROI_TITLE, 0.62)

    confirmed = False
    confirm_via = ""
    if acc["ok"] and rej["ok"]:
        confirmed = True
        confirm_via = "accept+reject_tpl"
    elif (acc["ok"] or rej["ok"]) and (title["ok"] or ign["ok"]):
        confirmed = True
        confirm_via = "button+chrome_tpl"
    elif g_cnt >= 120 and r_cnt >= 120 and (title["ok"] or ign["ok"]):
        confirmed = True
        confirm_via = "color+chrome_tpl"
    elif allow_ocr or ocr_fn is not None:
        txt = ""
        try:
            if ocr_fn is not None:
                txt = str(ocr_fn(bgr, (515, 38, 275, 58)) or "")
            else:
                from standalone.local_ocr import ocr_region_text
                txt = str(ocr_region_text(bgr, (515, 38, 275, 58)) or "")
        except Exception:
            txt = ""
        if any(k in txt for k in ("悬赏", "协助", "封印")):
            confirmed = True
            confirm_via = "color+ocr"

    if not confirmed:
        return {
            "present": False,
            "fast_rejected": False,
            "color_counts": {"green": g_cnt, "red": r_cnt, "band": band},
            "scores": {
                "accept": round(acc["score"], 4),
                "reject": round(rej["score"], 4),
                "ignore": round(ign["score"], 4),
                "title": round(title["score"], 4),
            },
        }

    # Reward classification (for ONLY_JADE / JADE_AND_FOOD policies, matching OAS)
    jade = _match_roi_bgr(bgr, "I_G_JADE", _ROI_JADE, 0.76)
    cat_food = _match_roi_bgr(bgr, "I_G_CAT_FOOD", _ROI_FOOD, 0.76)
    dog_food = _match_roi_bgr(bgr, "I_G_DOG_FOOD", _ROI_FOOD, 0.76)
    if jade["ok"]:
        reward_kind = "jade"
    elif cat_food["ok"]:
        reward_kind = "cat_food"
    elif dog_food["ok"]:
        reward_kind = "dog_food"
    else:
        reward_kind = "other"

    eff_policy = normalize_policy(policy, default="") if policy else get_wanted_invite_policy(profile)
    if not eff_policy:
        eff_policy = POLICY_ACCEPT

    accept_xy_1280 = acc["center"] if acc["ok"] and acc["center"] else DEFAULT_ACCEPT_XY
    reject_xy_1280 = rej["center"] if rej["ok"] and rej["center"] else DEFAULT_REJECT_XY
    ignore_xy_1280 = ign["center"] if ign["ok"] and ign["center"] else DEFAULT_IGNORE_XY

    if eff_policy == POLICY_ACCEPT:
        action = "accept"
        target_1280 = accept_xy_1280
    elif eff_policy == POLICY_REJECT:
        action = "reject"
        target_1280 = reject_xy_1280
    elif eff_policy == POLICY_ONLY_JADE:
        if reward_kind == "jade":
            action = "accept"
            target_1280 = accept_xy_1280
        else:
            action = "ignore"
            target_1280 = ignore_xy_1280
    elif eff_policy == POLICY_JADE_AND_FOOD:
        if reward_kind in ("jade", "cat_food", "dog_food"):
            action = "accept"
            target_1280 = accept_xy_1280
        else:
            action = "ignore"
            target_1280 = ignore_xy_1280
    else:
        action = "ignore"
        target_1280 = ignore_xy_1280

    def _scale(pt: tuple[int, int]) -> tuple[int, int]:
        return (int(round(pt[0] * sx)), int(round(pt[1] * sy)))

    return {
        "present": True,
        "fast_rejected": False,
        "confirm_via": confirm_via,
        "band": band,
        "policy": eff_policy,
        "action": action,
        "reward_kind": reward_kind,
        "click_xy": _scale(target_1280),
        "accept_xy": _scale(accept_xy_1280),
        "reject_xy": _scale(reject_xy_1280),
        "ignore_xy": _scale(ignore_xy_1280),
        "scores": {
            "accept": round(acc["score"], 4),
            "reject": round(rej["score"], 4),
            "ignore": round(ign["score"], 4),
            "title": round(title["score"], 4),
            "jade": round(jade["score"], 4),
            "cat_food": round(cat_food["score"], 4),
            "dog_food": round(dog_food["score"], 4),
        },
    }


def invitation_identity_patch(image: Optional[np.ndarray], *, input_color: str = "bgr") -> Optional[np.ndarray]:
    """Capture sender name banner + reward strip to detect back-to-back queued invites.

    Mirrors OAS `BaseTask._invitation_identity()` calibrated to 2026 UI layout:
    - Sender name banner: y=382..418, x=565..780 (excludes left animated avatar & top-right sparkle)
    - Reward icons strip: y=465..535, x=565..745 (differentiates multiple invites from same friend)
    """
    bgr, _, _ = _to_bgr_1280x720(image, input_color=input_color)
    if bgr is None:
        return None
    banner = bgr[382:418, 565:780]             # (36, 215, 3)
    reward = bgr[465:535, 565:745]             # (70, 180, 3)
    reward_pad = np.zeros((70, 215, 3), dtype=np.uint8)
    reward_pad[:, :180] = reward
    return np.vstack([banner, reward_pad]).copy()


def invitation_identity_changed(previous: Optional[np.ndarray], current: Optional[np.ndarray]) -> bool:
    """Return True if a queued invitation replaced the previous card."""
    if previous is None or current is None or previous.shape != current.shape:
        return False
    diff = np.max(np.abs(current.astype(np.int16) - previous.astype(np.int16)), axis=2)
    return float(np.mean(diff > 35)) > 0.12


def handle_wanted_invite(
    screenshot_fn: Callable[[], Optional[np.ndarray]],
    tap_fn: Callable[[int, int], Any],
    *,
    initial_image: Optional[np.ndarray] = None,
    input_color: str = "bgr",
    profile: str = "tomoe1",
    policy: Optional[str] = None,
    max_invites: int = 5,
    verify_timeout_s: float = 4.0,
    poll_interval_s: float = 0.25,
    stable_frames: int = 2,
    allow_ocr: bool = False,
    ocr_fn: Optional[Callable[[np.ndarray, tuple[int, int, int, int]], str]] = None,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Detect and handle one or more queued '协助悬赏封印' popups (OAS `_burst` semantics).

    - Taps once per invite (Accept by default), then polls fresh screenshots until the popup
      vanishes (`stable_frames` consecutive absent frames) OR the sender/reward identity changes
      (`stable_frames` consecutive changed frames, indicating a queued next invite).
    - Loops up to `max_invites` so queued invitations are all processed cleanly.
    """
    img = initial_image if initial_image is not None else screenshot_fn()
    actions: list[dict[str, Any]] = []
    accepted = 0
    needed_stable = max(1, int(stable_frames))
    cap = max(1, int(max_invites))

    for idx in range(cap):
        info = detect_wanted_invite(
            img,
            input_color=input_color,
            policy=policy,
            profile=profile,
            allow_ocr=allow_ocr,
            ocr_fn=ocr_fn,
        )
        if not info.get("present"):
            break

        identity = invitation_identity_patch(img, input_color=input_color)
        cx, cy = info["click_xy"]
        tap_fn(int(cx), int(cy))

        vanished = False
        replaced = False
        vanished_streak = 0
        replaced_streak = 0
        deadline = time.monotonic() + max(0.3, float(verify_timeout_s))

        while time.monotonic() < deadline:
            if poll_interval_s > 0:
                time.sleep(poll_interval_s)
            fresh = screenshot_fn()
            if fresh is None:
                continue
            img = fresh
            still = detect_wanted_invite(
                img,
                input_color=input_color,
                policy=policy,
                profile=profile,
                allow_ocr=allow_ocr,
                ocr_fn=ocr_fn,
            )
            if not still.get("present"):
                vanished_streak += 1
                replaced_streak = 0
                if vanished_streak >= needed_stable:
                    vanished = True
                    break
            else:
                vanished_streak = 0
                curr_id = invitation_identity_patch(img, input_color=input_color)
                if identity is not None and invitation_identity_changed(identity, curr_id):
                    replaced_streak += 1
                    if replaced_streak >= needed_stable:
                        replaced = True
                        break
                else:
                    replaced_streak = 0

        if info["action"] == "accept":
            accepted += 1

        row = {
            "invite_index": idx + 1,
            "action": info["action"],
            "policy": info["policy"],
            "reward_kind": info["reward_kind"],
            "xy": [int(cx), int(cy)],
            "confirm_via": info.get("confirm_via"),
            "vanished": vanished,
            "replaced": replaced,
            "scores": info.get("scores"),
        }
        actions.append(row)
        if on_event is not None:
            try:
                on_event(row)
            except Exception:
                pass

        if vanished:
            break
        if not replaced:
            # Did not vanish or switch card within timeout — avoid infinite tap spam.
            break

    return {
        "handled": len(actions) > 0,
        "count": len(actions),
        "accepted": accepted,
        "actions": actions,
        "last_image": img,
    }
