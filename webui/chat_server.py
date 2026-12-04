"""Tomoe chat 服务（端口 22300）— 直连 Kilo 免费池 / 可选本地 OFM。

启动:
    python F:/tomoe-ai/webui/chat_server.py
访问:
    http://127.0.0.1:22300/   (网页前端)
    http://127.0.0.1:22300/health
    GET  http://127.0.0.1:22300/models
    POST http://127.0.0.1:22300/chat
配置:
    F:/tomoe-ai/webui/llm_config.json  （可用环境变量 TOMOE_LLM_* 覆盖）

provider=kilo: 直连 https://api.kilo.ai/api/gateway，免费池无需 Key；
provider=ofm:  走本地独立服务 http://127.0.0.1:18900/v1。
额度用完 / 429 / 503 / unavailable 时自动顺延 models 链。
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

WEBUI_DIR = Path(__file__).resolve().parent
PORT = 22300
CONFIG_PATH = WEBUI_DIR / "llm_config.json"

KILO_DEFAULT_BASE = "https://api.kilo.ai/api/gateway"
OFM_DEFAULT_BASE = "http://127.0.0.1:18900/v1"
KILO_UA = "dsh-our-free-model"

# --- 阴阳师游戏控制代理（转发到 22271 控制服务）---
CONTROL_BASE = "http://127.0.0.1:22271"
CONTROL_TIMEOUT = 30

SYSTEM_PROMPT = (
    "你是阴阳师自动游戏工作台。你可以查看任务列表、启动/停止游戏任务、查看运行进度。"
    "当用户要求玩阴阳师时，先执行对应的游戏系统动作，并严格依据「游戏系统返回」的真实结果回复。"
    "如果游戏系统返回失败（如未识别任务、任务被拒绝、运行出错），你必须如实告诉用户失败原因和后续做法，"
    "绝对禁止编造「已完成」「已启动」「已停止」等虚假结果。不要回复「无法」。"
    "请始终直接用简体中文回复，不要输出英文思考过程，不要复述用户原话。同时保留原有的图片理解能力。"
)

# 指令词 -> 动作映射
RUN_WORDS = ("玩", "继续", "开始", "打一局", "跑一局", "启动", "开一局", "帮我玩", "现在玩", "开始玩", "接着玩")
STOP_WORDS = ("停止", "暂停")
TASKS_WORDS = ("任务列表", "有哪些任务", "看看任务")
STATUS_WORDS = ("状态", "进度", "运行情况", "跑得怎么样")

app = FastAPI(title="Tomoe Chat (kilo/ofm)", version="3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# LLM 配置
# ---------------------------------------------------------------------------

def _load_llm_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "provider": "kilo",
        "base_url": KILO_DEFAULT_BASE,
        "api_key": "",
        "model": "",
        "models": [],
        "timeout": 120,
        "supports_vision": True,
        "ofm_base_url": OFM_DEFAULT_BASE,
        "ofm_settings_path": r"F:\ofm-data\settings.json",
    }
    if CONFIG_PATH.exists():
        try:
            text = CONFIG_PATH.read_text(encoding="utf-8-sig")
            disk = json.loads(text)
            if isinstance(disk, dict):
                cfg.update({k: disk[k] for k in list(cfg.keys()) if k in disk})
                for k, v in disk.items():
                    if k not in cfg:
                        cfg[k] = v
                # legacy settings_path -> ofm_settings_path
                if disk.get("settings_path") and not disk.get("ofm_settings_path"):
                    cfg["ofm_settings_path"] = disk["settings_path"]
        except Exception as e:  # noqa: BLE001
            print(f"[init] warn: failed to read {CONFIG_PATH}: {e}", flush=True)

    # env overrides
    if os.environ.get("TOMOE_LLM_PROVIDER"):
        cfg["provider"] = os.environ["TOMOE_LLM_PROVIDER"].strip().lower()
    if os.environ.get("TOMOE_LLM_BASE_URL"):
        cfg["base_url"] = os.environ["TOMOE_LLM_BASE_URL"].rstrip("/")
    if os.environ.get("TOMOE_LLM_API_KEY"):
        cfg["api_key"] = os.environ["TOMOE_LLM_API_KEY"]
    if os.environ.get("TOMOE_LLM_MODEL"):
        cfg["model"] = os.environ["TOMOE_LLM_MODEL"]
    if os.environ.get("TOMOE_LLM_TIMEOUT"):
        try:
            cfg["timeout"] = float(os.environ["TOMOE_LLM_TIMEOUT"])
        except ValueError:
            pass
    if os.environ.get("TOMOE_LLM_SUPPORTS_VISION") is not None:
        cfg["supports_vision"] = os.environ["TOMOE_LLM_SUPPORTS_VISION"].strip().lower() in (
            "1", "true", "yes", "on",
        )

    provider = str(cfg.get("provider") or "kilo").strip().lower()
    if provider in ("openai", "custom", "openai_compatible", "openai-compatible", "api"):
        provider = "openai"
    elif provider not in ("kilo", "ofm"):
        provider = "kilo"
    cfg["provider"] = provider

    # resolve effective base_url by provider when user left defaults / empty
    if provider == "openai":
        cfg["base_url"] = str(cfg.get("base_url") or "").strip().rstrip("/")
    elif provider == "kilo":
        bu = str(cfg.get("base_url") or "").rstrip("/")
        # if still pointing at local ofm, force kilo default
        if (not bu) or ("127.0.0.1:18900" in bu) or ("localhost:18900" in bu):
            cfg["base_url"] = str(cfg.get("kilo_base_url") or KILO_DEFAULT_BASE).rstrip("/")
        else:
            cfg["base_url"] = bu
    else:
        ofm_bu = str(cfg.get("ofm_base_url") or OFM_DEFAULT_BASE).rstrip("/")
        bu = str(cfg.get("base_url") or "").rstrip("/")
        if (not bu) or ("api.kilo.ai" in bu) or bu == KILO_DEFAULT_BASE:
            cfg["base_url"] = ofm_bu
        else:
            cfg["base_url"] = bu

    # ofm: auto-read forwardKey if api_key empty
    if provider == "ofm" and not cfg.get("api_key"):
        key_candidates = [
            Path(r"F:\ofm-data\settings.json"),
            Path.home() / ".our-free-model" / "settings.json",
        ]
        if cfg.get("ofm_settings_path"):
            key_candidates.insert(0, Path(str(cfg["ofm_settings_path"])))
        if cfg.get("settings_path"):
            key_candidates.insert(0, Path(str(cfg["settings_path"])))
        for p in key_candidates:
            try:
                if p.exists():
                    data = json.loads(p.read_text(encoding="utf-8-sig"))
                    fk = data.get("forwardKey") or data.get("forward_key") or ""
                    if fk:
                        cfg["api_key"] = fk
                        cfg["_key_source"] = str(p)
                        break
            except Exception:  # noqa: BLE001
                continue

    return cfg


LLM_CFG = _load_llm_config()
print(
    f"[init] provider={LLM_CFG['provider']} base_url={LLM_CFG['base_url']} "
    f"model={LLM_CFG.get('model') or '(unset)'} "
    f"key={'set' if LLM_CFG.get('api_key') else ('n/a' if LLM_CFG['provider'] == 'kilo' else 'MISSING')} "
    f"key_src={LLM_CFG.get('_key_source', 'config/env')}",
    flush=True,
)


def _openai_url(path: str) -> str:
    base = str(LLM_CFG["base_url"]).rstrip("/")
    if not path.startswith("/"):
        path = "/" + path
    # ofm base ends with /v1; kilo gateway base has no /v1 suffix
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[3:]  # drop leading /v1
    return base + path


# 免费大模型池强制不走系统代理（HTTP_PROXY/HTTPS_PROXY）。
# ProxyHandler({}) 会让 opener 不安装任何代理处理器，请求直连上游。
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _openai_request(method: str, path: str, body: dict | None = None, timeout: float | None = None):
    url = _openai_url(path)
    data = None
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": KILO_UA if LLM_CFG.get("provider") == "kilo" else "tomoe-chat-server",
    }
    key = (LLM_CFG.get("api_key") or "").strip()
    # kilo free pool: no key required; still send Bearer if user set one
    if key:
        headers["Authorization"] = f"Bearer {key}"
    elif LLM_CFG.get("provider") == "ofm":
        headers["Authorization"] = "Bearer "
    if body is not None:
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t = timeout if timeout is not None else float(LLM_CFG.get("timeout") or 120)
    with NO_PROXY_OPENER.open(req, timeout=t) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def _extract_model_rows(data: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(data, dict):
        for m in data.get("data") or []:
            if isinstance(m, dict) and m.get("id"):
                rows.append(m)
            elif isinstance(m, str) and m.strip():
                rows.append({"id": m.strip()})
    return rows


def _is_kilo_free_row(row: dict[str, Any]) -> bool:
    if row.get("isFree") is True:
        return True
    mid = str(row.get("id") or "")
    # fallback: id ends with :free or known free routers
    if mid.endswith(":free") or mid.endswith("-free") or mid in ("kilo-auto/free", "openrouter/free"):
        return True
    return False


def _prefer_vision_first(ids: list[str]) -> list[str]:
    """视觉优先，其次快速对话模，再 auto；content-safety / ultra 往后放。"""
    vision, fast, auto, rest, demote = [], [], [], [], []
    for mid in ids:
        low = mid.lower()
        if any(k in low for k in ("content-safety", "ultra-550", "ultra:")):
            demote.append(mid)
        elif any(k in low for k in ("-vl", "vl:", "vision", "omni")):
            vision.append(mid)
        elif any(k in low for k in ("lightning", "ling-", "flash", "glyph", "flint", "lfm")):
            fast.append(mid)
        elif mid in ("kilo-auto/free", "openrouter/free") or ("auto" in low and mid.endswith("/free")):
            auto.append(mid)
        else:
            rest.append(mid)
    return vision + fast + auto + rest + demote


def _fetch_upstream_models(timeout: float = 20.0) -> tuple[list[dict[str, Any]], list[str]]:
    """返回 (raw_rows_filtered, id_list)。kilo 仅 isFree；ofm 全量。"""
    data = _openai_request("GET", "/models", timeout=timeout)
    rows = _extract_model_rows(data)
    if LLM_CFG.get("provider") == "kilo":
        rows = [r for r in rows if _is_kilo_free_row(r)]
    ids = []
    for r in rows:
        mid = str(r.get("id") or "").strip()
        if mid and mid not in ids:
            ids.append(mid)
    return rows, ids


def _ensure_model_chain_from_upstream(persist: bool = True) -> None:
    """models 为空时从上游拉免费列表填默认链；并设定默认 model。"""
    models = LLM_CFG.get("models") or []
    if isinstance(models, str):
        models = [x.strip() for x in models.split(",") if x.strip()]
    if not isinstance(models, list):
        models = []
    models = [str(m).strip() for m in models if str(m).strip()]

    if models and LLM_CFG.get("model"):
        LLM_CFG["models"] = models
        return

    try:
        _rows, ids = _fetch_upstream_models(timeout=25)
    except Exception as e:  # noqa: BLE001
        print(f"[init] warn: fetch upstream models failed: {e}", flush=True)
        if not models and LLM_CFG.get("provider") == "kilo":
            # hard fallback so chat still has a chain
            models = [
                "nvidia/nemotron-3.5-super-vl:free",
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                "kilo-auto/free",
                "nvidia/nemotron-3.5-lightning:free",
                "inclusionai/ling-3.1-flash-1019-free",
            ]
            LLM_CFG["models"] = models
            if not LLM_CFG.get("model"):
                LLM_CFG["model"] = models[0]
        return

    ids = _prefer_vision_first(ids)
    if not models:
        models = ids[:]
    LLM_CFG["models"] = models
    if not LLM_CFG.get("model") and models:
        LLM_CFG["model"] = models[0]
    print(
        f"[init] model chain filled ({len(models)}): default={LLM_CFG.get('model')}; "
        f"sample={models[:8]}",
        flush=True,
    )

    if persist and CONFIG_PATH.exists():
        try:
            disk = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
            if isinstance(disk, dict):
                # only fill empties; don't clobber user choices
                changed = False
                if not disk.get("models"):
                    disk["models"] = models
                    changed = True
                if not disk.get("model") and LLM_CFG.get("model"):
                    disk["model"] = LLM_CFG["model"]
                    changed = True
                if changed:
                    CONFIG_PATH.write_text(
                        json.dumps(disk, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    print(f"[init] wrote default model chain into {CONFIG_PATH}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[init] warn: persist models failed: {e}", flush=True)


_ensure_model_chain_from_upstream(persist=True)

_HEALTH_LOCK = threading.Lock()
_HEALTH_TTL = 60.0
_HEALTH_REFRESHING = False
_HEALTH_CACHE: dict[str, Any] = {
    "reachable": bool(LLM_CFG.get("models")),
    "models": list(LLM_CFG.get("models") or []),
    "error": None,
    # 设为 0.0 让首次 /health 立即触发后台真实探测，避免主 API 密钥已吊销却假绿 60 秒
    "checked_at": 0.0,
}


def _probe_upstream() -> dict[str, Any]:
    out: dict[str, Any] = {"reachable": False, "models": [], "error": None}
    try:
        _rows, ids = _fetch_upstream_models(timeout=8)
        out["reachable"] = True
        out["models"] = ids
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    return out


def _refresh_health_cache_bg() -> None:
    global _HEALTH_REFRESHING
    try:
        probe = _probe_upstream()
        with _HEALTH_LOCK:
            _HEALTH_CACHE.update(probe)
            _HEALTH_CACHE["checked_at"] = time.time()
    finally:
        with _HEALTH_LOCK:
            _HEALTH_REFRESHING = False


def _get_health_probe(force: bool = False) -> dict[str, Any]:
    global _HEALTH_REFRESHING
    if force:
        probe = _probe_upstream()
        with _HEALTH_LOCK:
            _HEALTH_CACHE.update(probe)
            _HEALTH_CACHE["checked_at"] = time.time()
            return dict(_HEALTH_CACHE)
    with _HEALTH_LOCK:
        stale = (time.time() - float(_HEALTH_CACHE.get("checked_at") or 0.0)) > _HEALTH_TTL
        if stale and not _HEALTH_REFRESHING:
            _HEALTH_REFRESHING = True
            threading.Thread(target=_refresh_health_cache_bg, daemon=True).start()
        return dict(_HEALTH_CACHE)


# ---------------------------------------------------------------------------
# 游戏控制代理（保留原行为）
# ---------------------------------------------------------------------------

def _proxy_control(method: str, path: str, body=None):
    """转发到 22271 控制服务并解析 JSON，失败时返回 {'ok': False, ...}。"""
    url = CONTROL_BASE + path
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=CONTROL_TIMEOUT) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw": raw}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(raw)
        except json.JSONDecodeError:
            detail = {"raw": raw}
        return {"ok": False, "status": e.code, "error": detail}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}


def _proxy_error(resp) -> bool:
    return isinstance(resp, dict) and resp.get("ok") is False


_TASK_ALIASES = None  # 懒加载: {中文名/英文标识 -> task 标识}


def _load_task_aliases():
    """从控制服务拉取任务列表，建立 中文名/英文标识 -> task 的映射。"""
    global _TASK_ALIASES
    try:
        data = _proxy_control("GET", "/tomoe-ai/tasks")
        m = {}
        for t in (data.get("tasks") or []):
            m[t["name"]] = t["task"]
            m[t["task"]] = t["task"]
        _TASK_ALIASES = m
    except Exception:  # noqa: BLE001
        _TASK_ALIASES = {}


def _resolve_task(text: str):
    """从用户文本中识别任务：返回 task 标识或 None。"""
    if _TASK_ALIASES is None:
        _load_task_aliases()
    for name, task in (_TASK_ALIASES or {}).items():
        if name and name in text:
            return task
    return None


def _game_status_data():
    """聚合 /tomoe-ai/runs 与最新 run 详情/事件。"""
    data = _proxy_control("GET", "/tomoe-ai/runs")
    if _proxy_error(data):
        return data
    runs = data.get("runs") or []
    out = {"runs": runs}
    if runs:
        latest = runs[0]
        run_id = latest.get("id")
        if run_id:
            out["latest"] = _proxy_control(
                "GET", f"/tomoe-ai/runs/{urllib.parse.quote(str(run_id))}")
            out["events"] = _proxy_control(
                "GET", f"/tomoe-ai/runs/{urllib.parse.quote(str(run_id))}/events?since=0")
    return out


def _run_game_command(action: str, task: str):
    """执行游戏控制动作，返回真实执行结果（dict）。"""
    if action == "tasks":
        return _proxy_control("GET", "/tomoe-ai/tasks")
    if action == "status":
        return _game_status_data()
    if not task:
        return {"ok": False, "error": "未识别到具体任务，请指定任务名（例如：玩地域鬼王）"}
    task_q = urllib.parse.quote(task)
    if action == "run":
        return _proxy_control(
            "POST", f"/tomoe-ai/tasks/{task_q}/run",
            {"mode": "model", "config": "tomoe1",
             "allow_experimental": True, "max_actions": 500})
    if action == "stop":
        return _proxy_control("GET", f"/tomoe-ai/tasks/{task_q}/stop")
    return {"ok": False, "error": f"未知动作: {action}"}


def _parse_game_command(text: str):
    """解析游戏指令，返回 (action, task) 或 None（未命中指令保持纯对话）。"""
    if not text:
        return None
    t = text.strip()
    if any(w in t for w in STATUS_WORDS):
        return ("status", None)
    if any(w in t for w in TASKS_WORDS):
        return ("tasks", None)
    if any(w in t for w in RUN_WORDS + STOP_WORDS):
        action = "run" if any(w in t for w in RUN_WORDS) else "stop"
        return (action, _resolve_task(t))
    return None


# ---------------------------------------------------------------------------
# 消息规范化（OpenAI 多模态）
# ---------------------------------------------------------------------------

def _file_to_data_url(path_or_data: str) -> str:
    if path_or_data.startswith("data:"):
        return path_or_data
    p = Path(path_or_data)
    if not p.exists():
        raise ValueError("image must be data URL or an existing file path")
    raw = p.read_bytes()
    suf = p.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(suf, "image/png")
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _normalize_messages_openai(messages: list) -> tuple[list, int]:
    """把现有 /chat JSON 转成 OpenAI chat/completions messages；返回 (msgs, image_count)。"""
    out = []
    image_count = 0
    for m in messages:
        role = m.get("role", "user")
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": role, "content": c})
            continue
        parts = []
        for p in (c or []):
            typ = p.get("type")
            if typ == "text":
                parts.append({"type": "text", "text": p.get("text", "")})
            elif typ == "image_url":
                url = p.get("image_url")
                if isinstance(url, dict):
                    url = url.get("url", "")
                url = _file_to_data_url(str(url))
                parts.append({"type": "image_url", "image_url": {"url": url}})
                image_count += 1
            elif typ == "image":
                url = _file_to_data_url(str(p.get("image", "")))
                parts.append({"type": "image_url", "image_url": {"url": url}})
                image_count += 1
        if len(parts) == 1 and parts[0].get("type") == "text":
            out.append({"role": role, "content": parts[0]["text"]})
        else:
            out.append({"role": role, "content": parts})
    return out, image_count


def _extract_user_text(messages_openai: list) -> str:
    user_text = ""
    for m in messages_openai:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            user_text += c + "\n"
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text":
                    user_text += p.get("text", "") + "\n"
    return user_text


def _is_retryable_upstream_error(exc: Exception) -> bool:
    """429 / unavailable / quota / 下架模型类错误可顺延下一模型。"""
    msg = str(exc).lower()
    keys = (
        "429", "502", "503", "504", "rate limit", "rate_limit", "quota", "capacity",
        "unavailable", "overloaded", "too many requests",
        "model is unavailable", "no available", "resource_exhausted",
        "exceeded", "限流", "额度", "配额", "paid_model_auth_required",
        "not on the free pool", "content 为空", "empty content",
        "timed out", "timeout", "model_not_found", "does not exist",
    )
    return any(k in msg for k in keys)


def _is_provider_auth_fatal(exc: Exception) -> bool:
    msg = str(exc).lower()
    if "paid_model_auth_required" in msg or "not on the free pool" in msg:
        return False
    return any(
        k in msg
        for k in (
            "key_revoked",
            "invalid_api_key",
            "incorrect api key",
            "authentication_error",
            "api key has been revoked",
            "llm_proxy_not_configured",
            "promotion_model_limit_reached",
            "free usage limit reached",
            "insufficient_quota",
        )
    )


def _model_chain(start: str | None) -> list[str]:
    """以用户所选（或默认）为起点，接 llm_config.models / fallback 有序列表，去重保序。"""
    req_start = (start or "").strip()
    if LLM_CFG.get("provider") == "kilo" and req_start and "/" not in req_start:
        req_start = ""
    start = req_start or (LLM_CFG.get("model") or "").strip()
    chain_src = LLM_CFG.get("models") or LLM_CFG.get("fallback") or []
    if isinstance(chain_src, str):
        chain_src = [x.strip() for x in chain_src.split(",") if x.strip()]
    if not isinstance(chain_src, list):
        chain_src = []
    chain: list[str] = []
    if start:
        chain.append(start)
    for m in chain_src:
        m = str(m).strip()
        if m and m not in chain:
            chain.append(m)
    return chain


def _call_chat_completions(
    messages: list,
    max_tokens: int,
    temperature: float | None = None,
    model: str | None = None,
) -> tuple[str, str, str, list[str]]:
    """返回 (reply, reasoning, used_model, tried_models)。遇 401 吊销/429/额度/空正文自动顺延 models 链并支持回退 Kilo。"""
    if LLM_CFG.get("provider") == "ofm" and not LLM_CFG.get("api_key"):
        raise RuntimeError("未找到 API Key（llm_config.json / 环境变量 / ofm settings.json forwardKey）")

    chain = _model_chain(model)
    if not chain:
        raise RuntimeError("未指定 model：请在请求 body.model 传入，或在 llm_config.json 配置 model / models")

    tried: list[str] = []
    last_err: Exception | None = None
    last_reasoning: tuple[str, str] | None = None
    for mid in chain:
        tried.append(mid)
        eff_temp = temperature
        if eff_temp is not None:
            bare_mid = str(mid or "").strip().lower().rsplit("/", 1)[-1].split(":", 1)[0]
            if any(
                bare_mid == p or bare_mid.startswith(p + "-") or bare_mid.startswith(p + ".")
                for p in ("kimi-for-coding", "kimi-k2.5", "kimi-k2-thinking", "o1", "o3", "o4", "gpt-5")
            ):
                eff_temp = 1.0
        body: dict[str, Any] = {
            "model": mid,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if eff_temp is not None:
            body["temperature"] = eff_temp
        # 免费推理模常先烧 reasoning tokens；过小的 max_tokens 易只剩空 content
        if LLM_CFG.get("provider") == "kilo" and 96 < int(body.get("max_tokens") or 0) < 512:
            body["max_tokens"] = 512
        try:
            try:
                data = _openai_request("POST", "/chat/completions", body)
            except urllib.error.HTTPError as e:
                raw = e.read().decode("utf-8", errors="replace")
                if e.code == 400 and "temperature" in raw.lower() and "temperature" in body:
                    low_raw = raw.lower()
                    if any(k in low_raw for k in ("only 1", "must be 1", "1 is allowed")) and body.get("temperature") != 1.0:
                        body["temperature"] = 1.0
                    else:
                        body.pop("temperature", None)
                    try:
                        data = _openai_request("POST", "/chat/completions", body)
                    except urllib.error.HTTPError as e2:
                        raw = e2.read().decode("utf-8", errors="replace")
                        e = e2
                        data = None
                else:
                    data = None
                if data is None:
                    err = RuntimeError(f"上游 HTTP {e.code}: {raw[:800]}")
                    if _is_provider_auth_fatal(err):
                        last_err = err
                        print(f"[chat] provider auth fatal on {mid}: {err}", flush=True)
                        break  # 整条主供应商密钥已失效，立即跳去 Kilo 回退
                    if e.code in (404, 429, 502, 503, 504) or _is_retryable_upstream_error(err):
                        last_err = err
                        print(f"[chat] model={mid} retryable: {err}", flush=True)
                        continue
                    raise err from e

            choices = data.get("choices") or []
            if not choices:
                err = RuntimeError(f"上游无 choices: {json.dumps(data, ensure_ascii=False)[:500]}")
                if _is_retryable_upstream_error(err):
                    last_err = err
                    continue
                raise err
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                texts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        texts.append(part.get("text", ""))
                    elif isinstance(part, str):
                        texts.append(part)
                content = "".join(texts)
            reasoning_raw = msg.get("reasoning") or msg.get("reasoning_content") or ""
            reasoning_text = reasoning_raw.strip() if isinstance(reasoning_raw, str) else ""
            # 若只返回 reasoning 而 content 为空，优先顺延下一模型，避免把英文思考伪装为最终答复
            if content is None or (isinstance(content, str) and not content.strip()):
                alt = reasoning_text or (msg.get("refusal") if isinstance(msg.get("refusal"), str) else "")
                if alt.strip() and last_reasoning is None:
                    last_reasoning = (alt.strip(), mid)
                err = RuntimeError(
                    f"上游 content 为空: {json.dumps(choices[0], ensure_ascii=False)[:500]}"
                )
                last_err = err
                print(f"[chat] model={mid} empty content (reasoning_only={bool(alt.strip())}), try next", flush=True)
                continue
            return str(content), reasoning_text, mid, tried
        except Exception as e:  # noqa: BLE001
            if _is_provider_auth_fatal(e):
                last_err = e
                break
            if _is_retryable_upstream_error(e):
                last_err = e
                print(f"[chat] model={mid} retryable: {e}", flush=True)
                continue
            raise

    # 主供应商（如 openai / ofm）全部失败或密钥被吊销时，若开启 fallback_to_kilo 则平滑回退 Kilo 免费池
    if LLM_CFG.get("provider") != "kilo" and bool(LLM_CFG.get("fallback_to_kilo", True)):
        kilo_base = str(LLM_CFG.get("kilo_base_url") or KILO_DEFAULT_BASE).rstrip("/")
        kilo_models = [
            str(m).strip()
            for m in (LLM_CFG.get("kilo_models") or [
                "baidu/ernie-5.5-flash-preview:free",
                "kilo-auto/free",
                "nvidia/nemotron-3.5-super-vl:free",
                "stealth/glyph-cluster",
            ])
            if str(m).strip() and str(m).strip() != "reflection/beam-free"
        ]
        for kmid in kilo_models:
            tried.append(f"kilo/{kmid}")
            kbody: dict[str, Any] = {
                "model": kmid,
                "messages": messages,
                "max_tokens": max(int(max_tokens or 512), 512) if int(max_tokens or 0) > 96 else int(max_tokens or 96),
                "stream": False,
            }
            if temperature is not None:
                kbody["temperature"] = temperature
            try:
                kreq = urllib.request.Request(
                    kilo_base + "/chat/completions",
                    data=json.dumps(kbody, ensure_ascii=False).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        "User-Agent": KILO_UA,
                    },
                    method="POST",
                )
                with NO_PROXY_OPENER.open(kreq, timeout=float(LLM_CFG.get("timeout") or 45)) as kresp:
                    kdata = json.loads(kresp.read().decode("utf-8", errors="replace"))
                kmsg = ((kdata.get("choices") or [{}])[0]).get("message") or {}
                kcontent = kmsg.get("content") or ""
                if isinstance(kcontent, list):
                    kcontent = "".join(
                        p.get("text", "") if isinstance(p, dict) else str(p)
                        for p in kcontent
                    )
                kreason = str(kmsg.get("reasoning") or kmsg.get("reasoning_content") or "").strip()
                if isinstance(kcontent, str) and kcontent.strip():
                    return kcontent, kreason, f"kilo/{kmid}", tried
                last_err = RuntimeError(f"kilo/{kmid} content 为空")
            except urllib.error.HTTPError as ke:
                raw = ke.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"kilo/{kmid} HTTP {ke.code}: {raw[:400]}")
                print(f"[chat] fallback kilo/{kmid} failed: {last_err}", flush=True)
            except Exception as ke:  # noqa: BLE001
                last_err = ke
                print(f"[chat] fallback kilo/{kmid} failed: {ke}", flush=True)

    if last_reasoning is not None:
        return "", last_reasoning[0], last_reasoning[1], tried
    raise RuntimeError(
        f"全部模型均失败（已试: {', '.join(tried)}）: {last_err}"
    )


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------


@app.get("/v1/models")
@app.get("/models")
def list_models():
    """返回可选模型（kilo 只列 isFree；ofm 代理 /v1/models）。"""
    try:
        rows, ids = _fetch_upstream_models(timeout=20)
        # if in-memory chain has extras not in listing, append as plain ids
        for mid in (LLM_CFG.get("models") or []):
            mid = str(mid).strip()
            if mid and mid not in ids:
                ids.append(mid)
                rows.append({"id": mid, "isFree": True})
        default = LLM_CFG.get("model") or (ids[0] if ids else "")
        return {
            "object": "list",
            "data": rows,
            "ids": ids,
            "default": default,
            "provider": LLM_CFG.get("provider"),
            "chain": LLM_CFG.get("models") or [],
        }
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        # fallback to configured chain
        chain = LLM_CFG.get("models") or []
        return JSONResponse(
            {
                "error": f"upstream HTTP {e.code}",
                "detail": raw[:800],
                "default": LLM_CFG.get("model") or "",
                "provider": LLM_CFG.get("provider"),
                "ids": chain,
                "data": [{"id": m, "isFree": True} for m in chain],
                "chain": chain,
            },
            status_code=200 if chain else 502,
        )
    except Exception as e:  # noqa: BLE001
        chain = LLM_CFG.get("models") or []
        if chain:
            return {
                "object": "list",
                "data": [{"id": m, "isFree": True} for m in chain],
                "ids": chain,
                "default": LLM_CFG.get("model") or "",
                "provider": LLM_CFG.get("provider"),
                "chain": chain,
                "upstream_error": str(e),
            }
        return JSONResponse(
            {"error": str(e), "default": LLM_CFG.get("model") or "", "provider": LLM_CFG.get("provider")},
            status_code=502,
        )


@app.post("/config/reload")
def reload_config():
    """热重载 webui/llm_config.json（供 :22271 配置更新后即时生效，无需重启 :22300）。"""
    global LLM_CFG
    LLM_CFG = _load_llm_config()
    _ensure_model_chain_from_upstream(persist=False)
    probe = _get_health_probe(force=True)
    return {
        "ok": True,
        "provider": LLM_CFG.get("provider"),
        "base_url": LLM_CFG.get("base_url"),
        "model": LLM_CFG.get("model") or "",
        "agent_model": LLM_CFG.get("agent_model") or LLM_CFG.get("model") or "",
        "teacher_model": LLM_CFG.get("teacher_model") or LLM_CFG.get("model") or "",
        "models": LLM_CFG.get("models") or [],
        "reachable": probe.get("reachable", False),
    }


@app.get("/health")
def health(refresh: bool = False):
    probe = _get_health_probe(force=refresh)
    prov = str(LLM_CFG.get("provider") or "kilo")
    return {
        "status": "ok" if probe["reachable"] else "degraded",
        "provider": prov,
        "model": LLM_CFG.get("model") or "",
        "agent_model": LLM_CFG.get("agent_model") or LLM_CFG.get("model") or "",
        "teacher_model": LLM_CFG.get("teacher_model") or LLM_CFG.get("model") or "",
        "models_chain_len": len(LLM_CFG.get("models") or []),
        "base_url": LLM_CFG.get("base_url"),
        "has_api_key": bool((LLM_CFG.get("api_key") or "").strip()),
        "upstream_reachable": probe["reachable"],
        "reachable": probe["reachable"],
        "upstream_error": probe.get("error"),
        "upstream_models_sample": (probe.get("models") or [])[:12],
        "supports_vision": bool(LLM_CFG.get("supports_vision", True)),
        "supports_tools": bool(LLM_CFG.get("supports_tools", True)),
        "agent_tools_enabled": bool(LLM_CFG.get("agent_tools_enabled", True)),
        "port": PORT,
        "note": "custom openai-compatible api active" if prov == "openai" else "kilo free pool may log prompts; do not send secrets",
    }


@app.get("/game/tasks")
def game_tasks(oas: str = ""):
    """任务列表（转发 22271 /tomoe-ai/tasks，可选 oas）。"""
    path = "/tomoe-ai/tasks"
    if oas:
        path += "?oas=" + urllib.parse.quote(oas)
    data = _proxy_control("GET", path)
    if _proxy_error(data):
        return JSONResponse(data, status_code=data.get("status", 502))
    model_data = _proxy_control("GET", "/tomoe-ai/task-models")
    model_map = model_data.get("models") if isinstance(model_data, dict) else {}
    if isinstance(model_map, dict):
        for row in data.get("tasks") or []:
            if isinstance(row, dict):
                row["model"] = model_map.get(row.get("task"))
        for group in data.get("groups") or []:
            for row in group.get("tasks") or []:
                if isinstance(row, dict):
                    row["model"] = model_map.get(row.get("task"))
    return data


@app.post("/game/run")
async def game_run(req: Request):
    """启动任务（转发 POST /tomoe-ai/tasks/{task}/run，body 透传）。"""
    body = await req.json()
    task = (body.get("task") or "").strip()
    if not task:
        return JSONResponse({"error": "task required"}, status_code=400)
    payload = {
        "mode": body.get("mode", "model"),
        "config": body.get("config", "tomoe1"),
        "allow_experimental": bool(body.get("allow_experimental", True)),
        "max_actions": int(body.get("max_actions", 500)),
    }
    path = f"/tomoe-ai/tasks/{urllib.parse.quote(task)}/run"
    oas = (body.get("oas") or "").strip()
    if oas:
        path += "?oas=" + urllib.parse.quote(oas)
    data = _proxy_control("POST", path, payload)
    if _proxy_error(data):
        return JSONResponse(data, status_code=data.get("status", 502))
    return data


@app.post("/game/stop")
async def game_stop(req: Request):
    """停止任务（22271 后端用 GET /tomoe-ai/tasks/{task}/stop）。"""
    body = await req.json()
    task = (body.get("task") or "").strip()
    if not task:
        return JSONResponse({"error": "task required"}, status_code=400)
    data = _proxy_control("GET", f"/tomoe-ai/tasks/{urllib.parse.quote(task)}/stop")
    if _proxy_error(data):
        return JSONResponse(data, status_code=data.get("status", 502))
    return data


@app.get("/game/status")
def game_status():
    """最近运行状态（转发 /tomoe-ai/runs 并附最新 run 详情与事件）。"""
    data = _game_status_data()
    if _proxy_error(data):
        return JSONResponse(data, status_code=data.get("status", 502))
    return data


@app.post("/chat")
async def chat(req: Request):
    body = await req.json()
    intent_mode = body.get("purpose") == "navigation_intent"
    if intent_mode and body.get("execute_commands", True):
        return JSONResponse({"error": "intent requests must disable game commands"}, status_code=400)

    messages = body.get("messages")
    max_new = int(body.get("max_tokens", 512))
    model_override = (body.get("model") or "").strip()
    if not model_override:
        try:
            model_override = (req.query_params.get("model") or "").strip()
        except Exception:  # noqa: BLE001
            model_override = ""
    if not messages:
        return JSONResponse({"error": "messages required"}, status_code=400)

    try:
        openai_msgs, image_count = _normalize_messages_openai(messages)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"invalid messages: {e}"}, status_code=400)

    if image_count > 0 and not LLM_CFG.get("supports_vision", True):
        # 若开启了 fallback_to_kilo，自动将图片轮次路由到 Kilo 免费视觉模型池
        if bool(LLM_CFG.get("fallback_to_kilo", True)) and LLM_CFG.get("provider") == "openai":
            kilo_base = str(LLM_CFG.get("kilo_base_url") or KILO_DEFAULT_BASE).rstrip("/")
            kilo_models = [
                m for m in (LLM_CFG.get("kilo_models") or [])
                if any(k in str(m).lower() for k in ("-vl", "vl:", "vision", "omni"))
            ] or ["nvidia/nemotron-3.5-super-vl:free", "kilo-auto/free"]
            t0_v = time.time()
            last_v_err = None
            for vmid in kilo_models:
                try:
                    vbody: dict[str, Any] = {
                        "model": vmid,
                        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *openai_msgs],
                        "max_tokens": max(max_new, 512),
                        "stream": False,
                    }
                    vreq = urllib.request.Request(
                        kilo_base + "/chat/completions",
                        data=json.dumps(vbody).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": KILO_UA},
                        method="POST",
                    )
                    with NO_PROXY_OPENER.open(vreq, timeout=float(LLM_CFG.get("timeout") or 45)) as vresp:
                        vdata = json.loads(vresp.read().decode("utf-8", errors="replace"))
                    vmsg = ((vdata.get("choices") or [{}])[0]).get("message") or {}
                    vcontent = vmsg.get("content") or ""
                    if isinstance(vcontent, str) and vcontent.strip():
                        return {
                            "reply": vcontent,
                            "final": vcontent,
                            "images": image_count,
                            "max_new_tokens": max_new,
                            "provider": "kilo",
                            "model": vmid,
                            "used_model": f"kilo/{vmid}",
                            "requested_model": vmid,
                            "tried_models": [vmid],
                            "latency_s": round(time.time() - t0_v, 3),
                        }
                except Exception as ve:  # noqa: BLE001
                    last_v_err = ve
                    continue
            return JSONResponse(
                {"error": f"当前主 API 不支持图片，且 Kilo 视觉回退失败：{last_v_err}"},
                status_code=502,
            )
        return JSONResponse(
            {
                "error": (
                    "当前配置的模型不支持视觉（supports_vision=false）。"
                    "请在 API 配置中开启图片自动回退 Kilo 视觉池，或换成支持多模态的模型。"
                ),
            },
            status_code=400,
        )

    # --- 游戏指令路由：命中动作指令先执行控制动作，注入真实结果 ---
    user_text = _extract_user_text(openai_msgs)
    cmd = _parse_game_command(user_text) if body.get("execute_commands", True) else None
    game_note = None
    if cmd:
        action, task = cmd
        result = _run_game_command(action, task)
        game_note = "游戏系统返回：" + json.dumps(result, ensure_ascii=False)
        if action in ("run", "stop"):
            _load_task_aliases()

    # --- system prompt 注入（当调用方已禁用指令且自带 system 时不重复拼接冲突 prompt）---
    has_system = bool(openai_msgs) and openai_msgs[0].get("role") == "system"
    final_msgs: list = []
    if not intent_mode and not (body.get("execute_commands", True) is False and has_system):
        final_msgs.append({"role": "system", "content": SYSTEM_PROMPT})
    final_msgs.extend(openai_msgs)
    if game_note:
        final_msgs.append({"role": "system", "content": game_note})

    temperature = 0.0 if intent_mode else None
    max_tokens = min(max_new, 96) if intent_mode else max_new

    t0 = time.time()
    try:
        reply, reasoning, used_model, tried_models = _call_chat_completions(
            final_msgs, max_tokens=max_tokens, temperature=temperature, model=model_override or None
        )
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        # RuntimeError from chain often embeds "已试: a, b"
        return JSONResponse({"error": msg, "tried_models": []}, status_code=502)

    out = {
        "reply": reply,
        "final": reply,
        "images": image_count,
        "max_new_tokens": max_tokens,
        "provider": LLM_CFG.get("provider"),
        "model": used_model,
        "used_model": used_model,
        "requested_model": model_override or LLM_CFG.get("model") or "",
        "tried_models": tried_models,
        "latency_s": round(time.time() - t0, 3),
    }
    if reasoning:
        out["reasoning"] = reasoning
    return out


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEBUI_DIR / "index.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
