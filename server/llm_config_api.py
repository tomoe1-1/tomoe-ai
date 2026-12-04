"""LLM API 配置、上游模型探测与能力体检路由（挂载于 :22271 控制服务）。

提供给 tomoe-bot 客户端的统一 API 管理接口：
- GET  /tomoe-ai/llm/config       读取脱敏后的当前大模型 API 配置
- POST /tomoe-ai/llm/config       原子保存 webui/llm_config.json 并通知 :22300 热重载
- POST /tomoe-ai/llm/fetch-models 实时拉取指定 Base URL / Key 的上游 /models 列表
- POST /tomoe-ai/llm/test         一键测试对话、原生工具调用（干活）与带教离散 JSON 能力
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Optional

from .llm_provider_chain import (
    DEFAULT_CONFIG,
    NO_PROXY_OPENER,
    activate_llm_profile,
    build_default_chain,
    delete_llm_profile,
    load_llm_config,
    public_llm_config,
    save_llm_config,
    save_llm_profile,
    test_llm_endpoint,
)


def _notify_chat_gateway_reload(chat_gateway_url: str = "http://127.0.0.1:22300") -> dict[str, Any]:
    """尽力通知本地 :22300 chat_server 热重载配置（未运行时静默忽略）。"""
    url = chat_gateway_url.rstrip("/") + "/config/reload"
    req = urllib.request.Request(
        url,
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with NO_PROXY_OPENER.open(req, timeout=2.5) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return {"reloaded": True, "gateway_response": json.loads(raw)}
    except Exception as exc:  # noqa: BLE001
        return {"reloaded": False, "note": str(exc)[:200]}


def attach_routes(app, *, config_path: Optional[Path] = None, chat_gateway_url: str = "http://127.0.0.1:22300") -> None:
    from fastapi import Body, HTTPException

    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG

    @app.get("/tomoe-ai/llm/config")
    def llm_config_get():
        cfg = load_llm_config(config_path=cfg_path)
        return {"ok": True, **public_llm_config(cfg, config_path=cfg_path)}

    @app.post("/tomoe-ai/llm/config")
    def llm_config_set(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(400, "body must be object")
        try:
            saved = save_llm_config(body, config_path=cfg_path)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        gw = _notify_chat_gateway_reload(chat_gateway_url)
        return {
            "ok": True,
            **public_llm_config(saved, config_path=cfg_path),
            "chat_gateway": gw,
        }

    @app.post("/tomoe-ai/llm/fetch-models")
    def llm_fetch_models(body: dict = Body(default={})):
        override = body if isinstance(body, dict) and body else None
        chain = build_default_chain(config_path=cfg_path, config_override=override)
        res = chain.fetch_models(timeout=12.0)
        return res

    @app.post("/tomoe-ai/llm/test")
    def llm_test(body: dict = Body(default={})):
        body = body if isinstance(body, dict) else {}
        override = {
            k: body[k]
            for k in (
                "provider", "base_url", "api_key", "model", "agent_model",
                "teacher_model", "models", "timeout", "teacher_timeout",
            )
            if k in body
        }
        return test_llm_endpoint(
            config_override=override or None,
            test_tools=bool(body.get("test_tools", True)),
            test_teacher=bool(body.get("test_teacher", True)),
            config_path=cfg_path,
        )

    @app.post("/tomoe-ai/llm/profiles")
    def llm_profile_save(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(400, "body must be object")
        try:
            saved = save_llm_profile(body, config_path=cfg_path)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"ok": True, **public_llm_config(saved, config_path=cfg_path)}

    @app.post("/tomoe-ai/llm/profiles/{name}/activate")
    def llm_profile_activate(name: str):
        try:
            saved = activate_llm_profile(name, config_path=cfg_path)
        except ValueError as exc:
            raise HTTPException(404, str(exc))
        gw = _notify_chat_gateway_reload(chat_gateway_url)
        return {"ok": True, **public_llm_config(saved, config_path=cfg_path), "chat_gateway": gw}

    @app.delete("/tomoe-ai/llm/profiles/{name}")
    def llm_profile_delete(name: str):
        saved = delete_llm_profile(name, config_path=cfg_path)
        return {"ok": True, **public_llm_config(saved, config_path=cfg_path)}
