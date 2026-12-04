"""大模型供应商/模型轮换链（支持自定义 OpenAI 兼容 API + Kilo 免费池 + 本地 OFM，强制直连禁代理）。

能力：
1. 统一读取/保存 `webui/llm_config.json`（支持 `provider=openai|kilo|ofm` 与环境变量覆盖）；
2. 支持按角色选模：`chat`（对话）、`agent`（工具调用干活）、`teacher`（带教液态小模型离散选动作）；
3. 支持普通对话 `call()` 与原生 OpenAI Function Calling `call_with_tools()`；
4. 额度用完 / 429 / 503 / 超时自动顺延同供应商下一模型及备用供应商（可选回退 Kilo 免费池）；
5. 显式 `ProxyHandler({})` 禁用系统 HTTP(S)_PROXY 环境变量；可注入 `send` 函数离线单测。
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = _ROOT / "webui" / "llm_config.json"
KILO_DEFAULT = "https://api.kilo.ai/api/gateway"
OFM_DEFAULT = "http://127.0.0.1:18900/v1"
KILO_UA = "Kilo/1.0 (Tomoe free-pool client)"
OPENAI_UA = "tomoe-ai/1.0"

DEFAULT_KILO_MODELS: list[str] = [
    "baidu/ernie-5.5-flash-preview:free",
    "kilo-auto/free",
    "nvidia/nemotron-3.5-super-vl:free",
    "stealth/glyph-cluster",
    "nvidia/nemotron-3.5-lightning:free",
]

# 进程级共享熔断/降级缓存（按 (provider_name, base_url) 区分，修改配置时自动清空）
_CIRCUIT_LOCK = threading.Lock()
_SHARED_DEMOTED: dict[tuple[str, str, str], float] = {}
_SHARED_PROVIDER_AUTH_DEAD: dict[tuple[str, str], float] = {}

# 显式空 ProxyHandler：覆盖系统 HTTP_PROXY/HTTPS_PROXY，绝不经代理出网。
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

RETRY_KEYS = (
    "429", "503", "502", "504", "rate limit", "rate_limit", "quota", "capacity",
    "unavailable", "overloaded", "too many requests", "resource_exhausted",
    "exceeded", "限流", "额度", "配额", "paid_model_auth_required",
    "not on the free pool", "content 为空", "empty content", "timed out", "timeout",
    "model_not_found", "does not exist",
)

PROVIDER_AUTH_FATAL_KEYS = (
    "key_revoked",
    "invalid_api_key",
    "incorrect api key",
    "authentication_error",
    "api key has been revoked",
    "api key is invalid",
    "api key expired",
    "llm_proxy_not_configured",
)

PROVIDER_QUOTA_EXHAUSTED_KEYS = (
    "promotion_model_limit_reached",
    "free usage limit reached",
    "account_quota_exceeded",
    "insufficient_quota",
)


def is_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in RETRY_KEYS)


def is_provider_auth_error(exc: Exception) -> bool:
    """判断是否为整条供应商级的鉴权失效（如 key_revoked / invalid_api_key），而非单模型需付费。"""
    msg = str(exc).lower()
    if "paid_model_auth_required" in msg or "not on the free pool" in msg:
        return False
    if any(k in msg for k in PROVIDER_AUTH_FATAL_KEYS):
        return True
    if ("http 401" in msg or "http 403" in msg) and ("unauthorized" in msg or "revoked" in msg or "invalid" in msg):
        return True
    return False


def is_provider_quota_exhausted(exc: Exception) -> bool:
    """判断是否为整条供应商/账号级配额耗尽（如 Kilo 匿名池 PROMOTION_MODEL_LIMIT_REACHED），无需再空试该供应商其他模型。"""
    msg = str(exc).lower()
    return any(k in msg for k in PROVIDER_QUOTA_EXHAUSTED_KEYS)


def clear_shared_demotions() -> None:
    """清空进程级共享供应商/模型熔断缓存（配置更新、换 Key 或手动修复后调用）。"""
    with _CIRCUIT_LOCK:
        _SHARED_DEMOTED.clear()
        _SHARED_PROVIDER_AUTH_DEAD.clear()


def circuit_breaker_snapshot() -> dict[str, Any]:
    """返回当前未过期的供应商熔断与模型降级状态（供诊断工具查看）。"""
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        auth_dead = {
            f"{prov}@{url}": round(exp - now, 1)
            for (prov, url), exp in _SHARED_PROVIDER_AUTH_DEAD.items()
            if exp > now
        }
        demoted = {
            f"{prov}/{mid}": round(exp - now, 1)
            for (prov, _url, mid), exp in _SHARED_DEMOTED.items()
            if exp > now
        }
    return {"auth_dead_providers": auth_dead, "demoted_models": demoted}


def normalize_provider(value: Any) -> str:
    raw = str(value or "kilo").strip().lower()
    if raw in ("openai", "custom", "openai_compatible", "openai-compatible", "api"):
        return "openai"
    if raw == "ofm":
        return "ofm"
    return "kilo"


def normalize_models_list(value: Any) -> list[str]:
    if isinstance(value, str):
        items = [x.strip() for x in value.replace("\n", ",").split(",") if x.strip()]
    elif isinstance(value, (list, tuple)):
        items = [str(x).strip() for x in value if str(x).strip()]
    else:
        items = []
    out: list[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def join_openai_url(base_url: str, path: str) -> str:
    base = str(base_url or "").rstrip("/")
    if not path.startswith("/"):
        path = "/" + path
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[3:]
    return base + path


def mask_api_key(key: str) -> str:
    k = str(key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:6]}...{k[-4:]}"


def _default_config_dict() -> dict[str, Any]:
    return {
        "provider": "kilo",
        "base_url": KILO_DEFAULT,
        "api_key": "",
        "model": "",
        "agent_model": "",
        "teacher_model": "",
        "models": [],
        "profiles": [],
        "fallback_to_kilo": True,
        "kilo_base_url": KILO_DEFAULT,
        "kilo_models": list(DEFAULT_KILO_MODELS),
        "timeout": 45,
        "teacher_timeout": 20,
        "supports_vision": True,
        "supports_tools": True,
        "agent_tools_enabled": True,
        "ofm_base_url": OFM_DEFAULT,
        "ofm_settings_path": r"F:\ofm-data\settings.json",
    }


def load_llm_config(config_path=None, root=None, *, apply_env: bool = True) -> dict[str, Any]:
    """加载 `webui/llm_config.json` 并规范化字段。"""
    root_dir = Path(root) if root else _ROOT
    path = Path(config_path) if config_path else (root_dir / "webui" / "llm_config.json")
    cfg = _default_config_dict()
    if path.exists():
        try:
            disk = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(disk, dict):
                cfg.update(disk)
                if disk.get("settings_path") and not disk.get("ofm_settings_path"):
                    cfg["ofm_settings_path"] = disk["settings_path"]
        except (ValueError, OSError):
            pass

    if apply_env:
        if os.environ.get("TOMOE_LLM_PROVIDER"):
            cfg["provider"] = os.environ["TOMOE_LLM_PROVIDER"].strip()
        if os.environ.get("TOMOE_LLM_BASE_URL"):
            cfg["base_url"] = os.environ["TOMOE_LLM_BASE_URL"].strip().rstrip("/")
        if os.environ.get("TOMOE_LLM_API_KEY"):
            cfg["api_key"] = os.environ["TOMOE_LLM_API_KEY"].strip()
        if os.environ.get("TOMOE_LLM_MODEL"):
            cfg["model"] = os.environ["TOMOE_LLM_MODEL"].strip()
        if os.environ.get("TOMOE_LLM_AGENT_MODEL"):
            cfg["agent_model"] = os.environ["TOMOE_LLM_AGENT_MODEL"].strip()
        if os.environ.get("TOMOE_LLM_TEACHER_MODEL"):
            cfg["teacher_model"] = os.environ["TOMOE_LLM_TEACHER_MODEL"].strip()
        if os.environ.get("TOMOE_LLM_TIMEOUT"):
            try:
                cfg["timeout"] = float(os.environ["TOMOE_LLM_TIMEOUT"])
            except ValueError:
                pass
        if os.environ.get("TOMOE_LLM_SUPPORTS_VISION") is not None:
            cfg["supports_vision"] = os.environ["TOMOE_LLM_SUPPORTS_VISION"].strip().lower() in (
                "1", "true", "yes", "on",
            )

    cfg["provider"] = normalize_provider(cfg.get("provider"))
    cfg["base_url"] = str(cfg.get("base_url") or "").strip().rstrip("/")
    cfg["api_key"] = str(cfg.get("api_key") or "").strip()
    cfg["model"] = str(cfg.get("model") or "").strip()
    cfg["agent_model"] = str(cfg.get("agent_model") or "").strip()
    cfg["teacher_model"] = str(cfg.get("teacher_model") or "").strip()
    cfg["models"] = normalize_models_list(cfg.get("models"))
    cfg["kilo_base_url"] = str(cfg.get("kilo_base_url") or KILO_DEFAULT).strip().rstrip("/")
    cfg["kilo_models"] = normalize_models_list(cfg.get("kilo_models")) or list(DEFAULT_KILO_MODELS)
    cfg["ofm_base_url"] = str(cfg.get("ofm_base_url") or OFM_DEFAULT).strip().rstrip("/")
    cfg["fallback_to_kilo"] = bool(cfg.get("fallback_to_kilo", True))
    cfg["supports_vision"] = bool(cfg.get("supports_vision", cfg["provider"] != "openai"))
    cfg["supports_tools"] = bool(cfg.get("supports_tools", True))
    cfg["agent_tools_enabled"] = bool(cfg.get("agent_tools_enabled", True))

    try:
        cfg["timeout"] = max(5.0, min(180.0, float(cfg.get("timeout") or 45.0)))
    except (TypeError, ValueError):
        cfg["timeout"] = 45.0
    try:
        cfg["teacher_timeout"] = max(5.0, min(120.0, float(cfg.get("teacher_timeout") or 20.0)))
    except (TypeError, ValueError):
        cfg["teacher_timeout"] = 20.0

    if cfg["provider"] == "kilo":
        if (not cfg["base_url"]) or ("127.0.0.1:18900" in cfg["base_url"]) or ("localhost:18900" in cfg["base_url"]):
            cfg["base_url"] = cfg["kilo_base_url"] or KILO_DEFAULT
    elif cfg["provider"] == "ofm":
        if (not cfg["base_url"]) or ("api.kilo.ai" in cfg["base_url"]):
            cfg["base_url"] = cfg["ofm_base_url"] or OFM_DEFAULT
        if not cfg["api_key"]:
            key_candidates = [
                Path(str(cfg.get("ofm_settings_path") or r"F:\ofm-data\settings.json")),
                Path.home() / ".our-free-model" / "settings.json",
            ]
            for kp in key_candidates:
                try:
                    if kp.is_file():
                        kd = json.loads(kp.read_text(encoding="utf-8-sig"))
                        fk = str(kd.get("forwardKey") or kd.get("forward_key") or "").strip()
                        if fk:
                            cfg["api_key"] = fk
                            break
                except (ValueError, OSError):
                    continue
    return cfg


def _public_profiles(raw_profiles: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_profiles, list):
        return out
    for row in raw_profiles:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        k = str(row.get("api_key") or "").strip()
        out.append({
            "name": name,
            "provider": normalize_provider(row.get("provider")),
            "base_url": str(row.get("base_url") or ""),
            "has_api_key": bool(k),
            "api_key_masked": mask_api_key(k),
            "model": str(row.get("model") or ""),
            "agent_model": str(row.get("agent_model") or row.get("model") or ""),
            "teacher_model": str(row.get("teacher_model") or row.get("model") or ""),
            "models": normalize_models_list(row.get("models")),
            "supports_vision": bool(row.get("supports_vision", False)),
            "supports_tools": bool(row.get("supports_tools", True)),
            "timeout": float(row.get("timeout") or 45.0),
            "teacher_timeout": float(row.get("teacher_timeout") or 20.0),
        })
    return out


def public_llm_config(cfg: Mapping[str, Any], config_path: Path | None = None) -> dict[str, Any]:
    """返回脱敏后的 LLM 配置视图（绝不回传明文 api_key）。"""
    key = str(cfg.get("api_key") or "").strip()
    return {
        "provider": normalize_provider(cfg.get("provider")),
        "base_url": str(cfg.get("base_url") or ""),
        "has_api_key": bool(key),
        "api_key_masked": mask_api_key(key),
        "model": str(cfg.get("model") or ""),
        "agent_model": str(cfg.get("agent_model") or cfg.get("model") or ""),
        "teacher_model": str(cfg.get("teacher_model") or cfg.get("model") or ""),
        "models": normalize_models_list(cfg.get("models")),
        "profiles": _public_profiles(cfg.get("profiles")),
        "fallback_to_kilo": bool(cfg.get("fallback_to_kilo", True)),
        "kilo_base_url": str(cfg.get("kilo_base_url") or KILO_DEFAULT),
        "kilo_models": normalize_models_list(cfg.get("kilo_models")) or list(DEFAULT_KILO_MODELS),
        "timeout": float(cfg.get("timeout") or 45.0),
        "teacher_timeout": float(cfg.get("teacher_timeout") or 20.0),
        "supports_vision": bool(cfg.get("supports_vision", False)),
        "supports_tools": bool(cfg.get("supports_tools", True)),
        "agent_tools_enabled": bool(cfg.get("agent_tools_enabled", True)),
        "ofm_base_url": str(cfg.get("ofm_base_url") or OFM_DEFAULT),
        "config_path": str(config_path or DEFAULT_CONFIG),
    }


def save_llm_profile(profile: Mapping[str, Any], config_path=None, root=None) -> dict[str, Any]:
    """保存或更新一套命名自定义 API 配置方案（含独立脱敏保存的 api_key）。"""
    root_dir = Path(root) if root else _ROOT
    path = Path(config_path) if config_path else (root_dir / "webui" / "llm_config.json")
    cur = load_llm_config(config_path=path, root=root_dir, apply_env=False)
    name = str(profile.get("name") or "").strip()[:48]
    if not name:
        raise ValueError("配置方案名称不能为空")
    prov = normalize_provider(profile.get("provider") or cur.get("provider"))
    base_url = str(profile.get("base_url") or "").strip().rstrip("/")
    if prov == "openai" and not (base_url.startswith("http://") or base_url.startswith("https://")):
        raise ValueError("自定义 API 的 base_url 必须以 http:// 或 https:// 开头")

    existing_list = [p for p in (cur.get("profiles") or []) if isinstance(p, dict)]
    old = next((p for p in existing_list if str(p.get("name") or "").strip() == name), None)
    raw_key = str(profile.get("api_key") or "").strip()
    if profile.get("clear_api_key") is True:
        eff_key = ""
    elif raw_key and "..." not in raw_key:
        eff_key = raw_key
    elif old is not None:
        eff_key = str(old.get("api_key") or "")
    else:
        eff_key = str(cur.get("api_key") or "") if base_url == str(cur.get("base_url") or "") else ""

    models = normalize_models_list(profile.get("models"))
    model = str(profile.get("model") or (models[0] if models else "")).strip()
    agent_model = str(profile.get("agent_model") or model).strip()
    teacher_model = str(profile.get("teacher_model") or model).strip()
    for special in (model, agent_model, teacher_model):
        if special and special not in models:
            models.insert(0, special)

    entry = {
        "name": name,
        "provider": prov,
        "base_url": base_url,
        "api_key": eff_key,
        "model": model,
        "agent_model": agent_model,
        "teacher_model": teacher_model,
        "models": models,
        "supports_vision": bool(profile.get("supports_vision", False)),
        "supports_tools": bool(profile.get("supports_tools", True)),
        "timeout": max(5.0, min(180.0, float(profile.get("timeout") or 45.0))),
        "teacher_timeout": max(5.0, min(120.0, float(profile.get("teacher_timeout") or 20.0))),
    }
    new_list = [p for p in existing_list if str(p.get("name") or "").strip() != name]
    new_list.append(entry)
    cur["profiles"] = new_list[-20:]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    clear_shared_demotions()
    return cur


def activate_llm_profile(name: str, config_path=None, root=None) -> dict[str, Any]:
    """一键将已保存的自定义 API 方案切换为当前生效配置。"""
    root_dir = Path(root) if root else _ROOT
    path = Path(config_path) if config_path else (root_dir / "webui" / "llm_config.json")
    cur = load_llm_config(config_path=path, root=root_dir, apply_env=False)
    target = next(
        (p for p in (cur.get("profiles") or []) if isinstance(p, dict) and str(p.get("name") or "").strip() == name.strip()),
        None,
    )
    if target is None:
        raise ValueError(f"未找到自定义 API 方案：{name}")
    patch = dict(target)
    if not str(target.get("api_key") or "").strip():
        patch["clear_api_key"] = True
    return save_llm_config(patch, config_path=path, root=root_dir)


def delete_llm_profile(name: str, config_path=None, root=None) -> dict[str, Any]:
    """删除一套已保存的自定义 API 方案。"""
    root_dir = Path(root) if root else _ROOT
    path = Path(config_path) if config_path else (root_dir / "webui" / "llm_config.json")
    cur = load_llm_config(config_path=path, root=root_dir, apply_env=False)
    cur["profiles"] = [
        p for p in (cur.get("profiles") or [])
        if isinstance(p, dict) and str(p.get("name") or "").strip() != name.strip()
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    clear_shared_demotions()
    return cur


def save_llm_config(patch: Mapping[str, Any], config_path=None, root=None) -> dict[str, Any]:
    """合并并原子保存 `webui/llm_config.json`。未传 api_key 或传空串时默认保留现有密钥。"""
    root_dir = Path(root) if root else _ROOT
    path = Path(config_path) if config_path else (root_dir / "webui" / "llm_config.json")
    cur = load_llm_config(config_path=path, root=root_dir, apply_env=False)

    if "provider" in patch and patch["provider"] is not None:
        cur["provider"] = normalize_provider(patch["provider"])
    if "base_url" in patch and patch["base_url"] is not None:
        bu = str(patch["base_url"]).strip().rstrip("/")
        if bu:
            if not (bu.startswith("http://") or bu.startswith("https://")):
                raise ValueError("base_url 必须以 http:// 或 https:// 开头")
            cur["base_url"] = bu
        elif cur["provider"] == "kilo":
            cur["base_url"] = cur.get("kilo_base_url") or KILO_DEFAULT
        elif cur["provider"] == "ofm":
            cur["base_url"] = cur.get("ofm_base_url") or OFM_DEFAULT

    if patch.get("clear_api_key") is True:
        cur["api_key"] = ""
    elif "api_key" in patch and patch["api_key"] is not None:
        raw_key = str(patch["api_key"]).strip()
        if raw_key and "..." not in raw_key:
            cur["api_key"] = raw_key

    for field_name in ("model", "agent_model", "teacher_model"):
        if field_name in patch and patch[field_name] is not None:
            cur[field_name] = str(patch[field_name]).strip()

    if "models" in patch and patch["models"] is not None:
        cur["models"] = normalize_models_list(patch["models"])

    # 确保选定的主模型/干活模型/带教模型都在可用链里
    for special in (cur.get("model"), cur.get("agent_model"), cur.get("teacher_model")):
        if special and special not in cur["models"]:
            cur["models"].insert(0, special)
    if not cur["model"] and cur["models"]:
        cur["model"] = cur["models"][0]
    if not cur["agent_model"] and cur["model"]:
        cur["agent_model"] = cur["model"]
    if not cur["teacher_model"] and cur["model"]:
        cur["teacher_model"] = cur["model"]

    if "fallback_to_kilo" in patch and patch["fallback_to_kilo"] is not None:
        cur["fallback_to_kilo"] = bool(patch["fallback_to_kilo"])
    if "kilo_base_url" in patch and patch["kilo_base_url"]:
        cur["kilo_base_url"] = str(patch["kilo_base_url"]).strip().rstrip("/")
    if "kilo_models" in patch and patch["kilo_models"] is not None:
        km = normalize_models_list(patch["kilo_models"])
        if km:
            cur["kilo_models"] = km
    if "ofm_base_url" in patch and patch["ofm_base_url"]:
        cur["ofm_base_url"] = str(patch["ofm_base_url"]).strip().rstrip("/")
    for bfield in ("supports_vision", "supports_tools", "agent_tools_enabled"):
        if bfield in patch and patch[bfield] is not None:
            cur[bfield] = bool(patch[bfield])
    for tfield in ("timeout", "teacher_timeout"):
        if tfield in patch and patch[tfield] is not None:
            try:
                cur[tfield] = max(5.0, min(180.0, float(patch[tfield])))
            except (TypeError, ValueError):
                raise ValueError(f"{tfield} 必须为有效秒数")

    if cur["provider"] == "openai" and not cur["base_url"]:
        raise ValueError("选择 OpenAI 兼容 API 时必须填写 API Base URL")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    clear_shared_demotions()
    return cur


@dataclass
class Provider:
    name: str
    base_url: str
    models: list[str] = field(default_factory=list)
    api_key: str = ""
    user_agent: str = OPENAI_UA

    def url(self, path: str) -> str:
        return join_openai_url(self.base_url, path)


def _ordered_models_for_role(cfg: Mapping[str, Any], role: Optional[str]) -> list[str]:
    models = normalize_models_list(cfg.get("models"))
    if not models:
        if normalize_provider(cfg.get("provider")) == "kilo":
            models = list(DEFAULT_KILO_MODELS)
    role_key = {
        "teacher": "teacher_model",
        "agent": "agent_model",
        "chat": "model",
    }.get(str(role or "").lower(), "model")
    preferred = str(cfg.get(role_key) or cfg.get("model") or (models[0] if models else "")).strip()
    out: list[str] = []
    if preferred:
        out.append(preferred)
    for m in models:
        if m not in out:
            out.append(m)
    return out


def build_default_chain(
    config_path=None,
    root=None,
    *,
    role: Optional[str] = None,
    config_override: Optional[Mapping[str, Any]] = None,
) -> "ProviderChain":
    """从 `llm_config.json`（或临时覆盖配置）构造多供应商轮换链。"""
    cfg = load_llm_config(config_path=config_path, root=root)
    if isinstance(config_override, Mapping):
        merged = dict(cfg)
        for k, v in config_override.items():
            if k == "api_key" and (v is None or str(v).strip() == "" or "..." in str(v)):
                continue
            if v is not None:
                merged[k] = v
        merged["provider"] = normalize_provider(merged.get("provider"))
        merged["models"] = normalize_models_list(merged.get("models"))
        cfg = merged

    providers: list[Provider] = []
    preferred = normalize_provider(cfg.get("provider"))
    chain_models = _ordered_models_for_role(cfg, role)
    kilo_models = normalize_models_list(cfg.get("kilo_models")) or list(DEFAULT_KILO_MODELS)
    kilo_base = str(cfg.get("kilo_base_url") or KILO_DEFAULT).rstrip("/")
    default_timeout = float(
        cfg.get("teacher_timeout" if role == "teacher" else "timeout")
        or (20.0 if role == "teacher" else 45.0)
    )

    if preferred == "openai":
        base = str(cfg.get("base_url") or "").rstrip("/")
        if base and chain_models:
            providers.append(
                Provider(
                    "openai",
                    base,
                    chain_models,
                    api_key=str(cfg.get("api_key") or ""),
                    user_agent=OPENAI_UA,
                )
            )
        if bool(cfg.get("fallback_to_kilo", True)):
            providers.append(
                Provider("kilo", kilo_base, kilo_models, api_key="", user_agent=KILO_UA)
            )
    elif preferred == "ofm":
        ofm_base = str(cfg.get("ofm_base_url") or OFM_DEFAULT).rstrip("/")
        providers.append(
            Provider(
                "ofm",
                ofm_base,
                chain_models[:1] or [str(cfg.get("model") or "")],
                api_key=str(cfg.get("api_key") or ""),
                user_agent="tomoe-hybrid-ofm",
            )
        )
        if bool(cfg.get("fallback_to_kilo", True)):
            providers.append(
                Provider("kilo", kilo_base, kilo_models, api_key="", user_agent=KILO_UA)
            )
    else:
        providers.append(
            Provider(
                "kilo",
                str(cfg.get("base_url") or kilo_base or KILO_DEFAULT).rstrip("/"),
                chain_models or kilo_models,
                api_key=str(cfg.get("api_key") or ""),
                user_agent=KILO_UA,
            )
        )
        ofm_base = str(cfg.get("ofm_base_url") or "").rstrip("/")
        if ofm_base and cfg.get("provider") == "ofm":
            providers.append(
                Provider("ofm", ofm_base, chain_models[:1], user_agent="tomoe-hybrid-ofm")
            )

    return ProviderChain(providers, timeout=default_timeout)


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
            elif isinstance(p, str):
                parts.append(p)
        return "".join(parts)
    return ""


def _parse_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    if not isinstance(raw_calls, list):
        return parsed
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments")
        args_obj: dict[str, Any] = {}
        if isinstance(raw_args, dict):
            args_obj = raw_args
            raw_args_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            raw_args_str = str(raw_args or "{}")
            try:
                loaded = json.loads(raw_args_str)
                if isinstance(loaded, dict):
                    args_obj = loaded
            except (ValueError, TypeError):
                args_obj = {}
        parsed.append({
            "id": str(tc.get("id") or f"call_{idx}_{int(time.time() * 1000)}"),
            "name": name,
            "arguments": args_obj,
            "raw_arguments": raw_args_str,
        })
    return parsed


class ProviderChain:
    """按顺序试 provider × model；可重试错误自动顺延；支持原生 Function Calling；全程无代理。"""

    def __init__(self, providers, *, send=None, opener=None, timeout=None):
        self.providers = list(providers)
        self._send = send
        self.opener = opener or NO_PROXY_OPENER
        self.timeout = timeout
        self._demoted: dict[str, float] = {}
        self._provider_auth_dead: dict[tuple[str, str], float] = {}

    def _use_shared_circuit(self) -> bool:
        return self._send is None

    def _is_provider_auth_dead(self, provider: Provider, now: float) -> bool:
        pkey = (provider.name, provider.base_url)
        if self._provider_auth_dead.get(pkey, 0.0) > now:
            return True
        if self._use_shared_circuit():
            with _CIRCUIT_LOCK:
                if _SHARED_PROVIDER_AUTH_DEAD.get(pkey, 0.0) > now:
                    return True
        return False

    def _mark_provider_auth_dead(self, provider: Provider, ttl: float = 180.0) -> None:
        exp = time.monotonic() + ttl
        pkey = (provider.name, provider.base_url)
        self._provider_auth_dead[pkey] = exp
        if self._use_shared_circuit():
            with _CIRCUIT_LOCK:
                _SHARED_PROVIDER_AUTH_DEAD[pkey] = exp

    def _clear_provider_auth_dead(self, provider: Provider) -> None:
        pkey = (provider.name, provider.base_url)
        self._provider_auth_dead.pop(pkey, None)
        if self._use_shared_circuit():
            with _CIRCUIT_LOCK:
                _SHARED_PROVIDER_AUTH_DEAD.pop(pkey, None)

    def _is_model_demoted(self, provider: Provider, mid: str, now: float) -> bool:
        key = f"{provider.name}/{mid}"
        if self._demoted.get(key, 0.0) > now:
            return True
        if self._use_shared_circuit():
            with _CIRCUIT_LOCK:
                if _SHARED_DEMOTED.get((provider.name, provider.base_url, mid), 0.0) > now:
                    return True
        return False

    def _mark_model_demoted(self, provider: Provider, mid: str, ttl: float = 300.0) -> None:
        exp = time.monotonic() + ttl
        self._demoted[f"{provider.name}/{mid}"] = exp
        if self._use_shared_circuit():
            with _CIRCUIT_LOCK:
                _SHARED_DEMOTED[(provider.name, provider.base_url, mid)] = exp

    def _clear_model_demoted(self, provider: Provider, mid: str) -> None:
        self._demoted.pop(f"{provider.name}/{mid}", None)
        if self._use_shared_circuit():
            with _CIRCUIT_LOCK:
                _SHARED_DEMOTED.pop((provider.name, provider.base_url, mid), None)

    def _ordered_providers(self) -> list[tuple[Provider, bool]]:
        """把已知鉴权失效的供应商排到健康备用供应商之后（仍保留垫底重试机会）。"""
        now = time.monotonic()
        healthy: list[tuple[Provider, bool]] = []
        dead: list[tuple[Provider, bool]] = []
        for idx, p in enumerate(self.providers):
            pair = (p, idx == 0)
            if self._is_provider_auth_dead(p, now):
                dead.append(pair)
            else:
                healthy.append(pair)
        return healthy + dead

    def _model_fits_provider(self, provider: Provider, model: str, *, is_primary: bool) -> bool:
        if not model:
            return False
        if model in provider.models:
            return True
        # 不把主供应商的专属模型名（如 openai/deepseek-chat）强行塞给备用供应商
        if not is_primary:
            return False
        # 若主供应商已切换为 Kilo，过滤掉客户端缓存的旧 OpenAI 裸模型名（Kilo 模型名均含 "/"）
        if provider.name == "kilo" and "/" not in model:
            return False
        return True

    def _ordered_ids(self, provider: Provider, model: Optional[str], *, is_primary: bool = True) -> list[str]:
        now = time.monotonic()
        req_model = str(model or "").strip()
        if req_model and self._model_fits_provider(provider, req_model, is_primary=is_primary):
            ids = [req_model] + [m for m in provider.models if m != req_model]
        else:
            ids = list(provider.models)
        ids = [m for m in ids if m]
        # 无论是否传了 model，只要该模型已被熔断/降级，一律把健康模型排到前面
        fresh = [m for m in ids if not self._is_model_demoted(provider, m, now)]
        stale = [m for m in ids if self._is_model_demoted(provider, m, now)]
        return fresh + stale

    def call(
        self,
        messages,
        *,
        max_tokens=1024,
        temperature=0.0,
        model=None,
        timeout=None,
    ) -> tuple[str, dict]:
        """返回 (reply, meta{used_model, tried_models, providers_tried})。"""
        tried: list[str] = []
        providers_tried: list[str] = []
        last_err: Optional[Exception] = None
        for provider, is_primary in self._ordered_providers():
            providers_tried.append(provider.name)
            for mid in self._ordered_ids(provider, model, is_primary=is_primary):
                key = f"{provider.name}/{mid}"
                tried.append(key)
                t0 = time.monotonic()
                try:
                    reply = self._request(
                        provider, mid, messages, max_tokens,
                        temperature, timeout or self.timeout,
                    )
                    if not isinstance(reply, str) or not reply.strip():
                        raise RuntimeError("empty content")
                    self._clear_model_demoted(provider, mid)
                    self._clear_provider_auth_dead(provider)
                    return reply, {
                        "provider": provider.name,
                        "model": mid,
                        "used_model": key,
                        "tried_models": tried,
                        "providers_tried": providers_tried,
                        "latency_s": round(time.monotonic() - t0, 3),
                    }
                except Exception as exc:  # noqa: BLE001 - 任何失败都顺延，绝不硬失败
                    last_err = exc
                    if is_provider_auth_error(exc):
                        self._mark_provider_auth_dead(provider, ttl=180.0)
                        break  # 整条供应商密钥失效，立刻切下一个供应商，避免重复 401
                    if is_provider_quota_exhausted(exc):
                        self._mark_provider_auth_dead(provider, ttl=60.0)
                        break  # 整条供应商匿名/账号限额已满，立刻跳出，避免连续空撞多个 429
                    ttl = 900.0 if ("model_not_found" in str(exc).lower() or "does not exist" in str(exc).lower()) else 300.0
                    self._mark_model_demoted(provider, mid, ttl=ttl)
                    continue
        raise RuntimeError(
            "全部供应商/模型失败（已试 " + ", ".join(tried) + f"）: {last_err}"
        )

    def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        *,
        tool_choice: Any = "auto",
        max_tokens: int = 1024,
        temperature: float = 0.1,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """发送支持原生 `tools` / Function Calling 的对话请求，返回 (assistant_msg, meta)。"""
        tried: list[str] = []
        providers_tried: list[str] = []
        last_err: Optional[Exception] = None
        for provider, is_primary in self._ordered_providers():
            providers_tried.append(provider.name)
            for mid in self._ordered_ids(provider, model, is_primary=is_primary):
                key = f"{provider.name}/{mid}"
                tried.append(key)
                t0 = time.monotonic()
                try:
                    msg = self._request_message(
                        provider,
                        mid,
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        timeout=timeout or self.timeout,
                        tools=tools,
                        tool_choice=tool_choice,
                    )
                    content = str(msg.get("content") or "")
                    tool_calls = msg.get("tool_calls") or []
                    if not content.strip() and not tool_calls:
                        raise RuntimeError("empty content and no tool_calls")
                    self._clear_model_demoted(provider, mid)
                    self._clear_provider_auth_dead(provider)
                    return msg, {
                        "provider": provider.name,
                        "model": mid,
                        "used_model": key,
                        "tried_models": tried,
                        "providers_tried": providers_tried,
                        "latency_s": round(time.monotonic() - t0, 3),
                    }
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    if is_provider_auth_error(exc):
                        self._mark_provider_auth_dead(provider, ttl=180.0)
                        break  # 整条供应商密钥失效，立刻切下一个供应商，避免每轮重复 401
                    if is_provider_quota_exhausted(exc):
                        self._mark_provider_auth_dead(provider, ttl=60.0)
                        break  # 整条供应商匿名/账号限额已满，立刻跳出，避免连续空撞多个 429
                    ttl = 900.0 if ("model_not_found" in str(exc).lower() or "does not exist" in str(exc).lower()) else 300.0
                    self._mark_model_demoted(provider, mid, ttl=ttl)
                    continue
        raise RuntimeError(
            "全部供应商/模型工具调用失败（已试 " + ", ".join(tried) + f"）: {last_err}"
        )

    # route() 注入签名适配：llm(messages) -> (reply, meta)
    def as_callable(self):
        return lambda messages: self.call(messages)

    @staticmethod
    def _effective_temperature(model: str, temperature: Optional[float]) -> Optional[float]:
        """兼容仅允许 temperature=1 或拒绝自定义 temperature 的推理/编码模型（如 kimi-for-coding / kimi-k2.5 / o1 / o3 / o4 / gpt-5）。"""
        if temperature is None:
            return None
        bare = str(model or "").strip().lower().rsplit("/", 1)[-1].split(":", 1)[0]
        if any(
            bare == p or bare.startswith(p + "-") or bare.startswith(p + ".")
            for p in ("kimi-for-coding", "kimi-k2.5", "kimi-k2-thinking", "o1", "o3", "o4", "gpt-5")
        ):
            return 1.0
        return temperature

    @staticmethod
    def _temperature_fallback_from_400(raw_error: str, sent_temperature: Optional[float]) -> tuple[bool, Optional[float]]:
        """检测 HTTP 400 是否因 temperature 限制引起；返回 (should_retry, next_temperature)。"""
        low = str(raw_error or "").lower()
        if "temperature" not in low:
            return False, sent_temperature
        if any(k in low for k in ("only 1", "must be 1", "1 is allowed", "only supports 1", "only default (1)")):
            if sent_temperature != 1.0:
                return True, 1.0
            return True, None
        if any(k in low for k in ("invalid temperature", "unsupported", "not supported", "not allowed", "does not support")):
            if sent_temperature is not None and sent_temperature != 1.0:
                return True, 1.0
            if sent_temperature is not None:
                return True, None
        return False, sent_temperature

    def _post_chat(
        self,
        provider: Provider,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: Optional[float],
        timeout: Optional[float],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> dict[str, Any]:
        eff_temp = self._effective_temperature(model, temperature)
        cache_key = (provider.base_url, model)
        temp_overrides = getattr(self, "_temp_overrides", None)
        if isinstance(temp_overrides, dict) and cache_key in temp_overrides:
            eff_temp = temp_overrides[cache_key]

        def _send_once(temp_val: Optional[float]) -> dict[str, Any]:
            body: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": int(max_tokens or 256),
                "stream": False,
            }
            if temp_val is not None:
                body["temperature"] = temp_val
            if tools:
                body["tools"] = tools
                if tool_choice is not None:
                    body["tool_choice"] = tool_choice
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": provider.user_agent or OPENAI_UA,
            }
            if provider.api_key:
                headers["Authorization"] = f"Bearer {provider.api_key}"
            req = urllib.request.Request(
                provider.url("/chat/completions"),
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with self.opener.open(req, timeout=timeout or 20) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))

        cur_temp = eff_temp
        for _attempt in range(3):
            try:
                return _send_once(cur_temp)
            except urllib.error.HTTPError as e:
                raw = e.read().decode("utf-8", errors="replace")
                if e.code == 400:
                    should_retry, next_temp = self._temperature_fallback_from_400(raw, cur_temp)
                    if should_retry:
                        cur_temp = next_temp
                        if not hasattr(self, "_temp_overrides"):
                            self._temp_overrides = {}
                        self._temp_overrides[cache_key] = next_temp
                        continue
                raise RuntimeError(f"HTTP {e.code}: {raw[:500]}") from e
        raise RuntimeError("HTTP 400: temperature retry exhausted")

    def _request_message(
        self,
        provider: Provider,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: Optional[float],
        timeout: Optional[float],
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> dict[str, Any]:
        if self._send is not None:
            res = self._send(provider, model, messages, max_tokens, temperature)
            if isinstance(res, dict):
                return {
                    "role": "assistant",
                    "content": _extract_text_content(res.get("content")),
                    "reasoning": str(res.get("reasoning") or res.get("reasoning_content") or "").strip(),
                    "tool_calls": _parse_tool_calls(res.get("tool_calls")),
                    "raw_tool_calls": res.get("tool_calls") or [],
                }
            return {"role": "assistant", "content": str(res), "reasoning": "", "tool_calls": [], "raw_tool_calls": []}

        data = self._post_chat(
            provider, model, messages, max_tokens, temperature, timeout,
            tools=tools, tool_choice=tool_choice,
        )
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("上游无 choices")
        msg = choices[0].get("message") or {}
        content = _extract_text_content(msg.get("content"))
        reasoning_raw = msg.get("reasoning") or msg.get("reasoning_content") or ""
        reasoning = reasoning_raw.strip() if isinstance(reasoning_raw, str) else ""
        raw_tc = msg.get("tool_calls") or []
        tool_calls = _parse_tool_calls(raw_tc)
        return {
            "role": "assistant",
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "raw_tool_calls": raw_tc if isinstance(raw_tc, list) else [],
        }

    def _request(self, provider, model, messages, max_tokens, temperature, timeout):
        if self._send is not None:
            res = self._send(provider, model, messages, max_tokens, temperature)
            if isinstance(res, dict):
                return str(res.get("content") or "")
            return res
        msg = self._request_message(
            provider, model, messages,
            max_tokens=max_tokens, temperature=temperature, timeout=timeout,
        )
        content = msg.get("content") or ""
        if not content.strip():
            alt = msg.get("reasoning") or ""
            # Do not return truncated chain-of-thought text when content is empty;
            # rotate to the next model unless a complete JSON object was emitted.
            if isinstance(alt, str) and "{" in alt and "}" in alt and '"selected"' in alt:
                content = alt[alt.rfind("{"):alt.rfind("}") + 1]
            else:
                raise RuntimeError("empty content (reasoning truncated)")
        return str(content)

    def fetch_models(self, provider_name: Optional[str] = None, timeout: float = 12.0) -> dict[str, Any]:
        """主动拉取上游 `/models` 列表（带鉴权头、禁代理）。"""
        provider = (
            next((p for p in self.providers if p.name == provider_name), None)
            if provider_name else (self.providers[0] if self.providers else None)
        )
        if provider is None:
            return {"ok": False, "provider": provider_name or "", "models": [], "error": "not_configured"}
        headers = {
            "Accept": "application/json",
            "User-Agent": provider.user_agent or OPENAI_UA,
        }
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        try:
            req = urllib.request.Request(provider.url("/models"), headers=headers, method="GET")
            with self.opener.open(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            raw_rows = data.get("data") if isinstance(data, dict) else []
            ids: list[str] = []
            rows: list[dict[str, Any]] = []
            for row in (raw_rows or []):
                if isinstance(row, dict) and row.get("id"):
                    mid = str(row["id"]).strip()
                    if mid and mid not in ids:
                        ids.append(mid)
                        rows.append(row)
                elif isinstance(row, str) and row.strip():
                    mid = row.strip()
                    if mid not in ids:
                        ids.append(mid)
                        rows.append({"id": mid})
            return {"ok": True, "provider": provider.name, "base_url": provider.base_url, "models": ids, "data": rows}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "provider": provider.name, "base_url": provider.base_url, "models": [], "error": str(exc)[:400]}

    def probe(self, provider_name: str) -> dict:
        """主动探测供应商可达性（可选；轮换本身由错误驱动，不依赖探测）。"""
        res = self.fetch_models(provider_name, timeout=10.0)
        if res.get("ok"):
            return {"provider": provider_name, "ok": True, "models": len(res.get("models") or [])}
        return {"provider": provider_name, "ok": False, "reason": res.get("error") or "probe_failed"}


def test_llm_endpoint(
    config_override: Optional[Mapping[str, Any]] = None,
    *,
    test_tools: bool = True,
    test_teacher: bool = True,
    config_path=None,
    root=None,
) -> dict[str, Any]:
    """综合体检当前或待保存的 LLM API：模型拉取 + 对话 + 原生工具调用 + 带教离散 JSON 决策。"""
    chain = build_default_chain(
        config_path=config_path,
        root=root,
        role="agent",
        config_override=config_override,
    )
    primary = chain.providers[0] if chain.providers else None
    if primary is None:
        return {"ok": False, "error": "未配置任何可用的模型供应商与模型名称"}

    # 仅测试主供应商（避免测试表单配置时悄悄回退到 Kilo 造成假绿）
    primary_only = ProviderChain([primary], timeout=min(float(chain.timeout or 25.0), 25.0))
    t_start = time.monotonic()

    models_res = primary_only.fetch_models(timeout=10.0)
    out: dict[str, Any] = {
        "ok": False,
        "provider": primary.name,
        "base_url": primary.base_url,
        "tested_model": primary.models[0] if primary.models else "",
        "models_ok": bool(models_res.get("ok")),
        "discovered_models": models_res.get("models") or [],
        "models_error": models_res.get("error"),
        "chat_ok": False,
        "tools_ok": False,
        "teacher_json_ok": False,
    }

    # 1. 基础中文对话 + 带教离散 JSON 决策检查
    try:
        prompt_msgs = [
            {
                "role": "system",
                "content": (
                    '你是阴阳师离散动作教学器。必须从给定候选动作中选择完整 id 字符串，'
                    '严格只输出 JSON：{"selected":"<完整候选id>"}，禁止输出序号或解释。'
                ),
            },
            {
                "role": "user",
                "content": (
                    "当前画面：page_main，目标：进入探索。\n"
                    "可选离散动作 id：\n"
                    "- click:PAGE_MAIN_GOTO_EXPLORATION\n"
                    "- click:UI_UI_BACK_YELLOW"
                ),
            },
        ]
        reply, meta = primary_only.call(prompt_msgs, max_tokens=512, temperature=0.0, timeout=25.0)
        out["chat_ok"] = bool(reply.strip())
        out["used_model"] = meta.get("used_model")
        out["chat_latency_ms"] = int(round(float(meta.get("latency_s") or 0) * 1000))
        out["reply_preview"] = reply.strip()[:200]
        if test_teacher:
            from .discrete_action_schema import validate as validate_discrete
            sel = validate_discrete(
                reply,
                ["click:PAGE_MAIN_GOTO_EXPLORATION", "click:UI_UI_BACK_YELLOW"],
            )
            out["teacher_json_ok"] = sel == "click:PAGE_MAIN_GOTO_EXPLORATION"
            out["teacher_selected"] = sel
    except Exception as exc:  # noqa: BLE001
        out["chat_error"] = str(exc)[:400]

    # 2. 原生 Function Calling（干活能力）检查
    if test_tools and out["chat_ok"]:
        probe_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_runtime_status",
                    "description": "获取阴阳师工作台当前运行状态与任务进度",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            }
        ]
        try:
            msg, tmeta = primary_only.call_with_tools(
                [{"role": "user", "content": "请调用工具查看当前工作台运行状态"}],
                tools=probe_tools,
                tool_choice="auto",
                max_tokens=512,
                temperature=0.0,
                timeout=22.0,
            )
            calls = msg.get("tool_calls") or []
            out["tools_ok"] = any(c.get("name") == "get_runtime_status" for c in calls)
            out["tools_latency_ms"] = int(round(float(tmeta.get("latency_s") or 0) * 1000))
            out["tool_calls_preview"] = [c.get("name") for c in calls]
        except Exception as exc:  # noqa: BLE001
            out["tools_error"] = str(exc)[:400]

    out["total_latency_ms"] = int(round((time.monotonic() - t_start) * 1000))
    out["ok"] = bool(out["chat_ok"])
    return out


def _selftest():
    p1 = Provider("openai", "https://example.test/v1", ["m1", "m2"], api_key="sk-test")
    p2 = Provider("kilo", "https://api.kilo.ai/api/gateway", ["m3"])

    assert p1.url("/chat/completions") == "https://example.test/v1/chat/completions"
    assert p1.url("/v1/chat/completions") == "https://example.test/v1/chat/completions"

    calls = []

    def flaky(provider, model, messages, max_tokens, temperature):
        calls.append(f"{provider.name}/{model}")
        if model == "m1":
            raise RuntimeError("429 quota exceeded")
        return '{"selected":"click:UI_UI_BACK_YELLOW"}'

    chain = ProviderChain([p1, p2], send=flaky)
    reply, meta = chain.call([{"role": "user", "content": "x"}])
    assert '"selected"' in reply, reply
    assert calls == ["openai/m1", "openai/m2"], calls
    assert meta["used_model"] == "openai/m2" and meta["providers_tried"] == ["openai"], meta

    def tool_send(provider, model, messages, max_tokens, temperature):
        return {
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "inspect_screen", "arguments": '{"profile":"tomoe1"}'}}
            ],
        }

    tmsg, tmeta = ProviderChain([p1], send=tool_send).call_with_tools(
        [{"role": "user", "content": "看画面"}],
        tools=[{"type": "function", "function": {"name": "inspect_screen", "parameters": {"type": "object"}}}],
    )
    assert tmsg["tool_calls"][0]["name"] == "inspect_screen"
    assert tmsg["tool_calls"][0]["arguments"] == {"profile": "tomoe1"}
    assert tmeta["used_model"] == "openai/m1"

    assert NO_PROXY_OPENER is not None
    print("SELFTEST PASS (openai/kilo/ofm chain + tool_calls + no-proxy opener)")


if __name__ == "__main__":
    _selftest()
