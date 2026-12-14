"""Opt-in collaborative training-data & model-iteration sync + Pull-Update engine.

Two-way closed-loop iteration for distributed Tomoe AI deployments:
1. **Opt-in Contribution (Push -> Owner Hub -> Owner Git Repo)**:
   - Default strictly **OFF** (``enabled: false``). Nothing is ever uploaded until
     the user explicitly ticks the consent checkbox in ``tomoe-bot`` or Web Console.
   - Collects ONLY sanitized gameplay decision traces / distillation episodes and
     locally improved model iterations (weights/metrics whose SHA256 differs from
     install baseline). Strips absolute machine paths, secrets, tokens, IPs,
     device serials, and raw screenshots.
   - Uploads verified zip bundles to the owner's Hub relay (no Git write token
     is ever placed inside distributed clients).
2. **Pull Updates (Owner Release -> Client Install)**:
   - Checks ``<hub_url>/api/v1/releases/latest`` (or a static ``latest.json`` URL).
   - Verifies exact SHA256 before applying, backs up replaced files to
     ``data/update_backups/``, never overwrites user configs (``profiles.json``,
     ``contribution_config.json``, ``llm_config.json``, ``tomoe-bot-state.json``).
   - Hot-updates models/web files immediately; stages locked Windows binaries
     (``.pyd`` / ``.exe`` / ``.dll``) into ``data/pending_update/`` to apply cleanly
     on next launcher startup. Supports one-click rollback.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

WORKSPACE = Path(__file__).resolve().parents[1]
TZ = timezone(timedelta(hours=8))
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SYSTEM_PROXY_OPENER = urllib.request.build_opener()

# Built-in official Hub & Release endpoints so Git-clone users and older configs
# always have working default contribution upload + pull-update addresses out of the box.
DEFAULT_HUB_URL = "https://tomoe-ai-hub.tomoe-ai.workers.dev"
DEFAULT_UPDATE_MANIFEST_URL = "https://github.com/tomoe1-1/tomoe-ai/releases/latest/download/latest.json"
DEFAULT_REPO_DISPLAY = "tomoe1-1/tomoe-ai"


def _open_url(req: urllib.request.Request, *, timeout: float = 30.0):
    """Use direct connection for loopback/LAN; for external hosts (e.g. GitHub)
    try system proxy first and automatically fall back to direct no-proxy."""
    host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1") or host.startswith(("192.168.", "10.")):
        return NO_PROXY_OPENER.open(req, timeout=timeout)
    try:
        return SYSTEM_PROXY_OPENER.open(req, timeout=timeout)
    except Exception:
        return NO_PROXY_OPENER.open(req, timeout=timeout)

_LOCK = threading.RLock()
_UPDATE_LOCK = threading.Lock()
_UPDATE_PROGRESS_LOCK = threading.Lock()
_UPDATE_PROGRESS: dict[str, Any] = {
    "running": False,
    "stage": "idle",
    "target_version": "",
    "downloaded_bytes": 0,
    "total_bytes": 0,
    "percent": 0.0,
    "speed_mbps": 0.0,
    "source_url": "",
    "message": "",
    "error": None,
    "result": None,
    "updated_at": None,
}
_SYNC_STOP = threading.Event()
_SYNC_THREAD: Optional[threading.Thread] = None
_SHA_STAT_CACHE: dict[str, tuple[int, int, str]] = {}
_LAST_PREVIEW_SUMMARY: dict[str, Any] = {
    "training_data_count": 0,
    "model_iteration_count": 0,
    "total_files": 0,
    "total_mb": 0.0,
    "scanned": False,
}

# Keys stripped/redacted from all uploaded JSON/JSONL training records
_SENSITIVE_KEY_PARTS = (
    "api_key", "apikey", "token", "secret", "password", "passwd", "cookie",
    "authorization", "auth_header", "webhook", "phone", "email", "qq", "openid",
    "serial", "device_serial", "adb", "emulatorinfo_path", "ofm_settings_path",
)
_ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/][^\s\"',}\]]+|/(?:Users|home|root)/[^\s\"',}\]]+)")

# User files that Pull-Update must NEVER overwrite
_PROTECTED_REL_PATHS = frozenset({
    "data/profiles.json",
    "data/contribution_config.json",
    "data/contribution_state.json",
    "data/cfc_play/control.json",
    "webui/llm_config.json",
    "bot/tomoe-bot-state.json",
    "tomoe-bot-state.json",
    "oas_embedded/config/tomoe1.json",
    "oas_embedded/config/tomoe2.json",
})

_LOCKED_BINARY_EXTS = frozenset({".pyd", ".dll", ".exe"})

_MODEL_ITERATION_FILES = (
    "models/model_v1.npz",
    "models/model_v1.json",
    "models/model_v2.npz",
    "models/model_v2.json",
    "models/current.json",
    "models/gate_report.json",
    "models/liquid_acceptance_report.json",
    "models/cfc_selected.json",
    "models/cfc_tomoe1_distilled.json",
    "models/chess_pro/chess_policy_v1.npz",
    "models/chess_pro/value_critic.npz",
)

_TRAINING_DATA_GLOBS = (
    "data/teacher_distill/*.jsonl",
    "data/learning_archive/*.jsonl",
    "data/learning_archive/*.json",
    "data/model-runs/*/events.jsonl",
    "data/discovery/candidates.json",
    "data/exploration/*.jsonl",
    "data/chess_pro/games.jsonl",
    "data/chess_pro/events.jsonl",
)


def _now_iso() -> str:
    return datetime.now(TZ).replace(microsecond=0).isoformat()


def _data_dir() -> Path:
    env = os.environ.get("TOMOE_DATA_DIR", "").strip()
    d = Path(env) if env else (WORKSPACE / "data")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _config_path() -> Path:
    return _data_dir() / "contribution_config.json"


def _state_path() -> Path:
    return _data_dir() / "contribution_state.json"


def _channel_path() -> Path:
    return WORKSPACE / "data" / "release_channel.json"


def _installed_version_path() -> Path:
    return WORKSPACE / "data" / "installed_version.json"


def _baseline_sha_path() -> Path:
    return WORKSPACE / "data" / "baseline_models_sha256.json"


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    st = path.stat()
    key = str(path)
    cached = _SHA_STAT_CACHE.get(key)
    if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _SHA_STAT_CACHE[key] = (st.st_mtime_ns, st.st_size, digest)
    return digest


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return {} if default is None else default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {} if default is None else default


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _release_channel_defaults() -> dict[str, Any]:
    d = _read_json(_channel_path(), {})
    return d if isinstance(d, dict) else {}


def _default_hub_url(channel: dict[str, Any]) -> str:
    return str(channel.get("hub_url") or os.environ.get("TOMOE_HUB_URL") or DEFAULT_HUB_URL).strip().rstrip("/")


def _default_manifest_url(channel: dict[str, Any]) -> str:
    return str(
        channel.get("update_manifest_url")
        or os.environ.get("TOMOE_UPDATE_MANIFEST_URL")
        or DEFAULT_UPDATE_MANIFEST_URL
    ).strip()


def _default_repo_display(channel: dict[str, Any]) -> str:
    return str(channel.get("repo_display") or DEFAULT_REPO_DISPLAY).strip()


def load_installed_version() -> dict[str, Any]:
    raw = _read_json(_installed_version_path(), {})
    if not isinstance(raw, dict):
        raw = {}
    ver = str(raw.get("version") or "1.0.0")
    return {
        "version": ver,
        "engine_version": str(raw.get("engine_version") or ver),
        "models_version": str(raw.get("models_version") or ver),
        "channel": str(raw.get("channel") or "stable"),
        "built_at": str(raw.get("built_at") or ""),
        "updated_at": str(raw.get("updated_at") or ""),
        "zero_source": bool(raw.get("zero_source", False)),
    }


def load_config() -> dict[str, Any]:
    with _LOCK:
        channel = _release_channel_defaults()
        cfg = _read_json(_config_path(), {})
        if not isinstance(cfg, dict):
            cfg = {}
        dirty = False
        if not cfg.get("client_id"):
            cfg["client_id"] = "u_" + uuid.uuid4().hex[:12]
            dirty = True
        default_hub = _default_hub_url(channel)
        default_manifest = _default_manifest_url(channel)
        default_repo = _default_repo_display(channel)
        defaults = {
            "enabled": False,  # MUST stay opt-in (unchecked by default)
            "share_training_data": True,
            "share_model_iterations": True,
            "auto_sync": True,
            "sync_interval_minutes": 30,
            "hub_url": default_hub,
            "update_manifest_url": default_manifest,
            "upload_key": str(channel.get("upload_key") or os.environ.get("TOMOE_UPLOAD_KEY", "")).strip(),
            "repo_display": default_repo,
            "consent_updated_at": None,
            "consent_source": "default_off",
        }
        for k, v in defaults.items():
            if k not in cfg:
                cfg[k] = v
                dirty = True
        # Backfill blank official endpoints for Git-clone installs or legacy empty configs
        if not str(cfg.get("hub_url") or "").strip():
            cfg["hub_url"] = default_hub
            dirty = True
        cur_hub = str(cfg.get("hub_url") or "").strip().rstrip("/")
        official_hubs = {DEFAULT_HUB_URL, default_hub}
        if cur_hub in official_hubs and not str(cfg.get("update_manifest_url") or "").strip():
            cfg["update_manifest_url"] = default_manifest
            dirty = True
        if not str(cfg.get("repo_display") or "").strip():
            cfg["repo_display"] = default_repo
            dirty = True
        # Normalize booleans safely
        cfg["enabled"] = bool(cfg.get("enabled", False))
        cfg["share_training_data"] = bool(cfg.get("share_training_data", True))
        cfg["share_model_iterations"] = bool(cfg.get("share_model_iterations", True))
        cfg["auto_sync"] = bool(cfg.get("auto_sync", True))
        try:
            cfg["sync_interval_minutes"] = max(5, min(1440, int(cfg.get("sync_interval_minutes", 30))))
        except (TypeError, ValueError):
            cfg["sync_interval_minutes"] = 30
        if dirty:
            try:
                _write_json_atomic(_config_path(), cfg)
            except OSError:
                pass
        return dict(cfg)


def save_config(patch: dict[str, Any], *, source: str = "ui") -> dict[str, Any]:
    with _LOCK:
        channel = _release_channel_defaults()
        default_hub = _default_hub_url(channel)
        default_manifest = _default_manifest_url(channel)
        cfg = load_config()
        allowed_bools = ("enabled", "share_training_data", "share_model_iterations", "auto_sync")
        for key in allowed_bools:
            if key in patch and patch[key] is not None:
                cfg[key] = bool(patch[key])
        for key in ("hub_url", "update_manifest_url", "upload_key", "repo_display"):
            if key in patch and patch[key] is not None:
                val = str(patch[key]).strip()
                if key in ("hub_url", "update_manifest_url") and val:
                    parsed = urllib.parse.urlparse(val)
                    if parsed.scheme not in ("http", "https") or not parsed.netloc:
                        raise ValueError(f"{key} 必须是有效的 http/https 地址")
                cfg[key] = val.rstrip("/") if key == "hub_url" else val
        # If user switched hub_url to a custom/self-hosted hub without specifying update_manifest_url,
        # clear the built-in official GitHub manifest URL so update checks target their custom hub.
        if (
            "hub_url" in patch
            and patch.get("hub_url") is not None
            and "update_manifest_url" not in patch
        ):
            new_hub = str(cfg.get("hub_url") or "").strip().rstrip("/")
            if new_hub and new_hub not in {DEFAULT_HUB_URL, default_hub}:
                if str(cfg.get("update_manifest_url") or "").strip() in {DEFAULT_UPDATE_MANIFEST_URL, default_manifest}:
                    cfg["update_manifest_url"] = ""
        # Restore official default if user cleared hub_url to empty string
        if not str(cfg.get("hub_url") or "").strip():
            cfg["hub_url"] = default_hub
            if not str(cfg.get("update_manifest_url") or "").strip():
                cfg["update_manifest_url"] = default_manifest
        if "sync_interval_minutes" in patch and patch["sync_interval_minutes"] is not None:
            cfg["sync_interval_minutes"] = max(5, min(1440, int(patch["sync_interval_minutes"])))
        if any(k in patch for k in allowed_bools):
            cfg["consent_updated_at"] = _now_iso()
            cfg["consent_source"] = str(patch.get("consent_source") or source)
        _write_json_atomic(_config_path(), cfg)
        return dict(cfg)


def _load_state() -> dict[str, Any]:
    st = _read_json(_state_path(), {})
    if not isinstance(st, dict):
        st = {}
    st.setdefault("uploaded_files", {})
    st.setdefault("history", [])
    st.setdefault("last_sync_at", None)
    st.setdefault("last_sync_status", "idle")
    st.setdefault("last_sync_error", None)
    st.setdefault("last_update_check", None)
    return st


def _save_state(st: dict[str, Any]) -> None:
    st["history"] = (st.get("history") or [])[-30:]
    _write_json_atomic(_state_path(), st)


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            kl = str(k).lower()
            if any(part in kl for part in _SENSITIVE_KEY_PARTS):
                continue
            if ("base64" in kl or "b64" in kl or kl in ("image", "png")) and isinstance(v, str) and len(v) > 256:
                continue
            out[str(k)] = _sanitize_value(v)
        return out
    if isinstance(val, list):
        return [_sanitize_value(x) for x in val[:2000]]
    if isinstance(val, str):
        if len(val) > 8192 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", val[:512]):
            return "<redacted_blob>"
        return _ABS_PATH_RE.sub("<path>", val)
    return val


def _sanitize_text_file(path: Path) -> bytes:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".jsonl":
        lines_out: list[str] = []
        for line in raw.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                lines_out.append(json.dumps(_sanitize_value(obj), ensure_ascii=False))
            except Exception:
                lines_out.append(_ABS_PATH_RE.sub("<path>", s))
        return ("\n".join(lines_out) + ("\n" if lines_out else "")).encode("utf-8")
    if path.suffix.lower() == ".json":
        try:
            obj = json.loads(raw)
            return (json.dumps(_sanitize_value(obj), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        except Exception:
            return _ABS_PATH_RE.sub("<path>", raw).encode("utf-8")
    return _ABS_PATH_RE.sub("<path>", raw).encode("utf-8")


def _collect_candidates(cfg: dict[str, Any], *, include_already_uploaded: bool = False) -> dict[str, Any]:
    state = _load_state()
    uploaded: dict[str, str] = state.get("uploaded_files") or {}
    baseline: dict[str, str] = _read_json(_baseline_sha_path(), {})
    if not isinstance(baseline, dict):
        baseline = {}

    trace_items: list[dict[str, Any]] = []
    model_items: list[dict[str, Any]] = []

    if cfg.get("share_training_data", True):
        seen_paths: set[Path] = set()
        for pattern in _TRAINING_DATA_GLOBS:
            for p in sorted(WORKSPACE.glob(pattern)):
                if not p.is_file() or p in seen_paths:
                    continue
                if p.stat().st_size == 0 or p.stat().st_size > 15 * 1024 * 1024:
                    continue
                seen_paths.add(p)
                rel = p.relative_to(WORKSPACE).as_posix()
                try:
                    sanitized = _sanitize_text_file(p)
                except OSError:
                    continue
                if not sanitized.strip():
                    continue
                sha = _sha256_bytes(sanitized)
                if not include_already_uploaded and uploaded.get(rel) == sha:
                    continue
                trace_items.append({
                    "kind": "training_data",
                    "rel_path": rel,
                    "size_bytes": len(sanitized),
                    "sha256": sha,
                    "content_bytes": sanitized,
                })

    if cfg.get("share_model_iterations", True):
        # 1. Core model files (only when changed vs install baseline AND not yet uploaded)
        for rel in _MODEL_ITERATION_FILES:
            p = WORKSPACE / rel
            if not p.is_file() or p.stat().st_size == 0 or p.stat().st_size > 40 * 1024 * 1024:
                continue
            if p.suffix.lower() == ".json":
                payload = _sanitize_text_file(p)
                sha = _sha256_bytes(payload)
            else:
                payload = None
                sha = _sha256_file(p)
            # If baseline exists and matches unchanged ship weight, skip so we only upload real iterations
            if baseline and baseline.get(rel) == sha:
                continue
            if not include_already_uploaded and uploaded.get(rel) == sha:
                continue
            model_items.append({
                "kind": "model_iteration",
                "rel_path": rel,
                "size_bytes": len(payload) if payload is not None else p.stat().st_size,
                "sha256": sha,
                "content_bytes": payload,
                "src_path": p,
            })

        # 2. Newly trained / updated CfC checkpoints under experiments/ (bounded to active + 30 most recent)
        exp_dir = WORKSPACE / "experiments"
        if exp_dir.is_dir():
            cand_dirs: list[Path] = []
            seen_cdirs: set[Path] = set()
            for reg_file in ("cfc_selected.json", "cfc_tomoe1_distilled.json"):
                rp = WORKSPACE / "models" / reg_file
                if rp.is_file():
                    raw_reg = _read_json(rp, {})
                    def _walk_refs(o):
                        if isinstance(o, dict):
                            for v in o.values(): _walk_refs(v)
                        elif isinstance(o, list):
                            for v in o: _walk_refs(v)
                        elif isinstance(o, str) and o.startswith("experiments/"):
                            d = WORKSPACE / Path(o)
                            if d.is_dir() and d not in seen_cdirs:
                                seen_cdirs.add(d)
                                cand_dirs.append(d)
                    _walk_refs(raw_reg)
            recent_dirs = sorted(
                (d for d in exp_dir.glob("liquid-*/cfc") if d.is_dir() and d not in seen_cdirs),
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )[:30]
            cand_dirs.extend(recent_dirs)
            for cfc_dir in cand_dirs:
                for fname in ("model.pt", "meta.json", "metrics.json", "eval.json"):
                    p = cfc_dir / fname
                    if not p.is_file() or p.stat().st_size == 0 or p.stat().st_size > 25 * 1024 * 1024:
                        continue
                    rel = p.relative_to(WORKSPACE).as_posix()
                    if p.suffix.lower() == ".json":
                        payload = _sanitize_text_file(p)
                        sha = _sha256_bytes(payload)
                    else:
                        payload = None
                        sha = _sha256_file(p)
                    if baseline and baseline.get(rel) == sha:
                        continue
                    if not include_already_uploaded and uploaded.get(rel) == sha:
                        continue
                    model_items.append({
                        "kind": "model_iteration",
                        "rel_path": rel,
                        "size_bytes": len(payload) if payload is not None else p.stat().st_size,
                        "sha256": sha,
                        "content_bytes": payload,
                        "src_path": p,
                    })

    total_bytes = sum(x["size_bytes"] for x in trace_items) + sum(x["size_bytes"] for x in model_items)
    return {
        "training_data": trace_items,
        "model_iterations": model_items,
        "total_files": len(trace_items) + len(model_items),
        "total_bytes": total_bytes,
    }


def preview_pending() -> dict[str, Any]:
    cfg = load_config()
    found = _collect_candidates(cfg, include_already_uploaded=False)

    def _public(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "kind": x["kind"],
                "rel_path": x["rel_path"],
                "size_bytes": x["size_bytes"],
                "sha256": x["sha256"][:16],
            }
            for x in items
        ]

    summary = {
        "training_data_count": len(found["training_data"]),
        "model_iteration_count": len(found["model_iterations"]),
        "total_files": found["total_files"],
        "total_mb": round(found["total_bytes"] / (1024 * 1024), 3),
        "scanned": True,
    }
    _LAST_PREVIEW_SUMMARY.update(summary)
    return {
        "ok": True,
        "enabled": cfg["enabled"],
        "client_id": cfg["client_id"],
        "hub_url": cfg["hub_url"],
        **summary,
        "items": _public(found["training_data"]) + _public(found["model_iterations"]),
    }


def _build_contribution_bundle(
    cfg: dict[str, Any],
    items: list[dict[str, Any]],
    max_bundle_bytes: int = 20 * 1024 * 1024,
) -> tuple[bytes, dict[str, Any], list[dict[str, Any]]]:
    selected: list[dict[str, Any]] = []
    acc = 0
    for it in items:
        if selected and acc + it["size_bytes"] > max_bundle_bytes:
            break
        selected.append(it)
        acc += it["size_bytes"]

    ver = load_installed_version()
    manifest = {
        "schema": "tomoe-contribution-v1",
        "client_id": cfg["client_id"],
        "created_at": _now_iso(),
        "installed_version": ver.get("version"),
        "models_version": ver.get("models_version"),
        "consent": {
            "enabled": True,
            "share_training_data": cfg["share_training_data"],
            "share_model_iterations": cfg["share_model_iterations"],
            "consent_updated_at": cfg.get("consent_updated_at"),
        },
        "files": [
            {
                "kind": it["kind"],
                "rel_path": it["rel_path"],
                "size_bytes": it["size_bytes"],
                "sha256": it["sha256"],
            }
            for it in selected
        ],
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        for it in selected:
            arc = ("data/" if it["kind"] == "training_data" else "models/") + it["rel_path"].lstrip("/")
            if it.get("content_bytes") is not None:
                zf.writestr(arc, it["content_bytes"])
            else:
                zf.write(it["src_path"], arc)
    return buf.getvalue(), manifest, selected


def sync_now(*, export_only: bool = False, force_all: bool = False) -> dict[str, Any]:
    with _LOCK:
        cfg = load_config()
        if not cfg.get("enabled"):
            raise PermissionError("用户未勾选同意参与数据与模型迭代优化，已拦截上传。")

        found = _collect_candidates(cfg, include_already_uploaded=force_all)
        all_items = found["training_data"] + found["model_iterations"]
        state = _load_state()

        if not all_items:
            state["last_sync_at"] = _now_iso()
            state["last_sync_status"] = "up_to_date"
            state["last_sync_error"] = None
            _save_state(state)
            return {
                "ok": True,
                "status": "up_to_date",
                "uploaded_files": 0,
                "message": "当前没有新增的训练数据或本地迭代模型需要同步。",
            }

        bundle_bytes, manifest, selected = _build_contribution_bundle(cfg, all_items)
        bundle_sha = _sha256_bytes(bundle_bytes)
        hub_url = str(cfg.get("hub_url") or "").strip().rstrip("/")

        if export_only or not hub_url:
            outbox = _data_dir() / "contributions_outbox"
            outbox.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
            out_file = outbox / f"contrib_{cfg['client_id']}_{ts}_{bundle_sha[:8]}.zip"
            out_file.write_bytes(bundle_bytes)
            for it in selected:
                state["uploaded_files"][it["rel_path"]] = it["sha256"]
            rec = {
                "at": _now_iso(),
                "mode": "local_export",
                "files": len(selected),
                "bytes": len(bundle_bytes),
                "bundle_sha256": bundle_sha[:16],
                "path": str(out_file),
            }
            state["last_sync_at"] = rec["at"]
            state["last_sync_status"] = "exported_locally"
            state["last_sync_error"] = None
            state["history"].append(rec)
            _save_state(state)
            return {
                "ok": True,
                "status": "exported_locally",
                "uploaded_files": len(selected),
                "bundle_bytes": len(bundle_bytes),
                "bundle_sha256": bundle_sha,
                "export_path": str(out_file),
                "message": "未配置中转仓库地址，已生成脱敏贡献包到本地 outbox 目录。",
            }

        upload_url = f"{hub_url}/api/v1/contributions/upload"
        headers = {
            "Content-Type": "application/zip",
            "X-Tomoe-Client-Id": cfg["client_id"],
            "X-Tomoe-Bundle-Sha256": bundle_sha,
            "X-Tomoe-Version": str(manifest.get("installed_version") or "1.0.0"),
            "User-Agent": "TomoeAI-ContribClient/1.0",
        }
        if cfg.get("upload_key"):
            headers["X-Tomoe-Upload-Key"] = str(cfg["upload_key"])

        req = urllib.request.Request(upload_url, data=bundle_bytes, headers=headers, method="POST")
        try:
            with _open_url(req, timeout=60) as resp:
                resp_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            state["last_sync_at"] = _now_iso()
            state["last_sync_status"] = "error"
            state["last_sync_error"] = str(exc)[:300]
            _save_state(state)
            raise RuntimeError(f"上传到仓库中转服务失败: {exc}") from exc

        if not isinstance(resp_data, dict) or not resp_data.get("ok"):
            err_msg = str(resp_data)
            state["last_sync_at"] = _now_iso()
            state["last_sync_status"] = "error"
            state["last_sync_error"] = err_msg[:300]
            _save_state(state)
            raise RuntimeError(f"仓库中转服务拒绝接收: {err_msg}")

        for it in selected:
            state["uploaded_files"][it["rel_path"]] = it["sha256"]
        rec = {
            "at": _now_iso(),
            "mode": "hub_upload",
            "files": len(selected),
            "bytes": len(bundle_bytes),
            "bundle_sha256": bundle_sha[:16],
            "hub_url": hub_url,
            "git_commit": resp_data.get("git_commit"),
            "git_pushed": resp_data.get("git_pushed"),
        }
        state["last_sync_at"] = rec["at"]
        state["last_sync_status"] = "uploaded"
        state["last_sync_error"] = None
        state["history"].append(rec)
        _save_state(state)
        return {
            "ok": True,
            "status": "uploaded",
            "uploaded_files": len(selected),
            "bundle_bytes": len(bundle_bytes),
            "bundle_sha256": bundle_sha,
            "hub_response": resp_data,
        }


# ---------------------------------------------------------------------------
# Pull-Update Engine (Client pulls Owner's latest model & compiled engine releases)
# ---------------------------------------------------------------------------

def _parse_ver_tuple(v: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", str(v or "0"))
    return tuple(int(x) for x in nums) if nums else (0,)


def _is_newer(remote_v: str, local_v: str) -> bool:
    rt = _parse_ver_tuple(remote_v)
    lt = _parse_ver_tuple(local_v)
    n = max(len(rt), len(lt))
    rt = rt + (0,) * (n - len(rt))
    lt = lt + (0,) * (n - len(lt))
    return rt > lt


def _set_update_progress(**fields: Any) -> dict[str, Any]:
    with _UPDATE_PROGRESS_LOCK:
        _UPDATE_PROGRESS.update(fields)
        _UPDATE_PROGRESS["updated_at"] = _now_iso()
        return dict(_UPDATE_PROGRESS)


def get_update_progress() -> dict[str, Any]:
    with _UPDATE_PROGRESS_LOCK:
        return dict(_UPDATE_PROGRESS)


def _resolve_manifest_url(cfg: dict[str, Any], channel: str) -> str:
    cands = _resolve_manifest_candidates(cfg, channel)
    return cands[0] if cands else ""


def _resolve_manifest_candidates(
    cfg: dict[str, Any],
    channel: str,
    manifest_url: Optional[str] = None,
) -> list[str]:
    explicit_arg = (manifest_url or "").strip()
    cfg_manifest = str(cfg.get("update_manifest_url") or "").strip()
    hub = str(cfg.get("hub_url") or "").strip().rstrip("/")
    hub_latest = f"{hub}/api/v1/releases/latest?channel={urllib.parse.quote(channel)}" if hub else ""

    channel_defaults = _release_channel_defaults()
    official_hubs = {DEFAULT_HUB_URL, str(channel_defaults.get("hub_url") or "").strip().rstrip("/")} - {""}
    official_manifests = {
        DEFAULT_UPDATE_MANIFEST_URL,
        str(channel_defaults.get("update_manifest_url") or "").strip(),
    } - {""}

    is_custom_hub = bool(hub) and hub not in official_hubs
    is_custom_manifest = bool(cfg_manifest) and cfg_manifest not in official_manifests

    ordered: list[str] = []
    if explicit_arg:
        ordered.append(explicit_arg)
    if is_custom_manifest:
        ordered.append(cfg_manifest)
        if hub_latest:
            ordered.append(hub_latest)
    elif is_custom_hub:
        ordered.append(hub_latest)
        if cfg_manifest:
            ordered.append(cfg_manifest)
    else:
        # Official endpoints: prefer Hub proxy first (fast CDN), auto-fallback to GitHub direct
        if hub_latest:
            ordered.append(hub_latest)
        if cfg_manifest:
            ordered.append(cfg_manifest)
        if not ordered:
            ordered.extend([
                f"{DEFAULT_HUB_URL}/api/v1/releases/latest?channel={urllib.parse.quote(channel)}",
                DEFAULT_UPDATE_MANIFEST_URL,
            ])

    out: list[str] = []
    for u in ordered:
        if u and u not in out:
            out.append(u)
    return out


_GH_RELEASE_DL_RE = re.compile(
    r"^https://github\.com/([^/]+/[^/]+)/releases/download/([^/]+)/([^/?#]+)$",
    re.IGNORECASE,
)
_HUB_RELEASE_DL_RE = re.compile(
    r"^https?://[^/]+/api/v1/releases/download/([^/]+)/([^/?#]+)$",
    re.IGNORECASE,
)


def _resolve_download_candidates(
    latest: dict[str, Any],
    cfg: dict[str, Any],
    *,
    manifest_source_url: str = "",
) -> list[str]:
    primary = str(latest.get("download_url") or "").strip()
    extras = [
        str(u).strip()
        for u in (latest.get("fallback_download_urls") or [])
        if isinstance(u, str) and str(u).strip()
    ]
    hub = str(cfg.get("hub_url") or "").strip().rstrip("/")
    derived: list[str] = []
    m_gh = _GH_RELEASE_DL_RE.match(primary)
    if m_gh:
        repo_path, tag, fname = m_gh.group(1), m_gh.group(2), m_gh.group(3)
        if hub and (hub == DEFAULT_HUB_URL or repo_path.lower() == DEFAULT_REPO_DISPLAY.lower()):
            derived.append(f"{hub}/api/v1/releases/download/{tag}/{fname}")
    else:
        m_hub = _HUB_RELEASE_DL_RE.match(primary)
        if m_hub and (not hub or hub == DEFAULT_HUB_URL):
            tag, fname = m_hub.group(1), m_hub.group(2)
            derived.append(f"https://github.com/{DEFAULT_REPO_DISPLAY}/releases/download/{tag}/{fname}")

    # Prefer the same origin family that just succeeded for manifest check (e.g. Hub proxy when GitHub is blocked)
    all_cands: list[str] = []
    src_host = (urllib.parse.urlparse(manifest_source_url).hostname or "").lower()
    hub_host = (urllib.parse.urlparse(hub).hostname or "").lower() if hub else ""
    prefer_hub = bool(src_host and hub_host and src_host == hub_host)

    raw_pool = [primary, *extras, *derived]
    if prefer_hub:
        hub_urls = [u for u in raw_pool if u and (urllib.parse.urlparse(u).hostname or "").lower() == hub_host]
        other_urls = [u for u in raw_pool if u and u not in hub_urls]
        raw_pool = hub_urls + other_urls

    for u in raw_pool:
        if u and u not in all_cands:
            all_cands.append(u)
    return all_cands


def check_for_updates(manifest_url: Optional[str] = None) -> dict[str, Any]:
    cfg = load_config()
    installed = load_installed_version()
    channel = installed.get("channel") or "stable"
    candidates = _resolve_manifest_candidates(cfg, channel, manifest_url=manifest_url)
    if not candidates:
        return {
            "ok": True,
            "configured": False,
            "has_update": False,
            "installed": installed,
            "message": "尚未配置更新服务地址（hub_url 或 update_manifest_url）。",
        }

    remote = None
    used_url = candidates[0]
    errors: list[str] = []
    for url in candidates:
        req = urllib.request.Request(url, headers={"User-Agent": "TomoeAI-Updater/1.1"}, method="GET")
        try:
            with _open_url(req, timeout=18) as resp:
                remote = json.loads(resp.read().decode("utf-8", errors="replace"))
            used_url = url
            break
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    if remote is None:
        return {
            "ok": False,
            "configured": True,
            "has_update": False,
            "installed": installed,
            "manifest_url": used_url,
            "error": f"检查更新失败（已尝试 {len(candidates)} 个源）: {' | '.join(errors)[:400]}",
        }

    if not isinstance(remote, dict) or not remote.get("version"):
        return {
            "ok": True,
            "configured": True,
            "has_update": False,
            "installed": installed,
            "manifest_url": used_url,
            "message": "更新源暂无已发布版本。",
        }

    remote_ver = str(remote.get("version"))
    remote_models_ver = str(remote.get("models_version") or remote_ver)
    has_update = (
        _is_newer(remote_ver, installed["version"])
        or _is_newer(remote_models_ver, installed["models_version"])
    )

    dl = str(remote.get("download_url") or "").strip()
    if dl and dl.startswith("/"):
        parsed = urllib.parse.urlparse(used_url)
        dl = f"{parsed.scheme}://{parsed.netloc}{dl}"

    fallbacks: list[str] = []
    for fb in (remote.get("fallback_download_urls") or []):
        fb_s = str(fb or "").strip()
        if fb_s.startswith("/"):
            parsed = urllib.parse.urlparse(used_url)
            fb_s = f"{parsed.scheme}://{parsed.netloc}{fb_s}"
        if fb_s and fb_s != dl and fb_s not in fallbacks:
            fallbacks.append(fb_s)

    result = {
        "ok": True,
        "configured": True,
        "has_update": has_update,
        "installed": installed,
        "manifest_url": used_url,
        "latest": {
            "version": remote_ver,
            "engine_version": str(remote.get("engine_version") or remote_ver),
            "models_version": remote_models_ver,
            "kind": str(remote.get("kind") or "models"),
            "published_at": str(remote.get("published_at") or ""),
            "notes": str(remote.get("notes") or ""),
            "sha256": str(remote.get("sha256") or ""),
            "size_bytes": int(remote.get("size_bytes") or 0),
            "size_mb": round(int(remote.get("size_bytes") or 0) / (1024 * 1024), 2),
            "download_url": dl,
            "fallback_download_urls": fallbacks,
        },
        "checked_at": _now_iso(),
    }
    with _LOCK:
        st = _load_state()
        st["last_update_check"] = result
        _save_state(st)
    return result


def _is_protected_rel(rel_posix: str) -> bool:
    norm = rel_posix.strip("/").lower()
    bare = norm.removeprefix("engine/")
    if norm in _PROTECTED_REL_PATHS or bare in _PROTECTED_REL_PATHS:
        return True
    if bare.startswith(("data/update_backups/", "data/update_downloads/", "data/contributions_outbox/")):
        return True
    if bare.startswith("oas_embedded/config/") and bare.endswith(".json") and bare != "oas_embedded/config/template.json":
        return True
    return False


def _release_root() -> Path:
    # Unified release layout: <ReleaseRoot>/engine (WORKSPACE) + <ReleaseRoot>/bot
    if WORKSPACE.name.lower() == "engine" and (WORKSPACE.parent / "bot").is_dir():
        return WORKSPACE.parent
    return WORKSPACE


def _download_update_archive(
    candidates: list[str],
    zip_file: Path,
    *,
    expected_sha: str,
    total_hint: int,
    target_ver: str,
) -> tuple[str, str]:
    part_file = zip_file.with_suffix(".zip.part")
    errors: list[str] = []
    for idx, dl_url in enumerate(candidates, start=1):
        _set_update_progress(
            running=True,
            stage="downloading",
            target_version=target_ver,
            downloaded_bytes=0,
            total_bytes=total_hint,
            percent=0.0,
            speed_mbps=0.0,
            source_url=dl_url,
            message=f"正在下载 v{target_ver}（源 {idx}/{len(candidates)}）…",
            error=None,
        )
        h = hashlib.sha256()
        downloaded = 0
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(dl_url, headers={"User-Agent": "TomoeAI-Updater/1.1"}, method="GET")
            with _open_url(req, timeout=45) as resp:
                hdr_len = int(resp.headers.get("Content-Length") or 0)
                total = hdr_len if hdr_len > 0 else total_hint
                with part_file.open("wb") as out_f:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        h.update(chunk)
                        downloaded += len(chunk)
                        elapsed = max(0.05, time.monotonic() - t0)
                        speed = (downloaded / (1024 * 1024)) / elapsed
                        pct = round((downloaded * 100.0 / total), 1) if total > 0 else 0.0
                        _set_update_progress(
                            downloaded_bytes=downloaded,
                            total_bytes=total,
                            percent=min(99.5, pct),
                            speed_mbps=round(speed, 2),
                            message=(
                                f"正在下载 v{target_ver}：{downloaded / (1024 * 1024):.1f}"
                                + (f" / {total / (1024 * 1024):.1f} MB（{pct:.0f}%）" if total > 0 else " MB")
                                + f" · {speed:.2f} MB/s"
                            ),
                        )
            actual_sha = h.hexdigest().lower()
            if expected_sha and actual_sha != expected_sha:
                part_file.unlink(missing_ok=True)
                errors.append(
                    f"{dl_url}: SHA256 校验失败（期望 {expected_sha[:16]}，实际 {actual_sha[:16]}）"
                )
                continue
            part_file.replace(zip_file)
            return actual_sha, dl_url
        except Exception as exc:
            part_file.unlink(missing_ok=True)
            errors.append(f"{dl_url}: {exc}")
    raise RuntimeError(f"下载更新包失败（已尝试 {len(candidates)} 个下载源）: {' | '.join(errors)[:500]}")


def apply_update(*, confirm: bool = False, manifest_url: Optional[str] = None) -> dict[str, Any]:
    if confirm is not True:
        raise PermissionError("需要用户显式确认（confirm=true）才会下载并应用更新。")

    if not _UPDATE_LOCK.acquire(blocking=False):
        raise RuntimeError("已有更新任务正在进行中，请稍候完成后再试。")

    try:
        _set_update_progress(
            running=True,
            stage="checking",
            target_version="",
            downloaded_bytes=0,
            total_bytes=0,
            percent=0.0,
            speed_mbps=0.0,
            source_url="",
            message="正在检查官方最新版本…",
            error=None,
            result=None,
        )
        cfg = load_config()
        info = check_for_updates(manifest_url=manifest_url)
        if not info.get("ok"):
            raise RuntimeError(info.get("error") or "检查更新失败")
        latest = info.get("latest")
        if not latest or not latest.get("download_url"):
            raise RuntimeError("未获取到有效的更新包下载地址")

        candidates = _resolve_download_candidates(
            latest,
            cfg,
            manifest_source_url=str(info.get("manifest_url") or ""),
        )
        expected_sha = str(latest.get("sha256") or "").strip().lower()
        target_ver = str(latest["version"])
        prev_ver = info["installed"]["version"]
        total_hint = int(latest.get("size_bytes") or 0)

        dl_dir = _data_dir() / "update_downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        zip_file = dl_dir / f"update_{target_ver}.zip"

        actual_sha, used_dl_url = _download_update_archive(
            candidates,
            zip_file,
            expected_sha=expected_sha,
            total_hint=total_hint,
            target_ver=target_ver,
        )

        _set_update_progress(
            stage="applying",
            percent=99.6,
            message=f"校验通过，正在安全写入 v{target_ver} 更新文件…",
        )

        ts = datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
        backup_dir = _data_dir() / "update_backups" / f"from_{prev_ver}_{ts}"
        pending_dir = _data_dir() / "pending_update"
        release_root = _release_root()

        updated_live: list[str] = []
        staged_restart: list[str] = []
        skipped_protected: list[str] = []
        skipped_unchanged: int = 0

        with _LOCK:
            with zipfile.ZipFile(zip_file, "r") as zf:
                if zf.testzip() is not None:
                    raise RuntimeError("更新压缩包 CRC 损坏，已中止安装。")
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    rel = member.filename.replace("\\", "/").lstrip("/")
                    # Reject zip-slip traversal
                    if ".." in Path(rel).parts or ":" in rel:
                        raise RuntimeError(f"更新包包含非法路径: {rel}")
                    if _is_protected_rel(rel):
                        skipped_protected.append(rel)
                        continue

                    # Map bot/* to release_root/bot/* if unified layout, else WORKSPACE/*
                    if rel.startswith("bot/") and release_root != WORKSPACE:
                        dst = (release_root / rel).resolve()
                        base_guard = release_root.resolve()
                    elif rel.startswith("engine/") and release_root != WORKSPACE:
                        dst = (release_root / rel).resolve()
                        base_guard = release_root.resolve()
                    else:
                        dst = (WORKSPACE / rel).resolve()
                        base_guard = WORKSPACE.resolve()

                    if not dst.is_relative_to(base_guard):
                        raise RuntimeError(f"更新目标越界: {rel}")

                    payload = zf.read(member)

                    # Skip identical files so updates stay fast and don't stage unchanged binaries
                    if dst.is_file():
                        try:
                            if dst.stat().st_size == len(payload) and _sha256_file(dst) == _sha256_bytes(payload):
                                skipped_unchanged += 1
                                continue
                        except OSError:
                            pass

                    # Backup previous file if it exists
                    if dst.is_file():
                        bk = backup_dir / dst.relative_to(base_guard)
                        bk.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(dst, bk)

                    # Try live atomic write for models/json/web/py; stage locked .pyd/.dll/.exe on Windows
                    is_binary = dst.suffix.lower() in _LOCKED_BINARY_EXTS
                    if is_binary and dst.exists():
                        staged = pending_dir / dst.relative_to(base_guard)
                        staged.parent.mkdir(parents=True, exist_ok=True)
                        staged.write_bytes(payload)
                        staged_restart.append(rel)
                    else:
                        try:
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            tmp = dst.with_suffix(dst.suffix + ".upd_tmp")
                            tmp.write_bytes(payload)
                            tmp.replace(dst)
                            updated_live.append(rel)
                        except PermissionError:
                            staged = pending_dir / dst.relative_to(base_guard)
                            staged.parent.mkdir(parents=True, exist_ok=True)
                            staged.write_bytes(payload)
                            staged_restart.append(rel)

            # Save metadata for backup & pending staging
            if backup_dir.exists():
                _write_json_atomic(backup_dir / "_backup_meta.json", {
                    "from_version": prev_ver,
                    "to_version": target_ver,
                    "created_at": _now_iso(),
                    "base_root": str(release_root),
                    "updated_live": updated_live,
                    "staged_restart": staged_restart,
                })

            if staged_restart:
                _write_json_atomic(pending_dir / "_pending_meta.json", {
                    "target_version": target_ver,
                    "target_root": str(release_root),
                    "files": staged_restart,
                    "created_at": _now_iso(),
                })

            # Update installed version record
            new_ver = load_installed_version()
            new_ver["version"] = target_ver
            new_ver["engine_version"] = latest["engine_version"]
            new_ver["models_version"] = latest["models_version"]
            new_ver["updated_at"] = _now_iso()
            _write_json_atomic(_installed_version_path(), new_ver)

            # Refresh baseline SHA256 for newly pulled official models so client won't re-upload owner's own update!
            baseline = _read_json(_baseline_sha_path(), {})
            if not isinstance(baseline, dict):
                baseline = {}
            for rel in updated_live:
                p = WORKSPACE / rel
                if p.is_file() and (rel.startswith("models/") or rel.startswith("experiments/")):
                    if p.suffix.lower() == ".json":
                        baseline[rel] = _sha256_bytes(_sanitize_text_file(p))
                    else:
                        baseline[rel] = _sha256_file(p)
            _write_json_atomic(_baseline_sha_path(), baseline)

        # Reload in-memory policy / OCR cache if models updated
        try:
            from chess_pro.brain import get_shared_policy_net
            get_shared_policy_net(reload=True)
        except Exception:
            pass

        res = {
            "ok": True,
            "from_version": prev_ver,
            "updated_to": target_ver,
            "models_version": latest["models_version"],
            "sha256": actual_sha,
            "download_source": used_dl_url,
            "updated_live_count": len(updated_live),
            "staged_restart_count": len(staged_restart),
            "skipped_unchanged_count": skipped_unchanged,
            "skipped_protected": skipped_protected,
            "restart_required": len(staged_restart) > 0,
            "backup_dir": str(backup_dir) if backup_dir.exists() else None,
        }
        _set_update_progress(
            running=False,
            stage="done",
            percent=100.0,
            message=f"已更新至 v{target_ver}（更新 {len(updated_live)} 项）",
            error=None,
            result=res,
        )
        return res
    except Exception as exc:
        _set_update_progress(
            running=False,
            stage="error",
            error=str(exc),
            message=f"更新失败：{exc}",
        )
        raise
    finally:
        _UPDATE_LOCK.release()


def start_apply_update_async(*, confirm: bool = False, manifest_url: Optional[str] = None) -> dict[str, Any]:
    if confirm is not True:
        raise PermissionError("需要用户显式确认（confirm=true）才会下载并应用更新。")
    cur = get_update_progress()
    if cur.get("running"):
        return {"ok": True, "started": False, "already_running": True, "progress": cur}

    _set_update_progress(
        running=True,
        stage="starting",
        target_version="",
        downloaded_bytes=0,
        total_bytes=0,
        percent=0.0,
        speed_mbps=0.0,
        source_url="",
        message="正在准备下载官方更新…",
        error=None,
        result=None,
    )

    def _worker() -> None:
        try:
            apply_update(confirm=True, manifest_url=manifest_url)
        except Exception:
            # Error state already recorded in _UPDATE_PROGRESS by apply_update()
            pass

    t = threading.Thread(target=_worker, name="tomoe-pull-update", daemon=True)
    t.start()
    return {"ok": True, "started": True, "already_running": False, "progress": get_update_progress()}


def rollback_last_update() -> dict[str, Any]:
    with _LOCK:
        broot = _data_dir() / "update_backups"
        if not broot.is_dir():
            raise FileNotFoundError("没有可回滚的历史备份")
        dirs = sorted([d for d in broot.iterdir() if d.is_dir()], reverse=True)
        if not dirs:
            raise FileNotFoundError("没有可回滚的历史备份")
        latest_bk = dirs[0]
        meta = _read_json(latest_bk / "_backup_meta.json", {})
        base_root = Path(meta.get("base_root") or _release_root())
        restored = 0
        for p in latest_bk.rglob("*"):
            if not p.is_file() or p.name == "_backup_meta.json":
                continue
            rel = p.relative_to(latest_bk)
            dst = base_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            restored += 1
        if meta.get("from_version"):
            ver = load_installed_version()
            ver["version"] = str(meta["from_version"])
            ver["updated_at"] = _now_iso()
            _write_json_atomic(_installed_version_path(), ver)
        return {
            "ok": True,
            "restored_files": restored,
            "restored_from": latest_bk.name,
            "version": meta.get("from_version"),
        }


def _background_sync_loop() -> None:
    while not _SYNC_STOP.wait(60.0):
        try:
            cfg = load_config()
            if not (cfg.get("enabled") and cfg.get("auto_sync") and cfg.get("hub_url")):
                continue
            st = _load_state()
            last = st.get("last_sync_at")
            if last:
                try:
                    dt = datetime.fromisoformat(str(last))
                    age_min = (datetime.now(TZ) - dt).total_seconds() / 60.0
                    if age_min < float(cfg.get("sync_interval_minutes", 30)):
                        continue
                except Exception:
                    pass
            found = _collect_candidates(cfg, include_already_uploaded=False)
            if found["total_files"] > 0:
                sync_now(export_only=False)
        except Exception:
            pass


def start_background_sync() -> None:
    global _SYNC_THREAD
    with _LOCK:
        if _SYNC_THREAD is not None and _SYNC_THREAD.is_alive():
            return
        _SYNC_STOP.clear()
        _SYNC_THREAD = threading.Thread(target=_background_sync_loop, name="tomoe-contrib-sync", daemon=True)
        _SYNC_THREAD.start()


def stop_background_sync() -> None:
    _SYNC_STOP.set()


def attach_routes(app):
    from fastapi import HTTPException, Query

    @app.on_event("startup")
    def _contrib_startup():
        start_background_sync()

    @app.on_event("shutdown")
    def _contrib_shutdown():
        stop_background_sync()

    @app.get("/tomoe-ai/contribution/config")
    def get_contribution_config(scan: bool = Query(default=False)):
        cfg = load_config()
        st = _load_state()
        if scan:
            prev = preview_pending()
            pending = {
                "training_data_count": prev["training_data_count"],
                "model_iteration_count": prev["model_iteration_count"],
                "total_files": prev["total_files"],
                "total_mb": prev["total_mb"],
                "scanned": True,
            }
        else:
            pending = dict(_LAST_PREVIEW_SUMMARY)
        return {
            "ok": True,
            "config": cfg,
            "installed_version": load_installed_version(),
            "pending": pending,
            "last_sync_at": st.get("last_sync_at"),
            "last_sync_status": st.get("last_sync_status"),
            "last_sync_error": st.get("last_sync_error"),
            "history": (st.get("history") or [])[-10:],
            "privacy_notice": (
                "默认关闭；仅在你主动勾选后才上传脱敏的操作轨迹与本地模型迭代权重，"
                "绝不上传账号密码、API 密钥、本机路径或未脱敏截图。"
            ),
        }

    @app.post("/tomoe-ai/contribution/config")
    def update_contribution_config(body: dict[str, Any]):
        try:
            cfg = save_config(body or {}, source=str((body or {}).get("consent_source") or "bot_ui"))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "ok": True,
            "config": cfg,
            "message": "已保存协同优化与更新配置" + ("（已启用贡献同步）" if cfg["enabled"] else "（当前未勾选贡献，不会上传任何数据）"),
        }

    @app.get("/tomoe-ai/contribution/preview")
    def get_contribution_preview():
        return preview_pending()

    @app.post("/tomoe-ai/contribution/sync")
    def post_contribution_sync(body: Optional[dict[str, Any]] = None):
        body = body or {}
        try:
            return sync_now(
                export_only=bool(body.get("export_only", False)),
                force_all=bool(body.get("force_all", False)),
            )
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.get("/tomoe-ai/update/status")
    def get_update_status():
        cfg = load_config()
        st = _load_state()
        broot = _data_dir() / "update_backups"
        backups = sorted([d.name for d in broot.iterdir() if d.is_dir()], reverse=True) if broot.is_dir() else []
        pending_meta_path = _data_dir() / "pending_update" / "_pending_meta.json"
        pending_meta = None
        if pending_meta_path.is_file():
            loaded_pending = _read_json(pending_meta_path, {})
            if isinstance(loaded_pending, dict) and (
                str(loaded_pending.get("target_version") or "").strip()
                or (isinstance(loaded_pending.get("files"), list) and len(loaded_pending.get("files") or []) > 0)
            ):
                pending_meta = loaded_pending
        return {
            "ok": True,
            "installed": load_installed_version(),
            "hub_url": cfg.get("hub_url", ""),
            "update_manifest_url": cfg.get("update_manifest_url", ""),
            "last_check": st.get("last_update_check"),
            "backups": backups[:5],
            "pending_restart_update": pending_meta,
        }

    @app.get("/tomoe-ai/update/check")
    def get_update_check(manifest_url: Optional[str] = Query(default=None)):
        return check_for_updates(manifest_url=manifest_url)

    @app.post("/tomoe-ai/update/check")
    def post_update_check(body: Optional[dict[str, Any]] = None):
        body = body or {}
        return check_for_updates(manifest_url=body.get("manifest_url"))

    @app.get("/tomoe-ai/update/progress")
    def get_update_progress_route():
        return {"ok": True, **get_update_progress()}

    @app.post("/tomoe-ai/update/apply-async")
    def post_update_apply_async(body: Optional[dict[str, Any]] = None):
        body = body or {}
        try:
            return start_apply_update_async(
                confirm=bool(body.get("confirm", False)),
                manifest_url=body.get("manifest_url"),
            )
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, str(exc)) from exc

    @app.post("/tomoe-ai/update/apply")
    def post_update_apply(body: Optional[dict[str, Any]] = None):
        body = body or {}
        try:
            return apply_update(
                confirm=bool(body.get("confirm", False)),
                manifest_url=body.get("manifest_url"),
            )
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, str(exc)) from exc

    @app.post("/tomoe-ai/update/rollback")
    def post_update_rollback():
        try:
            return rollback_last_update()
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc

    return app
