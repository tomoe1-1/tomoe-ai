"""Read/merge write play_progress.json for Learn/Play depth writeback."""
from __future__ import annotations
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

TZ = timezone(timedelta(hours=8))
_LOCK = threading.RLock()
_WORKSPACE = Path(__file__).resolve().parents[1]
_LOCAL_PROGRESS = _WORKSPACE / "data" / "play_progress.json"
_LEGACY_BOT_DIR = Path(r"F:/tomoe-bot")
CANDIDATES = [
    _LEGACY_BOT_DIR / "play_progress.json",
    _LOCAL_PROGRESS,
]


def resolve_path() -> Path:
    data_env = os.environ.get("TOMOE_DATA_DIR", "").strip()
    if data_env:
        p = Path(data_env) / "play_progress.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    use_legacy = False
    try:
        use_legacy = (
            _WORKSPACE.resolve() == Path(r"F:/tomoe-ai").resolve()
            and _LEGACY_BOT_DIR.is_dir()
        )
    except OSError:
        use_legacy = False
    if use_legacy:
        for path in CANDIDATES:
            if path.exists():
                return path
        CANDIDATES[0].parent.mkdir(parents=True, exist_ok=True)
        return CANDIDATES[0]
    _LOCAL_PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    return _LOCAL_PROGRESS


def read() -> dict:
    path = resolve_path()
    if not path.exists():
        return {"title": "会玩清单", "depths": {}, "ok": False}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    data.setdefault("depths", {})
    data["ok"] = True
    data["source"] = str(path)
    return data


def merge(patch: dict) -> dict:
    """Shallow-merge top-level keys; depths merged per-key."""
    with _LOCK:
        path = resolve_path()
        data = {}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        data.setdefault("depths", {})
        for key, value in (patch or {}).items():
            if key == "depths" and isinstance(value, dict):
                for dkey, dval in value.items():
                    prev = data["depths"].get(dkey)
                    if isinstance(prev, dict) and isinstance(dval, dict):
                        merged = dict(prev)
                        merged.update(dval)
                        data["depths"][dkey] = merged
                    else:
                        data["depths"][dkey] = dval
            elif key in ("ok", "source"):
                continue
            else:
                data[key] = value
        data["updated"] = datetime.now(TZ).strftime("%Y-%m-%d %H:%M Asia/Shanghai")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        data["ok"] = True
        data["source"] = str(path)
        return data


def note_learn(*, kind: str, item_id: str, status: str, detail: str = "") -> dict:
    depth = "可复用" if status in ("executable_tasks", "verified", "trial_passed") else "已保存待核验"
    reason = {
        "workflow": "workflow_" + status,
        "skill": "skill_" + status,
        "skill_run": "skill_run_" + status,
    }.get(kind, kind + "_" + status)
    learn = {
        "depth": depth,
        "reason": reason,
        "kind": kind,
        "id": item_id,
        "status": status,
        "detail": (detail or "")[:240],
        "at": datetime.now(TZ).isoformat(),
    }
    return merge({
        "Learn": learn,
        "depths": {"Learn": learn},
        "note": f"学路径写回：{kind} {item_id} → {status}",
    })
