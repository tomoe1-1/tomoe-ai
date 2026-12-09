"""Runtime CfC play helper: legal+confident predictions may be executed.

The real-device execute switch lives in training/liquid/auto_config.json
under the existing "execute" key. Checkpoint files stay shadow_only
(execute=false) so load_checkpoint still accepts them. Training / autotrain
never promotes into models/.

Pipeline: existing screenshot, page, OCR and features (unchanged) ->
legal_labels_for (current-frame allowlist) -> ShadowPolicy.observe ->
EXECUTE only when the switch is on AND would_accept AND a visible
template for that label is matched. Illegal, low-confidence, missing-
candidate, or unmatched actions fall back to the native/OAS path.
Never random taps. live.py is not imported.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONFIG_FILE = ROOT / "training" / "liquid" / "auto_config.json"
LIQUID_PYTHON = ROOT / "training" / "liquid" / ".venv" / "Scripts" / "python.exe"
DEFAULT_MODEL = ROOT / "experiments" / "run-cycle0403-20261110-111714" / "cfc"
FALLBACK_MODEL = ROOT / "experiments" / "liquid-ryoutoppa-20261110-cpu64" / "cfc"

# Pages the trained RyouToppa policy may actually tap on. page_guild is
# left out so a CollectiveMissions leftover cannot be dismissed by BACK.
SAFE_PAGES = frozenset({
    "page_main",
    "page_exploration",
    "page_realm_raid",
    "page_kekkai_toppa",
    "page_battle_prepare",
    "page_battle",
    "page_battle_result",
    "page_reward",
    "page_town",
})

# Trained vocab -> existing standalone play assets only. No invented coords.
LABEL_ASSETS = {
    "click:PAGE_MAIN_GOTO_EXPLORATION": ("I_MAIN_GOTO_EXPLORATION",),
    "click:PAGE_EXPLORATION_GOTO_REALM_RAID": ("I_EXPLORATION_GOTO_REALM_RAID",),
    "click:RES_RYOU_TOPPA": ("I_RYOU_TOPPA",),
    "click:RES_FIRE": ("I_FIRE", "I_FIRE_AGAIN", "GI_FIRE", "I_START_TOPPA_BUTTON"),
    "click:SETTLEMENT_RESULT_CONTINUE": ("I_SETTLEMENT_CONTINUE", "I_SECRET_RANK_CONTINUE"),
    "click:UI_UI_BACK_RED": ("I_UI_BACK_RED",),
    "click:UI_UI_BACK_YELLOW": ("I_UI_BACK_YELLOW",),
    "click:PAGE_TOWN_GOTO_MAIN": ("I_TOWN_GOTO_MAIN",),
    "click:GB_PREPARE_HIGHLIGHT": ("I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK"),
    "click:GG_G_ACCEPT": ("I_G_ACCEPT", "GG_G_ACCEPT"),
    "click:RECOVERY_EXIT_BACK_ARROW": (),
    "click:area_1": (),
    "click:area_2": (),
    "click:area_3": (),
    "click:safe_area": (),
}


# OAS RuleClick centers from tasks/RyouToppa/dev/click.json (roi x+w/2, y+h/2).
AREA_CLICK_ROIS = {
    "click:area_1": [533, 162, 177, 74],
    "click:area_2": [863, 164, 181, 71],
    "click:area_3": [532, 292, 181, 87],
    "click:safe_area": [182, 213, 160, 229],
}
AREA_DONE_ASSETS = {
    "click:area_1": ("I_AREA_1_FINISHED", "I_AREA_1_FINISHED_NEW", "I_AREA_1_IS_FAILURE", "I_AREA_1_IS_FAILURE_NEW"),
    "click:area_2": ("I_AREA_2_FINISHED", "I_AREA_2_FINISHED_NEW", "I_AREA_2_IS_FAILURE", "I_AREA_2_IS_FAILURE_NEW"),
    "click:area_3": ("I_AREA_3_FINISHED", "I_AREA_3_FINISHED_NEW", "I_AREA_3_IS_FAILURE", "I_AREA_3_IS_FAILURE_NEW"),
}


def area_mask_from_frame(image) -> int:
    """Bits 0..2 mark trained area_1..3 already finished/failed (OAS templates)."""
    from standalone.match import match_asset
    mask = 0
    for i, lab in enumerate(("click:area_1", "click:area_2", "click:area_3"), start=1):
        for aid in AREA_DONE_ASSETS[lab]:
            try:
                hit = match_asset(image, aid)
            except FileNotFoundError:
                continue
            if hit.get("ok") and float(hit.get("score") or 0) >= 0.80:
                mask |= 1 << (i - 1)
                break
    return mask


def resolve_area_click(image, label):
    """Return OAS click-ROI center if this area is still open."""
    from standalone.match import match_asset
    roi = AREA_CLICK_ROIS.get(label)
    if not roi:
        return {"ok": False, "reason": "not_an_area"}
    # OAS C_SAFE_AREA is only a post-进攻 miss click, never an opening tap.
    if label == "click:safe_area":
        return {"ok": False, "reason": "safe_area_not_an_opening_tap", "roi": roi}
    for aid in AREA_DONE_ASSETS.get(label, ()):
        try:
            hit = match_asset(image, aid)
        except FileNotFoundError:
            continue
        if hit.get("ok") and float(hit.get("score") or 0) >= 0.80:
            return {"ok": False, "reason": "area_finished_or_failed", "asset": aid, "score": hit.get("score")}
    x, y, w, h = [int(v) for v in roi]
    return {"ok": True, "asset": label, "score": 1.0, "center": [x + w // 2, y + h // 2], "roi": roi, "tried": []}



def load_play_config(path=None):
    raw = json.loads(Path(path or CONFIG_FILE).read_text(encoding="utf-8-sig"))
    execute = raw.get("execute")
    if execute not in (True, False):
        raise ValueError("auto_config execute must be a boolean")
    model = raw.get("play_model")
    model_path = Path(model) if model else DEFAULT_MODEL
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not (model_path / "policy.pt").is_file():
        model_path = FALLBACK_MODEL
    confidence = raw.get("confidence", 0.85)
    return {
        "execute": bool(execute),
        "confidence": float(confidence),
        "model": model_path,
        "task": raw.get("task") or "RyouToppa",
        "raw": raw,
    }


def resolve_model(config=None):
    cfg = config or load_play_config()
    path = Path(cfg["model"])
    if not (path / "policy.pt").is_file() or not (path / "policy.json").is_file():
        raise FileNotFoundError(f"CfC checkpoint missing: {path}")
    return path


def match_visible_asset(loop, image, label, page=None):
    """Return the first visible, unbanned template for a legal label, or None."""
    from standalone.match import match_asset

    if page is not None:
        loop._last_page = page
    assets = LABEL_ASSETS.get(label) or ()
    tried = []
    for asset_id in assets:
        try:
            # Prefer NativePlayLoop.match so avatar / top-bar bans apply.
            if hasattr(loop, "match"):
                hit = loop.match(asset_id, image)
            else:
                hit = match_asset(image, asset_id)
        except FileNotFoundError as exc:
            tried.append({"asset": asset_id, "ok": False, "error": "missing_template", "detail": str(exc)})
            continue
        row = {
            "asset": asset_id,
            "ok": bool(hit.get("ok")),
            "score": float(hit.get("score") or 0),
            "center": hit.get("center"),
            "reject": hit.get("reject"),
        }
        tried.append(row)
        if row["ok"] and row["center"] and len(row["center"]) >= 2 and not row["reject"]:
            return {"ok": True, "asset": asset_id, "score": row["score"],
                    "center": [int(row["center"][0]), int(row["center"][1])],
                    "tried": tried}
    if label in AREA_CLICK_ROIS:
        area = resolve_area_click(image, label)
        area["tried"] = tried + (area.get("tried") or [])
        return area
    return {"ok": False, "asset": None, "score": 0.0, "center": None, "tried": tried}


def build_state(task, page, *, episode_step=0, prev_target=None,
                steps_in_page=0, last_changed=None, battle_count=0, area_mask=0):
    return {
        "task": task,
        "page": page,
        "prev_target": prev_target,
        "steps_in_page": int(steps_in_page or 0),
        "last_changed": last_changed,
        "episode_step": int(episode_step or 0),
        "battle_count": int(battle_count or 0),
        "area_mask": int(area_mask or 0),
    }


_TORCH_AVAILABLE_CACHE: bool | None = None
_SHADOW_POLICY_CACHE: dict[tuple[str, float, bool], object] = {}


def decide_inprocess(state, *, device, session, timestamp, legal_labels,
                     allow_execute, model, confidence):
    from tools.liquid_shadow import pair_from_state
    from trace.liquid_model import ShadowPolicy

    pair = pair_from_state(state)
    cache_key = (str(model), round(float(confidence), 4), bool(allow_execute))
    policy = _SHADOW_POLICY_CACHE.get(cache_key)
    if policy is None:
        policy = ShadowPolicy(model, device="cpu", confidence=confidence,
                              allow_execute=bool(allow_execute))
        _SHADOW_POLICY_CACHE[cache_key] = policy
    result = policy.observe(
        pair, device=device, session=session, timestamp=timestamp,
        legal_labels=legal_labels,
    )
    result = dict(result)
    result["legal_labels"] = list(legal_labels) if legal_labels is not None else None
    result["model_path"] = str(model)
    return result


def decide_via_subprocess(state, *, device, session, timestamp, legal_labels,
                          allow_execute, model, confidence):
    if not LIQUID_PYTHON.is_file():
        raise FileNotFoundError(f"liquid venv missing: {LIQUID_PYTHON}")
    payload = {
        "state": state,
        "device": device,
        "session": session,
        "timestamp": timestamp,
        "legal_labels": list(legal_labels) if legal_labels is not None else None,
        "allow_execute": bool(allow_execute),
        "model": str(model),
        "confidence": confidence,
    }
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + ((os.pathsep + prev) if prev else "")
    proc = subprocess.run(
        [str(LIQUID_PYTHON), "-B", str(ROOT / "tools" / "liquid_play.py"), "--decide-json"],
        input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(ROOT),
        env=env,
        timeout=120,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"liquid decide failed rc={proc.returncode}: {err}")
    return json.loads(proc.stdout.decode("utf-8"))


def _torch_available():
    global _TORCH_AVAILABLE_CACHE
    if _TORCH_AVAILABLE_CACHE is not None:
        return _TORCH_AVAILABLE_CACHE
    try:
        import torch  # noqa: F401
        import ncps  # noqa: F401
        _TORCH_AVAILABLE_CACHE = True
    except ImportError:
        _TORCH_AVAILABLE_CACHE = False
    return _TORCH_AVAILABLE_CACHE


def decide(state, *, device, session, timestamp, legal_labels,
           allow_execute, model, confidence, allow_subprocess: bool = True):
    if _torch_available():
        return decide_inprocess(
            state, device=device, session=session, timestamp=timestamp,
            legal_labels=legal_labels, allow_execute=allow_execute,
            model=model, confidence=confidence,
        )
    if not allow_subprocess:
        return {
            "prediction": None,
            "confidence": 0.0,
            "would_accept": False,
            "reason": "inprocess_unavailable",
        }
    return decide_via_subprocess(
        state, device=device, session=session, timestamp=timestamp,
        legal_labels=legal_labels, allow_execute=allow_execute,
        model=model, confidence=confidence,
    )


def maybe_cfc_execute(loop, image, *, page, battle=None, episode_step=0,
                      area_mask=0, do_tap=True):
    """Attempt one legal CfC tap. Never handles mid-battle exit or Hunt start-Q.

    Returns executed=False so the caller falls back to native/OAS when the
    switch is off, the page is unsafe, the gate abstains, or no template hits.
    """
    cfg = load_play_config()
    out = {
        "executed": False,
        "reason": "not_attempted",
        "execute_flag": cfg["execute"],
        "prediction": None,
        "confidence": 0.0,
        "would_accept": False,
        "page": page,
        "task": getattr(loop, "task", None),
        "model": str(cfg["model"]),
    }
    if not cfg["execute"]:
        out["reason"] = "execute_flag_off"
        return out
    if getattr(loop, "read_only", False) or not do_tap:
        out["reason"] = "read_only_or_no_tap"
        return out
    if getattr(loop, "task", None) != "RyouToppa":
        out["reason"] = "untrained_or_other_task"
        return out
    if (battle or {}).get("exit_dialog") or (battle or {}).get("netherworld_start_question"):
        out["reason"] = "defer_hard_rule_dialog"
        return out
    if page not in SAFE_PAGES:
        out["reason"] = "unsafe_or_unknown_page"
        return out

    from trace.liquid_legal import legal_labels_for

    if not area_mask and page in ("page_kekkai_toppa", "page_realm_raid"):
        try:
            area_mask = area_mask_from_frame(image)
        except Exception:
            area_mask = 0
    state = build_state(
        "RyouToppa", page,
        episode_step=episode_step,
        area_mask=area_mask,
        battle_count=1 if str(page).startswith("page_battle") else 0,
    )
    legal = legal_labels_for(state)
    out["legal_labels"] = legal
    if not legal:
        out["reason"] = "no_verified_legal_candidate"
        return out

    serial = getattr(getattr(loop, "device", None), "serial", None) or "tomoe1"
    session = f"cfc-play-{getattr(loop, 'profile_name', 'tomoe1')}"
    decision = decide(
        state,
        device=str(serial),
        session=session,
        timestamp=time.time(),
        legal_labels=legal,
        allow_execute=True,
        model=resolve_model(cfg),
        confidence=cfg["confidence"],
    )
    out["prediction"] = decision.get("prediction")
    out["confidence"] = decision.get("confidence")
    out["would_accept"] = bool(decision.get("would_accept"))
    out["abstain_reason"] = decision.get("abstain_reason")
    out["observe_execute"] = decision.get("execute")
    out["observe_action"] = decision.get("action")
    if not decision.get("would_accept"):
        out["reason"] = decision.get("abstain_reason") or "not_would_accept"
        return out
    if not decision.get("execute") or decision.get("action") != decision.get("prediction"):
        out["reason"] = "observe_refused_execute"
        return out

    visible = match_visible_asset(loop, image, decision["prediction"], page=page)
    out["match"] = visible
    if not visible.get("ok"):
        out["reason"] = "no_visible_template"
        return out

    cx, cy = visible["center"]
    if do_tap and not getattr(loop, "read_only", False):
        loop.tap_xy(int(cx), int(cy))
        if decision["prediction"] == "click:GB_PREPARE_HIGHLIGHT":
            loop.prepare_clicked = True
    out["executed"] = True
    out["reason"] = "cfc_tapped"
    out["tap"] = {"x": int(cx), "y": int(cy), "asset": visible["asset"], "score": visible["score"]}
    return out


def _run_decide_json():
    payload = json.loads(sys.stdin.read())
    legal = payload.get("legal_labels")
    result = decide_inprocess(
        payload["state"],
        device=payload["device"],
        session=payload["session"],
        timestamp=payload["timestamp"],
        legal_labels=legal,
        allow_execute=bool(payload.get("allow_execute")),
        model=Path(payload["model"]),
        confidence=float(payload.get("confidence", 0.85)),
    )
    sys.stdout.write(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == "__main__":
    if "--decide-json" in sys.argv:
        _run_decide_json()
    else:
        raise SystemExit("usage: liquid_play.py --decide-json < payload.json")
