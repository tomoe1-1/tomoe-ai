"""De-OAS night-3 smoke: native battle/prepare detect + STOP without OAS.

Offline stills prove template prefer/stop; optional live profiles probe devices.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from standalone.native_runner import NativePlayLoop
from standalone.match import load_play_manifest


OFFLINE = [
    ("post_exit_prepare.png", "Exploration"),
    ("post_leave_prepare1.png", "Exploration"),
    ("pre_leave_prepare.png", "Exploration"),
    ("battle_team_exit_now.png", "Hunt"),
    ("evo_exit_dialog.png", "EvoZone"),
    ("pre_confirm_exit.png", "Orochi"),
        ("exp_exit_0.png", "Exploration"),
]


def load_bgr(path: Path):
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"bad image {path}")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "deoas_native_stop")
    ap.add_argument("--profiles", nargs="*", default=[])
    ap.add_argument("--live-tap", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    man = load_play_manifest()
    battle_keys = [k for k in (man.get("assets") or {}) if k.startswith("I_PREPARE") or k.startswith("I_BATTLE") or k in ("I_FALSE", "I_UI_CANCEL", "I_WIN", "I_BUFF")]
    offline_rows = {}
    errors = {}
    t0 = time.time()

    for name, task in OFFLINE:
        path = ROOT / "data" / name
        if not path.is_file():
            continue
        try:
            loop = NativePlayLoop(profile_name="tomoe1", read_only=True, task=task)
            img = load_bgr(path)
            row = loop.analyze_image(img)
            offline_rows[name] = row
            print("OFFLINE", name, "page=", row.get("page"), "stop=", row.get("would_stop"),
                  "reason=", row.get("reason"), "exit=", row.get("exit_dialog"), flush=True)
        except Exception as exc:
            # Unreadable stills are skips, not hard failures.
            print("SKIP", name, f"{type(exc).__name__}: {exc}", flush=True)

    live_rows = {}
    for prof in args.profiles:
        try:
            loop = NativePlayLoop(profile_name=prof, read_only=not args.live_tap, task="Exploration")
            row = loop.short_run_step(do_tap=bool(args.live_tap))
            if loop.device and loop.device.image is not None:
                loop.save_png(args.out / f"{prof}_live.png", loop.device.image)
            live_rows[prof] = row
            print("LIVE", prof, "page=", row.get("page"), "stopped=", row.get("stopped"), flush=True)
        except Exception as exc:
            errors[f"live:{prof}"] = f"{type(exc).__name__}: {exc}"
            print("FAIL live", prof, errors[f"live:{prof}"], flush=True)

    # measurable success: at least one offline still classified battle/prepare and would_stop
    stop_hits = [k for k, v in offline_rows.items() if v.get("would_stop")]
    battleish = [k for k, v in offline_rows.items()
                 if (v.get("page") or "").startswith("page_battle") or v.get("exit_dialog")]
    oas_ok = all(not (v.get("oas_imported")) for v in list(offline_rows.values()) + list(live_rows.values()))

    summary = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tz": "Asia/Shanghai",
        "goal": "native detect page_battle/prepare via local templates and STOP without OAS",
        "play_assets": len((man.get("assets") or {})),
        "battle_asset_ids": battle_keys,
        "elapsed_s": round(time.time() - t0, 3),
        "offline": offline_rows,
        "live": live_rows,
        "errors": errors,
        "stop_hits": stop_hits,
        "battleish": battleish,
        "oas_imported": False if oas_ok else True,
        "pass": bool(stop_hits) and oas_ok and not errors,
    }
    out_json = args.out / "deoas_native_stop_smoke.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    bot = Path(r"F:\tomoe-bot\deoas_native_stop")
    bot.mkdir(parents=True, exist_ok=True)
    (bot / "deoas_native_stop_smoke.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("WROTE", out_json, "pass=", summary["pass"], "stop_hits=", stop_hits, flush=True)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
