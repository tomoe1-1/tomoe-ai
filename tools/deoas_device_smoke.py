"""De-OAS device smoke: dual ADB capture + local template page check.

No OAS import, Script, image server, config, or tasks/*.assets.
Uses standalone.AdbClient + copied GameUi_page_check_main.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from standalone.adb import AdbClient
from standalone.profiles import PROFILES, profile


def match_template(image_bgr, tpl_path: Path, threshold: float = 0.72):
    tpl = cv2.imdecode(np.frombuffer(tpl_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if tpl is None:
        raise RuntimeError(f"bad template {tpl_path}")
    th, tw = tpl.shape[:2]
    h, w = image_bgr.shape[:2]
    if th > h or tw > w:
        return {"ok": False, "score": 0.0, "xy": None}
    res = cv2.matchTemplate(image_bgr, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    return {
        "ok": bool(max_val >= threshold),
        "score": float(max_val),
        "xy": [int(max_loc[0]), int(max_loc[1])],
        "threshold": threshold,
    }


def smoke_one(name: str, out_dir: Path) -> dict:
    p = profile(name)
    adb = AdbClient(p["adb"], p["serial"], read_only=True)
    adb.check()
    frame = adb.capture()
    png_path = out_dir / f"{name}_capture.png"
    ok, buf = cv2.imencode(".png", frame.image)
    if not ok:
        raise RuntimeError("imencode failed")
    png_path.write_bytes(buf.tobytes())
    main_tpl = ROOT / "standalone" / "assets" / "GameUi_page_check_main.png"
    town_tpl = ROOT / "standalone" / "assets" / "GameUi_page_check_town.png"
    main_m = match_template(frame.image, main_tpl)
    town_m = match_template(frame.image, town_tpl)
    page_guess = "page_main" if main_m["ok"] else ("page_town" if town_m["ok"] else "unknown")
    return {
        "profile": name,
        "serial": p["serial"],
        "label": p["label"],
        "adb": p["adb"],
        "online": True,
        "frame_id": frame.frame_id,
        "shape": list(frame.image.shape),
        "capture_png": str(png_path),
        "page_guess": page_guess,
        "match_main": main_m,
        "match_town": town_m,
        "oas_imported": False,
        "image_server": False,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "deoas_smoke")
    ap.add_argument("--profiles", nargs="+", default=["tomoe1", "tomoe2"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    errors = {}
    t0 = time.time()
    for name in args.profiles:
        try:
            results[name] = smoke_one(name, args.out)
            print("OK", name, results[name]["page_guess"], results[name]["match_main"]["score"], flush=True)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            print("FAIL", name, errors[name], flush=True)
    summary = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tz": "Asia/Shanghai",
        "goal": "first concrete de-OAS step: own ADB + local template page check",
        "profiles_known": sorted(PROFILES),
        "bundled_adb": str(ROOT / "standalone" / "bin" / "adb.exe"),
        "elapsed_s": round(time.time() - t0, 3),
        "results": results,
        "errors": errors,
        "pass": bool(results) and not errors,
    }
    out_json = args.out / "deoas_device_smoke.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # Mirror for bot report path
    bot = Path(r"F:\tomoe-bot\deoas_smoke")
    bot.mkdir(parents=True, exist_ok=True)
    (bot / "deoas_device_smoke.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, row in results.items():
        src = Path(row["capture_png"])
        if src.exists():
            (bot / src.name).write_bytes(src.read_bytes())
    print("WROTE", out_json, "pass=", summary["pass"], flush=True)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
