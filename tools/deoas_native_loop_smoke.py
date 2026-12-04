"""De-OAS native loop smoke: screenshot -> local match -> tap (no OAS).

Uses standalone.NativePlayLoop + play assets. Default tap is center of
I_CHECK_MAIN match (HUD check, not a nav button) to prove device ops.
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

from standalone.native_runner import NativePlayLoop
from standalone.match import load_play_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "deoas_native_loop")
    ap.add_argument("--profiles", nargs="+", default=["tomoe1"])
    ap.add_argument("--asset", default="auto")
    ap.add_argument("--no-tap", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    man = load_play_manifest()
    results = {}
    errors = {}
    t0 = time.time()
    for name in args.profiles:
        try:
            loop = NativePlayLoop(profile_name=name, read_only=False)
            row = loop.step_match_tap(args.asset, do_tap=not args.no_tap, threshold=args.threshold)
            pre = args.out / f"{name}_before.png"
            # re-save last image as after; also capture was already done
            if loop.device and loop.device.image is not None:
                loop.save_png(args.out / f"{name}_after.png", loop.device.image)
            # best-effort: also keep a second capture labeled after already in step
            row["after_png"] = str(args.out / f"{name}_after.png")
            results[name] = row
            print(
                "OK", name,
                "before", row["before"]["score"],
                "tapped", row["tapped"],
                "page", row["page_after"]["page"],
                flush=True,
            )
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            print("FAIL", name, errors[name], flush=True)

    summary = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tz": "Asia/Shanghai",
        "goal": "standalone screenshot -> match -> tap without OAS Script/ScriptTask",
        "asset": args.asset,
        "do_tap": not args.no_tap,
        "play_assets": len((man.get("assets") or {})),
        "elapsed_s": round(time.time() - t0, 3),
        "results": results,
        "errors": errors,
        "oas_imported": False,
        "pass": bool(results)
        and not errors
        and all(r.get("before", {}).get("ok") for r in results.values())
        and (args.no_tap or all(r.get("tapped") for r in results.values())),
    }
    out_json = args.out / "deoas_native_loop_smoke.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    bot = Path(r"F:\tomoe-bot\deoas_native_loop")
    bot.mkdir(parents=True, exist_ok=True)
    (bot / "deoas_native_loop_smoke.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for p in args.out.glob("*.png"):
        (bot / p.name).write_bytes(p.read_bytes())
    print("WROTE", out_json, "pass=", summary["pass"], flush=True)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
