"""Native short-run worker: no OAS toolkit cwd / image server / ScriptTask.

Uses tomoe-ai interpreter + standalone.NativePlayLoop prefer/stop path.
Emits the same events.jsonl shape the RunManager watcher expects.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--config", required=True, help="profile name e.g. tomoe1")
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--stop", type=Path, required=True)
    ap.add_argument("--max-actions", type=int, default=12)
    ap.add_argument("--read-only", action="store_true")
    ap.add_argument("--no-tap", action="store_true")
    ap.add_argument("--image", type=Path, default=None, help="offline still for analyze-only")
    args = ap.parse_args()

    stop_event = threading.Event()

    def monitor():
        while not stop_event.wait(0.2):
            if args.stop.exists():
                stop_event.set()

    threading.Thread(target=monitor, daemon=True).start()
    args.events.parent.mkdir(parents=True, exist_ok=True)

    with args.events.open("a", encoding="utf-8", buffering=1) as output:
        def sink(ev):
            if "ts" not in ev:
                ev["ts"] = time.time()
            output.write(json.dumps(ev, ensure_ascii=False) + "\n")
            output.flush()

        sink({
            "type": "dependency_ready",
            "service": "standalone_native",
            "cwd": str(ROOT),
            "oas_toolkit": False,
            "ts": time.time(),
        })

        from standalone.native_runner import NativePlayLoop

        loop = NativePlayLoop(
            profile_name=args.config,
            sink=sink,
            read_only=args.read_only or bool(args.image),
            task=args.task,
        )

        if args.image is not None:
            import cv2
            import numpy as np
            data = np.frombuffer(args.image.read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                sink({"type": "done", "stats": {"error": "bad_image", "reason": "bad_image"}, "ts": time.time()})
                stop_event.set()
                return
            row = loop.analyze_image(img)
            sink({"type": "action", "page": row.get("page"), "source": "native",
                  "tag": "NATIVE_OFFLINE_ANALYZE", "would_stop": row.get("would_stop"),
                  "reason": row.get("reason"), "ts": time.time()})
            stats = {
                "actions": 1,
                "reason": row.get("reason") or ("entered_battle" if row.get("would_stop") else "analyze_only"),
                "would_stop": row.get("would_stop"),
                "page": row.get("page"),
                "backend": "standalone",
                "oas_imported": False,
                "offline_image": str(args.image),
            }
            sink({"type": "done", "stats": stats, "ts": time.time()})
            stop_event.set()
            return

        if not args.read_only:
            import os
            if os.environ.get("TOMOE_AUTO_LAUNCH_GAME", "1").strip().lower() not in ("0", "false", "no"):
                from server.emulator_manager import ensure_ready as ensure_emulator_and_game
                ens = ensure_emulator_and_game(args.config, launch_emulator=True, launch_game=True)
                first_res = (ens.get("results") or [{}])[0] if isinstance(ens, dict) else {}
                sink({
                    "type": "emulator_game_ready",
                    "config": args.config,
                    "ok": bool(ens.get("ok")),
                    "serial": first_res.get("serial"),
                    "emulator_launched": bool(first_res.get("emulator_launched")),
                    "game_launched": bool(first_res.get("game_launched")),
                    "game_state": first_res.get("game_state"),
                    "error": ens.get("error"),
                    "ts": time.time(),
                })
                if not ens.get("ok"):
                    sink({
                        "type": "done",
                        "stats": {"actions": 0, "error": f"emulator_or_game_not_ready: {ens.get('error')}"},
                        "ts": time.time(),
                    })
                    stop_event.set()
                    return

        sink({"type": "start", "task": args.task, "mode": "native",
              "config": args.config, "ts": time.time()})
        result = loop.short_run(
            max_steps=max(1, int(args.max_actions)),
            do_tap=not args.no_tap,
            stop_event=stop_event,
        )
        stats = result.get("stats") or {}
        sink({"type": "done", "stats": stats, "ts": time.time()})
    stop_event.set()


if __name__ == "__main__":
    raise SystemExit(main())
