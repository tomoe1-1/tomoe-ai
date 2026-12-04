"""Bounded tomoe2 real-device collection with template decisions and CfC shadow.

Only current-frame template navigation is executed. This is not an automatic
model deployment and does not convert self-predictions into expert labels.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

import cv2
from standalone.device import StandaloneDevice
from standalone.mumu_capture import MuMuCaptureClient
from standalone.native_runner import NativePlayLoop
from standalone.profiles import profile

FORBIDDEN = ("BUY", "PURCHASE", "PAY", "SUMMON", "SELL", "DELETE", "REFRESH",
             "CONFIRM", "AUTO_FILL", "EXCHANGE", "UPGRADE", "PREPARE", "BATTLE_BUTTON", "FIRE")
ALLOWED_PREFIXES = ("I_MAIN_GOTO_", "I_EXPLORATION_GOTO_", "I_UI_BACK_", "I_GUILD_TO_")
ALLOWED_EXACT = {"I_ENTER_COURTYARD_AFFAIRS", "I_MAIN_GOTO_DAILY", "I_E_EXPLORATION_OPEN",
                 "I_E_EXPLORATION_CLICK", "I_HARVEST_MAIL", "I_DT_HARVEST_MAIL_COPY2",
                 "I_DT_COURTYARD_BACK", "I_RED_CLOSE", "I_MAIN_SCROLL_EXPAND"}


def allowed_asset(asset):
    return (not any(word in asset for word in FORBIDDEN)
            and (asset in ALLOWED_EXACT or asset.startswith(ALLOWED_PREFIXES)))


def run(args):
    if args.instance != "tomoe2" or not args.execute:
        raise ValueError("explicit --instance tomoe2 --execute is required")
    directory = ROOT / "data/liquid-live" / (args.run_id or f"tomoe2-{datetime.now():%Y%m%d-%H%M%S}")
    directory.mkdir(parents=True, exist_ok=False)
    stop = directory / "STOP"
    events = (directory / "events.jsonl").open("x", encoding="utf-8", buffering=1)
    status = {"pid": os.getpid(), "instance": "tomoe2", "serial": "127.0.0.1:16448",
              "state": "starting", "backend": "mumu_capture+bounded_mumu_touch", "actions": 0,
              "input_attempts": 0, "pending_input": None,
              "expert_labels_auto_accepted": False, "tasks": []}
    def emit(kind, **fields):
        events.write(json.dumps({"type": kind, "ts": time.time(), **fields}, ensure_ascii=False) + "\n")
    def publish():
        temporary = directory / "status.json.tmp"
        temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, directory / "status.json")
    def save_image(name, image):
        path = directory / name
        cv2.imencode(".png", image)[1].tofile(str(path))
        return str(path.relative_to(ROOT))
    publish()
    p = profile("tomoe2")
    client = MuMuCaptureClient(p["adb"], p["serial"], instance=2, read_only=False)
    device = StandaloneDevice(client, "tomoe2", p["serial"])
    batch = json.loads((ROOT / args.batch / "result.json").read_text(encoding="utf-8"))
    policies = {row["task"]: ROOT / row["checkpoint"] for row in batch["tasks"] if row["status"] in ("trained", "reused")}
    from trace.liquid_model import ShadowPolicy
    from trace.pairs import Pair
    started = time.monotonic()
    try:
        status["state"] = "running"
        publish()
        for task in args.tasks.split(","):
            loop = NativePlayLoop(profile_name="tomoe2", device=device, read_only=False, task=task)
            policy = ShadowPolicy(policies[task], confidence=0.95) if task in policies else None
            result = {"task": task, "actions": 0, "reason": "action_budget", "model_execution": False}
            previous_target = None
            for step in range(args.actions_per_task):
                if stop.exists() or time.monotonic() - started > args.max_seconds:
                    result["reason"] = "user_stop_or_time_budget"
                    break
                image = device.screenshot()
                before = save_image(f"{task}-{step:02d}-before.png", image)
                detected = loop.guess_page(image)
                page, score = detected.get("page"), float(detected.get("score") or 0)
                loop._last_page = page
                emit("observation", task=task, page=page, score=score, screenshot=before)
                if page in ("unknown", None) or score < 0.80:
                    result["reason"] = "unknown_or_weak_page"
                    break
                if str(page).startswith("page_battle"):
                    result["reason"] = "battle_boundary"
                    break
                candidates = []
                for label in loop.prefer_list(page):
                    asset = label.split(":", 1)[-1]
                    if not allowed_asset(asset):
                        continue
                    try:
                        match = loop.match(asset, image, threshold=0.90)
                    except FileNotFoundError:
                        continue
                    if match.get("ok") and match.get("center") and not match.get("reject"):
                        candidates.append((asset, match))
                if policy is not None:
                    pair = Pair(task, page, previous_target, step, None, "click", None, 0, 0, episode_step=step)
                    shadow = policy.observe(pair, device="tomoe2", session=directory.name + ":" + task,
                                            timestamp=time.time(), legal_labels=None)
                    emit("cfc_shadow", task=task, **{key: value for key, value in shadow.items() if key != "task"})
                if not candidates:
                    result["reason"] = "no_verified_safe_candidate"
                    break
                asset, match = candidates[0]
                fresh = device.screenshot()
                fresh_page = loop.guess_page(fresh).get("page")
                rematch = loop.match(asset, fresh, threshold=0.90)
                if (fresh_page != page or not rematch.get("ok")
                        or not rematch.get("center") or rematch.get("reject")):
                    result["reason"] = "dispatch_frame_changed"
                    break
                match = rematch
                x, y = map(int, match["center"])
                emit("input_intent", task=task, asset=asset, x=x, y=y, score=match["score"], source="native_template")
                status["input_attempts"] += 1
                status["pending_input"] = {"task": task, "asset": asset, "x": x, "y": y}
                publish()
                device.tap(x, y)
                result["actions"] += 1
                status["actions"] += 1
                time.sleep(0.8)
                one = device.screenshot()
                p1 = loop.guess_page(one).get("page")
                first = save_image(f"{task}-{step:02d}-after1.png", one)
                time.sleep(0.35)
                two = device.screenshot()
                p2 = loop.guess_page(two).get("page")
                second = save_image(f"{task}-{step:02d}-after2.png", two)
                verified = p1 == p2 and p1 not in (None, "unknown") and p1 != page
                emit("input_receipt", task=task, asset=asset, verified=verified,
                     before_page=page, after_pages=[p1, p2], screenshots=[first, second])
                if verified:
                    status["pending_input"] = None
                publish()
                if not verified:
                    result["reason"] = "uncertain_response_stop"
                    break
                previous_target = asset
            status["tasks"].append(result)
            emit("task_collection_done", **result)
            publish()
            if result["reason"] in ("uncertain_response_stop", "unknown_or_weak_page", "user_stop_or_time_budget", "battle_boundary"):
                status["state"] = "blocked" if result["reason"] != "battle_boundary" else "paused_battle"
                break
        else:
            status["state"] = "finished"
    except Exception as exc:
        status.update(state="error", error=f"{type(exc).__name__}: {exc}")
        emit("error", error=status["error"])
    finally:
        status["finished_at"] = datetime.now().isoformat(timespec="seconds")
        publish()
        events.close()
        client.close()
    print(json.dumps(status, ensure_ascii=False, indent=2))
    print(f"collection directory: {directory}")
    return status


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", choices=("tomoe2",), required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--tasks", default="DailyTrifles,Exploration,Orochi,EvoZone,KekkaiUtilize")
    parser.add_argument("--actions-per-task", type=int, default=3)
    parser.add_argument("--max-seconds", type=int, default=180)
    parser.add_argument("--run-id")
    parser.add_argument("--batch", default="experiments/liquid-tomoe2-all-20261110-a")
    args = parser.parse_args(argv)
    if not 1 <= args.actions_per_task <= 3 or not 1 <= args.max_seconds <= 600:
        parser.error("live collection budgets exceed the initial validation limits")
    if args.run_id and (Path(args.run_id).name != args.run_id or args.run_id in (".", "..")):
        parser.error("run ID must not be a path")
    return args


if __name__ == "__main__":
    run(parse_args(sys.argv[1:]))
