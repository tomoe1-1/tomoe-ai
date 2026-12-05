"""Guided live trajectory collection + immediate E2E Visual+CfC flywheel trigger.

Launches specified tasks sequentially on a target device profile via the local
Tomoe AI control API (:22271) so device leases, courtyard cleanup, and live
`TrajectoryRecorder` hooks operate normally, then triggers the background E2E
Visual+CfC flywheel daemon to train immediately on the new trajectories.

Usage:
    python -m e2e_policy.collect_and_train --config tomoe2 --tasks KekkaiUtilize WantedQuests DraftDuel
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

from . import PRIORITY_TASKS
from .flywheel import scan_trajectory_inventory


def _api_get(base: str, path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=8) as r:
        return json.loads(r.read().decode("utf-8"))


def _api_post(base: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def _wait_device_idle(base: str, config: str, timeout_s: float = 180.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        runs = _api_get(base, "/tomoe-ai/runs").get("runs") or []
        active = [
            r for r in runs
            if r.get("config") == config and r.get("status") in ("running", "starting", "queued")
        ]
        if not active:
            return True
        time.sleep(3.0)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect live E2E trajectories and trigger flywheel training")
    ap.add_argument("--base", default="http://127.0.0.1:22271")
    ap.add_argument("--config", default="tomoe2")
    ap.add_argument("--tasks", nargs="+", default=list(PRIORITY_TASKS))
    ap.add_argument("--max-actions", type=int, default=40)
    ap.add_argument("--per-task-timeout", type=int, default=420)
    ap.add_argument("--no-trigger", action="store_true")
    ap.add_argument("--trigger-only", action="store_true", help="Skip live collection and only trigger flywheel")
    ap.add_argument("--wait-flywheel", action="store_true")
    args = ap.parse_args()

    before = scan_trajectory_inventory()
    print(
        f"[collect] BEFORE | episodes={before['total_episodes']} "
        f"total_steps={before['total_steps']} live_steps={before['live_steps']}",
        flush=True,
    )

    run_summaries: list[dict] = []
    for task in ([] if args.trigger_only else args.tasks):
        if not _wait_device_idle(args.base, args.config, timeout_s=120.0):
            print(f"[collect] {args.config} busy >120s, skipping {task}", flush=True)
            continue
        print(f"[collect] START {task} on {args.config} ...", flush=True)
        try:
            rec = _api_post(
                args.base,
                f"/tomoe-ai/tasks/{task}/run",
                {
                    "mode": "model",
                    "config": args.config,
                    "allow_experimental": True,
                    "confirm_execution": True,
                    "max_actions": args.max_actions,
                },
            )
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            print(f"[collect] LAUNCH FAILED {task} ({exc.code}): {body}", flush=True)
            run_summaries.append({"task": task, "ok": False, "error": f"HTTP {exc.code}: {body[:200]}"})
            continue
        except Exception as exc:
            print(f"[collect] LAUNCH ERROR {task}: {exc}", flush=True)
            run_summaries.append({"task": task, "ok": False, "error": str(exc)})
            continue

        run_id = rec.get("id") or rec.get("run_id")
        t0 = time.time()
        print(f"[collect] running {task} run_id={run_id}", flush=True)
        final_info = {"task": task, "run_id": run_id, "ok": False, "status": "timeout"}
        while time.time() - t0 < args.per_task_timeout:
            time.sleep(4.0)
            try:
                runs = _api_get(args.base, "/tomoe-ai/runs").get("runs") or []
            except Exception:
                continue
            cur = next((r for r in runs if (r.get("id") or r.get("run_id")) == run_id), None)
            if cur is None:
                final_info.update(ok=True, status="gone")
                break
            st = cur.get("status")
            if st not in ("running", "starting", "queued"):
                stats = cur.get("stats") or {}
                final_info.update(
                    ok=(st == "done" or bool(stats.get("task_completed"))),
                    status=st,
                    reason=stats.get("reason"),
                    actions=stats.get("actions"),
                    elapsed_s=round(time.time() - t0, 1),
                )
                break
        else:
            print(f"[collect] timeout {task} ({run_id}), requesting stop", flush=True)
            try:
                _api_get(args.base, f"/tomoe-ai/tasks/{task}/stop?config={args.config}")
            except Exception:
                pass
            time.sleep(6.0)

        print(f"[collect] DONE {task}: {json.dumps(final_info, ensure_ascii=False)}", flush=True)
        run_summaries.append(final_info)

    after = scan_trajectory_inventory()
    delta_live = after["live_steps"] - before["live_steps"]
    print(
        f"[collect] AFTER | episodes={after['total_episodes']} "
        f"total_steps={after['total_steps']} live_steps={after['live_steps']} (+{delta_live} live)",
        flush=True,
    )
    for t in args.tasks:
        print(f"  {t}: {after['by_task'].get(t)}", flush=True)

    if not args.no_trigger:
        try:
            tr = _api_post(args.base, "/tomoe-ai/e2e/flywheel/trigger", {})
            print(f"[collect] triggered flywheel: {tr}", flush=True)
        except Exception as exc:
            print(f"[collect] trigger failed: {exc}", flush=True)

        if args.wait_flywheel:
            time.sleep(2.0)
            t0 = time.time()
            last_phase = None
            saw_running = False
            while time.time() - t0 < 600:
                try:
                    st = _api_get(args.base, "/tomoe-ai/e2e/status")
                except Exception:
                    time.sleep(3.0)
                    continue
                if st.get("state") == "running":
                    saw_running = True
                pl = f"cycle={st.get('cycle')} {st.get('state')}:{st.get('phase_label')} ({int((st.get('progress') or 0)*100)}%)"
                if pl != last_phase:
                    print(f"[flywheel] {pl} | {st.get('note')}", flush=True)
                    last_phase = pl
                if saw_running and st.get("state") in ("waiting", "stopped"):
                    print("[flywheel] cycle finished!", flush=True)
                    print(json.dumps({
                        "cycle": st.get("cycle"),
                        "snapshot": st.get("snapshot"),
                        "last_result": st.get("last_result"),
                        "promoted_by_task": st.get("promoted_by_task"),
                    }, ensure_ascii=False, indent=2), flush=True)
                    break
                time.sleep(4.0)


if __name__ == "__main__":
    main()
