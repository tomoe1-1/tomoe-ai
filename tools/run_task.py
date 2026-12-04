"""Task runner: ONE model drives ANY task; rules remain the fallback.

Usage:
    run_task.py list [--gate <json>]                       readiness table
    run_task.py <Task> --dry-run [--logs <dir>]            replay logged episodes
    run_task.py ALL --dry-run [--logs <dir>]               all tasks, one table
    run_task.py <Task> --execute [--mode auto|rule|model]
                        [--config <name>] [--oas <repo>]

Modes:
    rule   Delegate to OAS's own Script.run(task) — the existing, tested
           system. Works for every task.
    model  Model-driven loop (trace.live.LiveRunner). Works for ANY task;
           certified tasks (gate READY/PARTIAL) are validated, the rest are
           experimental. Full action space: rule clicks/swipes, random taps
           for *_RANDOM_CLICK, OAS settlement handler for settlement labels.
    auto   model if READY/PARTIAL, else rule.

The runner never modifies the OAS repo; it imports it read-only.
For frontend control use the HTTP service: python run_server.py
"""
import json
import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
MODEL_DIR = WORKSPACE / "models"
_ENV_OAS = os.environ.get("TOMOE_OAS_DIR", "").strip()
DEFAULT_OAS = Path(_ENV_OAS) if _ENV_OAS else (
    WORKSPACE / "oas_embedded"
    if (WORKSPACE / "oas_embedded" / "tasks").is_dir()
    else Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
)

sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.task_names import task_name


def load_gate(gate_path) -> dict:
    p = Path(gate_path) if gate_path else MODEL_DIR / "gate_report.json"
    if not p.exists():
        print(f"gate report not found: {p}\nrun tools/gate.py first")
        sys.exit(2)
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_list(gate) -> int:
    tasks = gate["tasks"]
    order = {"READY": 0, "PARTIAL": 1, "NEEDS_WORK": 2, "THIN": 3, "NO_DATA": 4}
    rows = sorted(tasks.items(), key=lambda kv: (order.get(kv[1]["verdict"], 9),
                                                 -kv[1].get("n", 0)))
    print(f"{'任务':12s} {'n':>6s} {'top1':>6s} {'prec':>6s} {'cov':>6s}  verdict")
    print("-" * 68)
    for name, t in rows:
        label = t.get("name") or task_name(name)
        if t["verdict"] == "NO_DATA":
            print(f"{label:12s} {0:6d} {'-':>6s} {'-':>6s} {'-':>6s}  NO_DATA")
        else:
            print(f"{label:12s} {t['n']:6d} {t['top1'] * 100:5.1f}% "
                  f"{t['precision'] * 100:5.1f}% {t['coverage'] * 100:5.1f}%  "
                  f"{t['verdict']}")
    counts = {}
    for t in tasks.values():
        counts[t["verdict"]] = counts.get(t["verdict"], 0) + 1
    print()
    print(f"summary: {counts}")
    print("--mode model works for ALL tasks (experimental outside READY/PARTIAL);")
    print("--mode rule delegates every task to OAS's own implementation.")
    return 0


def cmd_dry_run(task: str, logs_dir: str) -> int:
    from trace.replay import replay_task
    r = replay_task(task, logs_dir)
    if r["n"] == 0:
        print(f"{task_name(task)}: {r['note']}")
        return 1
    print(f"{task_name(task)}: {r['n']} logged actions — model top-1 {r['top1'] * 100:.1f}%  "
          f"top-3 {r['top3'] * 100:.1f}%  (simulation, no device)")
    return 0


def cmd_dry_run_all(logs_dir: str) -> int:
    from trace.replay import replay_all
    gate = load_gate(None)["tasks"]
    r = replay_all(logs_dir)
    print(f"replaying {len(r['tasks'])} tasks with logged data")
    print(f"{'任务':12s} {'actions':>8s} {'top1':>6s} {'top3':>6s}  gate")
    print("-" * 66)
    for task, s in r["tasks"].items():
        label = s.get("name") or task_name(task)
        print(f"{label:12s} {s['n']:8d} {s['top1'] * 100:5.1f}% "
              f"{s['top3'] * 100:5.1f}%  {gate.get(task, {}).get('verdict', '-')}")
    print("-" * 66)
    print(f"ALL replayed: {r['total_actions']} actions — "
          f"top-1 {r['overall_top1'] * 100:.1f}%  top-3 {r['overall_top3'] * 100:.1f}%")
    return 0


def cmd_execute(task: str, mode: str, config_name: str, oas_repo: Path) -> int:
    gate = load_gate(None)["tasks"].get(task, {"verdict": "NO_DATA"})
    verdict = gate["verdict"]
    if mode == "auto":
        mode = "model" if verdict in ("READY", "PARTIAL") else "rule"
    print(f"task={task_name(task)} gate={verdict} mode={mode}")

    if mode == "rule":
        os.chdir(oas_repo)
        sys.path.insert(0, str(oas_repo))
        from script import Script
        print(f"delegating to OAS Script.run('{task}') with config "
              f"'{config_name}' ...")
        Script(config_name).run(task)
        return 0

    if verdict not in ("READY", "PARTIAL"):
        print(f"WARNING: {task_name(task)} is {verdict} — model execution is experimental "
              f"and NOT validated for this task.")
    print("model-driven loop (full action space). Ctrl-C to stop.")

    from trace.live import LiveRunner

    def sink(ev):
        if ev.get("type") == "action":
            print(f"  [{ev['i']}] page={ev['page']} pred={ev['label']} "
                  f"conf={ev['conf']} src={ev['source']} -> {ev['tag']}")
        elif ev.get("type") == "error":
            print(f"  ERROR({ev.get('where')}): {ev.get('error')}")
        elif ev.get("type") == "done":
            print(f"  done: reason={ev['reason']} stats={ev['stats']}")

    runner = LiveRunner(task, oas_repo, config_name, sink=sink)
    runner.run()
    return 0


def main(argv) -> int:
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "list":
        return cmd_list(load_gate(_opt(argv, "--gate")))

    task = argv[0]
    if "--dry-run" in argv:
        logs = _opt(argv, "--logs") or str(DEFAULT_OAS / "log")
        if task == "ALL" or "--all" in argv:
            return cmd_dry_run_all(logs)
        return cmd_dry_run(task, logs)
    if "--execute" in argv:
        mode = _opt(argv, "--mode") or "auto"
        config = _opt(argv, "--config") or "tomoe1"
        oas = Path(_opt(argv, "--oas") or DEFAULT_OAS)
        return cmd_execute(task, mode, config, oas)
    print(__doc__)
    return 2


def _opt(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
