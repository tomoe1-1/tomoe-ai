"""Train a queue of independent CfC task policies for one explicit instance.

Only verified archived action logs for the selected instance are used.
No screenshots become labels, no failed trajectory becomes an expert, and
no training command imports a device or dispatches game input.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from tools import liquid_auto
from tools import liquid_experiment as liquid
from tools.experiment import NON_TASKS
from tools.train_status import write_run_status
from trace.episodes import segment
from trace.liquid_data import sequence_from_episode
from trace.parse import parse_file
from trace.task_names import task_name

PRIORITY = ("DailyTrifles", "KekkaiUtilize", "KekkaiActivation", "WantedQuests",
            "CollectiveMissions", "DemonEncounter", "Hunt", "Pets", "AreaBoss",
            "Tako", "GoldYoukai", "Exploration", "Sougenbi", "GoryouRealm", "SoulsTidy")


def archive_contents(instance):
    """Longest verified archived version per daily log, without altering originals."""
    versions = defaultdict(list)
    for path in (ROOT / "datasets").glob("snap-*/manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for item in manifest.get("files", []):
            name = item["name"]
            if name.endswith(f"_{instance}.txt") and Path(name).name == name:
                versions[name].append((item["size"], manifest["created_at"],
                                       path.parent / "logs" / name, item["sha256"]))
    selected, unavailable = {}, []
    for name, candidates in sorted(versions.items()):
        for size, _, path, expected in sorted(candidates, reverse=True):
            try:
                content = path.read_bytes()
            except OSError:
                continue
            if len(content) == size and hashlib.sha256(content).hexdigest() == expected:
                selected[name] = (path, content)
                break
        else:
            unavailable.append(name)
    if not selected:
        raise ValueError(f"no verified archived expert logs for {instance}")
    return selected, unavailable


def census(snapshot):
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    invalid = defaultdict(list)
    for path in sorted((snapshot / "logs").glob("*.txt")):
        for episode in segment(parse_file(path)):
            if episode.task in NON_TASKS:
                continue
            counts[episode.task][episode.outcome] += 1
            if episode.outcome != "success":
                continue
            try:
                sequence = sequence_from_episode(episode, path.name)
            except ValueError as exc:
                invalid[episode.task].append(str(exc))
                continue
            groups[episode.task].append(sequence)
    for items in groups.values():
        items.sort(key=lambda s: (s.start, s.source, s.task))
    return groups, counts, invalid


def task_order(task):
    if task in PRIORITY:
        return (0, PRIORITY.index(task))
    if task in ("RealmRaid", "RyouToppa"):
        return (2, task)
    return (1, task)


def plan_tasks(config, snapshot, manifest, requested="all"):
    groups, counts, invalid = census(snapshot)
    registry = json.loads((ROOT / "server" / "native_tasks.json").read_text(encoding="utf-8"))
    known = set(groups) | set(counts) | {row["id"] for row in registry["tasks"]}
    tasks = sorted(known if requested == "all" else set(requested), key=task_order)
    plans = []
    for task in tasks:
        items = groups.get(task, [])
        row = {"task": task, "name": task_name(task), "outcomes": dict(counts[task]),
               "success_episodes": len(items), "source_steps": sum(len(s.pairs) for s in items),
               "usable_days": len({s.day for s in items}), "invalid_sequences": len(invalid[task])}
        task_config = dict(config, task=task)
        args = liquid_auto.training_args(task_config, snapshot)
        audit = {"tasks": [task], "allowed_outcomes": ["success"], "outcomes": dict(counts[task]),
                 "excluded": {key: value for key, value in counts[task].items() if key != "success"},
                 "invalid_examples": invalid[task][:20]}
        try:
            prepared = liquid.prepare_sequences(manifest, items, audit, args)
            if prepared["data"]["instances"] != [config["training_scope"]["instance"]]:
                raise ValueError("instance isolation failed")
            if not (prepared["labels"]["val"] >= 0).any():
                raise ValueError("validation has no labels known to the training vocabulary")
            row.update(status="pending", identity=liquid.training_identity(prepared, args),
                       data=prepared["data"])
            row["_prepared"] = prepared
        except ValueError as exc:
            row.update(status="needs_data", reason=str(exc))
        plans.append(row)
    return plans


def progress(run_id, phase, label, **fields):
    write_run_status(run_id, {"state": "running", "phase": phase, "phase_label": label,
                             "primary_model": "cfc", "mode": "shadow_only",
                             "execute": False, **fields})


def public_plans(plans):
    return [{key: value for key, value in row.items() if not key.startswith("_")} for row in plans]


def save_report(directory, result):
    with (directory / "result.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    lines = [f"# {result['instance']} 多任务 CfC 训练", "",
             f"- 快照：`{result['snapshot_id']}`；数据只来自 `{result['instance']}`。",
             f"- 已训练 {result['counts']['trained']}；复用 {result['counts']['reused']}；"
             f"缺数据 {result['counts']['needs_data']}；失败 {result['counts']['failed']}。",
             "- 每个任务有独立 CfC 策略，MLP/GRU 仅作对照；不自动上线、不输入游戏。", "",
             "| 任务 | 状态 | 成功轨迹 | 动作数 | CfC 测试 top-1 | 说明 |",
             "|---|---|---:|---:|---:|---|"]
    for row in result["tasks"]:
        score = row.get("metrics", {}).get("top1")
        score_text = f"{score:.4f}" if score is not None else "—"
        lines.append(f"| {row['name']} ({row['task']}) | {row['status']} | "
                     f"{row['success_episodes']} | {row['source_steps']} | {score_text} | "
                     f"{row.get('reason') or row.get('run_id') or ''} |")
    lines += ["", "动作模仿准确率不是实机任务成功率。缺成功动作、缺独立日期或验证标签未知的任务",
              "不会用失败日志、其它实例数据或模型自预测冒充专家标签。", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    config = liquid_auto.load_config(args.config)
    config = dict(config, training_scope={"instance": args.instance, "tasks": args.tasks})
    selected, unavailable = archive_contents(args.instance)
    snapshot = liquid_auto.freeze_contents(selected)
    manifest = liquid.verify_snapshot(snapshot)
    if any(not item["name"].endswith(f"_{args.instance}.txt") for item in manifest["files"]):
        raise ValueError("the batch snapshot contains another instance")
    run_id = args.run_id or f"liquid-{args.instance}-batch-{datetime.now():%Y%m%d-%H%M%S-%f}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,85}", run_id):
        raise ValueError("invalid batch run ID")
    directory = ROOT / "experiments" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    progress(run_id, "dataset", f"整理 {args.instance} 多任务专家轨迹", instance=args.instance)
    plans = plan_tasks(config, snapshot, manifest, args.tasks)
    result = {"run_id": run_id, "instance": args.instance, "primary_model": "cfc",
              "snapshot_id": snapshot.name, "snapshot_content_sha256": manifest["content_sha256"],
              "created_at": datetime.now().isoformat(timespec="seconds"),
              "mode": "shadow_only", "execute": False, "promoted": False,
              "unavailable_archived_files": unavailable, "tasks": public_plans(plans),
              "counts": dict(Counter(row["status"] for row in plans))}
    for key in ("trained", "reused", "needs_data", "failed", "pending"):
        result["counts"].setdefault(key, 0)
    save_report(directory, result)
    print(f"{args.instance}: {len(plans)} tasks; "
          f"{result['counts']['pending']} queued, {result['counts']['needs_data']} need data\n"
          f"artifacts: {directory}", flush=True)
    if args.inspect:
        return result
    queue = [row for row in plans if row["status"] == "pending"]
    for number, row in enumerate(queue, 1):
        task_config = dict(config, task=row["task"])
        task_run = f"{run_id}-{row['task']}"
        progress(run_id, "train", f"{args.instance} {number}/{len(queue)}：{row['name']}",
                 task=row["task"], instance=args.instance, queued=len(queue), completed=number - 1)
        print(f"[{number}/{len(queue)}] {row['task']} ({row['name']})", flush=True)
        completed = None if args.force else liquid_auto.find_completed(
            task_config, row["_prepared"], row["identity"])
        if completed is None:
            try:
                proc = subprocess.run(liquid_auto.command(task_config, snapshot, task_run),
                                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                                      cwd=str(ROOT), timeout=3600,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.TimeoutExpired) as exc:
                row.update(status="failed", reason=str(exc))
                result["tasks"] = public_plans(plans)
                result["counts"] = {key: sum(item["status"] == key for item in plans)
                                    for key in ("trained", "reused", "needs_data", "failed", "pending")}
                save_report(directory, result)
                continue
            child = ROOT / "experiments" / task_run
            child.mkdir(parents=True, exist_ok=True)
            (child / "train.log").write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
            completed = liquid_auto._compatible_result(child, task_config, row["_prepared"], row["identity"])
            if proc.returncode != 0 or completed is None:
                row.update(status="failed", reason=f"training/validation failed, rc={proc.returncode}")
            else:
                row["status"] = "trained"
        else:
            row["status"] = "reused"
        if completed is not None and row["status"] != "failed":
            row.update(run_id=completed["run_id"], checkpoint=f"experiments/{completed['run_id']}/cfc",
                       metrics=completed["models"]["cfc"]["metrics"]["test"],
                       offline_checks_passed=completed["deployment"]["offline_checks_passed"])
        result["tasks"] = public_plans(plans)
        result["counts"] = {key: sum(row["status"] == key for row in plans)
                            for key in ("trained", "reused", "needs_data", "failed", "pending")}
        save_report(directory, result)
        print(f"  {row['status']}: {row.get('checkpoint') or row.get('reason')}", flush=True)
    result["finished_at"] = datetime.now().isoformat(timespec="seconds")
    save_report(directory, result)
    progress(run_id, "done", f"{args.instance} 多任务训练完成", state="done",
             instance=args.instance, counts=result["counts"])
    print(json.dumps(result["counts"], ensure_ascii=False), flush=True)
    return result


def parse_args(argv):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(liquid_auto.CONFIG_FILE))
    parser.add_argument("--instance", choices=("tomoe1", "tomoe2"), required=True)
    parser.add_argument("--tasks", default="all", help="all or comma-separated task IDs")
    parser.add_argument("--run-id")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.tasks != "all":
        args.tasks = [value.strip() for value in args.tasks.split(",") if value.strip()]
        if not args.tasks or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", t) for t in args.tasks):
            parser.error("invalid task IDs")
    return args


if __name__ == "__main__":
    try:
        run(parse_args(sys.argv[1:]))
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(f"Multi-task training stopped safely: {exc}") from exc
