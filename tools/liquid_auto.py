"""Numpy-only planning, immutable source merging and CfC deduplication.

Used by the existing automatic scheduler, including pythonw/.playvenv.
Only the actual training subprocess needs the isolated torch/ncps environment.
There is no legacy-model fallback, promotion, emulator I/O or pruning here.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from tools import liquid_experiment as liquid
from trace.training import LOG_GLOB_PATTERNS

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "training" / "liquid" / "auto_config.json"
OPTION_NAMES = (*liquid.TRAINING_OPTIONS, "max_delta", "reset_gap", "time_scale")


def workspace_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path=None):
    config = json.loads(Path(path or CONFIG_FILE).read_text(encoding="utf-8-sig"))
    if config.get("schema_version") != 1 or config.get("primary_model") != "cfc":
        raise ValueError("automatic action training must use the supported CfC profile")
    # execute=true is the authorized real-device play switch (t94u).
    # Training still refuses promotion; checkpoints stay shadow_only.
    if config.get("mode") != "shadow_only" or config.get("auto_promote") is not False:
        raise ValueError("automatic CfC training cannot enable promotion or leave shadow mode")
    if config.get("execute") not in (True, False):
        raise ValueError("execute must be a boolean")
    # The play switch belongs to liquid_play.py, not the training subprocess.
    # Keep these permissions separate, including profiles created before this key.
    if config.get("training_execute", False) is not False:
        raise ValueError("automatic CfC training cannot enable device execution")
    for key in ("enabled", "merge_latest_history", "reuse_completed_runs"):
        if not isinstance(config.get(key), bool):
            raise ValueError(f"{key} must be a boolean")
    if not isinstance(config.get("logs"), list) or not all(isinstance(p, str) for p in config["logs"]):
        raise ValueError("logs must be a list of expert log directories")
    # Reuse the training CLI's dimension, finite-value and task-ID validation.
    try:
        training_args(config, ROOT / "datasets" / "unused-preview")
    except (SystemExit, KeyError, TypeError) as exc:
        raise ValueError("invalid CfC automatic training parameters") from exc
    config = dict(config)
    config["training_execute"] = False
    scope = config.get("training_scope")
    if scope is not None:
        if not isinstance(scope, dict) or scope.get("instance") not in ("tomoe1", "tomoe2"):
            raise ValueError("training_scope must select an explicit instance")
        tasks = scope.get("tasks")
        if tasks != "all" and (not isinstance(tasks, list) or not tasks or any(
                not isinstance(task, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", task)
                for task in tasks)):
            raise ValueError("training_scope.tasks must be all or task IDs")
        initial = scope.get("initial_batch")
        if initial is not None and (not isinstance(initial, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,85}", initial)):
            raise ValueError("invalid initial multi-task batch ID")
    if not isinstance(config.get("python"), str) or not config["python"]:
        raise ValueError("python must identify the isolated CfC interpreter")
    config["python"] = str(workspace_path(config["python"]))
    if not Path(config["python"]).is_file():
        raise ValueError("isolated CfC Python is missing; run training/liquid/setup.ps1")
    return config


def argument_list(config, snapshot, run_id=None):
    args = ["--snapshot", str(snapshot), "--task", config["task"]]
    if run_id is not None:
        args += ["--run-id", run_id]
    for name in OPTION_NAMES:
        args += ["--" + name.replace("_", "-"), str(config[name])]
    for name, default in liquid.EXTENDED_DEFAULTS.items():
        if name not in config:
            continue
        val = config[name]
        if isinstance(default, bool):
            if val:
                args.append("--" + name.replace("_", "-"))
        elif val != default:
            args += ["--" + name.replace("_", "-"), str(val)]
    return args


def training_args(config, snapshot, run_id=None):
    return liquid.parse_args(argument_list(config, snapshot, run_id))


def command(config, snapshot, run_id):
    return [config["python"], "-B", str(ROOT / "tools" / "liquid_experiment.py"),
            *argument_list(config, snapshot, run_id)]


def _log_paths(directories):
    paths = set()
    for directory in directories:
        directory = workspace_path(directory)
        if directory.is_dir():
            for pattern in LOG_GLOB_PATTERNS:
                paths.update(directory.glob(pattern))
    return sorted(paths)


def merge_log_contents(paths):
    """Never discard a conflicting log. Same-name versions must be append-only."""
    selected = {}
    for path in paths:
        path = Path(path)
        data = path.read_bytes()
        if path.name not in selected:
            selected[path.name] = (path, data)
            continue
        previous_path, previous_data = selected[path.name]
        if data.startswith(previous_data):
            selected[path.name] = (path, data)
        elif not previous_data.startswith(data):
            raise ValueError(f"conflicting non-append expert logs: {path.name} "
                             f"({previous_path.parent} vs {path.parent})")
    return selected


def freeze_contents(selected):
    files = []
    for name, (path, content) in sorted(selected.items()):
        files.append({"name": name, "size": len(content),
                      "sha256": hashlib.sha256(content).hexdigest(),
                      "source_dir": str(path.parent)})
    if not files:
        raise ValueError("no expert logs to freeze")
    digest = hashlib.sha256(json.dumps(
        [(f["name"], f["sha256"]) for f in files]).encode()).hexdigest()
    snapshot_id = f"snap-{files[-1]['name'][:10]}-{digest[:8]}"
    target = ROOT / "datasets" / snapshot_id
    if target.exists():
        manifest = liquid.verify_snapshot(target)
        if manifest["content_sha256"] != digest:
            raise ValueError("snapshot ID collision; existing data was not overwritten")
        return target
    target.mkdir(parents=True, exist_ok=False)
    (target / "logs").mkdir()
    for name, (_, content) in selected.items():
        with (target / "logs" / name).open("xb") as destination:
            destination.write(content)
    manifest = {
        "snapshot_id": snapshot_id, "created_at": datetime.now().isoformat(timespec="seconds"),
        "content_sha256": digest, "files": files,
        "total_bytes": sum(f["size"] for f in files),
        "source_dir": ";".join(sorted({f["source_dir"] for f in files})),
        "protocol": "verified-history-plus-append-only-expert-logs",
    }
    with (target / "manifest.json").open("x", encoding="utf-8") as destination:
        json.dump(manifest, destination, ensure_ascii=False, indent=2)
    return target


def select_snapshot(config, monitored_dirs=()):
    if config.get("snapshot"):
        snapshot = liquid.resolve_snapshot(config["snapshot"])
        liquid.verify_snapshot(snapshot)
        return snapshot
    try:
        history = liquid.resolve_snapshot()
    except ValueError:
        history = None
    live = _log_paths([*config["logs"], *monitored_dirs])
    if not live:
        if history is None:
            return None
        liquid.verify_snapshot(history)
        return history
    paths = []
    if history is not None and config["merge_latest_history"]:
        liquid.verify_snapshot(history)
        paths += _log_paths([history / "logs"])
    paths += live
    return freeze_contents(merge_log_contents(paths))


def _compatible_result(directory, config, prepared, identity):
    """Old manual pilots can be adopted, without pretending to retrain them."""
    try:
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        if result["run_id"] != directory.name:
            return None
        if result["task"] != config["task"] or result["deployment"]["mode"] != "shadow_only":
            return None
        if result["deployment"]["execute"] is not False or result["deployment"]["promoted"] is not False:
            return None
        cfc = result["models"]["cfc"]
        if cfc["reload_verified"] is not True:
            return None
        for key in liquid.TRAINING_OPTIONS:
            if key in ("device", "threads", "min_test_steps", "min_test_episodes"):
                continue
            if result["hyperparams"].get(key) != config[key]:
                return None
        for key, default in liquid.EXTENDED_DEFAULTS.items():
            expected = config.get(key, default)
            actual = result["hyperparams"].get(key, default)
            if actual != expected:
                return None
        # These float32 checkpoints are portable between CPU and CUDA. Changing
        # worker hardware alone should not retrain identical expert data.
        if result["data"]["time_config"] != prepared["data"]["time_config"]:
            return None
        # A changed data protocol or partition cannot reuse old weights silently.
        if result["data"]["episodes"] != prepared["data"]["episodes"]:
            return None
        if result.get("training_identity_version") == 2:
            if result["training_identity"] != identity:
                return None
        elif result["snapshot_content_sha256"] != prepared["manifest"]["content_sha256"]:
            old_snapshot = liquid.resolve_snapshot(result["snapshot_id"])
            old = liquid.prepare_dataset(old_snapshot, training_args(config, old_snapshot))
            if old["manifest"]["content_sha256"] != result["snapshot_content_sha256"]:
                return None
            if liquid.training_identity(old, training_args(config, old_snapshot)) != identity:
                return None
        meta = json.loads((directory / "cfc" / "policy.json").read_text(encoding="utf-8"))
        if (meta["mode"] != "shadow_only" or meta["execute"] is not False
                or meta["kind"] != "cfc" or meta["format_version"] != 1):
            return None
        if meta["featurizer"] != prepared["featurizer"].to_dict():
            return None
        if (meta["time_config"] != prepared["data"]["time_config"]
                or meta["hidden"] != config["hidden"]
                or meta["feature_dim"] != prepared["featurizer"].dim
                or meta["n_labels"] != len(prepared["featurizer"].vocabs["label"])
                or meta["data"]["tasks"] != [config["task"]]):
            return None
        checksum = liquid.sha256_file(directory / "cfc" / "policy.pt")
        if checksum != meta["weights_sha256"] or checksum != cfc["weights_sha256"]:
            return None
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def find_completed(config, prepared, identity, preferred=None):
    if not config["reuse_completed_runs"]:
        return None
    # Earlier CfC automatic runs used the existing run-cycle naming convention.
    # Candidate validation, not the directory prefix, decides whether reuse is safe.
    files = set((ROOT / "experiments").glob("liquid-*/result.json"))
    files.update((ROOT / "experiments").glob("run-cycle*/result.json"))
    directories = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
    if preferred:
        name = Path(preferred).name
        if name != preferred:
            raise ValueError("invalid saved CfC run ID")
        preferred_file = ROOT / "experiments" / name / "result.json"
        directories = [preferred_file] + [p for p in directories if p != preferred_file]
    for file in directories:
        result = _compatible_result(file.parent, config, prepared, identity)
        if result is not None:
            return result
    return None
