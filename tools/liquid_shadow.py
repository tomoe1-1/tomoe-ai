"""Read-only liquid-policy replay or JSONL observation adapter.

No device, screenshot, tap, training, promotion or --execute interface exists.
Default replay uses the candidate's frozen held-out test episodes. An external
verified snapshot or decision-aligned JSONL stream can supply new observations.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.liquid_data import load_sequences
from trace.liquid_legal import legal_labels_for
from trace.pairs import Pair
from trace.training import collect_log_paths
from tools.liquid_experiment import resolve_snapshot, verify_snapshot


def pair_from_state(state):
    if not isinstance(state, dict):
        raise ValueError("state must be an object")
    allowed = {"task", "page", "prev_target", "steps_in_page", "last_changed",
               "episode_step", "battle_count", "area_mask"}
    if set(state) - allowed:
        raise ValueError(f"unsupported state fields: {sorted(set(state) - allowed)}")
    if not isinstance(state.get("task"), str) or not state["task"]:
        raise ValueError("state.task is required")
    for name in ("page", "prev_target"):
        if state.get(name) is not None and not isinstance(state[name], str):
            raise ValueError(f"state.{name} must be a string or null")
    values = {}
    for name in ("steps_in_page", "episode_step", "battle_count", "area_mask"):
        value = state.get(name, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"state.{name} must be a nonnegative integer")
        values[name] = value
    if "episode_step" not in state:
        raise ValueError("state.episode_step is required to reject duplicate observations")
    changed = state.get("last_changed")
    if changed is not None and not isinstance(changed, bool):
        raise ValueError("state.last_changed must be a boolean or null")
    # Current target/coordinates/answer are intentionally not observation fields.
    return Pair(task=state["task"], page=state.get("page"),
                prev_target=state.get("prev_target"), last_changed=changed,
                action_kind="click", action_target=None, x=0, y=0, **values)


def jsonl_records(stream):
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            pair = pair_from_state(event["state"])
            timestamp = event["timestamp"]
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp).timestamp()
            yield pair, {
                "device": event["device"], "session": event["session"],
                "timestamp": timestamp, "legal_labels": event.get("legal_labels"),
                "baseline_label": event.get("baseline_label"),
            }, {"input_line": number}
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"invalid observation JSONL line {number}: {exc}") from exc


def replay_records(policy, snapshot, all_outcomes=False, external=False):
    manifest = verify_snapshot(snapshot)
    training = policy.meta["data"]
    same_snapshot = manifest["content_sha256"] == training["snapshot_content_sha256"]
    if not external and not same_snapshot:
        raise ValueError("candidate training snapshot changed; refusing held-out replay")
    outcomes = ("success", "failed", "incomplete", "interrupted", "open") if all_outcomes else ("success",)
    sequences, _ = load_sequences(collect_log_paths([snapshot / "logs"]), training["tasks"], outcomes)
    if same_snapshot:
        test_keys = set(training["episodes"]["test"])
        test_days = set(training["days"]["test"])
        sequences = [s for s in sequences if
                     (s.day in test_days if all_outcomes else s.key in test_keys)]
    else:
        # New snapshot inference never uses the training/validation days for evaluation.
        last_val = max(training["days"]["val"])
        sequences = [s for s in sequences if min(s.span_days) > last_val]
    if not sequences:
        raise ValueError("no held-out task observations in this snapshot")
    for seq in sequences:
        for pair, timestamp in zip(seq.pairs, seq.timestamps):
            yield pair, {"device": seq.device, "session": seq.key,
                         "timestamp": timestamp.timestamp()}, {
                "source": seq.source, "outcome": seq.outcome,
                "logged_action": policy.featurizer.label(pair),
                "timestamp": timestamp.isoformat(),
            }


def run(args):
    try:
        from trace.liquid_model import ShadowPolicy
    except ImportError as exc:
        raise ImportError("use training/liquid/.venv/Scripts/python.exe after running setup.ps1") from exc
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    meta = json.loads((model_path / "policy.json").read_text(encoding="utf-8"))
    confidence = args.confidence if args.confidence is not None else meta["data"]["confidence"]
    policy = ShadowPolicy(model_path, device=args.device, confidence=confidence)
    output = Path(args.output) if args.output else model_path.parent / f"shadow-{datetime.now():%Y%m%d-%H%M%S-%f}.jsonl"
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    if not any(output.is_relative_to(root.resolve()) for root in
               (ROOT / "experiments", ROOT / "data" / "liquid_shadow")):
        raise ValueError("shadow output must be in experiments/ or data/liquid_shadow/")
    summary_path = output.with_suffix(".summary.json")
    if output.exists() or summary_path.exists():
        raise FileExistsError(f"refusing to overwrite shadow artifacts: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = None
    if args.events:
        stream = sys.stdin if args.events == "-" else open(args.events, encoding="utf-8-sig")
        records = jsonl_records(stream)
    else:
        snapshot = resolve_snapshot(args.snapshot or meta["data"]["snapshot_path"])
        records = replay_records(policy, snapshot, args.all_outcomes, external=args.snapshot is not None)
    count, labelled, agreements, would_accept = 0, 0, 0, 0
    reasons, outcomes = Counter(), Counter()
    try:
        with output.open("x", encoding="utf-8") as destination:
            for pair, context, extra in records:
                if args.legalize:
                    # Frame-derived candidates only. Never copy logged actions
                    # or the model prediction into legal_labels.
                    context = dict(context)
                    context["legal_labels"] = legal_labels_for(
                        pair, vocab=policy.labels, task=pair.task)
                    extra = dict(extra)
                    extra["legal_source"] = "frame_page_prefer_area_mask"
                    extra["legal_labels"] = list(context["legal_labels"])
                result = policy.observe(pair, **context)
                result.update(extra)
                if "logged_action" in extra:
                    result["matches_logged_action"] = result["prediction"] == extra["logged_action"]
                    labelled += 1
                    agreements += int(result["matches_logged_action"])
                assert result["action"] is None and result["execute"] is False
                destination.write(json.dumps(result, ensure_ascii=False) + "\n")
                count += 1
                would_accept += int(result["would_accept"])
                reasons[result["abstain_reason"] or "legal_but_shadow_only"] += 1
                if "outcome" in extra:
                    outcomes[extra["outcome"]] += 1
    finally:
        if stream is not None and stream is not sys.stdin:
            stream.close()
    summary = {
        "mode": "shadow_only", "execute": False, "model": str(model_path),
        "model_sha256": policy.meta["weights_sha256"], "observations": count,
        "labelled_observations": labelled,
        "agreement_with_logged_actions": agreements / labelled if labelled else None,
        "would_accept_if_candidates_verified": would_accept,
        "abstain_reasons": dict(reasons), "observed_outcomes": dict(outcomes),
        "note": "Logged-action agreement is not live task success or proof that a failed trajectory's actions were correct.",
        "legalize": bool(args.legalize),
        "legal_source": "frame_page_prefer_area_mask" if args.legalize else None,
    }
    with summary_path.open("x", encoding="utf-8") as destination:
        json.dump(summary, destination, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"shadow events: {output}\nsummary: {summary_path}")
    return summary


def parse_args(argv):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="candidate directory containing policy.json/.pt")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--snapshot", help="verified snapshot; default is the candidate's held-out snapshot")
    source.add_argument("--events", help="decision-aligned observation JSONL file, or '-' for stdin")
    parser.add_argument("--output", help="new JSONL file in experiments/ or data/liquid_shadow/")
    parser.add_argument("--all-outcomes", action="store_true", help="include failed/open traces for error analysis only")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--legalize", action="store_true",
                        help="fill legal_labels from current page, prefer/assets and area_mask; never from the logged action or model top-1")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        run(parse_args(sys.argv[1:]))
    except (ValueError, ImportError, FileExistsError) as exc:
        raise SystemExit(f"Shadow stopped safely: {exc}") from exc
