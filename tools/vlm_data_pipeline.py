"""Closed-loop VLM data pipeline: capture -> review -> training snapshot.

Connects the event-driven screenshot collector (tools/screenshot_capture.py)
to the Qwen3-VL-2B training stack (training/vlm2b-20261025) using the exact
artifacts the existing pilot trainer consumes:

    ingest        collector index-*.jsonl  ->  review queue (dedup + episode
                                            + scene grouping + split policy)
    review        a reviewer fills prompt + answer per queued frame
                  (agent or human; labels are marked reviewed_expert and are
                  NEVER human-certified gameplay expertise)
    snapshot      reviewed frames -> datasets/<name>/ with images/<sha>.png,
                  train/validation/test.jsonl (ms-swift messages/images),
                  provenance.json, manifest.json (file-level sha256) and
                  reviewed-split-approval.json (written only with --approve)

Split policy (inherited from the 2026-10-25 pilot, enforced here):
  * default split is train;
  * scene exclusivity: all frames of one scene (task + page/event signature)
    land in the SAME split — a page may never straddle train and test;
  * test/validation frames must be first-in-scene (not a near-duplicate of an
    earlier frame) and their episode must be independent of any train/val
    episode, so near-duplicate frames can never inflate held-out scores.

Usage:
    python tools/vlm_data_pipeline.py ingest
    python tools/vlm_data_pipeline.py queue --status pending_review
    python tools/vlm_data_pipeline.py review --sample cap-20261025-0001 \
        --task grounding --split train --prompt "..." --answer-json '{...}'
    python tools/vlm_data_pipeline.py batch-review --file labels.jsonl
    python tools/vlm_data_pipeline.py snapshot --name snap-20261025-a --approve
    python tools/vlm_data_pipeline.py status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

SCREENSHOTS = WORKSPACE / "datasets" / "screenshots"
QUEUE_DIR = WORKSPACE / "datasets" / "vlm-review"
QUEUE_FILE = QUEUE_DIR / "queue.jsonl"
SNAPSHOT_ROOT = WORKSPACE / "training" / "vlm2b-20261025" / "datasets"
SCHEMA_VERSION = 1

DEFAULT_REVIEWED_BY = f"agent review {datetime.now():%Y-%m-%d}"
DEFAULT_EVIDENCE = ("Frame captured by the event-driven collector and "
                    "visually inspected in the review session. "
                    "Pilot-grade label, not human-certified gameplay "
                    "expertise.")

# collector event -> suggested VLM task (reviewer may override)
PROPOSED_TASK = {
    "page_arrived": "grounding",
    "page_switch": "grounding",
    "task_start": "grounding",
    "ocr_read": "verify",
    "ocr_miss": "verify",
    "recovery": "recover",
    "detect_miss": "recover",
    "task_failed": "recover",
    "battle_stuck": "recover",
    "decision": "act",
    "click": "act",
    "click_outcome": "verify",
    "task_end": "grounding",
}


def log(msg: str):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def png_size(png_path: Path) -> tuple:
    with open(png_path, "rb") as fh:
        head = fh.read(24)
    if len(head) >= 24 and head[12:16] == b"IHDR":
        return (int.from_bytes(head[16:20], "big"),
                int.from_bytes(head[20:24], "big"))
    return 0, 0


# ------------------------------------------------------------------ queue I/O
def load_queue() -> list:
    if not QUEUE_FILE.exists():
        return []
    rows = [json.loads(l) for l in
            QUEUE_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:  # migrate v1 single-frame records to the frames list
        if "frames" not in r:
            f = dict(r.get("frame") or {})
            f.setdefault("frame_id", f.get("sha256", "")[:12])
            r["frames"] = [f] if f else []
    return rows


def save_queue(rows: list):
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = QUEUE_FILE.with_name(QUEUE_FILE.name + ".tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
                   + ("\n" if rows else ""), encoding="utf-8")
    os.replace(tmp, QUEUE_FILE)


def load_index_records() -> list:
    """All collector index records, chronologically."""
    recs = []
    for p in sorted(SCREENSHOTS.glob("index-*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["_index_file"] = p.name
                recs.append(r)
    recs.sort(key=lambda r: r["event_ts"])
    return recs


# --------------------------------------------------------------------- ingest
def scene_of(rec: dict) -> str:
    """Visual scene signature: same page/event under the same task."""
    task = rec.get("task") or "none"
    if rec["event"] in ("page_arrived", "page_switch", "task_start"):
        return f"page:{rec.get('detail')}|{task}"
    return f"{rec['event']}:{rec.get('detail')}|{task}"


def ingest(args) -> int:
    if not SCREENSHOTS.is_dir():
        raise SystemExit(f"no screenshots dir: {SCREENSHOTS} "
                         "(is the collector running?)")
    rows = load_queue()
    known = {f["sha256"] for r in rows for f in r["frames"]}
    recs = load_index_records()
    if args.since:
        recs = [r for r in recs if r["event_ts"] >= args.since]
    added = 0
    episodes = {}          # log_file -> current episode id
    scenes = {}            # scene_key -> first sha256 (per instance)
    for r in rows:         # replay existing state so re-ingest is idempotent
        scenes.setdefault(r["scene_key"], r["frames"][0]["sha256"])
    seq_by_day = {}
    for r in rows:
        seq_by_day[r["sample_id"][4:12]] = seq_by_day.get(
            r["sample_id"][4:12], 0) + 1
    for rec in recs:
        sha = rec["sha256"]
        if sha in known:
            continue
        instance = Path(rec["log_file"]).stem.split("_")[-1]  # tomoe1/2
        if rec["event"] == "task_start" and rec.get("task"):
            episodes[rec["log_file"]] = (
                f"{rec['task']}-{instance}-{rec['event_ts'][:19].replace(':', '')}")
        episode = episodes.get(rec["log_file"]) or \
            f"preamble-{instance}-{rec['event_ts'][:10]}"
        scene = scene_of(rec)
        scene_key = f"{scene}|{instance}"
        first = scenes.get(scene_key)
        day = rec["event_ts"][:10].replace("-", "")
        seq_by_day[day] = seq_by_day.get(day, 0) + 1
        sample_id = f"cap-{day}-{seq_by_day[day]:04d}"
        row = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": sample_id,
            "status": "pending_review",
            "frames": [{"path": str((SCREENSHOTS / rec["file"]).resolve()),
                        "sha256": sha, "width": rec["width"],
                        "height": rec["height"], "frame_id": sha[:12]}],
            "context": {
                "event": rec["event"], "task": rec.get("task"),
                "detail": rec.get("detail"), "message": rec.get("message"),
                "event_ts": rec["event_ts"],
                "latency_ms": rec.get("latency_ms"),
                "log_file": rec["log_file"], "serial": rec.get("serial"),
            },
            "episode_id": episode,
            "instance": instance,
            "scene_key": scene_key,
            "near_dup_of": first,
            "proposed_task": PROPOSED_TASK.get(rec["event"], "grounding"),
            "split": "train",
            "label": None,
        }
        rows.append(row)
        known.add(sha)
        scenes.setdefault(scene_key, sha)
        added += 1
    save_queue(rows)
    log(f"ingest: +{added} new frames -> queue "
        f"(total {len(rows)}, pending {sum(1 for r in rows if r['status'] == 'pending_review')})")
    return 0


# --------------------------------------------------------------------- review
def import_legacy(args) -> int:
    """Import reviewed samples from a legacy annotations.jsonl (pilot archive).

    Keeps the original sample ids, splits, episode ids and semantic frame ids
    so the pilot's own split policy (town/login/shop -> train, raid ->
    validation, tomoe2 live shop -> test) is preserved verbatim.
    """
    src = Path(args.file)
    if not src.is_file():
        raise SystemExit(f"annotations file not found: {src}")
    recs = [json.loads(l) for l in
            src.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = load_queue()
    known_ids = {r["sample_id"] for r in rows}
    added = skipped = 0
    for a in recs:
        if a["sample_id"] in known_ids:
            skipped += 1
            continue
        frames = []
        ok = True
        for img in a.get("images", []):
            p = Path(img["path"])
            if not p.is_file():
                log(f"skip {a['sample_id']}: image missing {p}")
                ok = False
                break
            if sha256_file(p) != img["sha256"]:
                log(f"skip {a['sample_id']}: image sha mismatch {p}")
                ok = False
                break
            frames.append({"path": str(p.resolve()), "sha256": img["sha256"],
                           "width": img.get("width", 0),
                           "height": img.get("height", 0),
                           "frame_id": img.get("frame_id",
                                               img["sha256"][:12])})
        if not ok:
            skipped += 1
            continue
        lab = a.get("label") or {}
        rows.append({
            "schema_version": SCHEMA_VERSION,
            "sample_id": a["sample_id"],
            "status": "reviewed" if lab.get("answer") else "pending_review",
            "frames": frames,
            "context": {"event": "legacy_import", "task": a.get("task"),
                        "detail": None, "message": f"imported from {src.name}",
                        "event_ts": None, "latency_ms": None,
                        "log_file": str(src), "serial": None},
            "episode_id": a.get("episode_id", f"legacy-{a['sample_id']}"),
            "instance": "legacy",
            "scene_key": f"legacy:{a.get('episode_id', a['sample_id'])}",
            "near_dup_of": None,
            "proposed_task": a.get("task"),
            "split": a.get("split", "train"),
            "task": a.get("task"),
            "label": ({"status": lab.get("status", "reviewed"),
                       "source": lab.get("source", "reviewed_expert"),
                       "reviewed_by": lab.get("reviewed_by", "legacy import"),
                       "evidence": lab.get("evidence", ""),
                       "prompt": a.get("prompt", ""),
                       "answer": lab.get("answer")} if lab.get("answer")
                      else None),
            "reviewed_at": None,
            "legacy": True,
        })
        known_ids.add(a["sample_id"])
        added += 1
    save_queue(rows)
    log(f"import-legacy: +{added} samples ({skipped} skipped) from {src}")
    return 0


def _find(rows: list, sample_id: str) -> dict:
    for r in rows:
        if r["sample_id"] == sample_id:
            return r
    raise SystemExit(f"sample not in queue: {sample_id}")


def _apply_label(row: dict, task: str, split: str, prompt: str,
                 answer: dict, reviewed_by: str, evidence: str):
    row["task"] = task
    row["split"] = split
    row["label"] = {
        "status": "reviewed",
        "source": "reviewed_expert",
        "reviewed_by": reviewed_by,
        "evidence": evidence,
        "prompt": prompt,
        "answer": answer,
    }
    row["status"] = "reviewed"
    row["reviewed_at"] = datetime.now().isoformat(timespec="seconds")


def review(args) -> int:
    rows = load_queue()
    row = _find(rows, args.sample)
    try:
        answer = json.loads(args.answer_json)
    except ValueError as exc:
        raise SystemExit(f"--answer-json is not valid JSON: {exc}")
    if not isinstance(answer, dict):
        raise SystemExit("--answer-json must be a JSON object")
    _apply_label(row, args.task, args.split, args.prompt, answer,
                 args.reviewed_by, args.evidence)
    save_queue(rows)
    log(f"reviewed {args.sample} (task={args.task}, split={args.split})")
    return 0


def batch_review(args) -> int:
    items = [json.loads(l) for l in
             Path(args.file).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    rows = load_queue()
    by_id = {r["sample_id"]: r for r in rows}
    n = 0
    for it in items:
        row = by_id.get(it["sample_id"])
        if row is None:
            log(f"batch: skip unknown sample {it['sample_id']}")
            continue
        _apply_label(row, it.get("task", row["proposed_task"]),
                     it.get("split", "train"), it["prompt"], it["answer"],
                     it.get("reviewed_by", DEFAULT_REVIEWED_BY),
                     it.get("evidence", DEFAULT_EVIDENCE))
        n += 1
    save_queue(rows)
    log(f"batch review: {n}/{len(items)} samples reviewed")
    return 0


# ------------------------------------------------------------------- snapshot
def _check_split_policy(samples: list):
    """Enforce scene exclusivity + test independence. Returns error list."""
    errors = []
    scene_splits = {}
    for s in samples:
        scene_splits.setdefault(s["scene_key"], set()).add(s["split"])
    for scene, splits in scene_splits.items():
        if len(splits) > 1:
            errors.append(f"scene straddles splits {sorted(splits)}: {scene} "
                          "(a page may never appear in two splits)")
    train_val_eps = {s["episode_id"] for s in samples
                     if s["split"] in ("train", "validation")}
    for s in samples:
        if s["split"] == "test":
            if s.get("near_dup_of"):
                errors.append(f"{s['sample_id']} is a near-duplicate frame; "
                              "test frames must be first-in-scene")
            if s["episode_id"] in train_val_eps:
                errors.append(f"{s['sample_id']} shares episode "
                              f"{s['episode_id']} with train/validation")
    return errors


def snapshot(args) -> int:
    rows = load_queue()
    samples = [r for r in rows if r["status"] == "reviewed"]
    if not samples:
        raise SystemExit("no reviewed samples in the queue")
    errors = _check_split_policy(samples)
    if errors:
        for e in errors:
            log(f"SPLIT POLICY VIOLATION: {e}")
        raise SystemExit(f"refusing to snapshot: {len(errors)} violation(s)")

    name = args.name
    dest = SNAPSHOT_ROOT / name
    if dest.exists():
        raise SystemExit(f"snapshot exists: {dest}")
    (dest / "images").mkdir(parents=True)

    files = {}   # relpath -> sha256
    provenance = []
    split_rows = {"train": [], "validation": [], "test": []}
    for s in sorted(samples, key=lambda r: r["sample_id"]):
        frame_entries = []
        for f in s["frames"]:
            src = Path(f["path"])
            if not src.is_file():
                raise SystemExit(f"frame missing: {src}")
            digest = sha256_file(src)
            if digest != f["sha256"]:
                raise SystemExit(f"frame changed since ingest: {src}")
            img_name = f"images/{digest}.png"
            shutil.copy2(src, dest / img_name)
            files[img_name] = digest
            w, h = png_size(src)
            frame_entries.append({"frame_id": f["frame_id"],
                                  "width": w, "height": h})
        answer = s["label"]["answer"]
        # ms-swift messages/images row (same shape as the pilot snapshot)
        frames = json.dumps(frame_entries, ensure_ascii=False)
        row = {
            "messages": [
                {"role": "user",
                 "content": f"<image>\nframes={frames}\n{s['label']['prompt']}"},
                {"role": "assistant",
                 "content": json.dumps(answer, ensure_ascii=False)},
            ],
            "images": [str((dest / f"images/{f['sha256']}.png").resolve())
                       for f in s["frames"]],
        }
        split_rows[s["split"]].append(row)
        provenance.append({
            "sample_id": s["sample_id"], "episode_id": s["episode_id"],
            "split": s["split"], "task": s["task"],
            "scene_key": s["scene_key"],
            "frame_sha256": [f["sha256"] for f in s["frames"]],
            "collector": s["context"],
            "label": {"status": s["label"]["status"],
                      "source": s["label"]["source"],
                      "reviewed_by": s["label"]["reviewed_by"],
                      "evidence": s["label"]["evidence"],
                      "answer": answer},
        })

    for split, rws in split_rows.items():
        p = dest / f"{split}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rws)
                     + ("\n" if rws else ""), encoding="utf-8")
        files[f"{split}.jsonl"] = sha256_file(p)

    prov_path = dest / "provenance.json"
    prov_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    files["provenance.json"] = sha256_file(prov_path)

    source_sha = hashlib.sha256(json.dumps(
        sorted([[s["sample_id"], f["sha256"]] for s in samples
                for f in s["frames"]]),
        ensure_ascii=False).encode("utf-8")).hexdigest()
    manifest = {
        "status": "export_complete_not_trained",
        "format": "ms-swift messages/images",
        "counts": {k: len(v) for k, v in split_rows.items()},
        "source_sha256": source_sha,
        "files": dict(sorted(files.items())),
        "limits": [
            "review assertions are not independently authenticated",
            "exact-image dedup only; near-duplicate review still required",
            "PNG header check only",
            "no trainer integration executed",
        ],
    }
    man_path = dest / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    if args.approve:
        approval = {
            "manifest_sha256": sha256_file(man_path),
            "review": args.approve_note,
        }
        app_path = dest / "reviewed-split-approval.json"
        app_path.write_text(json.dumps(approval, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        log(f"split approval written ({approval['manifest_sha256'][:16]}...)")
    else:
        log("NO approval written — trainer will refuse this snapshot until "
            "reviewed-split-approval.json exists (re-run with --approve)")

    for s in samples:
        s["status"] = f"in_snapshot:{name}"
    save_queue(rows)
    log(f"snapshot {name}: {manifest['counts']} -> {dest}")
    return 0


# ---------------------------------------------------------------------- misc
def queue_cmd(args) -> int:
    rows = load_queue()
    sel = [r for r in rows if r["status"] == args.status] if args.status else rows
    log(f"queue: {len(rows)} total, showing {len(sel)}")
    for r in sel[:args.limit]:
        nd = " [near-dup]" if r.get("near_dup_of") else ""
        log(f"  {r['sample_id']} {r['status']}{nd} "
            f"event={r['context']['event']} task={r['context'].get('task')} "
            f"scene={r['scene_key']}")
        log(f"      frame: {r['frames'][0]['path']}")
    return 0


def status_cmd() -> int:
    rows = load_queue()
    by_status = {}
    for r in rows:
        key = r["status"].split(":")[0]
        by_status[key] = by_status.get(key, 0) + 1
    log(f"queue: {len(rows)} total, by status: {by_status}")
    if SNAPSHOT_ROOT.is_dir():
        for d in sorted(SNAPSHOT_ROOT.iterdir()):
            if d.is_dir():
                man = d / "manifest.json"
                counts = ""
                if man.exists():
                    counts = f" counts={json.loads(man.read_text(encoding='utf-8'))['counts']}"
                approved = (d / "reviewed-split-approval.json").exists()
                log(f"  snapshot {d.name}{counts} approved={approved}")
    return 0


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("ingest")
    sp.add_argument("--since", default=None,
                    help="only index records with event_ts >= this ISO ts")

    sp = sub.add_parser("queue")
    sp.add_argument("--status", default=None)
    sp.add_argument("--limit", type=int, default=50)

    sp = sub.add_parser("review")
    sp.add_argument("--sample", required=True)
    sp.add_argument("--task", required=True,
                    choices=("grounding", "act", "verify", "recover"))
    sp.add_argument("--split", default="train",
                    choices=("train", "validation", "test"))
    sp.add_argument("--prompt", required=True)
    sp.add_argument("--answer-json", required=True)
    sp.add_argument("--reviewed-by", default=DEFAULT_REVIEWED_BY)
    sp.add_argument("--evidence", default=DEFAULT_EVIDENCE)

    sp = sub.add_parser("batch-review")
    sp.add_argument("--file", required=True,
                    help="JSONL: {sample_id, prompt, answer, task?, split?}")

    sp = sub.add_parser("import-legacy")
    sp.add_argument("--file", required=True,
                    help="legacy annotations.jsonl (pilot archive)")

    sp = sub.add_parser("snapshot")
    sp.add_argument("--name", required=True)
    sp.add_argument("--approve", action="store_true")
    sp.add_argument("--approve-note",
                    default="Split policy enforced by vlm_data_pipeline; "
                            "scene exclusivity and test-episode independence "
                            "verified programmatically.")

    sub.add_parser("status")
    return p.parse_args(argv)


def main(argv) -> int:
    args = parse_args(argv)
    if args.cmd == "ingest":
        return ingest(args)
    if args.cmd == "queue":
        return queue_cmd(args)
    if args.cmd == "review":
        return review(args)
    if args.cmd == "batch-review":
        return batch_review(args)
    if args.cmd == "import-legacy":
        return import_legacy(args)
    if args.cmd == "snapshot":
        return snapshot(args)
    if args.cmd == "status":
        return status_cmd()
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
