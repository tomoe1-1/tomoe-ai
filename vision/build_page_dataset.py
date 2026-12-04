"""Build the page-classification dataset from collector indices (no manual labels).

The event-driven collector (tools/screenshot_capture.py) stamps every frame
with the symbolic state that triggered it, so `page_arrived` frames already
carry a page label for free (`detail` == OAS page id, same vocabulary as
trace/features.py). This tool turns those frames into the layout
vision/train_classifier.py consumes:

    datasets/screenshots/train/<page_class>/<date>_<fname>.png
    datasets/screenshots/val/<page_class>/<date>_<fname>.png

Split policy (mirrors tools/vlm_data_pipeline.py):
  * scene exclusivity — consecutive same-(page, task) frames within
    SCENE_GAP_MAX form a scene; a scene never straddles train and val, so
    near-duplicate frames cannot inflate the held-out accuracy;
  * deterministic — every 8th scene (by start time) goes to val, and the
    LAST scene is forced to val so every included class gets val coverage
    (torchvision ImageFolder requires train/val to share the class set);
  * classes with fewer than MIN_CLASS_SCENES scenes are dropped entirely
    (both splits) — too few to supervise, and dropping keeps class sets identical.

Frames whose PNG was pruned by collector retention (or whose sha256 was
already copied) are skipped; existing train/val dirs are REBUILT from
scratch each run (idempotent -> re-runnable after new captures).

Usage:
    python vision/build_page_dataset.py                 # read all index-*.jsonl
    python vision/build_page_dataset.py --min-scenes 5  # relax class threshold
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

SCREENSHOTS = WORKSPACE / "datasets" / "screenshots"
TRAIN_ROOT = SCREENSHOTS / "train"
VAL_ROOT = SCREENSHOTS / "val"

# Two page_arrived events on the same (page, task) belong to the same scene
# when the gap between them is at most this many seconds.
SCENE_GAP_MAX = 15 * 60
# A class needs at least this many scenes to be supervised at all.
MIN_CLASS_SCENES = 4
# Every Nth scene (sorted by first event_ts) -> val.
VAL_EVERY = 8
SPLIT_COMPLETE = "split_manifest.json"


def safe_page(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in name) or "unknown"


def load_index() -> list:
    rows_used = []
    skipped_bad = 0
    # OAS config pins each instance to one serial (config/<name>.json ->
    # script.device.serial). Frames whose record says the screenshot came
    # from a DIFFERENT serial than the event's own config belong to the
    # other emulator's screen — their label is unreliable, so they are
    # skipped (seen live on 2026-10-27: Chess frames snapped the wrong
    # device). The collector now writes the pin itself; this filter only
    # guards previously collected data.
    try:
        status = json.loads((WORKSPACE / "models" / "screenshot_capture_status.json")
                            .read_text(encoding="utf-8"))
        logs_dir = Path(status.get("logs", ""))
    except (OSError, ValueError):
        logs_dir = None
    if logs_dir and logs_dir.is_dir():
        import importlib.util
        _spec = importlib.util.spec_from_file_location(
            "screenshot_capture_for_serial",
            WORKSPACE / "tools" / "screenshot_capture.py")
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        config_serial_for = _mod.config_serial_for
    else:
        config_serial_for = None
    for idx in sorted(SCREENSHOTS.glob("index-*.jsonl")):
        for line in idx.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("event") != "page_arrived":
                continue  # only page arrivals carry a page class
            png = SCREENSHOTS / r.get("file", "")
            if not png.is_file():
                continue  # pruned by collector retention
            if config_serial_for is not None and r.get("serial") \
                    and r.get("log_file"):
                pin = config_serial_for(r["log_file"], logs_dir)
                if pin and r["serial"] != pin:
                    skipped_bad += 1
                    continue  # captured from the wrong emulator
            rows_used.append(r)
    if skipped_bad:
        print(f"skipped {skipped_bad} frames: serial mismatches the "
              f"event's OAS config pin (captured from the wrong device)")
    # frames re-captured across files are identical -> dedupe by sha256
    return list({r["sha256"]: r for r in rows_used}.values())


def scene_join(rows: list) -> list:
    """Group rows into scenes: same (page, task) and gaps <= SCENE_GAP_MAX."""
    by_key: dict = defaultdict(list)
    for r in rows:
        by_key[(r.get("detail") or "__none__", r.get("task") or "__none__")].append(r)
    scenes = []
    for key, group in sorted(by_key.items()):
        group.sort(key=lambda r: r["event_ts"])
        # split the sorted group at gaps > SCENE_GAP_MAX
        chunks = [[]]
        prev = None
        for r in group:
            t = datetime.fromisoformat(r["event_ts"])
            if prev is not None and \
                    (t - prev).total_seconds() > SCENE_GAP_MAX:
                chunks.append([])
            chunks[-1].append(r)
            prev = t
        for chunk in chunks:
            scenes.append({"page": key[0], "task": key[1], "frames": chunk,
                           "start": chunk[0]["event_ts"]})
    return scenes


def main(argv) -> int:
    min_scenes = MIN_CLASS_SCENES
    for i, a in enumerate(argv):
        if a == "--min-scenes":
            min_scenes = int(argv[i + 1])

    rows = load_index()
    if not rows:
        print("no page_arrived frames found under index-*.jsonl — run the collector first")
        return 2
    frames_used = len(rows)
    print(f"usable page_arrived frames: {frames_used} (files on disk after dedup)")

    scenes = scene_join(rows)
    by_class: dict = defaultdict(list)
    for s in scenes:
        by_class[s["page"]].append(s)

    plan = []
    dropped = []
    for page, cls_scenes in sorted(by_class.items()):
        cls_scenes.sort(key=lambda s: s["start"])
        if len(cls_scenes) < min_scenes:
            dropped.append((page, len(cls_scenes),
                            sum(len(s["frames"]) for s in cls_scenes)))
            continue
        val_idx = {i for i in range(len(cls_scenes)) if i % VAL_EVERY == (VAL_EVERY - 1)}
        val_idx.add(len(cls_scenes) - 1)  # force: last scene always -> val
        for i, s in enumerate(cls_scenes):
            split = "val" if i in val_idx else "train"
            plan.append((page, split, s))

    # ---- idempotent rebuild -------------------------------------------------
    for root in (TRAIN_ROOT, VAL_ROOT):
        if root.exists():
            shutil.rmtree(root)
    copied = {"train": 0, "val": 0}
    seen_sha = set()
    for page, split, s in plan:
        cls_dir = (TRAIN_ROOT if split == "train" else VAL_ROOT) / safe_page(page)
        cls_dir.mkdir(parents=True, exist_ok=True)
        for r in s["frames"]:
            if r["sha256"] in seen_sha:
                continue
            seen_sha.add(r["sha256"])
            src = SCREENSHOTS / r["file"]
            dst = cls_dir / f"{s['start'][:10]}_{Path(r['file']).name}"
            if not dst.exists():
                shutil.copy2(src, dst)
            copied[split] += 1

    # ---- manifest -----------------------------------------------------------
    scene_rows = [{"page": page, "task": s["task"], "split": split,
                   "n_frames": len(s["frames"]), "scene_start": s["start"]}
                  for page, split, s in plan]
    manifest = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "policy": {"scene_gap_max_s": SCENE_GAP_MAX, "min_class_scenes": min_scenes,
                   "val_every": VAL_EVERY, "forced_val": "last scene"},
        "counts": {"train": copied["train"], "val": copied["val"],
                   "classes": len(plan and {p for p, _, _ in plan} or set()),
                   "scenes": len(scene_rows)},
        "dropped_classes": [{"page": p, "scenes": n, "frames": f}
                            for p, n, f in dropped],
        "scenes": scene_rows,
    }
    (SCREENSHOTS / SPLIT_COMPLETE).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"train frames: {copied['train']}  val frames: {copied['val']}  "
          f"classes: {len({p for p, _, _ in plan})}  scenes: {len(scene_rows)}")
    for p, n, f in dropped:
        print(f"  dropped (too few scenes): {p} scenes={n} frames={f}")
    print(f"manifest: {SCREENSHOTS / SPLIT_COMPLETE}")
    print("next: vision/.venv/Scripts/python.exe vision/train_classifier.py "
          "--data datasets/screenshots --epochs 20 --batch 16 --size 640")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
