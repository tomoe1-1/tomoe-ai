"""Bootstrap E2E visual+coordinate training data from existing workspace archives.

Mines two real on-disk sources without touching the emulator:
  1. Reviewed grounding samples in `training/vlm2b-20261025/datasets/snap-20261025-round8/`
     (normalized [0,1000] points/bboxes -> 1280x720 pixel click targets).
  2. Timestamp-aligned `(screenshot_before, Click(x, y))` pairs joining
     `datasets/screenshots/index-*.jsonl` with OAS logs in `oas_embedded/log/*.txt`
     and `datasets/*/logs/*.txt` (strictly requiring screenshot_ts <= click_ts <= screenshot_ts + 4.0s
     on the exact same task).

Usage:
    python -m e2e_policy.bootstrap
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from . import SCREEN_H, SCREEN_W, TRAJECTORY_ROOT, WORKSPACE, clamp_pixel
from .dataset import load_rgb_image
from .recorder import save_frame_jpeg

_TASK_RE = re.compile(r"\[Task\]\s+([A-Za-z0-9_]+)")
_CLICK_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s*[│|].*?\[\d+\.\d+s\]\s*Click\s*\(\s*(?P<x>\d+)\s*,\s*(?P<y>\d+)\s*\)\s*@\s*(?P<name>\S+)"
)
_SWIPE_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s*[│|].*?\[\d+\.\d+s\]\s*Swipe\s*\(\s*(?P<x1>\d+)\s*,\s*(?P<y1>\d+)\s*\)\s*->\s*\(\s*(?P<x2>\d+)\s*,\s*(?P<y2>\d+)\s*\)"
)
_DRAG_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s*[│|].*?\[\d+\.\d+s\]\s*(?:DraftDuel hold-drag-release|Drag)\s*\(\s*(?P<x1>\d+)\s*,\s*(?P<y1>\d+)\s*\)\s*->\s*\(\s*(?P<x2>\d+)\s*,\s*(?P<y2>\d+)\s*\)"
)


def _parse_iso(ts_str: str) -> Optional[float]:
    if not ts_str:
        return None
    s = ts_str.strip().replace(" ", "T")
    try:
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def bootstrap_vlm_grounding(
    out_root: Path = TRAJECTORY_ROOT,
    snap_dir: Path = WORKSPACE / "training" / "vlm2b-20261025" / "datasets" / "snap-20261025-round8",
) -> dict:
    """Convert reviewed normalized_1000 grounding samples into E2E click episodes."""
    if not snap_dir.exists():
        return {"source": "vlm_round8", "episodes": 0, "steps": 0}

    out_ep = out_root / "_bootstrap_grounding" / "vlm_round8_clicks"
    steps_path = out_ep / "steps.jsonl"
    if steps_path.exists():
        steps_path.unlink()

    records: list[dict] = []
    idx = 0
    for split_name in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        p = snap_dir / split_name
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                asst = json.loads(row["messages"][-1]["content"])
            except Exception:
                continue
            imgs = row.get("images") or []
            if not imgs:
                continue
            img_path = Path(imgs[0])
            if not img_path.is_file():
                continue

            pt = asst.get("point")
            bbox = asst.get("bbox")
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                nx, ny = float(pt[0]), float(pt[1])
            elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                nx = 0.5 * (float(bbox[0]) + float(bbox[2]))
                ny = 0.5 * (float(bbox[1]) + float(bbox[3]))
            else:
                continue

            # normalized_1000 -> 1280x720 pixels
            px, py = clamp_pixel(nx * SCREEN_W / 1000.0, ny * SCREEN_H / 1000.0)
            frame_rel = f"frames/step_{idx:04d}.jpg"
            try:
                rgb = load_rgb_image(img_path)
            except Exception:
                continue
            if not save_frame_jpeg(rgb, out_ep / frame_rel):
                continue

            records.append(
                {
                    "step": idx,
                    "ts": 0.0,
                    "dt_s": 1.0,
                    "task": "_bootstrap_grounding",
                    "config": "bootstrap",
                    "run_id": "vlm_round8_clicks",
                    "kind": "click",
                    "x1": px,
                    "y1": py,
                    "x2": px,
                    "y2": py,
                    "frame": frame_rel,
                    "changed": True,
                    "control_name": str(asst.get("target") or "grounding"),
                    "source": f"bootstrap_vlm_{split_name}",
                    "dagger_correction": False,
                }
            )
            idx += 1

    if records:
        out_ep.mkdir(parents=True, exist_ok=True)
        steps_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        (out_ep / "episode.json").write_text(
            json.dumps({"task": "_bootstrap_grounding", "total_steps": len(records), "completed": True}, indent=2),
            encoding="utf-8",
        )
    return {"source": "vlm_round8", "episodes": 1 if records else 0, "steps": len(records)}


def _load_log_actions(log_files: Iterable[Path]) -> list[dict]:
    actions: list[dict] = []
    seen: set[tuple[str, int, int, int]] = set()
    for lf in log_files:
        if not lf.is_file():
            continue
        cur_task: Optional[str] = None
        for line in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
            tm = _TASK_RE.search(line)
            if tm:
                cur_task = tm.group(1)
                continue
            cm = _CLICK_RE.search(line)
            if cm and cur_task:
                ts = _parse_iso(cm.group("ts"))
                if ts is None:
                    continue
                x, y = int(cm.group("x")), int(cm.group("y"))
                key = (cur_task, int(ts * 10), x, y)
                if key in seen:
                    continue
                seen.add(key)
                actions.append(
                    {
                        "ts": ts,
                        "task": cur_task,
                        "kind": "click",
                        "x1": x,
                        "y1": y,
                        "x2": x,
                        "y2": y,
                        "name": cm.group("name"),
                    }
                )
                continue
            sm = _SWIPE_RE.search(line)
            if sm and cur_task:
                ts = _parse_iso(sm.group("ts"))
                if ts is None:
                    continue
                x1, y1 = int(sm.group("x1")), int(sm.group("y1"))
                x2, y2 = int(sm.group("x2")), int(sm.group("y2"))
                key = (cur_task, int(ts * 10), x1, y1)
                if key in seen:
                    continue
                seen.add(key)
                actions.append(
                    {
                        "ts": ts,
                        "task": cur_task,
                        "kind": "swipe",
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "name": "SWIPE",
                    }
                )
                continue
            dm = _DRAG_RE.search(line)
            if dm and cur_task:
                ts = _parse_iso(dm.group("ts"))
                if ts is None:
                    continue
                x1, y1 = int(dm.group("x1")), int(dm.group("y1"))
                x2, y2 = int(dm.group("x2")), int(dm.group("y2"))
                key = (cur_task, int(ts * 10), x1, y1)
                if key in seen:
                    continue
                seen.add(key)
                actions.append(
                    {
                        "ts": ts,
                        "task": cur_task,
                        "kind": "drag",
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "name": "DRAG",
                    }
                )
    actions.sort(key=lambda r: r["ts"])
    return actions


def bootstrap_aligned_screenshots(
    out_root: Path = TRAJECTORY_ROOT,
    screenshots_root: Path = WORKSPACE / "datasets" / "screenshots",
    max_lead_s: float = 4.0,
) -> dict:
    """Align historical screenshots (`datasets/screenshots`) with exact Click/Swipe logs."""
    if not screenshots_root.exists():
        return {"source": "aligned_screenshots", "episodes": 0, "steps": 0, "by_task": {}}

    # Deduplicate snapshots by filename, keeping the largest (most complete) log per day/config
    best_by_name: dict[str, Path] = {}
    cand_logs: list[Path] = []
    oas_log_dir = WORKSPACE / "oas_embedded" / "log"
    if oas_log_dir.exists():
        cand_logs.extend(sorted(oas_log_dir.glob("2026-10-*.txt")))
    ds_root = WORKSPACE / "datasets"
    if ds_root.exists():
        snap_dirs = sorted(ds_root.glob("snap-2026-10-*"))
        # Deduplicated lossless archive of all historical snapshot logs (see snap-archive-dedup/manifest.json)
        if (ds_root / "snap-archive-dedup").is_dir():
            snap_dirs.append(ds_root / "snap-archive-dedup")
        for snap in snap_dirs:
            ld = snap / "logs"
            if ld.exists():
                cand_logs.extend(sorted(ld.glob("2026-10-2*.txt")))
                cand_logs.extend(sorted(ld.glob("2026-10-3*.txt")))
    for lf in cand_logs:
        if not lf.is_file():
            continue
        prev = best_by_name.get(lf.name)
        if prev is None or lf.stat().st_size > prev.stat().st_size:
            best_by_name[lf.name] = lf
    log_files = sorted(best_by_name.values())

    actions = _load_log_actions(log_files)
    if not actions:
        return {"source": "aligned_screenshots", "episodes": 0, "steps": 0, "by_task": {}}

    # Index actions by task for fast binary search
    import bisect

    by_task_actions: dict[str, tuple[list[float], list[dict]]] = {}
    tmp: dict[str, list[dict]] = {}
    for a in actions:
        tmp.setdefault(a["task"], []).append(a)
    for t, lst in tmp.items():
        lst.sort(key=lambda r: r["ts"])
        by_task_actions[t] = ([r["ts"] for r in lst], lst)

    # Group aligned frames into episodes separated by >120s gap
    aligned_by_task: dict[str, list[dict]] = {}
    used_action_ts: set[tuple[str, float]] = set()
    for idx_file in sorted(screenshots_root.glob("index*.jsonl")):
        for line in idx_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            task = rec.get("task")
            if not task or task not in by_task_actions:
                continue
            ts = _parse_iso(rec.get("capture_ts") or rec.get("event_ts") or "")
            if ts is None:
                continue
            rel = rec.get("file")
            if not rel:
                continue
            png_path = screenshots_root / rel
            if not png_path.is_file():
                continue

            ts_list, act_list = by_task_actions[task]
            pos = bisect.bisect_left(ts_list, ts)
            if pos >= len(act_list):
                continue
            act = act_list[pos]
            lead = act["ts"] - ts
            if 0.0 <= lead <= max_lead_s and (task, act["ts"]) not in used_action_ts:
                used_action_ts.add((task, act["ts"]))
                aligned_by_task.setdefault(task, []).append(
                    {
                        "ts": ts,
                        "action_ts": act["ts"],
                        "task": task,
                        "kind": act["kind"],
                        "x1": act["x1"],
                        "y1": act["y1"],
                        "x2": act["x2"],
                        "y2": act["y2"],
                        "control_name": act["name"],
                        "src_png": png_path,
                    }
                )

    total_eps = 0
    total_steps = 0
    by_task_counts: dict[str, int] = {}

    for task, rows in sorted(aligned_by_task.items()):
        rows.sort(key=lambda r: r["ts"])
        # Split into episodes whenever consecutive frames are >120s apart
        ep_chunks: list[list[dict]] = []
        cur: list[dict] = []
        for r in rows:
            if cur and (r["ts"] - cur[-1]["ts"]) > 120.0:
                ep_chunks.append(cur)
                cur = []
            cur.append(r)
        if cur:
            ep_chunks.append(cur)

        for ep_i, chunk in enumerate(ep_chunks):
            run_id = f"bootstrap_hist_{ep_i:03d}"
            ep_dir = out_root / task / run_id
            steps_file = ep_dir / "steps.jsonl"
            out_recs: list[dict] = []
            prev_ts = None
            for s_i, item in enumerate(chunk):
                frame_rel = f"frames/step_{s_i:04d}.jpg"
                try:
                    rgb = load_rgb_image(item["src_png"])
                except Exception:
                    continue
                if not save_frame_jpeg(rgb, ep_dir / frame_rel):
                    continue
                dt_s = 1.5 if prev_ts is None else max(0.1, min(120.0, item["ts"] - prev_ts))
                prev_ts = item["ts"]
                ix1, iy1 = clamp_pixel(item["x1"], item["y1"])
                ix2, iy2 = clamp_pixel(item["x2"], item["y2"])
                out_recs.append(
                    {
                        "step": s_i,
                        "ts": item["ts"],
                        "dt_s": round(dt_s, 3),
                        "task": task,
                        "config": "bootstrap_hist",
                        "run_id": run_id,
                        "kind": item["kind"],
                        "x1": ix1,
                        "y1": iy1,
                        "x2": ix2,
                        "y2": iy2,
                        "frame": frame_rel,
                        "changed": True,
                        "control_name": item["control_name"],
                        "source": "bootstrap_aligned_hist",
                        "dagger_correction": False,
                    }
                )
            if out_recs:
                ep_dir.mkdir(parents=True, exist_ok=True)
                steps_file.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in out_recs) + "\n",
                    encoding="utf-8",
                )
                (ep_dir / "episode.json").write_text(
                    json.dumps({"task": task, "run_id": run_id, "total_steps": len(out_recs), "source": "bootstrap_hist"}, indent=2),
                    encoding="utf-8",
                )
                total_eps += 1
                total_steps += len(out_recs)
                by_task_counts[task] = by_task_counts.get(task, 0) + len(out_recs)

    return {
        "source": "aligned_screenshots",
        "episodes": total_eps,
        "steps": total_steps,
        "by_task": by_task_counts,
    }


def main() -> None:
    r1 = bootstrap_vlm_grounding()
    r2 = bootstrap_aligned_screenshots()
    print(json.dumps({"vlm_grounding": r1, "aligned_screenshots": r2}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
