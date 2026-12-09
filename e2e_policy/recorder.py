"""Synchronous multimodal trajectory recorder for end-to-end policy training.

Hooks into Control (click/swipe/drag/press_escape), DraftDuel drag_to_field,
and LiveRunner (wait/done/DAgger fallback) without adding extra ADB calls.
Frames are saved as 640x360 JPEG (~18 KB each) alongside exact 1280x720 pixel
coordinates and visual post-action change verification.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import PRIORITY_TASKS, SCREEN_H, SCREEN_W, TRAJECTORY_ROOT, clamp_pixel

RECORD_W = 640
RECORD_H = 360
JPEG_QUALITY = 85


def should_record_task(task: str | None) -> bool:
    """Default: record ALL tasks for continuous E2E visual trajectory collection.

    Override via env `TOMOE_E2E_RECORD_TASKS`:
      * "none" or "0" -> disable recording
      * "priority"    -> only record DraftDuel, WantedQuests, KekkaiUtilize
      * "all" or "*"  -> record every task
      * comma list    -> record listed tasks (e.g. "DraftDuel,WantedQuests,RyouToppa")
    """
    if not task:
        return False
    raw = os.environ.get("TOMOE_E2E_RECORD_TASKS", "").strip()
    if not raw:
        return True
    low = raw.lower()
    if low in ("0", "false", "none", "off"):
        return False
    if low == "priority":
        return str(task) in PRIORITY_TASKS
    if low in ("1", "true", "all", "*"):
        return True
    allowed = {part.strip() for part in raw.split(",") if part.strip()}
    return str(task) in allowed


def _frame_thumb(rgb: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if rgb is None or not isinstance(rgb, np.ndarray) or rgb.ndim != 3:
        return None
    return cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def _thumbs_differ(
    t1: Optional[np.ndarray],
    t2: Optional[np.ndarray],
    mae_thresh: float = 2.5,
    block_mae_thresh: float = 6.0,
) -> Optional[bool]:
    """Detect both global page transitions and localized UI highlights (e.g. select_card)."""
    if t1 is None or t2 is None or t1.shape != t2.shape:
        return None
    diff = np.abs(t1 - t2)
    if float(np.mean(diff)) >= mae_thresh:
        return True
    # 4x4 spatial block check catches localized card selection borders / popups
    h, w = diff.shape[0], diff.shape[1]
    bh, bw = max(1, h // 4), max(1, w // 4)
    trimmed = diff[: bh * 4, : bw * 4]
    blocks = trimmed.reshape(4, bh, 4, bw, -1).mean(axis=(1, 3, 4))
    return float(np.max(blocks)) >= block_mae_thresh


def frames_changed(before: Optional[np.ndarray], after: Optional[np.ndarray], mae_thresh: float = 2.5) -> Optional[bool]:
    return _thumbs_differ(_frame_thumb(before), _frame_thumb(after), mae_thresh=mae_thresh)


def save_frame_jpeg(rgb: np.ndarray, path: Path) -> bool:
    try:
        if rgb.shape[1] != RECORD_W or rgb.shape[0] != RECORD_H:
            small = cv2.resize(rgb, (RECORD_W, RECORD_H), interpolation=cv2.INTER_AREA)
        else:
            small = rgb
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.tobytes())
        return True
    except Exception:
        return False


class TrajectoryRecorder:
    """Thread-safe per-episode multimodal step recorder."""

    def __init__(
        self,
        task: str,
        config: str = "",
        run_id: Optional[str] = None,
        root: Path = TRAJECTORY_ROOT,
    ):
        self.task = str(task)
        self.config = str(config or "")
        self.run_id = str(run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}")
        self.ep_dir = Path(root) / self.task / self.run_id
        self.frames_dir = self.ep_dir / "frames"
        self.steps_file = self.ep_dir / "steps.jsonl"
        self.meta_file = self.ep_dir / "episode.json"

        self._lock = threading.Lock()
        self._io_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="e2e_rec")
        self._pending_future: Optional[Future] = None
        self._bg_futures: list[Future] = []
        self._step_idx = 0
        self._started_ts = time.time()
        self._last_action_mono: Optional[float] = None
        self._pending_record: Optional[dict] = None
        self._pending_thumb: Optional[np.ndarray] = None
        self._dagger_flag = False
        self._current_source = "runtime"
        self._closed = False
        self._step_counts: dict[str, int] = {}
        self._last_written_changed: Optional[bool] = None
        self.shadow = None  # Optional[e2e_policy.shadow.ShadowEvaluator]
        self.on_external_action = None  # Optional callback(kind, x1, y1, x2, y2, changed) for DAgger sync

    def set_context(self, *, source: Optional[str] = None, dagger_correction: Optional[bool] = None) -> None:
        with self._lock:
            if source is not None:
                self._current_source = str(source)
            if dagger_correction is not None:
                self._dagger_flag = bool(dagger_correction)

    def _flush_pending_locked(self, after_rgb: Optional[np.ndarray], explicit_changed: Optional[bool] = None) -> None:
        if self._pending_record is None:
            return
        rec = self._pending_record
        fut = self._pending_future
        self._pending_record = None
        self._pending_future = None
        if fut is not None:
            try:
                ok_save, sres = fut.result(timeout=10.0)
            except Exception:
                ok_save, sres = True, None
            if not ok_save:
                self._pending_thumb = None
                return
            if sres:
                rec.update(sres)
        if explicit_changed is not None:
            rec["changed"] = bool(explicit_changed)
        elif after_rgb is not None and self._pending_thumb is not None:
            t_after = _frame_thumb(after_rgb)
            diff_flag = _thumbs_differ(self._pending_thumb, t_after)
            if diff_flag is not None:
                rec["changed"] = diff_flag
        self._write_record_locked(rec)
        self._pending_thumb = None

    def _write_record_locked(self, rec: dict) -> None:
        self.ep_dir.mkdir(parents=True, exist_ok=True)
        with self.steps_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        kind = str(rec.get("kind") or "unknown")
        self._step_counts[kind] = self._step_counts.get(kind, 0) + 1
        self._last_written_changed = rec.get("changed")

    def begin_action(
        self,
        kind: str,
        image_rgb: Optional[np.ndarray],
        *,
        x1: float = 0.0,
        y1: float = 0.0,
        x2: Optional[float] = None,
        y2: Optional[float] = None,
        control_name: str = "",
        source: Optional[str] = None,
        dagger_correction: Optional[bool] = None,
        immediate_changed: Optional[bool] = None,
    ) -> Optional[int]:
        """Record an action using the pre-action screenshot (zero extra capture)."""
        if self._closed or image_rgb is None or not isinstance(image_rgb, np.ndarray):
            return None
        with self._lock:
            # Resolve any previous pending step using the current pre-action frame
            if self._pending_record is not None:
                self._flush_pending_locked(image_rgb)

            now_mono = time.monotonic()
            dt_s = 1.0 if self._last_action_mono is None else max(0.05, min(120.0, now_mono - self._last_action_mono))
            self._last_action_mono = now_mono

            idx = self._step_idx
            self._step_idx += 1
            frame_rel = f"frames/step_{idx:04d}.jpg"
            frame_path = self.ep_dir / frame_rel

            ix1, iy1 = clamp_pixel(x1, y1, SCREEN_W, SCREEN_H)
            ix2, iy2 = clamp_pixel(x1 if x2 is None else x2, y1 if y2 is None else y2, SCREEN_W, SCREEN_H)

            use_dagger = self._dagger_flag if dagger_correction is None else bool(dagger_correction)
            rec = {
                "step": idx,
                "ts": time.time(),
                "dt_s": round(dt_s, 3),
                "task": self.task,
                "config": self.config,
                "run_id": self.run_id,
                "kind": str(kind),
                "x1": ix1,
                "y1": iy1,
                "x2": ix2,
                "y2": iy2,
                "frame": frame_rel,
                "changed": immediate_changed,
                "control_name": str(control_name or ""),
                "source": str(source or self._current_source),
                "dagger_correction": use_dagger,
            }
            # Consume one-shot dagger flag
            self._dagger_flag = False

            # Notify E2E runtime when OAS teacher executes a fallback action (keeps CfC prev_action synced)
            if self.on_external_action is not None and rec["source"] != "e2e_primary":
                try:
                    self.on_external_action(
                        str(kind), ix1, iy1, ix2, iy2, self._last_written_changed
                    )
                except Exception:
                    pass

            shadow_ref = self.shadow
            last_chg_snap = self._last_written_changed
            img_copy = image_rgb.copy()

            def _bg_save_and_shadow() -> tuple[bool, Optional[dict]]:
                ok_s = save_frame_jpeg(img_copy, frame_path)
                if not ok_s:
                    return False, None
                sres_out = None
                if shadow_ref is not None:
                    try:
                        sres_out = shadow_ref.evaluate(
                            img_copy,
                            kind=str(kind),
                            x1=ix1, y1=iy1, x2=ix2, y2=iy2,
                            dt_s=dt_s,
                            last_changed=last_chg_snap,
                        )
                    except Exception:
                        sres_out = None
                return True, sres_out

            if kind in ("wait", "done") or immediate_changed is not None:
                # 异步保存帧与影子评估并在后台顺序落盘，不阻塞点击/轮询关键路径
                def _bg_immediate():
                    ok_s, sres_out = _bg_save_and_shadow()
                    if not ok_s:
                        return
                    if sres_out:
                        rec.update(sres_out)
                    with self._lock:
                        self._write_record_locked(rec)

                self._bg_futures = [f for f in self._bg_futures if not f.done()]
                self._bg_futures.append(self._io_exec.submit(_bg_immediate))
            else:
                # 点击/滑动：JPEG 写盘与 CPU 影子推理藏进 after_click 自然等待期内并行完成
                self._pending_record = rec
                self._pending_thumb = _frame_thumb(image_rgb)
                self._pending_future = self._io_exec.submit(_bg_save_and_shadow)
            return idx

    def finish_action(
        self,
        after_rgb: Optional[np.ndarray] = None,
        *,
        changed: Optional[bool] = None,
    ) -> None:
        if self._closed:
            return
        with self._lock:
            if self._pending_record is not None:
                self._flush_pending_locked(after_rgb, explicit_changed=changed)

    def record_wait(self, image_rgb: Optional[np.ndarray], *, reason: str = "") -> None:
        self.begin_action("wait", image_rgb, control_name=reason, immediate_changed=True)

    def record_done(self, image_rgb: Optional[np.ndarray], *, reason: str = "") -> None:
        self.begin_action("done", image_rgb, control_name=reason, immediate_changed=True)

    def close(self, *, reason: str = "", completed: Optional[bool] = None, last_image: Optional[np.ndarray] = None) -> None:
        with self._lock:
            if self._closed:
                return
            self._flush_pending_locked(last_image)
            bg_list = list(self._bg_futures)
            self._bg_futures.clear()
        for f in bg_list:
            try:
                f.result(timeout=15.0)
            except Exception:
                pass
        try:
            self._io_exec.shutdown(wait=True)
        except Exception:
            pass
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._step_idx == 0:
                return
            meta = {
                "task": self.task,
                "config": self.config,
                "run_id": self.run_id,
                "started_ts": self._started_ts,
                "finished_ts": time.time(),
                "total_steps": sum(self._step_counts.values()),
                "step_counts": dict(self._step_counts),
                "reason": str(reason or ""),
                "completed": completed,
            }
            if self.shadow is not None:
                try:
                    meta["shadow"] = self.shadow.summary()
                except Exception:
                    pass
            self.ep_dir.mkdir(parents=True, exist_ok=True)
            self.meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
