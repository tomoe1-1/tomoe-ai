"""FastAPI routes integrating Tomoe AI's local ONNX OCR + OpenCV fusion into :22271.

Replaces OAS port 22268 (ZeroRPC) completely. Mounted directly onto ``server/app.py``:

    GET  /tomoe-ai/ocr/health          OCR + OpenCV engine health & metrics
    POST /tomoe-ai/ocr/single-line     Fast single-line OCR (TMAI raw ndarray / PNG / JSON base64)
    POST /tomoe-ai/ocr/detect          Full text detection + recognition (boxes + text + scores)
    POST /tomoe-ai/vision/match        OpenCV template matching (with brightness/saturation checks)
    POST /tomoe-ai/vision/recognize    Unified OpenCV + OCR joint screen recognition
"""
from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import HTTPException, Query, Request

from vision.cv_ocr_fusion import match_asset_cv, recognize_screen
from vision.ocr_bridge import RAW_MAGIC, decode_ndarray_wire
from vision.ocr_engine import get_ocr_engine


def _crop_roi(img: np.ndarray, roi: Optional[list[int] | tuple[int, int, int, int]]) -> np.ndarray:
    if not roi or len(roi) != 4:
        return img
    x, y, w, h = [int(v) for v in roi]
    ih, iw = img.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(iw, x + w), min(ih, y + h)
    if x2 <= x1 or y2 <= y1:
        return img
    return img[y1:y2, x1:x2]


def _decode_image_bytes(raw: bytes, *, default_color: str = "bgr") -> tuple[np.ndarray, str]:
    """Decode TMAI fast ndarray wire bytes OR encoded image bytes (PNG/JPEG/BMP)."""
    if not raw:
        raise ValueError("empty image payload")
    if len(raw) >= 4 and raw[:4] == RAW_MAGIC:
        return decode_ndarray_wire(raw)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("invalid image bytes (expected TMAI ndarray or PNG/JPEG)")
    return img, default_color if default_color in ("bgr", "rgb") else "bgr"


async def _extract_image_and_opts(
    request: Request,
    *,
    default_color: str = "bgr",
) -> tuple[np.ndarray, str, dict[str, Any]]:
    content_type = (request.headers.get("content-type") or "").lower()
    raw = await request.body()
    if not raw:
        raise HTTPException(400, "empty request body")

    if "application/json" in content_type or raw.lstrip()[:1] == b"{":
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(400, f"invalid json body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "json body must be an object")
        color = str(body.get("color") or default_color).lower()
        img_b64 = body.get("image_base64") or body.get("png_base64")
        img_path = body.get("image_path") or body.get("png_path")
        if img_b64:
            if "," in str(img_b64):
                img_b64 = str(img_b64).split(",", 1)[1]
            try:
                img_bytes = base64.b64decode(img_b64)
            except Exception as exc:
                raise HTTPException(400, f"invalid base64 image: {exc}") from exc
            img, dec_color = _decode_image_bytes(img_bytes, default_color=color)
        elif img_path:
            p = Path(str(img_path))
            if not p.is_file():
                raise HTTPException(404, f"image file not found: {p}")
            img, dec_color = _decode_image_bytes(p.read_bytes(), default_color="bgr")
        else:
            raise HTTPException(400, "json body requires image_base64 or image_path")
        roi = body.get("roi")
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            img = _crop_roi(img, roi)
        return img, dec_color, body

    try:
        img, dec_color = _decode_image_bytes(raw, default_color=default_color)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return img, dec_color, {}


def _ensure_bgr(img: np.ndarray, color: str) -> np.ndarray:
    if color.lower() == "rgb" and img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def attach_routes(app) -> None:
    """Mount Tomoe AI integrated OCR + OpenCV routes onto FastAPI ``app``."""

    @app.on_event("startup")
    def _bg_warmup_ocr():
        def _warm():
            try:
                get_ocr_engine().warmup()
            except Exception:
                pass
        threading.Thread(target=_warm, name="tomoe_ocr_warmup", daemon=True).start()

    @app.get("/tomoe-ai/ocr/health")
    def ocr_health():
        try:
            info = get_ocr_engine().get_info()
            return info
        except Exception as exc:
            return {
                "ok": False,
                "engine": "tomoe-local-onnx-cv",
                "uses_oas_22268": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    @app.post("/tomoe-ai/ocr/single-line")
    async def ocr_single_line(
        request: Request,
        color: str = Query(default="bgr"),
        enhance: bool = Query(default=True),
    ):
        t0 = time.perf_counter()
        img, dec_color, body = await _extract_image_and_opts(request, default_color=color)
        eff_enhance = bool(body.get("enhance", enhance))
        eff_color = str(body.get("color") or dec_color or color).lower()
        eng = get_ocr_engine()
        try:
            text, score = await asyncio.to_thread(
                eng.ocr_single_line,
                img,
                input_color=eff_color,
                enhance=eff_enhance,
            )
        except Exception as exc:
            raise HTTPException(500, f"ocr_single_line failed: {type(exc).__name__}: {exc}") from exc
        return {
            "ok": True,
            "text": text,
            "score": float(score),
            "engine": eng.engine_name,
            "ocr_version": eng.ocr_version,
            "opencv_version": cv2.__version__,
            "uses_oas_22268": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @app.post("/tomoe-ai/ocr/detect")
    async def ocr_detect(
        request: Request,
        drop_score: float = Query(default=0.5),
        unclip_ratio: Optional[float] = Query(default=None),
        box_thresh: Optional[float] = Query(default=None),
        vertical: bool = Query(default=False),
        color: str = Query(default="bgr"),
        enhance: bool = Query(default=True),
    ):
        t0 = time.perf_counter()
        img, dec_color, body = await _extract_image_and_opts(request, default_color=color)
        eff_drop = float(body.get("drop_score", drop_score))
        eff_unclip = body.get("unclip_ratio", unclip_ratio)
        eff_box = body.get("box_thresh", box_thresh)
        eff_vert = bool(body.get("vertical", vertical))
        eff_enhance = bool(body.get("enhance", enhance))
        eff_color = str(body.get("color") or dec_color or color).lower()
        eng = get_ocr_engine()
        try:
            items = await asyncio.to_thread(
                eng.detect_and_ocr,
                img,
                drop_score=eff_drop,
                unclip_ratio=float(eff_unclip) if eff_unclip is not None else None,
                box_thresh=float(eff_box) if eff_box is not None else None,
                vertical=eff_vert,
                input_color=eff_color,
                enhance=eff_enhance,
            )
        except Exception as exc:
            raise HTTPException(500, f"ocr_detect failed: {type(exc).__name__}: {exc}") from exc
        return {
            "ok": True,
            "items": items,
            "count": len(items),
            "engine": eng.engine_name,
            "ocr_version": eng.ocr_version,
            "opencv_version": cv2.__version__,
            "uses_oas_22268": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @app.post("/tomoe-ai/vision/match")
    async def vision_match(
        request: Request,
        asset: Optional[str] = Query(default=None),
        threshold: Optional[float] = Query(default=None),
        verify_edges: bool = Query(default=False),
        allow_full_fallback: bool = Query(default=True),
        color: str = Query(default="bgr"),
    ):
        t0 = time.perf_counter()
        img, dec_color, body = await _extract_image_and_opts(request, default_color=color)
        bgr = _ensure_bgr(img, dec_color)
        assets = body.get("assets")
        if not assets:
            single = body.get("asset") or asset
            if not single:
                raise HTTPException(400, "provide 'asset' query/field or 'assets' list")
            assets = [str(single)]
        eff_thr = body.get("threshold", threshold)
        eff_edges = bool(body.get("verify_edges", verify_edges))
        eff_fallback = bool(body.get("allow_full_fallback", allow_full_fallback))

        def _match_all() -> dict[str, Any]:
            out: dict[str, Any] = {}
            for aid in assets:
                out[str(aid)] = match_asset_cv(
                    bgr,
                    str(aid),
                    threshold=float(eff_thr) if eff_thr is not None else None,
                    verify_edges=eff_edges,
                    allow_full_fallback=eff_fallback,
                )
            return out

        matches = await asyncio.to_thread(_match_all)
        return {
            "ok": True,
            "matches": matches,
            "engine": "tomoe-opencv",
            "uses_oas_22268": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @app.post("/tomoe-ai/vision/recognize")
    async def vision_recognize(
        request: Request,
        run_ocr: bool = Query(default=True),
        drop_score: float = Query(default=0.5),
        color: str = Query(default="bgr"),
    ):
        raw = await request.body()
        if raw and raw.lstrip()[:1] == b"{":
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise HTTPException(400, f"invalid json body: {exc}") from exc
            if isinstance(body, dict) and body.get("profile") and not (
                body.get("image_base64") or body.get("png_base64") or body.get("image_path") or body.get("png_path")
            ):
                from .bot_permissions import capture_and_recognize
                return await asyncio.to_thread(capture_and_recognize, str(body["profile"]))

        img, dec_color, body = await _extract_image_and_opts(request, default_color=color)
        bgr = _ensure_bgr(img, dec_color)
        eff_run_ocr = bool(body.get("run_ocr", run_ocr))
        eff_drop = float(body.get("drop_score", drop_score))
        ocr_roi = body.get("ocr_roi")
        return await asyncio.to_thread(
            recognize_screen,
            bgr,
            run_ocr=eff_run_ocr,
            ocr_roi=ocr_roi if isinstance(ocr_roi, (list, tuple)) and len(ocr_roi) == 4 else None,
            ocr_drop_score=eff_drop,
        )
