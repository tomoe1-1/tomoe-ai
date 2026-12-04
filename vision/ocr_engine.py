"""Self-contained Tomoe AI OCR engine (ONNX Runtime PP-OCRv6_medium + OpenCV preprocessing).

Zero dependency on OAS port 22268, ZeroRPC, PaddleOCR, or external services.
Runs identically on Python 3.10 / 3.12 / 3.13 using only:
    cv2, numpy, onnxruntime (+ optional pyclipper & shapely with OpenCV fallback).

Default bundled weights live in ``F:\\tomoe-ai\\models\\ocr\\ppocr_v6\\``
(PP-OCRv6_medium det/rec ONNX, 18,708-char dictionary), with automatic fallback
to bundled PP-OCRv4 ONNX in ``F:\\tomoe-ai\\models\\ocr\\`` if V6 is absent or
``TOMOE_OCR_VERSION=v4`` is explicitly requested.
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

try:
    import pyclipper  # type: ignore
except Exception:  # pragma: no cover - optional fallback handled below
    pyclipper = None

try:
    from shapely.geometry import Polygon as _ShapelyPolygon  # type: ignore
except Exception:  # pragma: no cover - optional fallback handled below
    _ShapelyPolygon = None


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = WORKSPACE / "models" / "ocr"
FALLBACK_MODEL_DIR = (
    WORKSPACE / ".playvenv" / "Lib" / "site-packages" / "rapidocr_onnxruntime" / "models"
)

DET_FILENAME = "ch_PP-OCRv4_det_infer.onnx"
REC_FILENAME = "ch_PP-OCRv4_rec_infer.onnx"
CLS_FILENAME = "ch_ppocr_mobile_v2.0_cls_infer.onnx"

V6_SUBDIR = "ppocr_v6"
V6_DET_DIR = "PP-OCRv6_medium_det_onnx"
V6_REC_DIR = "PP-OCRv6_medium_rec_onnx"
V6_ONNX_NAME = "inference.onnx"
V6_DICT_NAME = "character_dict.txt"
V6_YAML_NAME = "inference.yml"


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    """Resolve the directory holding Tomoe's bundled ONNX OCR models."""
    candidates: list[Path] = []
    if model_dir is not None:
        candidates.append(Path(model_dir))
    env_dir = os.environ.get("TOMOE_OCR_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(DEFAULT_MODEL_DIR)
    candidates.append(FALLBACK_MODEL_DIR)

    for cand in candidates:
        if (cand / V6_SUBDIR / V6_DET_DIR / V6_ONNX_NAME).is_file() and (
            cand / V6_SUBDIR / V6_REC_DIR / V6_ONNX_NAME
        ).is_file():
            return cand
        if (cand / DET_FILENAME).is_file() and (cand / REC_FILENAME).is_file():
            return cand
    raise FileNotFoundError(
        f"Tomoe OCR ONNX models (PP-OCRv6 or PP-OCRv4) not found in: "
        + ", ".join(str(c) for c in candidates)
    )


def resolve_model_spec(
    model_dir: Path,
    version: Optional[str] = None,
) -> dict[str, Any]:
    """Resolve active OCR model version ('v6' default, 'v4' fallback) and file paths."""
    req = (version or os.environ.get("TOMOE_OCR_VERSION") or "v6").strip().lower()
    v6_det = model_dir / V6_SUBDIR / V6_DET_DIR / V6_ONNX_NAME
    v6_rec = model_dir / V6_SUBDIR / V6_REC_DIR / V6_ONNX_NAME
    v6_dict = model_dir / V6_SUBDIR / V6_REC_DIR / V6_DICT_NAME
    v6_yml = model_dir / V6_SUBDIR / V6_REC_DIR / V6_YAML_NAME

    if req != "v4" and v6_det.is_file() and v6_rec.is_file():
        return {
            "version": "PP-OCRv6_medium",
            "short_version": "v6",
            "engine_name": "tomoe-local-ppocrv6-onnx-cv",
            "det_path": v6_det,
            "rec_path": v6_rec,
            "dict_path": v6_dict if v6_dict.is_file() else None,
            "rec_yml_path": v6_yml if v6_yml.is_file() else None,
            "det_mean": (0.485, 0.456, 0.406),
            "det_std": (0.229, 0.224, 0.225),
            "det_thresh": 0.2,
            "det_box_thresh": 0.45,
            "det_unclip_ratio": 1.4,
            "det_use_dilation": False,
            "det_max_candidates": 3000,
        }

    v4_det = model_dir / DET_FILENAME
    v4_rec = model_dir / REC_FILENAME
    if v4_det.is_file() and v4_rec.is_file():
        return {
            "version": "PP-OCRv4",
            "short_version": "v4",
            "engine_name": "tomoe-local-ppocrv4-onnx-cv",
            "det_path": v4_det,
            "rec_path": v4_rec,
            "dict_path": None,
            "rec_yml_path": None,
            "det_mean": (0.5, 0.5, 0.5),
            "det_std": (0.5, 0.5, 0.5),
            "det_thresh": 0.3,
            "det_box_thresh": 0.5,
            "det_unclip_ratio": 1.6,
            "det_use_dilation": True,
            "det_max_candidates": 1000,
        }

    raise FileNotFoundError(f"No valid PP-OCRv6 or PP-OCRv4 ONNX models found in {model_dir}")


def _create_ort_session(model_path: Path, threads: int) -> Any:
    """Create a tuned CPU ONNX Runtime session (arena enabled, bounded threads)."""
    import onnxruntime as ort

    sess_opt = ort.SessionOptions()
    sess_opt.log_severity_level = 3
    sess_opt.enable_cpu_mem_arena = True
    sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opt.intra_op_num_threads = max(1, int(threads))
    sess_opt.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=sess_opt,
        providers=[("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})],
    )


def _ensure_bgr_uint8(image: np.ndarray, input_color: str = "bgr") -> np.ndarray:
    """Normalize input ndarray to contiguous HxWx3 uint8 BGR."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty numpy.ndarray")
    arr = image
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        code = cv2.COLOR_RGBA2BGR if input_color.lower() == "rgb" else cv2.COLOR_BGRA2BGR
        arr = cv2.cvtColor(arr, code)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        if input_color.lower() == "rgb":
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"unsupported image shape: {arr.shape}")
    return np.ascontiguousarray(arr)


def _is_uniform_or_empty(image: np.ndarray) -> bool:
    if image is None or image.size == 0 or image.shape[0] < 2 or image.shape[1] < 2:
        return True
    return bool(int(image.max()) - int(image.min()) < 2)


def _order_points_clockwise(pts: np.ndarray) -> np.ndarray:
    x_sorted = pts[np.argsort(pts[:, 0]), :]
    left_most = x_sorted[:2, :]
    right_most = x_sorted[2:, :]
    left_most = left_most[np.argsort(left_most[:, 1]), :]
    tl, bl = left_most
    right_most = right_most[np.argsort(right_most[:, 1]), :]
    tr, br = right_most
    return np.array([tl, tr, br, bl], dtype=np.float32)


def sorted_boxes(dt_boxes: list[np.ndarray] | np.ndarray) -> list[np.ndarray]:
    """Sort text boxes top-to-bottom, left-to-right (matches OAS ppocr.sorted_boxes)."""
    boxes = [np.asarray(b, dtype=np.float32) for b in dt_boxes]
    if len(boxes) <= 1:
        return boxes
    boxes.sort(key=lambda x: (float(x[0][1]), float(x[0][0])))
    for i in range(len(boxes) - 1):
        for j in range(i, -1, -1):
            if abs(boxes[j + 1][0][1] - boxes[j][0][1]) < 10.0 and boxes[j + 1][0][0] < boxes[j][0][0]:
                boxes[j], boxes[j + 1] = boxes[j + 1], boxes[j]
            else:
                break
    return boxes


def _get_rotate_crop_image(
    img: np.ndarray,
    points: np.ndarray,
    *,
    vertical_ratio: float = 1.5,
) -> Optional[np.ndarray]:
    pts = np.asarray(points, dtype=np.float32)
    crop_w = int(
        max(
            float(np.linalg.norm(pts[0] - pts[1])),
            float(np.linalg.norm(pts[2] - pts[3])),
        )
    )
    crop_h = int(
        max(
            float(np.linalg.norm(pts[0] - pts[3])),
            float(np.linalg.norm(pts[1] - pts[2])),
        )
    )
    if crop_w < 2 or crop_h < 2:
        return None
    pts_std = np.array(
        [[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]], dtype=np.float32
    )
    mat = cv2.getPerspectiveTransform(pts, pts_std)
    dst = cv2.warpPerspective(
        img,
        mat,
        (crop_w, crop_h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    dh, dw = dst.shape[:2]
    if dw > 0 and (dh / float(dw)) >= vertical_ratio:
        dst = np.ascontiguousarray(np.rot90(dst))
    return dst


def enhance_for_ocr_clahe(bgr: np.ndarray) -> np.ndarray:
    """OpenCV LAB-CLAHE + mild unsharp mask to boost low-contrast game UI text."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_enh = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(merged, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(merged, 1.35, blur, -0.35, 0)
    return sharp


def enhance_for_ocr_binary(bgr: np.ndarray) -> np.ndarray:
    """OpenCV upscale + Otsu binarization + border padding for tiny HUD digits/labels."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h < 44:
        scale = min(3.0, max(1.5, 48.0 / max(1, h)))
        gray = cv2.resize(
            gray,
            (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Prefer dark text on bright background for CRNN stability.
    border_pixels = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if float(border_pixels.mean()) < 127.0:
        binary = cv2.bitwise_not(binary)
    padded = cv2.copyMakeBorder(binary, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


class _ResultCache:
    """Thread-safe short-TTL LRU cache avoiding duplicate OCR on identical frames."""

    def __init__(self, ttl_seconds: float = 2.0, max_items: int = 128) -> None:
        self.ttl_seconds = max(0.05, float(ttl_seconds))
        self.max_items = max(1, int(max_items))
        self._items: OrderedDict[tuple[Any, ...], tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def digest(arr: np.ndarray) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(f"{arr.shape}:{arr.dtype}".encode("ascii"))
        h.update(memoryview(np.ascontiguousarray(arr)))
        return h.digest()

    def get(self, key: tuple[Any, ...]) -> tuple[bool, Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                self.misses += 1
                return False, None
            ts, val = entry
            if now - ts > self.ttl_seconds:
                self._items.pop(key, None)
                self.misses += 1
                return False, None
            self._items.move_to_end(key)
            self.hits += 1
            return True, val

    def put(self, key: tuple[Any, ...], value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            self._items[key] = (now, value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class _DBDetector:
    """PP-OCRv6 / PP-OCRv4 DBNet text detector over ONNX Runtime."""

    def __init__(
        self,
        model_path: Path,
        *,
        threads: int = 4,
        limit_side_len: int = 736,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        thresh: float = 0.2,
        box_thresh: float = 0.45,
        unclip_ratio: float = 1.4,
        use_dilation: bool = False,
        max_candidates: int = 3000,
    ) -> None:
        self.model_path = model_path
        self.session = _create_ort_session(model_path, threads=threads)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.limit_side_len = int(limit_side_len)
        self.mean = np.array(mean, dtype=np.float32).reshape((1, 1, 3))
        self.std = np.array(std, dtype=np.float32).reshape((1, 1, 3))
        self.thresh = float(thresh)
        self.box_thresh = float(box_thresh)
        self.unclip_ratio = float(unclip_ratio)
        self.use_dilation = bool(use_dilation)
        self.max_candidates = int(max_candidates)
        self._dilation_kernel = np.array([[1, 1], [1, 1]], dtype=np.uint8) if self.use_dilation else None

    def _preprocess(self, bgr: np.ndarray, limit_side_len: int) -> tuple[np.ndarray, int, int, int, int]:
        h, w = bgr.shape[:2]
        pad_top = 0
        pad_bottom = 0
        pad_left = 0
        pad_right = 0

        # Protect narrow/short strips from collapsing during /32 resize
        if h < 32 or (h > 0 and w / float(h) > 8.0):
            target_h = max(32, int(round(w / 8.0)))
            if target_h > h:
                pad_v = max(4, (target_h - h) // 2)
                pad_top = pad_v
                pad_bottom = pad_v
        if w < 32:
            pad_h = max(4, (32 - w) // 2)
            pad_left = pad_h
            pad_right = pad_h

        work = bgr
        if pad_top or pad_bottom or pad_left or pad_right:
            work = cv2.copyMakeBorder(
                bgr, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
            )

        wh, ww = work.shape[:2]
        max_side = max(wh, ww)
        ratio = float(limit_side_len) / max_side if max_side > limit_side_len else 1.0
        resize_h = max(32, int(round((wh * ratio) / 32.0) * 32))
        resize_w = max(32, int(round((ww * ratio) / 32.0) * 32))
        resized = cv2.resize(work, (resize_w, resize_h), interpolation=cv2.INTER_LINEAR)
        tensor = (resized.astype(np.float32) * (1.0 / 255.0) - self.mean) / self.std
        tensor = np.expand_dims(tensor.transpose((2, 0, 1)), axis=0)
        return np.ascontiguousarray(tensor), wh, ww, pad_top, pad_left

    @staticmethod
    def _get_mini_boxes(contour: np.ndarray) -> tuple[np.ndarray, float]:
        bounding_box = cv2.minAreaRect(contour)
        points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])
        if points[1][1] > points[0][1]:
            i1, i4 = 0, 1
        else:
            i1, i4 = 1, 0
        if points[3][1] > points[2][1]:
            i2, i3 = 2, 3
        else:
            i2, i3 = 3, 2
        box = np.array([points[i1], points[i2], points[i3], points[i4]], dtype=np.float32)
        return box, float(min(bounding_box[1]))

    @staticmethod
    def _box_score_fast(pred_map: np.ndarray, box: np.ndarray) -> float:
        h, w = pred_map.shape[:2]
        b = box.copy()
        xmin = int(np.clip(np.floor(b[:, 0].min()), 0, w - 1))
        xmax = int(np.clip(np.ceil(b[:, 0].max()), 0, w - 1))
        ymin = int(np.clip(np.floor(b[:, 1].min()), 0, h - 1))
        ymax = int(np.clip(np.ceil(b[:, 1].max()), 0, h - 1))
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        b[:, 0] -= xmin
        b[:, 1] -= ymin
        cv2.fillPoly(mask, b.reshape(1, -1, 2).astype(np.int32), 1)
        return float(cv2.mean(pred_map[ymin : ymax + 1, xmin : xmax + 1], mask)[0])

    @staticmethod
    def _unclip(box: np.ndarray, unclip_ratio: float) -> Optional[np.ndarray]:
        if pyclipper is not None and _ShapelyPolygon is not None:
            poly = _ShapelyPolygon(box)
            if poly.length <= 1e-6 or poly.area <= 1e-6:
                return None
            distance = float(poly.area) * float(unclip_ratio) / float(poly.length)
            offset = pyclipper.PyclipperOffset()
            offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            executed = offset.Execute(distance)
            if not executed:
                return None
            return np.array(executed[0], dtype=np.float32).reshape((-1, 1, 2))
        # Pure-OpenCV fallback if pyclipper/shapely unavailable
        center = box.mean(axis=0, keepdims=True)
        area = float(cv2.contourArea(box.astype(np.float32)))
        peri = float(cv2.arcLength(box.astype(np.float32), True))
        if peri <= 1e-6:
            return None
        dist = area * float(unclip_ratio) / peri
        vecs = box - center
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-6)
        expanded = box + (vecs / norms) * dist
        return expanded.astype(np.float32).reshape((-1, 1, 2))

    def detect(
        self,
        bgr: np.ndarray,
        *,
        box_thresh: Optional[float] = None,
        unclip_ratio: Optional[float] = None,
        limit_side_len: Optional[int] = None,
    ) -> list[np.ndarray]:
        orig_h, orig_w = bgr.shape[:2]
        eff_limit = int(limit_side_len or self.limit_side_len)
        eff_box_thresh = self.box_thresh if box_thresh is None else float(box_thresh)
        eff_unclip = self.unclip_ratio if unclip_ratio is None else float(unclip_ratio)

        tensor, work_h, work_w, pad_top, pad_left = self._preprocess(bgr, eff_limit)
        pred = self.session.run(self.output_names, {self.input_name: tensor})[0]
        pred_map = pred[0, 0, :, :]
        bitmap = (pred_map > self.thresh).astype(np.uint8)
        if self._dilation_kernel is not None:
            bitmap = cv2.dilate(bitmap, self._dilation_kernel)

        bm_h, bm_w = bitmap.shape[:2]
        outs = cv2.findContours((bitmap * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = outs[1] if len(outs) == 3 else outs[0]

        boxes: list[np.ndarray] = []
        for contour in contours[: self.max_candidates]:
            pts, sside = self._get_mini_boxes(contour)
            if sside < 3.0:
                continue
            score = self._box_score_fast(pred_map, pts.reshape(-1, 2))
            if score < eff_box_thresh:
                continue
            expanded = self._unclip(pts, eff_unclip)
            if expanded is None:
                continue
            box, sside2 = self._get_mini_boxes(expanded)
            if sside2 < 5.0:
                continue
            box[:, 0] = np.clip(np.round(box[:, 0] / float(bm_w) * work_w) - pad_left, 0, orig_w - 1)
            box[:, 1] = np.clip(np.round(box[:, 1] / float(bm_h) * work_h) - pad_top, 0, orig_h - 1)
            ordered = _order_points_clockwise(box)
            rw = float(np.linalg.norm(ordered[0] - ordered[1]))
            rh = float(np.linalg.norm(ordered[0] - ordered[3]))
            if rw <= 3.0 or rh <= 3.0:
                continue
            boxes.append(ordered)

        return sorted_boxes(boxes)


class _CRNNRecognizer:
    """PP-OCRv6 / PP-OCRv4 CRNN text recognizer over ONNX Runtime."""

    def __init__(
        self,
        model_path: Path,
        *,
        threads: int = 4,
        batch_size: int = 6,
        dict_path: Optional[Path] = None,
        rec_yml_path: Optional[Path] = None,
    ) -> None:
        self.model_path = model_path
        self.session = _create_ort_session(model_path, threads=threads)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.img_shape = (3, 48, 320)
        self.batch_size = max(1, int(batch_size))

        chars: list[str] = []
        if dict_path is not None and dict_path.is_file():
            chars = dict_path.read_text(encoding="utf-8").splitlines()
        elif rec_yml_path is not None and rec_yml_path.is_file():
            import yaml
            yml = yaml.safe_load(rec_yml_path.read_text(encoding="utf-8"))
            chars = [str(c) for c in ((yml or {}).get("PostProcess") or {}).get("character_dict") or []]
        else:
            meta = self.session.get_modelmeta().custom_metadata_map
            raw_chars = meta.get("character", "")
            if raw_chars:
                chars = raw_chars.splitlines()
        if not chars:
            raise RuntimeError(f"ONNX rec model missing character dictionary: {model_path}")
        chars.append(" ")
        chars.insert(0, "blank")
        self.characters = chars

    def _resize_norm(self, img: np.ndarray, max_wh_ratio: float) -> np.ndarray:
        img_c, img_h, _ = self.img_shape
        img_w = max(1, int(img_h * max_wh_ratio))
        h, w = img.shape[:2]
        ratio = w / float(max(1, h))
        resized_w = min(img_w, max(1, int(math.ceil(img_h * ratio))))
        resized = cv2.resize(img, (resized_w, img_h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32).transpose((2, 0, 1)) / 255.0
        arr = (arr - 0.5) * 2.0
        padded = np.zeros((img_c, img_h, img_w), dtype=np.float32)
        padded[:, :, :resized_w] = arr
        return padded

    def _decode(self, preds: np.ndarray) -> list[tuple[str, float]]:
        preds_idx = preds.argmax(axis=2)
        preds_prob = preds.max(axis=2)
        out: list[tuple[str, float]] = []
        n_chars = len(self.characters)
        for b in range(len(preds_idx)):
            idxs = preds_idx[b]
            probs = preds_prob[b]
            sel = np.ones(len(idxs), dtype=bool)
            sel[1:] = idxs[1:] != idxs[:-1]
            sel &= idxs != 0
            valid_idx = idxs[sel]
            valid_prob = probs[sel]
            if len(valid_idx) == 0:
                out.append(("", 0.0))
                continue
            text = "".join(
                self.characters[int(i)] for i in valid_idx if 0 <= int(i) < n_chars
            )
            conf = float(np.mean(valid_prob))
            if not math.isfinite(conf):
                conf = 0.0
            out.append((text.strip(), max(0.0, min(1.0, conf))))
        return out

    def recognize_batch(self, images: list[np.ndarray]) -> list[tuple[str, float]]:
        if not images:
            return []
        widths = [img.shape[1] / float(max(1, img.shape[0])) for img in images]
        order = np.argsort(np.array(widths))
        results: list[tuple[str, float]] = [("", 0.0)] * len(images)
        _, img_h, img_w = self.img_shape

        for beg in range(0, len(images), self.batch_size):
            end = min(len(images), beg + self.batch_size)
            max_wh = img_w / float(img_h)
            for idx in range(beg, end):
                im = images[int(order[idx])]
                max_wh = max(max_wh, im.shape[1] / float(max(1, im.shape[0])))
            batch = np.stack(
                [self._resize_norm(images[int(order[idx])], max_wh) for idx in range(beg, end)],
                axis=0,
            ).astype(np.float32)
            preds = self.session.run(self.output_names, {self.input_name: batch})[0]
            decoded = self._decode(preds)
            for offset, pair in enumerate(decoded):
                results[int(order[beg + offset])] = pair
        return results


class TomoeOcrEngine:
    """Tomoe AI integrated local OCR + OpenCV preprocessing engine.

    Thread-safe singleton-friendly service used by:
    - ``server/ocr_vision_service.py`` (HTTP endpoints on :22271)
    - ``vision/cv_ocr_fusion.py`` (OpenCV + OCR joint recognition)
    - ``vision/ocr_bridge.py`` (in-process fallback & OAS RuleOcr replacement)
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        version: Optional[str] = None,
        threads: Optional[int] = None,
        det_limit_side_len: int = 736,
        cache_ttl_seconds: float = 2.0,
        cache_max_items: int = 128,
        max_concurrency: int = 2,
    ) -> None:
        self.model_dir = resolve_model_dir(model_dir)
        self.model_spec = resolve_model_spec(self.model_dir, version=version)
        self.ocr_version = str(self.model_spec["version"])
        self.engine_name = str(self.model_spec["engine_name"])
        env_threads = os.environ.get("TOMOE_OCR_THREADS", "").strip()
        if threads is None:
            threads = int(env_threads) if env_threads.isdigit() else min(4, max(2, (os.cpu_count() or 4) // 4))
        self.threads = max(1, min(8, int(threads)))
        self.det_limit_side_len = int(det_limit_side_len)
        self._init_lock = threading.RLock()
        self._sem = threading.Semaphore(max(1, int(max_concurrency)))
        self._detector: Optional[_DBDetector] = None
        self._recognizer: Optional[_CRNNRecognizer] = None
        self._cache = _ResultCache(ttl_seconds=cache_ttl_seconds, max_items=cache_max_items)
        self._stats_lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "requests_total": 0,
            "requests_succeeded": 0,
            "requests_failed": 0,
            "single_line_calls": 0,
            "detect_and_ocr_calls": 0,
            "cv_enhance_rescues": 0,
            "last_elapsed_ms": None,
            "avg_elapsed_ms": 0.0,
            "warmed_up": False,
            "loaded_at": None,
        }

    def _ensure_loaded(self) -> tuple[_DBDetector, _CRNNRecognizer]:
        if self._detector is not None and self._recognizer is not None:
            return self._detector, self._recognizer
        with self._init_lock:
            spec = self.model_spec
            if self._detector is None:
                self._detector = _DBDetector(
                    spec["det_path"],
                    threads=self.threads,
                    limit_side_len=self.det_limit_side_len,
                    mean=spec["det_mean"],
                    std=spec["det_std"],
                    thresh=spec["det_thresh"],
                    box_thresh=spec["det_box_thresh"],
                    unclip_ratio=spec["det_unclip_ratio"],
                    use_dilation=spec["det_use_dilation"],
                    max_candidates=spec["det_max_candidates"],
                )
            if self._recognizer is None:
                self._recognizer = _CRNNRecognizer(
                    spec["rec_path"],
                    threads=self.threads,
                    dict_path=spec.get("dict_path"),
                    rec_yml_path=spec.get("rec_yml_path"),
                )
            with self._stats_lock:
                if self._stats["loaded_at"] is None:
                    self._stats["loaded_at"] = time.time()
            return self._detector, self._recognizer

    def ping(self) -> bool:
        return True

    def warmup(self) -> bool:
        det, rec = self._ensure_loaded()
        dummy = np.full((64, 160, 3), 240, dtype=np.uint8)
        cv2.putText(dummy, "123", (20, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
        with self._sem:
            det.detect(dummy)
            rec.recognize_batch([dummy])
        with self._stats_lock:
            self._stats["warmed_up"] = True
        return True

    def _record_stats(self, *, kind: str, elapsed_ms: float, ok: bool, enhanced: bool = False) -> None:
        with self._stats_lock:
            self._stats["requests_total"] += 1
            if ok:
                self._stats["requests_succeeded"] += 1
            else:
                self._stats["requests_failed"] += 1
            self._stats[kind] = int(self._stats.get(kind, 0)) + 1
            if enhanced:
                self._stats["cv_enhance_rescues"] += 1
            self._stats["last_elapsed_ms"] = round(elapsed_ms, 2)
            n = self._stats["requests_succeeded"]
            if ok and n > 0:
                prev = float(self._stats["avg_elapsed_ms"] or 0.0)
                self._stats["avg_elapsed_ms"] = round(prev + (elapsed_ms - prev) / n, 2)

    def get_info(self) -> dict[str, Any]:
        with self._stats_lock:
            st = dict(self._stats)
        return {
            "ok": True,
            "engine": self.engine_name,
            "ocr_version": self.ocr_version,
            "opencv_version": cv2.__version__,
            "uses_oas_22268": False,
            "model_dir": str(self.model_dir),
            "det_model": str(self.model_spec["det_path"]),
            "rec_model": str(self.model_spec["rec_path"]),
            "dict_size": len(self._recognizer.characters) if self._recognizer is not None else None,
            "loaded": self._detector is not None and self._recognizer is not None,
            "threads": self.threads,
            "det_limit_side_len": self.det_limit_side_len,
            "cache": {"hits": self._cache.hits, "misses": self._cache.misses},
            "stats": st,
        }

    def ocr_single_line(
        self,
        image: np.ndarray,
        *,
        input_color: str = "bgr",
        enhance: bool = True,
        use_cache: bool = True,
    ) -> tuple[str, float]:
        """Recognize text from a single-line or small ROI crop.

        Returns ``(text, score)``. Uses direct CRNN first for strip-shaped crops,
        falls back to detection + left-to-right join (matching OAS behavior), and
        applies OpenCV CLAHE/Otsu contrast rescue when raw confidence is low.
        """
        t0 = time.perf_counter()
        try:
            bgr = _ensure_bgr_uint8(image, input_color=input_color)
            if _is_uniform_or_empty(bgr):
                self._record_stats(kind="single_line_calls", elapsed_ms=0.0, ok=True)
                return "", 0.0

            cache_key = None
            if use_cache:
                cache_key = ("single", _ResultCache.digest(bgr), bool(enhance))
                hit, cached = self._cache.get(cache_key)
                if hit:
                    return cached

            det, rec = self._ensure_loaded()
            h, w = bgr.shape[:2]
            best_text, best_score = "", 0.0
            rescued = False

            with self._sem:
                # Fast path: single horizontal strip -> direct CRNN (~10-20ms)
                aspect = w / float(max(1, h))
                if h <= 96 and aspect >= 1.1:
                    t_raw, s_raw = rec.recognize_batch([bgr])[0]
                    if t_raw and s_raw > best_score:
                        best_text, best_score = t_raw, s_raw
                elif h / float(max(1, w)) >= 1.5:
                    # Vertical single line -> try rotated + upright
                    rot = np.ascontiguousarray(np.rot90(bgr))
                    pair_list = rec.recognize_batch([rot, bgr])
                    for t_cand, s_cand in pair_list:
                        if t_cand and s_cand > best_score:
                            best_text, best_score = t_cand, s_cand

                # If fast path wasn't confident or crop may hold multiple fragments, run DBNet det
                if not best_text or best_score < 0.78 or h > 96:
                    boxes = det.detect(bgr, limit_side_len=max(640, min(self.det_limit_side_len, max(h, w))))
                    if boxes:
                        crops = []
                        kept_boxes = []
                        for box in boxes:
                            crop = _get_rotate_crop_image(bgr, box)
                            if crop is not None:
                                crops.append(crop)
                                kept_boxes.append(box)
                        if crops:
                            rec_out = rec.recognize_batch(crops)
                            # Left-to-right join (compatible with OAS ppocr.ocr_single_line)
                            combined = sorted(
                                zip(kept_boxes, rec_out),
                                key=lambda item: float(item[0][0][0]),
                            )
                            texts = [t for _, (t, s) in combined if t and s >= 0.3]
                            scores = [s for _, (t, s) in combined if t and s >= 0.3]
                            if texts:
                                joined = "".join(texts)
                                avg_s = sum(scores) / len(scores)
                                if avg_s > best_score or (not best_text and joined):
                                    best_text, best_score = joined, avg_s
                    elif not best_text:
                        # Direct rec fallback if det found nothing
                        t_raw, s_raw = rec.recognize_batch([bgr])[0]
                        if t_raw and s_raw > best_score:
                            best_text, best_score = t_raw, s_raw

                # OpenCV enhancement rescue when raw reading is empty or low-confidence
                if enhance and (not best_text or best_score < 0.72):
                    variants = [enhance_for_ocr_clahe(bgr)]
                    if h <= 140 and w <= 640:
                        variants.append(enhance_for_ocr_binary(bgr))
                    cand_res = rec.recognize_batch(variants)
                    for t_enh, s_enh in cand_res:
                        if t_enh and s_enh > best_score + 0.03:
                            best_text, best_score = t_enh, s_enh
                            rescued = True

            res = (best_text, float(best_score))
            if cache_key is not None:
                self._cache.put(cache_key, res)
            self._record_stats(
                kind="single_line_calls",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ok=True,
                enhanced=rescued,
            )
            return res
        except Exception:
            self._record_stats(
                kind="single_line_calls",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ok=False,
            )
            raise

    def detect_and_ocr(
        self,
        image: np.ndarray,
        *,
        drop_score: float = 0.5,
        unclip_ratio: Optional[float] = None,
        box_thresh: Optional[float] = None,
        vertical: bool = False,
        input_color: str = "bgr",
        enhance: bool = True,
        limit_side_len: Optional[int] = None,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Detect all text boxes and recognize each box.

        Returns a list of dicts:
            {"box": [[x0,y0],[x1,y1],[x2,y2],[x3,y3]],
             "ocr_text": str, "score": float,
             "center": [cx, cy], "rect": [x, y, w, h]}
        """
        t0 = time.perf_counter()
        try:
            bgr = _ensure_bgr_uint8(image, input_color=input_color)
            if _is_uniform_or_empty(bgr):
                self._record_stats(kind="detect_and_ocr_calls", elapsed_ms=0.0, ok=True)
                return []

            cache_key = None
            if use_cache:
                cache_key = (
                    "detect",
                    _ResultCache.digest(bgr),
                    round(float(drop_score), 4),
                    unclip_ratio,
                    box_thresh,
                    bool(vertical),
                    bool(enhance),
                    limit_side_len,
                )
                hit, cached = self._cache.get(cache_key)
                if hit:
                    return cached

            det, rec = self._ensure_loaded()
            h, w = bgr.shape[:2]
            rescued = False
            items: list[dict[str, Any]] = []

            with self._sem:
                boxes = det.detect(
                    bgr,
                    box_thresh=box_thresh,
                    unclip_ratio=unclip_ratio,
                    limit_side_len=limit_side_len,
                )
                work_img = bgr
                # OpenCV CLAHE rescue if detector found nothing on a non-uniform ROI
                if not boxes and enhance and max(h, w) <= 640:
                    enh = enhance_for_ocr_clahe(bgr)
                    boxes = det.detect(
                        enh,
                        box_thresh=min(0.4, box_thresh) if box_thresh is not None else 0.4,
                        unclip_ratio=unclip_ratio,
                        limit_side_len=limit_side_len,
                    )
                    if boxes:
                        work_img = enh
                        rescued = True

                if boxes:
                    crops: list[np.ndarray] = []
                    valid_boxes: list[np.ndarray] = []
                    v_ratio = 1.15 if vertical else 1.5
                    for box in boxes:
                        crop = _get_rotate_crop_image(work_img, box, vertical_ratio=v_ratio)
                        if crop is not None:
                            crops.append(crop)
                            valid_boxes.append(box)
                    if crops:
                        rec_out = rec.recognize_batch(crops)
                        # OpenCV rescue for low-score individual boxes
                        low_indices = [
                            i for i, (txt, sc) in enumerate(rec_out)
                            if enhance and (not txt or sc < max(float(drop_score), 0.65))
                        ]
                        if low_indices and len(low_indices) <= 12:
                            enh_crops = [enhance_for_ocr_clahe(crops[i]) for i in low_indices]
                            enh_out = rec.recognize_batch(enh_crops)
                            for i, (et, es) in zip(low_indices, enh_out):
                                if et and es > rec_out[i][1] + 0.04:
                                    rec_out[i] = (et, es)
                                    rescued = True

                        for box, (text, score) in zip(valid_boxes, rec_out):
                            if not text or float(score) < float(drop_score):
                                continue
                            xs = [float(p[0]) for p in box]
                            ys = [float(p[1]) for p in box]
                            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                            items.append({
                                "box": [[float(p[0]), float(p[1])] for p in box],
                                "ocr_text": text,
                                "score": float(score),
                                "center": [int(round((x0 + x1) / 2.0)), int(round((y0 + y1) / 2.0))],
                                "rect": [
                                    int(round(x0)),
                                    int(round(y0)),
                                    max(1, int(round(x1 - x0))),
                                    max(1, int(round(y1 - y0))),
                                ],
                            })
                elif enhance and min(h, w) <= 110 and max(h, w) <= 520:
                    # Single small ROI where DBNet had no contour: fall back to direct CRNN
                    cand_imgs = [bgr, enhance_for_ocr_clahe(bgr)]
                    if h / float(max(1, w)) >= 1.5:
                        cand_imgs.insert(0, np.ascontiguousarray(np.rot90(bgr)))
                    elif h <= 96:
                        cand_imgs.append(enhance_for_ocr_binary(bgr))
                    best_t, best_s = "", 0.0
                    for t_c, s_c in rec.recognize_batch(cand_imgs):
                        if t_c and s_c > best_s:
                            best_t, best_s = t_c, s_c
                    if best_t and best_s >= float(drop_score):
                        rescued = True
                        items.append({
                            "box": [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
                            "ocr_text": best_t,
                            "score": float(best_s),
                            "center": [w // 2, h // 2],
                            "rect": [0, 0, w, h],
                        })

            if cache_key is not None:
                self._cache.put(cache_key, items)
            self._record_stats(
                kind="detect_and_ocr_calls",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ok=True,
                enhanced=rescued,
            )
            return items
        except Exception:
            self._record_stats(
                kind="detect_and_ocr_calls",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ok=False,
            )
            raise


_GLOBAL_ENGINE: Optional[TomoeOcrEngine] = None
_GLOBAL_LOCK = threading.Lock()


def get_ocr_engine() -> TomoeOcrEngine:
    """Return the process-wide TomoeOcrEngine singleton."""
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is not None:
        return _GLOBAL_ENGINE
    with _GLOBAL_LOCK:
        if _GLOBAL_ENGINE is None:
            _GLOBAL_ENGINE = TomoeOcrEngine()
        return _GLOBAL_ENGINE
