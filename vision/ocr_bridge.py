"""Drop-in Tomoe AI OCR bridge replacing OAS port 22268 (ZeroRPC).

Routes all OCR calls (including OAS ``RuleOcr`` / ``module.ocr.models`` /
``module.ocr.rpc``) to Tomoe AI's integrated OCR + OpenCV service on ``:22271``
over low-latency keep-alive HTTP, with automatic in-process ONNX fallback when
``:22271`` is offline.

NEVER connects to OAS port 22268.
"""
from __future__ import annotations

import http.client
import json
import os
import struct
import threading
import time
from typing import Any, Optional
from urllib.parse import urlencode, urlparse

import numpy as np

RAW_MAGIC = b"TMAI"
RAW_HEADER_FMT = "<4sIIBB"
RAW_HEADER_SIZE = struct.calcsize(RAW_HEADER_FMT)
COLOR_BGR = 0
COLOR_RGB = 1
COLOR_GRAY = 2

DEFAULT_OCR_HTTP_URL = "http://127.0.0.1:22271"


def encode_ndarray_wire(image: np.ndarray, *, input_color: str = "rgb") -> bytes:
    """Zero-compression wire format for fast localhost HTTP transport (<0.3ms)."""
    arr = np.ascontiguousarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        c = 1
        color_code = COLOR_GRAY
    elif arr.ndim == 3:
        h, w, c = arr.shape
        color_code = COLOR_RGB if input_color.lower() == "rgb" else COLOR_BGR
    else:
        raise ValueError(f"unsupported ndarray shape for OCR wire encode: {arr.shape}")
    header = struct.pack(RAW_HEADER_FMT, RAW_MAGIC, int(h), int(w), int(c), int(color_code))
    return header + arr.tobytes()


def decode_ndarray_wire(payload: bytes) -> tuple[np.ndarray, str]:
    """Decode ``encode_ndarray_wire`` payload -> ``(ndarray, 'bgr'|'rgb')``."""
    if len(payload) < RAW_HEADER_SIZE or payload[:4] != RAW_MAGIC:
        raise ValueError("not a TMAI ndarray payload")
    _, h, w, c, color_code = struct.unpack(RAW_HEADER_FMT, payload[:RAW_HEADER_SIZE])
    expected = int(h) * int(w) * int(c)
    body = payload[RAW_HEADER_SIZE:]
    if len(body) != expected or h <= 0 or w <= 0 or c not in (1, 3, 4):
        raise ValueError(f"corrupt TMAI ndarray payload: shape=({h},{w},{c}) len={len(body)}")
    arr = np.frombuffer(body, dtype=np.uint8)
    if c == 1:
        arr = arr.reshape((h, w))
        color = "bgr"
    else:
        arr = arr.reshape((h, w, c))
        color = "rgb" if color_code == COLOR_RGB else "bgr"
    return arr, color


class TomoeBoxedResult:
    """Drop-in compatible with OAS ``module.ocr.common.BoxedResult``."""

    __slots__ = ("box", "text_img", "ocr_text", "score")

    def __init__(
        self,
        box: np.ndarray,
        text_img: Optional[np.ndarray],
        ocr_text: str,
        score: float,
    ) -> None:
        self.box = box
        self.text_img = text_img
        self.ocr_text = ocr_text
        self.score = float(score)

    def __repr__(self) -> str:
        return f"BoxedResult[{self.ocr_text}, {self.score}]"

    __str__ = __repr__


def _make_boxed_result(box: Any, text: str, score: float) -> Any:
    arr = np.array(box, dtype=np.float32)
    try:
        from module.ocr.common import BoxedResult  # type: ignore
        return BoxedResult(arr, None, text, float(score))
    except Exception:
        return TomoeBoxedResult(arr, None, text, float(score))


class TomoeOcrModelProxy:
    """Drop-in replacement for OAS ``module.ocr.rpc.ModelProxy``.

    Supports:
    - ``ping()``
    - ``warmup()``
    - ``get_server_info()``
    - ``set_low_spec_mode(enabled)``
    - ``ocr_single_line(image)`` -> ``(text, score)``
    - ``detect_and_ocr(image, drop_score=0.5, unclip_ratio=None, box_thresh=None, vertical=False)`` -> ``list[BoxedResult]``

    Defaults to calling Tomoe AI's integrated HTTP OCR service on ``:22271``
    (warm, shared across workers, zero gevent/ZeroRPC bugs, zero port 22268
    dependency). Automatically falls back to in-process ``TomoeOcrEngine`` if
    ``:22271`` is unavailable.
    """

    def __init__(
        self,
        server_url: Optional[str] = None,
        *,
        prefer_http: bool = True,
        timeout: float = 10.0,
        input_color: str = "rgb",
    ) -> None:
        raw_url = (server_url or os.environ.get("TOMOE_OCR_HTTP_URL") or DEFAULT_OCR_HTTP_URL).strip()
        parsed = urlparse(raw_url if "://" in raw_url else f"http://{raw_url}")
        self.host = parsed.hostname or "127.0.0.1"
        self.port = int(parsed.port or 22271)
        self.address = f"http://{self.host}:{self.port}"
        self.prefer_http = bool(prefer_http)
        self.timeout = float(timeout)
        self.input_color = input_color
        self.save_log = False
        self.model_size = "tomoe-onnx-cv"
        self.low_spec_mode = False
        self._tls = threading.local()
        self._http_retry_at = 0.0
        self._local_engine = None
        self._local_lock = threading.Lock()
        self._last_mode = "init"

    def _get_conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._tls, "conn", None)
        if conn is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            self._tls.conn = conn
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls.conn = None

    def _http_request(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        content_type: Optional[str] = None,
    ) -> dict[str, Any]:
        headers: dict[str, str] = {"Connection": "keep-alive"}
        if content_type:
            headers["Content-Type"] = content_type
        if body is not None:
            headers["Content-Length"] = str(len(body))
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:200]!r}")
                return json.loads(raw.decode("utf-8"))
            except Exception:
                self._reset_conn()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")

    def _get_local_engine(self):
        if self._local_engine is not None:
            return self._local_engine
        with self._local_lock:
            if self._local_engine is None:
                from vision.ocr_engine import get_ocr_engine
                self._local_engine = get_ocr_engine()
            return self._local_engine

    def _should_try_http(self) -> bool:
        return self.prefer_http and time.monotonic() >= self._http_retry_at

    def _mark_http_down(self) -> None:
        self._reset_conn()
        self._http_retry_at = time.monotonic() + 15.0

    def set_low_spec_mode(self, enabled: bool) -> None:
        self.low_spec_mode = bool(enabled)
        self.timeout = 25.0 if self.low_spec_mode else 10.0
        self._reset_conn()

    def ping(self) -> bool:
        if self._should_try_http():
            try:
                data = self._http_request("GET", "/tomoe-ai/ocr/health")
                if data.get("ok"):
                    self._last_mode = "http"
                    return True
            except Exception:
                self._mark_http_down()
        self._last_mode = "in_process"
        return bool(self._get_local_engine().ping())

    def warmup(self) -> bool:
        if self._should_try_http():
            try:
                data = self._http_request("GET", "/tomoe-ai/ocr/health")
                if data.get("ok"):
                    self._last_mode = "http"
                    return True
            except Exception:
                self._mark_http_down()
        self._last_mode = "in_process"
        return bool(self._get_local_engine().warmup())

    def get_server_info(self) -> dict[str, Any]:
        if self._should_try_http():
            try:
                data = self._http_request("GET", "/tomoe-ai/ocr/health")
                data["bridge_mode"] = "http"
                data["uses_oas_22268"] = False
                return data
            except Exception:
                self._mark_http_down()
        info = self._get_local_engine().get_info()
        info["bridge_mode"] = "in_process"
        info["uses_oas_22268"] = False
        return info

    def ocr_single_line(self, image: np.ndarray) -> tuple[str, float]:
        if self._should_try_http():
            try:
                payload = encode_ndarray_wire(image, input_color=self.input_color)
                qs = urlencode({"color": self.input_color, "enhance": "1"})
                data = self._http_request(
                    "POST",
                    f"/tomoe-ai/ocr/single-line?{qs}",
                    body=payload,
                    content_type="application/x-tomoe-ndarray",
                )
                if data.get("ok"):
                    self._last_mode = "http"
                    return str(data.get("text") or ""), float(data.get("score") or 0.0)
            except Exception:
                self._mark_http_down()
        self._last_mode = "in_process"
        return self._get_local_engine().ocr_single_line(
            image, input_color=self.input_color, enhance=True
        )

    def detect_and_ocr(
        self,
        image: np.ndarray,
        drop_score: float = 0.5,
        unclip_ratio: Optional[float] = None,
        box_thresh: Optional[float] = None,
        vertical: bool = False,
    ) -> list[Any]:
        items: Optional[list[dict[str, Any]]] = None
        if self._should_try_http():
            try:
                payload = encode_ndarray_wire(image, input_color=self.input_color)
                params: dict[str, Any] = {
                    "drop_score": float(drop_score),
                    "vertical": "1" if vertical else "0",
                    "color": self.input_color,
                    "enhance": "1",
                }
                if unclip_ratio is not None:
                    params["unclip_ratio"] = float(unclip_ratio)
                if box_thresh is not None:
                    params["box_thresh"] = float(box_thresh)
                data = self._http_request(
                    "POST",
                    f"/tomoe-ai/ocr/detect?{urlencode(params)}",
                    body=payload,
                    content_type="application/x-tomoe-ndarray",
                )
                if data.get("ok"):
                    self._last_mode = "http"
                    items = list(data.get("items") or [])
            except Exception:
                self._mark_http_down()

        if items is None:
            self._last_mode = "in_process"
            items = self._get_local_engine().detect_and_ocr(
                image,
                drop_score=drop_score,
                unclip_ratio=unclip_ratio,
                box_thresh=box_thresh,
                vertical=vertical,
                input_color=self.input_color,
                enhance=True,
            )

        return [
            _make_boxed_result(it["box"], str(it.get("ocr_text") or ""), float(it.get("score") or 0.0))
            for it in items
        ]


_BRIDGE_LOCK = threading.Lock()
_BRIDGE_PROXY: Optional[TomoeOcrModelProxy] = None


def get_tomoe_ocr_proxy(
    server_url: Optional[str] = None,
    *,
    prefer_http: bool = True,
    input_color: str = "rgb",
    refresh: bool = False,
) -> TomoeOcrModelProxy:
    global _BRIDGE_PROXY
    with _BRIDGE_LOCK:
        if refresh or _BRIDGE_PROXY is None:
            if _BRIDGE_PROXY is not None:
                _BRIDGE_PROXY._reset_conn()
            _BRIDGE_PROXY = TomoeOcrModelProxy(
                server_url=server_url,
                prefer_http=prefer_http,
                input_color=input_color,
            )
        return _BRIDGE_PROXY


def install_tomoe_ocr_bridge(
    server_url: Optional[str] = None,
    *,
    prefer_http: bool = True,
    warmup: bool = False,
) -> dict[str, Any]:
    """Patch OAS ``module.ocr.rpc`` & ``module.ocr.models`` in-process to route to Tomoe AI.

    After this call, every ``RuleOcr`` / ``get_ocr_model()`` / ``get_ocr_client()`` /
    ``ensure_ocr_server_ready()`` invocation uses Tomoe AI's integrated OCR + OpenCV
    service (``:22271`` HTTP with local ONNX fallback) and NEVER touches OAS port 22268.
    """
    os.environ["TOMOE_OCR_INTEGRATED"] = "1"
    proxy = get_tomoe_ocr_proxy(server_url=server_url, prefer_http=prefer_http, refresh=True)
    if warmup:
        proxy.warmup()
    else:
        proxy.ping()

    patched_modules: list[str] = []
    try:
        import module.ocr.rpc as oas_rpc  # type: ignore

        def _get_ocr_client(address: str | None = None, refresh: bool = False):
            _ = (address, refresh)
            return proxy

        def _ensure_ocr_server_started() -> bool:
            return proxy.ping()

        def _ensure_ocr_server_ready() -> bool:
            return proxy.ping()

        def _shutdown_ocr_server(timeout: float = 2.0) -> bool:
            _ = timeout
            return False

        def _set_ocr_logging_enabled(enabled: bool) -> None:
            proxy.save_log = bool(enabled)

        def _set_ocr_model_size(model_size: str) -> None:
            proxy.model_size = str(model_size)

        def _set_ocr_low_spec_mode(enabled: bool) -> None:
            proxy.set_low_spec_mode(bool(enabled))

        oas_rpc.get_ocr_client = _get_ocr_client
        oas_rpc.ensure_ocr_server_started = _ensure_ocr_server_started
        oas_rpc.ensure_ocr_server_ready = _ensure_ocr_server_ready
        oas_rpc.shutdown_ocr_server = _shutdown_ocr_server
        oas_rpc.set_ocr_logging_enabled = _set_ocr_logging_enabled
        oas_rpc.set_ocr_model_size = _set_ocr_model_size
        oas_rpc.set_ocr_low_spec_mode = _set_ocr_low_spec_mode
        if hasattr(oas_rpc, "_OCR_CLIENT_CACHE") and isinstance(oas_rpc._OCR_CLIENT_CACHE, dict):
            oas_rpc._OCR_CLIENT_CACHE.clear()
        oas_rpc._TOMOE_OCR_BRIDGE_INSTALLED = True
        patched_modules.append("module.ocr.rpc")
    except Exception:
        pass

    try:
        import module.ocr.models as oas_models  # type: ignore

        def _get_ocr_model(lang: str = "ch"):
            _ = lang
            return proxy

        oas_models.get_ocr_model = _get_ocr_model
        oas_models._TOMOE_OCR_BRIDGE_INSTALLED = True
        patched_modules.append("module.ocr.models")
    except Exception:
        pass

    return {
        "ok": True,
        "installed": True,
        "uses_oas_22268": False,
        "mode": proxy._last_mode,
        "server_url": proxy.address,
        "patched_modules": patched_modules,
    }
