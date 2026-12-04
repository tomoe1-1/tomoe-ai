"""Vision page reader for the live unified state protocol.

Reads the OAS `page` string from `vision/page_classifier.pt` — the same
class vocabulary the symbolic pipeline emits (`page_battle`, `page_main`,
...), learned from page_arrived frames whose labels come from the log line
that triggered capture. This is the fused "screen" half of the protocol:
screenshots stop being decoration and become a first-class page perception.

Out-of-process BY DESIGN: torch lives in the vision training venv behind
`vision/page_server.py` (local HTTP); this module is a stdlib-only client so
the OAS runtime environment needs zero new dependencies.

Merge semantics (never silently rewrites policy inputs — every decision is
returned with evidence and counted by trace/live.py):

    reading is None                      -> None (caller keeps symbolic page)
    vision == symbolic                   -> {"source": "agree", ...}
    symbolic page is None, conf>=FILL    -> {"source": "vision_fill"}
    symbolic page set,   conf>=OVERRIDE  -> {"source": "vision_override"}
    disagreement below thresholds        -> {"source": "symbolic_wins"}

Required confidence for FILL (0.80) is lower than for OVERRIDE (0.85):
filling a hole the symbolic cannot see loses nothing, but overriding a
concrete symbolic answer must clear a higher bar.

Env:
    TOMOE_VISION_PAGE_URL       e.g. http://127.0.0.1:25071/page (set = enable)
    TOMOE_VISION_PAGE_TIMEOUT   seconds, default 0.9
    TOMOE_VISION_FILL           default 0.80
    TOMOE_VISION_OVERRIDE       default 0.85
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]

DEFAULT_FILL = 0.80
DEFAULT_OVERRIDE = 0.85
DEFAULT_TIMEOUT = 0.9


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class VisionPage:
    """Local-service client. Disabled entirely without TOMOE_VISION_PAGE_URL."""

    def __init__(self, url: str | None = None, timeout: float | None = None):
        self.url = (url if url is not None
                    else os.environ.get("TOMOE_VISION_PAGE_URL", "")).strip()
        self.enabled = bool(self.url)
        self.timeout = (timeout if timeout is not None
                        else _float_env("TOMOE_VISION_PAGE_TIMEOUT",
                                        DEFAULT_TIMEOUT))
        self.fill_conf = _float_env("TOMOE_VISION_FILL", DEFAULT_FILL)
        self.override_conf = _float_env("TOMOE_VISION_OVERRIDE",
                                        DEFAULT_OVERRIDE)
        self.last_error = None

    # ---- HTTP client -------------------------------------------------------
    def classify_png(self, png_bytes: bytes) -> dict | None:
        """One POST with the PNG body. Returns the service JSON, or None."""
        if not self.enabled or not png_bytes:
            return None
        try:
            req = urllib.request.Request(
                self.url, data=png_bytes, method="POST",
                headers={"Content-Type": "image/png"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 — vision must never break a run
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]
            return None

    # ---- merge policy --------------------------------------------------------
    def merge(self, symbolic_page: str | None, png_bytes: bytes,
              settled: bool | None = None) -> dict | None:
        """Fuse the vision reading into the symbolic page.

        `settled` is the caller's knowledge of screen stability: False means
        an action was just executed and the frame has not visibly changed
        yet — transition/loading screens render below the page id and can
        still be estimated as a full-blown page with HIGH confidence (seen
        live on 2026-10-27: a guild-entrance transition read as
        page_reward@0.9994). In that window only a vision/symbolic AGREEMENT
        is accepted; fill and override are refused and the symbolic page
        (or None) stands. None (stability unknown) keeps the old behaviour.

        Returns an evidence dict (incl. the final `page`) or None when the
        caller must keep exactly what it had (service off, PNG unavailable,
        request failed).
        """
        if not self.enabled or not png_bytes:
            return None
        answer = self.classify_png(png_bytes)
        if not isinstance(answer, dict) or "page" not in answer:
            return {"source": "vision_unavailable",
                    "error": self.last_error,
                    "page": symbolic_page,
                    "symbolic_page": symbolic_page}
        conf = answer.get("confidence")
        vision_page = answer.get("page")
        base = {"vision_page": vision_page, "vision_confidence": conf,
                "symbolic_page": symbolic_page,
                "top3": answer.get("top3"),
                "elapsed_ms": answer.get("elapsed_ms")}
        if symbolic_page == vision_page:
            return {**base, "page": symbolic_page, "source": "agree"}
        if settled is False:
            # post-action frame without visible change: accept nothing new
            return {**base, "page": symbolic_page,
                    "source": "symbolic_wins", "settle_guard": True}
        if conf is None:
            return {**base, "page": symbolic_page, "source": "vision_unavailable"}
        if symbolic_page is None and conf >= self.fill_conf:
            return {**base, "page": vision_page, "source": "vision_fill"}
        if symbolic_page is not None and conf >= self.override_conf:
            return {**base, "page": vision_page, "source": "vision_override"}
        return {**base, "page": symbolic_page, "source": "symbolic_wins"}


def encode_png(image) -> bytes | None:
    """Screenshot -> PNG bytes; None when cv2/pixels are unavailable.

    Runs inside the OAS environment (opencv guaranteed there). Returning None
    cleanly disables vision for that iteration instead of failing the loop.
    """
    if image is None:
        return None
    try:
        import cv2
        if not hasattr(image, "shape"):
            image = __import__("numpy").asarray(image)
        if image is None or getattr(image, "ndim", 0) != 3:
            return None
        ok, buf = cv2.imencode(".png", image)
        return buf.tobytes() if ok else None
    except Exception:  # noqa: BLE001 — encoding failure = vision off this step
        return None
