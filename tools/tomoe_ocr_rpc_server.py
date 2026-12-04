"""Optional ZeroRPC-compatible standalone OCR server powered by Tomoe AI's ONNX + OpenCV engine.

Tomoe AI itself already integrates OCR + OpenCV directly into the main FastAPI
service on port 22271 (``/tomoe-ai/ocr/*`` and ``/tomoe-ai/vision/*``), so no
separate ZeroRPC process is required for Tomoe AI.

Use this script only if a legacy ZeroRPC client explicitly requires a TCP
ZeroRPC OCR endpoint (e.g. ``--port 22272``, or ``--port 22268`` after stopping
OAS's own OCR server):

    F:\\tomoe-ai\\.stackvenv-313\\Scripts\\python.exe tools\\tomoe_ocr_rpc_server.py --port 22272
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))


class TomoeZeroRpcOcrRuntime:
    """ZeroRPC facade matching OAS ``OcrRuntime`` methods using ``TomoeOcrEngine``."""

    def __init__(self, *, input_color: str = "rgb") -> None:
        from vision.ocr_engine import TomoeOcrEngine
        self.engine = TomoeOcrEngine()
        self.input_color = input_color

    def ping(self) -> bool:
        return self.engine.ping()

    def warmup(self, model_size: str = "medium") -> bool:
        _ = model_size
        return self.engine.warmup()

    def get_server_info(self) -> dict[str, Any]:
        return self.engine.get_info()

    @staticmethod
    def _decode(image_bytes: bytes) -> np.ndarray:
        img = pickle.loads(image_bytes)
        if not isinstance(img, np.ndarray):
            raise TypeError("OCR payload must be numpy.ndarray")
        return img

    def ocr_single_line(
        self,
        image_bytes: bytes,
        save_log: bool = False,
        model_size: str = "medium",
    ) -> tuple[str, float]:
        _ = (save_log, model_size)
        img = self._decode(image_bytes)
        return self.engine.ocr_single_line(img, input_color=self.input_color, enhance=True)

    def detect_and_ocr(
        self,
        image_bytes: bytes,
        drop_score: float = 0.5,
        unclip_ratio: Optional[float] = None,
        box_thresh: Optional[float] = None,
        vertical: bool = False,
        save_log: bool = False,
        model_size: str = "medium",
    ) -> list[dict[str, Any]]:
        _ = (save_log, model_size)
        img = self._decode(image_bytes)
        items = self.engine.detect_and_ocr(
            img,
            drop_score=drop_score,
            unclip_ratio=unclip_ratio,
            box_thresh=box_thresh,
            vertical=vertical,
            input_color=self.input_color,
            enhance=True,
        )
        return [
            {"box": it["box"], "ocr_text": it["ocr_text"], "score": float(it["score"])}
            for it in items
        ]

    def shutdown(self) -> bool:
        return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=22272)
    ap.add_argument("--color", choices=("rgb", "bgr"), default="rgb")
    args = ap.parse_args(argv)

    # Import onnxruntime BEFORE zerorpc/gevent on Windows!
    import onnxruntime as _ort  # noqa: F401
    import zerorpc

    runtime = TomoeZeroRpcOcrRuntime(input_color=args.color)
    runtime.warmup()
    server = zerorpc.Server(runtime)
    endpoint = f"tcp://{args.host}:{args.port}"
    print(f"Tomoe AI ZeroRPC OCR server listening on {endpoint} (uses_oas_22268=False)", flush=True)
    server.bind(endpoint)
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
