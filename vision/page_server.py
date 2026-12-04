"""Page-classifier HTTP service for the live unified state protocol.

Serves `vision/page_classifier.pt` over local HTTP so the policy runtime
(trace/live.py, running inside the OAS Python 3.10 environment) can use the
vision page reader WITHOUT any torch dependency in the OAS environment.
House rule: per `standalone/perception.py`, the runtime may call an already
running local service; it never starts or contains one.

Contract:
    POST /page      body = PNG bytes (emulator screenshot, any size — it is
                    resized to the training input exactly like training did)
                    -> 200 {"page": "...", "confidence": 0.97,
                            "top3": [["page_main", 0.97], ...],
                            "elapsed_ms": 14, "classes": 13,
                            "model_sha256": "..."}
    GET  /health    -> 200 {"state": "running", "loaded": true, ...}

Endpoints bind 127.0.0.1 ONLY (no LAN exposure). Responses are advisory:
the caller (trace/vision_page.py) owns all merge/fallback semantics and must
degrade to the symbolic page when this service is absent, slow or wrong.

Environment: vision training venv (torch + torchvision). Never install torch
into the OAS toolkit environment.

Usage:
    training/vlm2b-20261025/venv/Scripts/python.exe vision/page_server.py
        [--port 25071] [--device auto|cuda|cpu] [--checkpoint vision/...]

Start (see vision/start_page_server.ps1) then set in the OAS runtime:
    set TOMOE_VISION_PAGE_URL=http://127.0.0.1:25071/page
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

MODEL_DIR = WORKSPACE / "models"
LOG_FILE = MODEL_DIR / "page_server.log"
STATUS_FILE = MODEL_DIR / "page_server_status.json"
DEFAULT_PORT = 25071
MAX_BODY = 8 * (1 << 20)  # 8 MiB; real frames are ~1.4-1.6 MB PNG
HOUSE_RULE_NO_WINDOW_NOTE = "runs hidden via start_page_server.ps1"

_stats = {"served": 0, "errors": 0, "last_request_at": None,
          "last_page": None, "last_confidence": None}


def log(msg: str):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def write_status(**fields):
    try:
        data = {"state": "running", "pid": os.getpid(),
                "port": _PORT,
                "updated_at": datetime.now().isoformat(timespec="seconds")}
        data.update(_stats)
        data.update(fields)
        tmp = STATUS_FILE.with_name(STATUS_FILE.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, STATUS_FILE)
    except OSError:
        pass


class PageModel:
    """Self-contained loader: exactly the preprocessing of train_classifier.py."""

    def __init__(self, checkpoint: Path, device: str = "auto"):
        import torch
        import torch.nn as nn
        from PIL import Image
        from torchvision import models, transforms

        self.torch = torch
        classes = json.loads((checkpoint.parent / "page_classes.json")
                             .read_text(encoding="utf-8"))
        self.classes = classes

        state = torch.load(str(checkpoint), map_location="cpu",
                           weights_only=True)
        model = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features,
                                        len(classes))
        model.load_state_dict(state)
        self.device = device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.eval().to(self.device)
        self.model_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

        # identical to train_classifier.py / eval_classifier.py transforms
        self.transform = transforms.Compose([
            transforms.Resize((640, 640)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        import threading
        self._lock = threading.Lock()   # one forward at a time: bound CPU/GPU spikes
        torch.set_num_threads(2)
        self._warmup()
        log(f"model loaded: {checkpoint.name} device={self.device} "
            f"classes={len(classes)} sha={self.model_sha256[:12]}")

    def _warmup(self):
        """One dummy forward so the first real request pays no cold cost."""
        try:
            from PIL import Image
            import io
            dummy = Image.new("RGB", (1280, 720), "gray")
            buf = io.BytesIO()
            dummy.save(buf, format="PNG")
            self.classify(buf.getvalue())
        except Exception as exc:  # noqa: BLE001 — warmup must never kill serve
            log(f"warmup skipped: {type(exc).__name__}: {exc}")

    def classify(self, png_bytes: bytes) -> dict:
        import io
        import torch
        from PIL import Image

        t0 = time.perf_counter()
        image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad(), (self._lock or _Null()):
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
        top = sorted(zip(self.classes, probs), key=lambda kv: -kv[1])
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return {"page": top[0][0], "confidence": round(top[0][1], 4),
                "top3": [[name, round(p, 4)] for name, p in top[:3]],
                "elapsed_ms": elapsed}


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Handler(BaseHTTPRequestHandler):
    model: PageModel = None  # injected by serve()

    def do_GET(self):
        if self.path in ("/health", "/"):
            self._json(200, {"state": "running", "loaded": self.model is not None,
                             "device": getattr(self.model, "device", None),
                             "classes": len(getattr(self.model, "classes", ())),
                             "stats": _stats})
            return
        self._json(404, {"error": "not_found"})

    def do_POST(self):
        if self.path != "/page":
            self._json(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BODY:
            _stats["errors"] += 1
            self._json(413, {"error": "body_size_out_of_bounds", "bytes": length})
            return
        body = self.rfile.read(length)
        try:
            result = self.model.classify(body)
        except Exception as exc:  # noqa: BLE001 — a bad frame must not kill the daemon
            _stats["errors"] += 1
            log(f"classify failed: {type(exc).__name__}: {exc}")
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"[:160]})
            return
        _stats["served"] += 1
        _stats["last_request_at"] = datetime.now().isoformat(timespec="seconds")
        _stats["last_page"] = result["page"]
        _stats["last_confidence"] = result["confidence"]
        result["model_sha256"] = self.model.model_sha256
        self._json(200, result)

    def _json(self, code, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        pass  # request lines -> page_server.log only when counted above


_PORT = DEFAULT_PORT


def serve(port: int, device: str, checkpoint: Path):
    global _PORT
    _PORT = port
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    log(f"page_server starting: port={port} device={device} "
        f"checkpoint={checkpoint}")
    Handler.model = PageModel(checkpoint, device)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    write_status(started_at=datetime.now().isoformat(timespec="seconds"))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        write_status(state="stopped")
        log("page_server stopped")


def main(argv) -> int:
    checkpoint = WORKSPACE / "vision" / "page_classifier.pt"
    port, device = DEFAULT_PORT, "auto"
    for i, a in enumerate(argv):
        if a == "--port":
            port = int(argv[i + 1])
        elif a == "--device":
            device = argv[i + 1]
        elif a == "--checkpoint":
            checkpoint = Path(argv[i + 1])
    if not checkpoint.is_file():
        print(f"checkpoint not found: {checkpoint}\n"
              "run vision/.venv training first (train_classifier.py)")
        return 2
    serve(port, device, checkpoint)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
