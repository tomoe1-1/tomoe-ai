"""Tests for vision page fusion in the unified state protocol.

Covers:
1. trace/vision_page.py merge semantics (agree / fill / override / thresholds)
   and its fail-safe paths (service unreachable, malformed answer, no cv2).
2. end-to-end page_server POST contract on real collected frames — skipped
   automatically unless vision/page_classifier.pt exists (torch loading is
   done only in the process spawned for this test).
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from trace.vision_page import VisionPage, encode_png  # noqa: E402

VLM_PY = WORKSPACE / "training" / "vlm2b-20261025" / "venv" / "Scripts" / "python.exe"
CHECKPOINT = WORKSPACE / "vision" / "page_classifier.pt"
CLASSES_JSON = WORKSPACE / "vision" / "page_classes.json"

ANS = {"top3": [["page_main", 0.9], ["page_town", 0.05], ["page_reward", 0.03]],
       "elapsed_ms": 12.0}


def answer(page: str, conf: float) -> dict:
    top3 = [[page, conf], ["other_1", (1 - conf) / 2],
            ["other_2", (1 - conf) / 2]]
    return {"page": page, "confidence": conf, **ANS}


class MergeSemantics(unittest.TestCase):
    """Fusion rules — pure, no network in these paths (client injected)."""

    def setUp(self):
        self.vp = VisionPage(url="http://127.0.0.1:25071/page")

    def test_disabled_without_url(self):
        self.assertFalse(VisionPage().enabled)
        self.assertIsNone(VisionPage().merge("page_main", b"x"))
        self.assertIsNone(VisionPage().classify_png(b"x"))

    def test_agree_keeps_symbolic_with_evidence(self):
        self.vp.classify_png = lambda data: answer("page_main", 0.97)
        r = self.vp.merge("page_main", b"\x89PNG")
        self.assertEqual(r["source"], "agree")
        self.assertEqual(r["page"], "page_main")
        self.assertEqual(r["vision_page"], "page_main")
        self.assertEqual(r["top3"][0][0], "page_main")
        self.assertEqual(r["elapsed_ms"], 12.0)

    def test_fill_when_symbolic_none(self):
        self.vp.classify_png = lambda data: answer("page_reward", 0.95)
        r = self.vp.merge(None, b"p")
        self.assertEqual(r["source"], "vision_fill")
        self.assertEqual(r["page"], "page_reward")
        # below the fill bar the caller keeps exactly what it had (None)
        self.vp.classify_png = lambda data: answer("page_reward", 0.50)
        r = self.vp.merge(None, b"p")
        self.assertEqual(r["source"], "symbolic_wins")
        self.assertIsNone(r["page"])

    def test_override_requires_higher_bar(self):
        self.vp.classify_png = lambda data: answer("page_battle", 0.90)
        r = self.vp.merge("page_main", b"p")
        self.assertEqual(r["source"], "vision_override")
        self.assertEqual(r["page"], "page_battle")
        # confident-disagree below the override bar stays symbolic
        self.vp.classify_png = lambda data: answer("page_battle", 0.84)
        r = self.vp.merge("page_main", b"p")
        self.assertEqual(r["source"], "symbolic_wins")
        self.assertEqual(r["page"], "page_main")

    def test_settle_guard_blocks_fill_and_override(self):
        # post-action frame without visible change: high-confidence fills and
        # overrides are refused (transition screens read as full pages); only
        # agreement stands.
        self.vp.classify_png = lambda data: answer("page_reward", 0.9994)
        r = self.vp.merge(None, b"p", settled=False)
        self.assertEqual(r["source"], "symbolic_wins")
        self.assertIsNone(r["page"])
        self.assertTrue(r.get("settle_guard"))
        self.vp.classify_png = lambda data: answer("page_battle", 0.99)
        r = self.vp.merge("page_main", b"p", settled=False)
        self.assertEqual(r["source"], "symbolic_wins")
        self.assertEqual(r["page"], "page_main")
        self.assertTrue(r.get("settle_guard"))
        # agreement passes even mid-transition
        self.vp.classify_png = lambda data: answer("page_main", 0.98)
        r = self.vp.merge("page_main", b"p", settled=False)
        self.assertEqual(r["source"], "agree")
        self.assertNotIn("settle_guard", r)
        # settled=True (or unknown) restores the unguarded behaviour
        r = self.vp.merge(None, b"p", settled=True)
        self.assertEqual(r["source"], "vision_fill")
        r = self.vp.merge(None, b"p")
        self.assertEqual(r["source"], "vision_fill")

    def test_unreachable_service_falls_back(self):
        vp = VisionPage(url="http://127.0.0.1:1/page", timeout=0.3)
        r = vp.merge("page_town", b"\x89PNG")
        self.assertEqual(r["source"], "vision_unavailable")
        self.assertEqual(r["page"], "page_town")
        self.assertIn("error", r)
        self.assertTrue(vp.last_error)

    def test_malformed_answer_falls_back(self):
        self.vp.classify_png = lambda data: None
        r = self.vp.merge("page_town", b"p")
        self.assertEqual(r["source"], "vision_unavailable")
        self.assertEqual(r["page"], "page_town")
        # an answer without a page is equally unusable
        self.vp.classify_png = lambda data: {"confidence": 0.9}
        r = self.vp.merge("page_town", b"p")
        self.assertEqual(r["source"], "vision_unavailable")

    def test_merge_ignores_bytes_when_disabled(self):
        self.vp.enabled = False
        self.assertIsNone(self.vp.merge("page_main", b"p"))

    def test_encode_png_degrades_without_pixels(self):
        self.assertIsNone(encode_png(None))
        self.assertIsNone(encode_png([]))  # no shape / no cv2 -> vision off


def trained_classes() -> list:
    try:
        return json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


class PageServerE2E(unittest.TestCase):
    """Real HTTP contract against the real checkpoint + collector frames."""

    def setUp(self):
        if not (CHECKPOINT.is_file() and VLM_PY.is_file()):
            self.skipTest("page_classifier.pt or vlm venv missing")
        self.dir = WORKSPACE / "datasets" / "screenshots"
        self.cases = self._pick_frames()
        if len(self.cases) < 3:
            self.skipTest("fewer than 3 usable collector frames on disk")

    def _pick_frames(self) -> list:
        rows = []
        for idx in sorted(self.dir.glob("index-*.jsonl")):
            for line in idx.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("event") != "page_arrived":
                    continue
                png = self.dir / r.get("file", "")
                if png.is_file():
                    rows.append((r["detail"], png))
        seen, picked = set(), []
        trained = set(trained_classes())
        for label, path in rows:  # distinct page classes first
            if label in seen or label not in trained:
                continue
            seen.add(label)
            picked.append((label, path))
            if len(picked) == 5:
                break
        return picked

    def test_service_roundtrip(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = f"http://127.0.0.1:{port}/page"
        args = [str(VLM_PY), "-u",
                str(WORKSPACE / "vision" / "page_server.py"),
                "--port", str(port), "--device", "cpu"]
        proc = subprocess.Popen(args, creationflags=getattr(
            subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline, last = time.monotonic() + 60, None
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(
                            url.replace("/page", "/health"), timeout=2) as r:
                        last = json.loads(r.read().decode())
                    if last.get("loaded"):
                        break
                except Exception as exc:
                    last = exc
                time.sleep(1.0)
            self.assertIsInstance(last, dict,
                                  f"server never became healthy: {last}")
            self.assertTrue(last["loaded"])
            self.assertEqual(last["classes"], len(trained_classes()))
            ok = 0
            for label, path in self.cases:
                req = urllib.request.Request(
                    url, data=path.read_bytes(), method="POST",
                    headers={"Content-Type": "image/png"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    result = json.loads(resp.read().decode())
                self.assertIn("page", result)
                self.assertIn("confidence", result)
                if result["page"] == label:
                    ok += 1
                else:
                    print(f"  note: class {label}: served "
                          f"{result['page']} @ {result['confidence']:0.3f}")
            self.assertGreaterEqual(ok, max(1, len(self.cases) - 2),
                                    "too many served-page mismatches")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    unittest.main()
