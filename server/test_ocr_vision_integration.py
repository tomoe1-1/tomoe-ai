"""Tomoe AI integrated ONNX OCR + OpenCV fusion & OAS 22268 elimination tests."""
from __future__ import annotations

import base64
import json
import sys
import types
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from vision.cv_ocr_fusion import (
    analyze_frame_cv,
    compute_frame_diff_cv,
    match_asset_cv,
    recognize_screen,
)
from vision.ocr_bridge import (
    TomoeOcrModelProxy,
    decode_ndarray_wire,
    encode_ndarray_wire,
    install_tomoe_ocr_bridge,
)
from vision.ocr_engine import TomoeOcrEngine, enhance_for_ocr_binary, enhance_for_ocr_clahe, get_ocr_engine


class TestTomoeOcrVisionIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = get_ocr_engine()
        cls.engine.warmup()

    def test_bundled_models_and_manifest(self) -> None:
        mdir = WORKSPACE / "models" / "ocr"
        manifest = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["default_version"], "v6")
        self.assertEqual(manifest["engine"], "tomoe-onnx-ppocrv6-medium")
        v6_models = manifest["v6"]["models"]
        for key in ("det", "rec"):
            info = v6_models[key]["inference.onnx"]
            p = mdir / info["path"]
            self.assertTrue(p.is_file(), f"missing bundled V6 model {p}")
            self.assertEqual(p.stat().st_size, info["bytes"])
        self.assertGreaterEqual(manifest["v6"]["dict_len"], 18000)

        eng_info = self.engine.get_info()
        self.assertEqual(eng_info["ocr_version"], "PP-OCRv6_medium")
        self.assertGreaterEqual(eng_info["dict_size"], 18700)
        self.assertTrue(str(eng_info["opencv_version"]).startswith("5."))

    def test_wire_codec_roundtrip(self) -> None:
        rgb = np.arange(30 * 40 * 3, dtype=np.uint8).reshape((30, 40, 3))
        raw = encode_ndarray_wire(rgb, input_color="rgb")
        arr, color = decode_ndarray_wire(raw)
        self.assertEqual(color, "rgb")
        self.assertEqual(arr.shape, (30, 40, 3))
        self.assertTrue(np.array_equal(arr, rgb))

        gray = np.full((24, 60), 128, dtype=np.uint8)
        raw_g = encode_ndarray_wire(gray, input_color="bgr")
        arr_g, _ = decode_ndarray_wire(raw_g)
        self.assertEqual(arr_g.shape, (24, 60))

    def test_ocr_engine_single_line_detect_and_cv_enhance(self) -> None:
        # Synthetic high-contrast + low-contrast numeric crop
        img = np.full((60, 220, 3), 245, dtype=np.uint8)
        cv2.putText(img, "14/15", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (25, 25, 25), 3)
        text, score = self.engine.ocr_single_line(img, input_color="bgr", use_cache=False)
        self.assertIn("14/15", text.replace(" ", ""))
        self.assertGreater(score, 0.8)

        # Low-contrast text where CLAHE / Otsu rescue helps
        low = np.full((50, 200, 3), 70, dtype=np.uint8)
        cv2.putText(low, "05:58", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (96, 96, 96), 2)
        enh_c = enhance_for_ocr_clahe(low)
        enh_b = enhance_for_ocr_binary(low)
        self.assertEqual(enh_c.shape, low.shape)
        self.assertEqual(enh_b.ndim, 3)
        t_low, s_low = self.engine.ocr_single_line(low, input_color="bgr", enhance=True, use_cache=False)
        self.assertTrue(any(d in t_low for d in ("05", "58")), f"low-contrast OCR got: {t_low!r} ({s_low})")

        # Uniform blank image -> empty cleanly
        blank = np.zeros((40, 120, 3), dtype=np.uint8)
        self.assertEqual(self.engine.ocr_single_line(blank, use_cache=False), ("", 0.0))
        self.assertEqual(self.engine.detect_and_ocr(blank, use_cache=False), [])

    def test_real_onmyoji_screenshots_cv_ocr_fusion(self) -> None:
        p_exit = WORKSPACE / "data" / "evo_exit_dialog.png"
        if p_exit.is_file():
            img = cv2.imread(str(p_exit))
            res = recognize_screen(img, ocr_engine=self.engine)
            self.assertTrue(res["ok"])
            self.assertFalse(res["uses_oas_22268"])
            self.assertEqual(res["page_guess"], "dialog_exit_battle")
            self.assertIn(res["fusion_mode"], ("cv+ocr_modal", "ocr_modal_override"))
            self.assertTrue(res["cv_diagnostics"]["modal_overlay_hint"])
            tags = {el["tag"] for el in res["ocr_clickable_elements"]}
            self.assertIn("ocr_cancel", tags)
            self.assertIn("ocr_confirm", tags)
            # Single-line RGB check matching OAS RuleOcr crop
            crop_rgb = cv2.cvtColor(img[280:340, 480:800], cv2.COLOR_BGR2RGB)
            txt, sc = self.engine.ocr_single_line(crop_rgb, input_color="rgb", use_cache=False)
            self.assertIn("确认退出战斗", txt)
            self.assertGreater(sc, 0.9)

        p_team = WORKSPACE / "data" / "battle_team_exit_now.png"
        if p_team.is_file():
            img = cv2.imread(str(p_team))
            res = recognize_screen(img, ocr_engine=self.engine)
            self.assertEqual(res["page_guess"], "dialog_exit_team")
            self.assertEqual(res["fusion_mode"], "cv+ocr_modal")

        p_ku = WORKSPACE / "data" / "ku_stuck_before_recover.png"
        if p_ku.is_file():
            img = cv2.imread(str(p_ku))
            res = recognize_screen(img, ocr_engine=self.engine)
            self.assertEqual(res["fusion_mode"], "ocr_rescue")
            self.assertIn(res["page_guess"], ("page_kekkai", "page_courtyard_affairs", "page_guild"))

    def test_opencv_frame_diff_and_diagnostics(self) -> None:
        a = np.full((120, 200, 3), 40, dtype=np.uint8)
        b = a.copy()
        self.assertFalse(compute_frame_diff_cv(a, b)["changed"])
        cv2.circle(b, (100, 60), 16, (0, 0, 240), -1)  # bright red circle
        diff = compute_frame_diff_cv(a, b)
        self.assertTrue(diff["changed"])
        diag = analyze_frame_cv(b)
        self.assertGreaterEqual(len(diag["red_dots"]), 1)

    def test_oas_bridge_eliminates_22268_and_works_offline(self) -> None:
        # Install mock module.ocr.rpc / module.ocr.models that would FAIL if 22268 were touched
        fake_rpc = types.ModuleType("module.ocr.rpc")
        fake_models = types.ModuleType("module.ocr.models")
        fake_rpc._OCR_CLIENT_CACHE = {"127.0.0.1:22268": object()}

        def _forbidden_22268(*args, **kwargs):
            raise AssertionError("OAS 22268 must never be called!")

        fake_rpc.get_ocr_client = _forbidden_22268
        fake_rpc.ensure_ocr_server_ready = _forbidden_22268
        fake_rpc.ensure_ocr_server_started = _forbidden_22268
        fake_rpc.shutdown_ocr_server = _forbidden_22268
        fake_models.get_ocr_model = _forbidden_22268

        saved_mods = {k: sys.modules.get(k) for k in ("module", "module.ocr", "module.ocr.rpc", "module.ocr.models")}
        try:
            sys.modules["module"] = types.ModuleType("module")
            sys.modules["module.ocr"] = types.ModuleType("module.ocr")
            sys.modules["module.ocr.rpc"] = fake_rpc
            sys.modules["module.ocr.models"] = fake_models

            # Point HTTP URL at an unused port so bridge exercises automatic in-process fallback (never 22268)
            info = install_tomoe_ocr_bridge(server_url="http://127.0.0.1:19", prefer_http=True)
            self.assertTrue(info["installed"])
            self.assertFalse(info["uses_oas_22268"])
            self.assertEqual(info["mode"], "in_process")
            self.assertEqual(fake_rpc._OCR_CLIENT_CACHE, {})

            self.assertTrue(fake_rpc.ensure_ocr_server_ready())
            client = fake_models.get_ocr_model("ch")
            self.assertIsInstance(client, TomoeOcrModelProxy)

            sample = np.full((60, 220, 3), 245, dtype=np.uint8)
            cv2.putText(sample, "2026", (35, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
            txt, sc = client.ocr_single_line(sample)
            self.assertIn("2026", txt)
            self.assertGreater(sc, 0.8)

            boxed = client.detect_and_ocr(sample, drop_score=0.5)
            self.assertTrue(any("2026" in b.ocr_text for b in boxed))
            self.assertEqual(boxed[0].box.shape, (4, 2))
        finally:
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_fastapi_ocr_and_vision_endpoints(self) -> None:
        from server.app import app

        client = TestClient(app)

        h = client.get("/tomoe-ai/health").json()
        self.assertTrue(h["ocr_integrated"])
        self.assertTrue(h["opencv_ocr_fusion"])
        self.assertFalse(h["uses_oas_22268"])

        cap = client.get("/tomoe-ai/capabilities").json()
        self.assertTrue(cap["ocr_vision"]["integrated"])
        self.assertFalse(cap["ocr_vision"]["uses_oas_22268"])

        oh = client.get("/tomoe-ai/ocr/health").json()
        self.assertTrue(oh["ok"])
        self.assertFalse(oh["uses_oas_22268"])

        # TMAI raw wire single-line
        sample = np.full((60, 220, 3), 245, dtype=np.uint8)
        cv2.putText(sample, "987", (45, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
        wire = encode_ndarray_wire(sample, input_color="bgr")
        r1 = client.post(
            "/tomoe-ai/ocr/single-line?color=bgr",
            content=wire,
            headers={"Content-Type": "application/x-tomoe-ndarray"},
        )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertTrue(d1["ok"])
        self.assertIn("987", d1["text"])
        self.assertFalse(d1["uses_oas_22268"])

        # JSON base64 detect
        ok_enc, png_buf = cv2.imencode(".png", sample)
        self.assertTrue(ok_enc)
        b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")
        r2 = client.post("/tomoe-ai/ocr/detect", json={"image_base64": b64})
        self.assertEqual(r2.status_code, 200)
        d2 = r2.json()
        self.assertTrue(d2["ok"])
        self.assertTrue(any("987" in it["ocr_text"] for it in d2["items"]))

        # OpenCV + OCR fused /tomoe-ai/vision/recognize on real screenshot
        p_exit = WORKSPACE / "data" / "evo_exit_dialog.png"
        if p_exit.is_file():
            r3 = client.post("/tomoe-ai/vision/recognize", json={"image_path": str(p_exit)})
            self.assertEqual(r3.status_code, 200)
            d3 = r3.json()
            self.assertTrue(d3["ok"])
            self.assertEqual(d3["page_guess"], "dialog_exit_battle")
            self.assertFalse(d3["uses_oas_22268"])

            r4 = client.post(
                "/tomoe-ai/vision/match",
                json={"image_path": str(p_exit), "assets": ["I_PREPARE_HIGHLIGHT", "I_CHECK_MAIN"]},
            )
            self.assertEqual(r4.status_code, 200)
            d4 = r4.json()
            self.assertTrue(d4["ok"])
            self.assertIn("I_PREPARE_HIGHLIGHT", d4["matches"])

    def test_standalone_local_ocr_fallback_in_stackvenv(self) -> None:
        from standalone.local_ocr import LocalOcrReader

        reader = LocalOcrReader(threads=2)
        sample = np.full((56, 200, 3), 245, dtype=np.uint8)
        cv2.putText(sample, "12/30", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
        rgb = cv2.cvtColor(sample, cv2.COLOR_BGR2RGB)
        res = reader(rgb)
        self.assertIsNotNone(res)
        self.assertIn("12/30", res[0].replace(" ", ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
