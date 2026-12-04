"""discovery.py 离线回归测试 — 不依赖 vision 服务/OAS/网络。

运行（在 F:/tomoe-ai 下）：
    & .stackvenv-313/Scripts/python.exe -m unittest server.test_discovery -v
"""
from __future__ import annotations

import base64
import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

try:
    from server import discovery  # 从 F:/tomoe-ai 根目录运行
except ModuleNotFoundError:  # 从 server/ 目录运行
    import discovery


def _png(color=(30, 60, 90), size=(1280, 720)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = discovery.CANDIDATES
        discovery.CANDIDATES = Path(self._tmp.name) / "candidates.jsonl"
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        self.app = FastAPI()
        discovery.attach_routes(self.app)
        self.client = TestClient(self.app)

    def tearDown(self):
        discovery.CANDIDATES = self._orig
        self._tmp.cleanup()

    # ---- 核心判定 ---------------------------------------------------------
    def test_analyze_vision_offline_uses_heuristic(self):
        # TOMOE_VISION_PAGE_URL 未设置/不可达 -> 走启发式，不抛异常
        res = discovery.analyze(_png(color=(1, 1, 1)))
        self.assertEqual(res["source"], "heuristic")
        self.assertIn("ood", res)
        self.assertTrue(res["ood"])  # 近纯色应被标记可疑

    def test_analyze_normal_image_not_ood(self):
        # 正常分辨率 + 有纹理的图，启发式不报可疑
        import random
        random.seed(0)
        im = Image.new("RGB", (1280, 720))
        im.putdata([(random.randint(0, 255), random.randint(0, 255),
                     random.randint(0, 255)) for _ in range(1280 * 720 // 64 * 64)])
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        res = discovery.analyze(buf.getvalue())
        self.assertFalse(res["ood"])

    def test_observe_dedup_by_sha256(self):
        data = _png()
        r1 = discovery.observe(data)
        r2 = discovery.observe(data)
        self.assertTrue(r1["recorded"])
        self.assertFalse(r2["recorded"])
        self.assertEqual(len(discovery._load_candidates()), 1)

    # ---- HTTP 路由 --------------------------------------------------------
    def test_http_observe_and_list(self):
        resp = self.client.post("/tomoe-ai/discovery/observe",
                                json={"png_base64": base64.b64encode(_png()).decode()})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("sha256", body)
        listed = self.client.get("/tomoe-ai/discovery/candidates").json()
        self.assertEqual(listed["count"], 1)

    def test_http_confirm_and_reject(self):
        self.client.post("/tomoe-ai/discovery/observe",
                         json={"png_base64": base64.b64encode(_png()).decode()})
        row = discovery._load_candidates()[0]
        sha8 = row["id"]
        r = self.client.post(f"/tomoe-ai/discovery/candidates/{sha8}/confirm",
                             json={"label": "page_new_activity"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "confirmed")
        self.assertEqual(r.json()["label"], "page_new_activity")
        r = self.client.post(f"/tomoe-ai/discovery/candidates/{sha8}/reject")
        self.assertEqual(r.json()["status"], "rejected")

    def test_http_confirm_unknown_404(self):
        r = self.client.post("/tomoe-ai/discovery/candidates/deadbeef/confirm",
                             json={"label": "x"})
        self.assertEqual(r.status_code, 404)

    def test_http_observe_bad_body_400(self):
        r = self.client.post("/tomoe-ai/discovery/observe", json={})
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
