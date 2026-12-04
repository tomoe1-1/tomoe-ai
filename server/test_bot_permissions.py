"""Bot 实时截图识图、直接安全操作与遇卡自愈权限单元测试。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from server.bot_permissions import (
    capture_and_recognize,
    get_permissions,
    self_heal_screen,
    set_permissions,
)
from server.grounded_chat import GroundedChat


class DummyDevice:
    def __init__(self):
        self.taps = []
        self.step = 0

    def screenshot(self):
        self.step += 1
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[:, :, 0] = (self.step * 40) % 255
        return img

    def tap(self, x, y):
        self.taps.append((x, y))


class TestBotPermissions(unittest.TestCase):
    def test_permissions_default_false_and_self_heal_requires_grant(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "perms.json"
            perms = get_permissions(p)
            self.assertFalse(perms["screenshot_vision"])
            self.assertFalse(perms["direct_game_op"])
            self.assertFalse(perms["auto_self_heal"])

            denied_cap = capture_and_recognize("tomoe1", perm_path=p)
            self.assertFalse(denied_cap["ok"])
            self.assertIn("permission_denied", denied_cap["error"])

            denied_heal = self_heal_screen("tomoe1", perm_path=p, use_lease=False)
            self.assertFalse(denied_heal["ok"])
            self.assertIn("permission_denied", denied_heal["error"])

    def test_capture_and_self_heal_respects_action_policy(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "perms.json"
            set_permissions(screenshot_vision=True, direct_game_op=True, auto_self_heal=True, path=p)
            dev = DummyDevice()

            def fake_match(img, asset_id):
                if asset_id == "I_EVOZONE_FIRE":
                    return {"ok": True, "score": 0.95, "center": [1180, 620]}
                if asset_id == "I_UI_BACK_YELLOW":
                    return {"ok": True, "score": 0.91, "center": [48, 52]}
                if asset_id == "I_S_BUY_UP":
                    return {"ok": True, "score": 0.99, "center": [500, 500]}
                return {"ok": False, "score": 0.1}

            cap = capture_and_recognize(
                "tomoe1",
                perm_path=p,
                device_factory=lambda prof, read_only=True: dev,
                matcher=fake_match,
            )
            self.assertTrue(cap["ok"])
            self.assertEqual(cap["page_guess"], "page_awake_zones")
            self.assertTrue(any(b["label"] == "click:I_UI_BACK_YELLOW" for b in cap["visible_safe_buttons"]))

            heal = self_heal_screen(
                "tomoe1",
                max_clicks=1,
                perm_path=p,
                device_factory=lambda prof, read_only=False: dev,
                matcher=fake_match,
                use_lease=False,
            )
            self.assertTrue(heal["ok"])
            self.assertEqual(len(heal["actions_taken"]), 1)
            self.assertEqual(heal["actions_taken"][0]["target"], "click:I_UI_BACK_YELLOW")
            self.assertTrue(heal["actions_taken"][0]["changed"])
            self.assertEqual(dev.taps, [(48, 52)])

    def test_chat_grant_and_revoke_permissions(self):
        class DummyMgr:
            def list(self):
                return []

            def get(self, rid):
                return None

        with tempfile.TemporaryDirectory() as td:
            # 临时隔离全局 PERM_PATH 避免污染真实配置
            import server.bot_permissions as bp
            old_perm = bp.PERM_PATH
            bp.PERM_PATH = Path(td) / "bot_permissions.json"
            try:
                rows = lambda: [{"task": "AreaBoss", "name": "地域鬼王", "verdict": "READY"}]
                chat = GroundedChat(DummyMgr(), rows, "fake", Path(td) / "chat.json", relay=lambda p: {"reply": "ok"})
                res = chat.reply("给你截图或画面识别权限，给你直接操作游戏的权限")
                self.assertEqual(res["kind"], "permissions_updated")
                self.assertTrue(res["permissions"]["screenshot_vision"])
                self.assertTrue(res["permissions"]["direct_game_op"])
                self.assertTrue(res["permissions"]["auto_self_heal"])

                rev = chat.reply("收回直接操作权限")
                self.assertEqual(rev["kind"], "permissions_updated")
                self.assertFalse(rev["permissions"]["direct_game_op"])
            finally:
                bp.PERM_PATH = old_perm

    def test_http_bot_permissions_endpoint(self):
        from server.app import app

        client = TestClient(app)
        r = client.get("/tomoe-ai/bot/permissions")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
