import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.model_run_worker import _detect_engine_update_skip_point


def _box_item(text: str, x: int, y: int, w: int, h: int):
    return types.SimpleNamespace(
        ocr_text=text,
        box=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
    )


class LoginEngineUpdateDismissTests(unittest.TestCase):
    def test_detects_skip_button_when_context_and_button_present(self):
        items = [
            _box_item("提示", 232, 35, 55, 32),
            _box_item("发现全新的引擎版本！更新包大小为51.4", 59, 87, 355, 18),
            _box_item("暂不更新", 104, 243, 95, 29),
            _box_item("后台下载", 327, 244, 95, 26),
        ]
        pt = _detect_engine_update_skip_point(None, ocr_results=items)
        self.assertEqual(pt, (380 + 152, 200 + 258))

    def test_ignores_normal_screens_without_update_context(self):
        items = [
            _box_item("暂不更新", 104, 243, 95, 29),
        ]
        self.assertIsNone(_detect_engine_update_skip_point(None, ocr_results=items))

    def test_real_tomoe2_popup_screenshot(self):
        snap = Path(
            r"C:\Users\12296\.gemini\antigravity\brain\2b483bf4-340b-4913-8796-42bee5799875\scratch\tomoe2_now.png"
        )
        if not snap.is_file():
            self.skipTest("live capture not available")
        oas_root = str(ROOT / "oas_embedded")
        if oas_root not in sys.path:
            sys.path.append(oas_root)
        import cv2

        img_rgb = cv2.cvtColor(cv2.imread(str(snap)), cv2.COLOR_BGR2RGB)
        pt = _detect_engine_update_skip_point(img_rgb)
        self.assertIsNotNone(pt)
        x, y = pt
        self.assertTrue(460 <= x <= 600, f"unexpected x={x}")
        self.assertTrue(430 <= y <= 485, f"unexpected y={y}")


if __name__ == "__main__":
    unittest.main()
