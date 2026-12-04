"""One-shot: score OAS I_UI_BACK_YELLOW template against today's guild frames.

Root-cause probe for the page_guild->page_main exit failures: the transition
asset (RuleImage, threshold 0.8, roi_front 26,17,47,46) must appear() before
the navigator will click it. No click lines in the 11:23:43-49 window mean
appear() kept failing. This script measures the actual NCC score per frame.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OAS = r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install"
TMPL = Path(OAS) / "tasks" / "GlobalGame" / "ui" / "ui_ui_back_yellow.png"
ROI = (26, 17, 47, 46)  # x, y, w, h — asset's search region
FRAMES = [
    ("FAIL 112352 expanded-banner", Path(
        r"F:\tomoe-ai\datasets\screenshots\2026-10-27"
        r"\112352_992_task_failed_KekkaiUtilize_e96f53b5.png")),
    ("FAIL 111006 ryou-toppa", Path(
        r"F:\tomoe-ai\datasets\screenshots\2026-10-27"
        r"\111006_681_task_failed_RyouToppa_a9340e8e.png")),
    ("OK   112449 after-recovery", Path(
        r"F:\tomoe-ai\datasets\screenshots\2026-10-27"
        r"\112449_496_page_arrived_KekkaiUtilize_37ce24cd.png")),
    ("OK   112303 normal-enter", Path(
        r"F:\tomoe-ai\datasets\screenshots\2026-10-27"
        r"\112303_617_page_arrived_KekkaiUtilize_2d358c3b.png")),
]


def main() -> int:
    img_t = np.asarray(Image.open(TMPL).convert("L"), dtype=np.float32) / 255.0
    print("template shape:", img_t.shape)
    x, y, w, h = ROI
    t = img_t - img_t.mean()
    tn = np.sqrt((t * t).sum()) + 1e-6
    th, tw = t.shape
    for name, path in FRAMES:
        img = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        roi = img[y:y + h + 8, x:x + w + 8]
        best, pos = -1.0, None
        for dy in range(roi.shape[0] - th + 1):
            for dx in range(roi.shape[1] - tw + 1):
                win = roi[dy:dy + th, dx:dx + tw]
                wm = win - win.mean()
                d = float((wm * t).sum() / (np.sqrt((wm * wm).sum()) * tn))
                if d > best:
                    best, pos = d, (dx + x, dy + y)
        verdict = "MATCH" if best >= 0.8 else "MISS"
        print(f"{name}: ncc={best:.3f} [{verdict}] at {pos}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
