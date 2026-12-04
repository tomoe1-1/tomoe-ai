# -*- coding: utf-8 -*-
"""Probe RapidOCR with det on realm screens; find 式神/育成/寄 boxes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"F:\tomoe-ai")
from standalone.native_runner import NativePlayLoop

OUT = Path(r"F:\tomoe-ai\data\deoas_night16")
OUT.mkdir(parents=True, exist_ok=True)


def ocr_det(bgr, roi=None):
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(print_verbose=False)
    img = bgr
    ox = oy = 0
    if roi:
        x, y, w, h = roi
        img = bgr[y:y + h, x:x + w]
        ox, oy = x, y
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result, _ = engine(rgb)
    hits = []
    if not result:
        return hits
    for item in result:
        # item: [box, text, conf]
        box, text, conf = item[0], item[1], item[2]
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        cx = int((min(xs) + max(xs)) / 2) + ox
        cy = int((min(ys) + max(ys)) / 2) + oy
        hits.append({"text": text, "conf": float(conf), "center": [cx, cy],
                     "box": [[int(p[0] + ox), int(p[1] + oy)] for p in box]})
    return hits


def main():
    report = {}
    for name in ("tomoe1", "tomoe2"):
        loop = NativePlayLoop(name)
        loop.read_only = True
        img = loop.screenshot()
        loop.save_png(OUT / f"{name}_det_pre.png", img)
        full = ocr_det(img)
        keywords = ("式神", "育成", "寄", "结界", "智能", "放入", "确定", "确认", "可放置", "好友")
        interesting = [h for h in full if any(k in (h.get("text") or "") for k in keywords)]
        # also scan OAS ROI
        roi_hits = ocr_det(img, (500, 80, 300, 560))
        roi_int = [h for h in roi_hits if any(k in (h.get("text") or "") for k in keywords)]
        report[name] = {
            "full_n": len(full),
            "full_sample": full[:25],
            "interesting": interesting,
            "roi_interesting": roi_int,
            "roi_sample": roi_hits[:20],
        }
        print(name, "full", len(full), "interesting", interesting)
        print(name, "roi_int", roi_int)
        print(name, "full_sample", [h["text"] for h in full[:30]])
    (OUT / "debug_ocr_det.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
