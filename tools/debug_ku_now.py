# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, r"F:\tomoe-ai")
from standalone.native_runner import NativePlayLoop
from standalone.match import match_asset

OUT = Path(r"F:\tomoe-ai\data\deoas_night16")
OUT.mkdir(parents=True, exist_ok=True)
for name in ("tomoe1", "tomoe2"):
    loop = NativePlayLoop(name)
    loop.read_only = True
    loop.task = "KekkaiUtilize"
    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_debug_now.png", img)
    g = loop.guess_page(img)
    print("===", name, "page", g.get("page"), "mark", g.get("night16_mark"))
    for aid in [
        "I_REALM_SHIN", "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2", "I_AUTO_FILL",
        "I_RS_RECORDS_SHIKI", "I_KU_GUILD_REALM", "I_U_ENTER_REALM", "I_UI_BACK_YELLOW",
        "I_DETECT_EMPTY_1", "I_CHECK_GUILD", "I_CHECK_MAIN",
    ]:
        try:
            m = match_asset(img, aid)
            print(f"  {aid}: ok={m.get('ok')} score={round(float(m.get('score') or 0),3)} center={m.get('center')}")
        except Exception as e:
            print(" ", aid, e)
    for kw, roi in [
        ("式神", (400, 100, 480, 500)),
        ("式神", (556, 174, 191, 437)),
        ("育成", (400, 100, 480, 500)),
        ("结界", (60, 8, 400, 60)),
        ("寄", (1000, 40, 260, 220)),
    ]:
        loc = loop.ocr_locate_keyword(img, kw, roi, grid=(4, 3))
        print(f"  OCR {kw} roi={roi} ok={loc.get('ok')} text={loc.get('text')!r} center={loc.get('center')}")
        if not loc.get("ok"):
            nonempty = [h for h in (loc.get("hits") or []) if h.get("text")]
            print("    tiles", nonempty[:8])
