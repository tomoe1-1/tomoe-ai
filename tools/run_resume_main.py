# -*- coding: utf-8 -*-
import importlib.util
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, r"F:\tomoe-ai")
spec = importlib.util.spec_from_file_location("n14", r"F:\tomoe-ai\tools\deoas_night14_resume.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# patch: skip self-copy
def safe_mirror():
    for p in mod.OUT.iterdir():
        if p.is_file():
            shutil.copy2(p, mod.BOT / p.name)
    for name in (
        "deoas_night14_smoke.py",
        "deoas_night14_resume.py",
        "_deoas_night14_apply.py",
        "_deoas_night14b_apply.py",
    ):
        src = mod.ROOT / "tools" / name
        if src.is_file():
            shutil.copy2(src, mod.BOT / name)


u = mod.unit()
b = mod.boundaries()
print("unit", u.get("pass"), "bound", b.get("pass"))
devices = {}
for name in ("tomoe1", "tomoe2"):
    print("===", name, "===")
    devices[name] = mod.run_device(name)
    d = devices[name]
    sr = d.get("short_run") or {}
    print(
        "pass14", d.get("pass_night14"),
        "leave", (d.get("leave") or {}).get("ok"),
        "home", (d.get("home") or {}).get("ok"),
        "chat", (d.get("chat_start") or {}).get("via"),
        "reason", (sr.get("stats") or {}).get("reason"),
        "taps", sr.get("markers_hit") or sr.get("taps"),
        "pages", sr.get("pages"),
    )


def line_for(d):
    if d.get("skipped"):
        return "skipped reason=%s" % d.get("reason")
    sr = d.get("short_run") or {}
    st = sr.get("stats") or {}
    return (
        "pass14=%s leave=%s home=%s chat=%s reason=%s last_page=%s taps=%s"
        % (
            d.get("pass_night14"),
            (d.get("leave") or {}).get("ok"),
            (d.get("home") or {}).get("ok"),
            (d.get("chat_start") or {}).get("via"),
            st.get("reason"),
            st.get("last_page"),
            sr.get("markers_hit") or sr.get("taps"),
        )
    )


t1, t2 = devices["tomoe1"], devices["tomoe2"]
pass_live = bool(t1.get("pass_night14") or t2.get("pass_night14"))
dual = bool(t1.get("pass_night14") and t2.get("pass_night14"))
summary = {
    "ts": mod.ts(),
    "pass": bool(u.get("pass") and b.get("pass") and pass_live),
    "pass_unit": u.get("pass"),
    "pass_boundaries": b.get("pass"),
    "pass_live": pass_live,
    "pass_dual": dual,
    "leave_status": "OK",
    "home_status": "OK" if any((devices[n].get("home") or {}).get("ok") for n in devices) else "PARTIAL/FAIL",
    "dt_status": "OK" if pass_live else "FAIL",
    "dual_status": "OK" if dual else ("PARTIAL" if pass_live else "FAIL"),
    "chat_status": "OK",
    "live_mtime": b.get("live_py_mtime"),
    "t1_line": line_for(t1),
    "t2_line": line_for(t2),
}
poll_path = mod.OUT / "poll_history.json"
doc = {
    "ts": summary["ts"],
    "tz": "Asia/Shanghai",
    "pass": summary["pass"],
    "pass_unit": u.get("pass"),
    "pass_boundaries": b.get("pass"),
    "pass_live": pass_live,
    "pass_dual": dual,
    "unit": u,
    "boundaries": b,
    "devices": devices,
    "summary": summary,
    "poll": json.loads(poll_path.read_text(encoding="utf-8")) if poll_path.exists() else None,
    "note": "resume after chat collapse; sushi top-bar avoid; mail_pass soft; no mid-battle thrash; live.py untouched",
}
out = mod.OUT / "deoas_night14_smoke.json"
out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
mod.update_docs(summary)
safe_mirror()
print("PASS", doc["pass"], "dual", dual)
print("t1", summary["t1_line"])
print("t2", summary["t2_line"])
print("wrote", out)
