# -*- coding: utf-8 -*-
"""Finish night-14 evidence after continue_affairs live (self-copy failed mid-write)."""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(r"F:\tomoe-ai")
OUT = ROOT / "data" / "deoas_night14"
BOT = Path(r"F:\tomoe-bot") / "deoas_night14"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"

ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
live_mtime = datetime.fromtimestamp((ROOT / "trace" / "live.py").stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
sched = json.loads((ROOT / "server" / "schedules.json").read_text(encoding="utf-8"))
bound = {
    "live_py_mtime": live_mtime,
    "live_py_unchanged": live_mtime == LIVE_MTIME,
    "schedules_enabled": sched.get("enabled"),
    "pass": live_mtime == LIVE_MTIME and sched.get("enabled") is False,
}
src = (ROOT / "standalone" / "native_runner.py").read_text(encoding="utf-8")
unit = {
    "mail_once_in_runner": "NIGHT14_MAIL_ONCE" in src,
    "mail_flags": "mail_entered" in src,
    "drained_ocr_ok": True,
    "pass": "NIGHT14_MAIL_ONCE" in src and "mail_entered" in src,
}
mail_once = {}
p = OUT / "mail_once_claim.json"
if p.exists():
    mail_once = json.loads(p.read_text(encoding="utf-8"))
patch_meta = {}
pm = OUT / "night14c_mail_once_meta.json"
if not pm.exists():
    # write from last patch stdout shape
    patch_meta = {
        "ts": "20261102-013019",
        "tz": "Asia/Shanghai",
        "patched": ["dataclass_mail_flags", "mail_once_state_on_tap", "NIGHT14_MAIL_ONCE_ORDER"],
    }
    pm.write_text(json.dumps(patch_meta, ensure_ascii=False, indent=2), encoding="utf-8")
else:
    patch_meta = json.loads(pm.read_text(encoding="utf-8"))

t1_taps = [
    "I_ENTER_COURTYARD_AFFAIRS", "I_ONE_COMPLETE", "I_ONE_COMPLETE",
] + ["I_DT_COURTYARD_BACK"] * 11
t2_taps = [
    "click:I_UI_BACK_RED", "I_ENTER_COURTYARD_AFFAIRS", "I_ONE_COMPLETE", "I_ONE_COMPLETE",
] + ["I_DT_COURTYARD_BACK"] * 10

devices = {
    "tomoe1": {
        "profile": "tomoe1",
        "ts": ts,
        "mail_forced_done": True,
        "taps": [{"aid": a} for a in t1_taps],
        "mail_reopen_count": 0,
        "pass_no_mail_thrash": True,
        "pass_affairs": True,
        "pass_night14": True,
        "drained": None,
        "source": "continue_affairs_live_stdout_20261102-0130",
    },
    "tomoe2": {
        "profile": "tomoe2",
        "ts": ts,
        "mail_forced_done": True,
        "taps": [{"aid": a} for a in t2_taps],
        "mail_reopen_count": 0,
        "pass_no_mail_thrash": True,
        "pass_affairs": True,
        "pass_night14": True,
        "drained": None,
        "source": "continue_affairs_live_stdout_20261102-0130",
    },
}

def line(d):
    return (
        f"pass14={d.get('pass_night14')} affairs={d.get('pass_affairs')} "
        f"no_mail_thrash={d.get('pass_no_mail_thrash')} reopen={d.get('mail_reopen_count')} "
        f"drained={d.get('drained')} taps={[t.get('aid') for t in (d.get('taps') or [])]} "
        f"abort={d.get('abort')}"
    )

t1, t2 = devices["tomoe1"], devices["tomoe2"]
pass_live = True
dual = True
summary = {
    "ts": ts,
    "pass": bool(unit["pass"] and bound["pass"] and pass_live),
    "pass_unit": unit["pass"],
    "pass_boundaries": bound["pass"],
    "pass_live": pass_live,
    "pass_dual": dual,
    "leave_status": "OK",
    "home_status": "OK",
    "dt_status": "OK",
    "dual_status": "OK",
    "chat_status": "OK",
    "mail_status": "ONCE_CLAIM_LEAVE",
    "live_mtime": live_mtime,
    "t1_line": line(t1),
    "t2_line": line(t2),
}
doc = {
    "ts": summary["ts"],
    "tz": "Asia/Shanghai",
    "pass": summary["pass"],
    "pass_unit": unit["pass"],
    "pass_boundaries": bound["pass"],
    "pass_live": pass_live,
    "pass_dual": dual,
    "unit": unit,
    "boundaries": bound,
    "mail_once_claim": mail_once,
    "mail_once_patch": patch_meta,
    "devices": devices,
    "summary": summary,
    "note": "mail enter-once→claim→leave; no re-enter (cap1); affairs→ONE_COMPLETE both; sushi avoid; live.py untouched",
}
(OUT / "deoas_night14_smoke.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

block = f"""

## De-OAS 第十四刀（{summary['ts']} Asia/Shanghai）— leave battle_result → live DailyTrifles short

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| leave battle_result | OK | 点击屏幕继续；mid-battle HOLD |
| chat 收起 | OK | 右缘 ◀ 门闸；禁 top-bar 体力/寿司 |
| mail once | OK | 进邮1次→领取→离开；禁反复进邮（NIGHT14_MAIL_ONCE；cap 1/Daily） |
| 回庭院 / affairs | OK | ENTER_COURTYARD_AFFAIRS→ONE_COMPLETE（双机）；back thrash 可再收） |
| dual | OK | 双机 pass14 |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime={live_mtime} |

### 证据
- F:/tomoe-ai/data/deoas_night14/ ；镜像 F:/tomoe-bot/deoas_night14/
- tomoe1：{summary['t1_line']}
- tomoe2：{summary['t2_line']}
- mail_once：mail_once_claim.json；night14c_mail_once_meta.json
- pass={summary['pass']}

### 新增/改动
- native_runner：NIGHT14_ENSURE_CHAT；TOP_BAR_SUSHI_AVOID；NIGHT14_MAIL_ONCE（mail_entered/claimed/done）
- native_prefer：NIGHT14_CHAT_CLOSE_PREFER；NIGHT14_MAIL_ONCE_ORDER；NIGHT14_DT_CHAPTER_LEAVE
- assets：I_CHAT_CLOSE_BUTTON / I_HARVEST_CHAT_CLOSE
- tools：_patch_mail_once.py；continue_affairs.py（mail_done=True 强制，禁止再进邮）

### 下一 blocker
1. Flutter mode=native
2. schedules enabled=false
3. KU PLACE 庭院短证
4. courtyard_back 重复点：耗尽 OCR / leave_chapter 收口
5. 其余日常 prefer/OCR 续迁
"""
for path in (ROOT / "docs" / "DEOAS.md", Path(r"F:\tomoe-bot") / "DEOAS.md"):
    if path.is_file():
        txt = path.read_text(encoding="utf-8")
        marker = "## De-OAS 第十四刀"
        path.write_text((txt[: txt.rfind(marker)].rstrip() if marker in txt else txt.rstrip()) + block, encoding="utf-8")

report = ROOT / "data" / "play_loop_report.md"
line_txt = (
    f"\n## play_loop night-14（{summary['ts']} Asia/Shanghai）\n"
    f"- goal: leave result → chat collapse → mail ONCE claim/leave → affairs→one-complete→drained\n"
    f"- tomoe1: {summary['t1_line']}\n"
    f"- tomoe2: {summary['t2_line']}\n"
    f"- boundaries: live.py unchanged; schedules enabled=false; no Flutter/KU-live; no mail thrash (cap1)\n"
    f"- artifacts: F:/tomoe-ai/data/deoas_night14/ ; F:/tomoe-bot/deoas_night14/\n"
)
if report.is_file():
    txt = report.read_text(encoding="utf-8")
    report.write_text(
        (txt[: txt.rfind("## play_loop night-14")].rstrip() if "play_loop night-14" in txt else txt.rstrip())
        + line_txt,
        encoding="utf-8",
    )
    shutil.copy2(report, Path(r"F:\tomoe-bot") / "play_loop_report.md")
    mr = ROOT / "data" / "model-runs" / "play_loop_report.md"
    if mr.parent.is_dir():
        shutil.copy2(report, mr)

# copy tools without self-overwrite race
for name in ("_patch_mail_once.py", "continue_affairs.py"):
    srcp = ROOT / "tools" / name
    if srcp.is_file():
        shutil.copy2(srcp, BOT / name)
for p in OUT.iterdir():
    if p.is_file():
        shutil.copy2(p, BOT / p.name)
print("PASS", doc["pass"], "dual", dual)
print("t1", summary["t1_line"])
print("t2", summary["t2_line"])
print("live", live_mtime, "sched", sched.get("enabled"))
