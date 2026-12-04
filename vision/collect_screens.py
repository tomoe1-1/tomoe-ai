"""Collect screenshots from the emulator for the vision line.

READ-ONLY: uses `adb screencap` to grab frames. Never clicks, never drives
the device — safe to run while the user's OAS is idle (avoid running it at
the exact moment OAS holds the adb connection to prevent a transient adb
contention; screenshots themselves don't touch the live game state).

This only produces RAW images. Labelling (page class / control boxes / OCR
text) is described in LABELING.md and done by the user side.

Usage:
    # one-shot:
    python vision/collect_screens.py --out datasets/screenshots/raw --n 50
    # timed capture every 3s for 5 min:
    python vision/collect_screens.py --out datasets/screenshots/raw --every 3 --minutes 5
"""
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

DEFAULT_DEVICE = "127.0.0.1:62001"  # 常见模拟器端口；按你环境改或留空自动


def adb(args, device=None, timeout=30):
    cmd = ["adb"]
    if device:
        cmd += ["-s", device]
    cmd += args
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def grab(device, out_dir: Path, idx: int) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"shot_{idx:05d}.png"
    try:
        # exec-out 直接输出 PNG 二进制
        r = adb(["exec-out", "screencap", "-p"], device=device, timeout=30)
        if r.returncode != 0 or not r.stdout:
            return False
        p.write_bytes(r.stdout)
        return True
    except Exception as e:
        print(f"  grab failed: {e}")
        return False


def main(argv) -> int:
    device = DEFAULT_DEVICE
    out = WORKSPACE / "datasets" / "screenshots" / "raw"
    n, every, minutes = 50, 0, 0
    if "--device" in argv:
        device = argv[argv.index("--device") + 1]
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    if "--n" in argv:
        n = int(argv[argv.index("--n") + 1])
    if "--every" in argv:
        every = float(argv[argv.index("--every") + 1])
    if "--minutes" in argv:
        minutes = float(argv[argv.index("--minutes") + 1])

    # 探测 adb 是否可用 / 设备在线
    try:
        r = adb(["devices"], timeout=15)
        print("adb devices:\n" + r.stdout.decode(errors="replace"))
    except Exception as e:
        print(f"adb 不可用: {e}\n请先安装 Android platform-tools 并连接模拟器。")
        return 2

    ok = 0
    if every > 0 and minutes > 0:
        total = int(minutes * 60 / every)
        print(f"timed capture: every {every}s for {minutes}min (~{total} shots) -> {out}")
        for i in range(total):
            if grab(device, out, i):
                ok += 1
            time.sleep(every)
    else:
        print(f"one-shot: {n} shots -> {out}")
        for i in range(n):
            if grab(device, out, i):
                ok += 1
    print(f"done: {ok} screenshots saved to {out}")
    print("下一步: 按 LABELING.md 标注（页面类别放入 train/<class>/, val/<class>/）。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
