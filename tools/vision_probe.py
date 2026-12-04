"""Read-only live probe: adb screencap -> POST page_server -> report.

No clicks, no OAS import; byte-exact pipeline identical to
tools/screenshot_capture.py (subprocess binary stdout).

Usage:
    python tools/vision_probe.py                    # both serials
    python tools/vision_probe.py --serial 127.0.0.1:16448 --save out.png
"""
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
ADB = WORKSPACE / "standalone" / "bin" / "adb.exe"
URL = "http://127.0.0.1:25071/page"
DEFAULT_SERIALS = ("127.0.0.1:16384", "127.0.0.1:16448")


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", action="append",
                    help="device serial (repeatable; default both tomoe)")
    ap.add_argument("--save", help="save the png of the FIRST probed serial "
                                   "to this path for human review")
    args = ap.parse_args(argv)
    serials = tuple(args.serial) if args.serial else DEFAULT_SERIALS

    saved = False
    for serial in serials:
        try:
            r = subprocess.run([str(ADB), "-s", serial, "exec-out",
                                "screencap", "-p"],
                               capture_output=True, timeout=30)
            png = r.stdout
            ok = png.startswith(b"\x89PNG\r\n\x1a\n")
            print(f"{serial}: {len(png)} bytes png_magic={'OK' if ok else 'BAD'}")
            if not ok:
                continue
            if args.save and not saved:
                Path(args.save).write_bytes(png)
                print(f"   saved -> {args.save}")
                saved = True
            req = urllib.request.Request(URL, data=png, method="POST",
                                         headers={"Content-Type": "image/png"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                result = resp.read().decode("utf-8")
            print(f"   -> {result}")
        except Exception as exc:
            print(f"{serial}: probe failed {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
