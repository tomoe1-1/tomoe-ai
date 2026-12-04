"""Legacy entrypoint, kept for compatibility: use tools/experiment.py.

The old train.py wrote models/model_v1.* directly, with a temporal split that
moved every time logs were added and included failed episodes as expert data.
That is no longer a valid production training path. This wrapper forwards to
the isolated experiment runner, which freezes a snapshot and never touches
models/ unless --promote is given explicitly.

Usage:
    python tools/train.py <log_dir_or_file> [--val-days D] [--test-days D]
                           [--model softmax|mlp] [--promote]

Examples:
    python tools/train.py C:\\...\\OAS\\...\\log
    python tools/train.py C:\\...\\log --val-days 2026-10-20 --test-days 2026-10-21
"""
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        print(__doc__)
        sys.exit(2)
    cmd = [sys.executable, "-B", str(WORKSPACE / "tools" / "experiment.py"),
           "--logs", sys.argv[1]]
    passthrough = sys.argv[2:]
    if "--val-days" not in passthrough and "--test-days" not in passthrough:
        passthrough.append("--auto")
    sys.exit(subprocess.call(cmd + passthrough))
