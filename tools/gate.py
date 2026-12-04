"""Per-task safety gate, generated from a frozen held-out experiment.

The old gate.py trained model_v2 and overwrote models/gate_report.json before
any promotion decision. This wrapper forwards to tools/experiment.py, which
trains and evaluates in experiments/<run_id>/.

Usage:
    python tools/gate.py <oas_repo> <log_dir> [--promote]

- default: evaluate only; nothing in models/ changes
- --promote: run the full promotion decision and update model_v2 atomically
"""
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    oas, logs = argv[0], argv[1]
    extra = argv[2:]
    cmd = [sys.executable, "-B", str(WORKSPACE / "tools" / "experiment.py"),
           "--logs", logs, "--oas", oas, "--auto"]
    if "--promote" in extra:
        cmd.append("--promote")
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
