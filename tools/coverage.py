"""Coverage audit: every OAS task vs what the logs actually contain.

Usage:
    python tools/coverage.py <oas_repo> <log_dir>

Read-only on the OAS repo: lists tasks/ directories and cross-references
them with episode task names parsed from the logs.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.episodes import segment
from trace.parse import parse_file

# tasks/ entries that are infrastructure, not runnable activities
NON_TASKS = {
    "GameUi", "GotoMain", "Restart", "Script", "Utils", "Component",
    "base_task.py", "__pycache__",
}


def main(args) -> int:
    repo, log_dir = Path(args[0]), Path(args[1])
    all_dirs = sorted(p.name for p in (repo / "tasks").iterdir() if p.is_dir())
    activities = [d for d in all_dirs if d not in NON_TASKS]

    episodes = []
    logs = sorted(log_dir.glob("*_tomoe*.txt"))
    for path in logs:
        episodes.extend(segment(parse_file(path)))
    seen = Counter(ep.task for ep in episodes)

    covered = {t: seen.get(t, 0) for t in activities if seen.get(t)}
    missing = [t for t in activities if not seen.get(t)]
    extra = [t for t in seen if t not in activities]  # infra tasks that ran

    print(f"OAS tasks/ dirs : {len(all_dirs)} ({len(activities)} activities "
          f"+ {len(all_dirs) - len(activities)} infra)")
    print(f"logs            : {len(logs)} files, {len(episodes)} episodes")
    print(f"covered         : {len(covered)}/{len(activities)} activities")
    print()
    print("--- covered (episodes) ---")
    for t, n in sorted(covered.items(), key=lambda kv: -kv[1]):
        print(f"  {t:28s} {n:5d}")
    print()
    print(f"--- MISSING ({len(missing)}) — no data in logs ---")
    for t in missing:
        print(f"  {t}")
    if extra:
        print()
        print(f"--- infra tasks seen in logs: {', '.join(sorted(extra))}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
