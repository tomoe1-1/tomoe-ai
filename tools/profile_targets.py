"""Profile click-target naming variants in the training data.

Groups targets that collapse under simple normalization rules, to design
the canonical-name mapping. Usage: python tools/profile_targets.py <log_dir>
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.episodes import segment
from trace.pairs import extract_pairs
from trace.parse import parse_file

# candidate normalizers: strip known prefixes and trailing _NN profile markers
_PREFIXES = ("MAIN17_", "PAGE_", "UI_", "VERSION_", "MAIN_")
_SUFFIX = re.compile(r"_\d+$")


def norm(name: str) -> str:
    n = name
    for p in _PREFIXES:
        if n.startswith(p):
            n = n[len(p):]
            break
    n = _SUFFIX.sub("", n)
    return n


def main(args) -> int:
    log_dir = Path(args[0])
    counts = defaultdict(int)
    for path in sorted(log_dir.glob("*_tomoe*.txt")):
        for ep in segment(parse_file(path)):
            for p in extract_pairs(ep):
                if p.action_target:
                    counts[p.action_target] += 1
    print(f"distinct targets: {len(counts)}")

    groups = defaultdict(list)
    for name, n in counts.items():
        groups[norm(name)].append((name, n))
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    print(f"normalized groups: {len(groups)}, multi-variant groups: {len(multi)}")
    print("--- multi-variant groups (variant, count) ---")
    for k, variants in sorted(multi.items(), key=lambda kv: -sum(n for _, n in kv[1]))[:25]:
        vs = ", ".join(f"{name}({n})" for name, n in sorted(variants, key=lambda x: -x[1]))
        print(f"  {k:34s} <- {vs}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
