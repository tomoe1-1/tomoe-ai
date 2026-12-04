"""Replay-live validation: drive the REAL LiveRunner against recorded
episodes with a fake device — no emulator required.

What this proves (that dry-run cannot):
    the full execution path — state building -> prediction -> asset
    resolution (resolve_rule against the task's REAL assets) -> dispatch
    (click/swipe/random-tap/settlement-handler) -> stats/events/circuit
    breaker — using the real ScriptTask class and the real OAS imports.

Pages are teacher-forced from the recorded timeline (environment response);
actions are the model's own (closed loop). Each action is compared with the
recorded ground truth using runtime-behaviour equivalence.

Usage:
    python tools/replay_live.py <Task|ALL> [--oas <repo>] [--logs <dir>]
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
MODEL_DIR = WORKSPACE / "models"
DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")

sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

import numpy as np  # noqa: E402

from trace.episodes import segment  # noqa: E402
from trace.model import PolicyModel  # noqa: E402
from trace.pairs import extract_pairs  # noqa: E402
from trace.parse import parse_file  # noqa: E402
from trace.replay import load_pairs_by_task  # noqa: E402


def exec_equiv(label):
    if label is None:
        return None
    if "RANDOM_CLICK" in label:
        return "EXEC:RANDOM_TAP"
    if label.endswith("SETTLEMENT_CONTINUE") or label.endswith("SETTLEMENT_RESULT_CONTINUE"):
        return "EXEC:SETTLEMENT"
    return label


class FakeDevice:
    """Minimal device stand-in: records inputs, serves a static frame."""

    def __init__(self):
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.clicks = []

    def click(self, x, y, **kw):
        self.clicks.append((x, y))

    def screenshot(self):
        return self.image


class _DummySettlementClick:
    name = "SETTLEMENT_HANDLER"


def build_replay_task(task, oas_repo, config_name, holder):
    """Factory for LiveRunner: real ScriptTask class + fake device, with
    page/asset calls served from the recorded pairs in `holder`."""
    os.chdir(oas_repo)
    if str(oas_repo) not in sys.path:
        sys.path.insert(0, str(oas_repo))
    from script import Script
    s = Script(config_name)

    spec = importlib.util.spec_from_file_location(
        f"replay_{task}", oas_repo / "tasks" / task / "script_task.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fake = FakeDevice()
    runner = mod.ScriptTask(config=s.config, device=fake)
    executed = []

    def next_page(*a, **k):
        pairs = holder["pairs"]
        i = holder["i"]
        holder["i"] = i + 1
        return pairs[i].page if i < len(pairs) else None

    runner.screenshot = lambda *a, **k: None
    runner.get_current_page = next_page
    runner.click = lambda rule, *a, **k: executed.append(
        ("click", getattr(rule, "name", str(rule))))
    runner.swipe = lambda rule, *a, **k: executed.append(
        ("swipe", getattr(rule, "name", str(rule))))
    fake.click = lambda x, y, **kw: executed.append(("random_tap", f"({x},{y})"))
    if hasattr(runner, "check_area"):
        def fake_check(i, *a, **k):
            cur = holder.get("current")
            if cur is None:
                return True
            return not ((cur.area_mask >> i) & 1)
        runner.check_area = fake_check

    # settlement handler -> dummy click (records as executed)
    import tasks.GameUi.settlement_prompt as sp
    sp.settlement_continue_click = lambda t: _DummySettlementClick()
    return runner, executed


def run_task_replay(task, pairs, oas_repo, model, config_name="tomoe1"):
    """One replay run over the task's recorded pairs.

    Mode A (teacher-forced state): the recorded state drives the model, so
    the comparison isolates prediction + execution-machinery quality.
    Mode B (closed loop): LiveRunner tracks its own state from its own
    actions — reported separately as `closed` to show drift behaviour.
    """
    from trace.live import LiveRunner
    from trace.pairs import Pair

    holder = {"pairs": pairs, "i": 0, "current": None}

    def state_provider(i):
        if i >= len(pairs):
            return None
        p = pairs[i]
        holder["current"] = p
        return Pair(task=task, page=p.page, prev_target=p.prev_target,
                    steps_in_page=p.steps_in_page, last_changed=p.last_changed,
                    action_kind="click", action_target=None, x=0, y=0,
                    last_ocr=p.last_ocr, ocr_miss_in_page=p.ocr_miss_in_page,
                    episode_step=p.episode_step,
                    last_chip_round=p.last_chip_round,
                    battle_count=p.battle_count, area_mask=p.area_mask)

    def run_once(use_provider):
        holder["i"] = 0
        holder["current"] = None
        events = []

        def sink(ev):
            events.append(ev)

        def factory(script):
            return build_replay_task(task, oas_repo, config_name, holder)[0]

        runner = LiveRunner(task, oas_repo, config_name, model=model, sink=sink,
                            task_factory=factory,
                            state_provider=state_provider if use_provider else None,
                            continue_on_abstain=use_provider,
                            circuit_breaker=not use_provider,
                            unsupported_limit=10000 if use_provider else 20)
        stats = runner.run(max_actions=len(pairs) + 5)
        # The model LiveRunner actually used (self.model): it may have routed
        # to the per-task specialist when we passed model=None, so use the
        # real model for ground-truth instead of the placeholder we passed in.
        real_model = runner.model
        matched = total = 0
        first_mismatch = None
        for ev in events:
            if ev.get("type") != "action":
                continue
            i = ev.get("i", 0)
            if i >= len(pairs):
                continue
            total += 1
            want = real_model.featurizer.label(pairs[i])
            got = ev.get("label")
            if exec_equiv(got) == exec_equiv(want):
                matched += 1
            elif first_mismatch is None:
                first_mismatch = (i, want, got)
        return {"matched": matched, "total": total, "stats": stats,
                "first_mismatch": first_mismatch}

    forced = run_once(True)
    closed = run_once(False)
    return {"n": len(pairs), "forced": forced, "closed": closed}


def main(argv) -> int:
    oas_repo = DEFAULT_OAS
    if "--oas" in argv:
        oas_repo = Path(argv[argv.index("--oas") + 1])
    logs = oas_repo / "log"
    if "--logs" in argv:
        logs = Path(argv[argv.index("--logs") + 1])
    target = argv[0] if argv else "ALL"

    model = PolicyModel.load(MODEL_DIR, 2)
    print(f"model_v2 loaded ({model.n_labels} labels)")

    if target == "ALL":
        # one subprocess per task: loading many OAS task modules into one
        # process leaks global state (asset registries, device stubs) and
        # eventually hard-crashes. Subprocess isolation matches how the real
        # system runs (one task per process).
        by_task = load_pairs_by_task(logs)
        tasks = sorted(by_task, key=lambda t: -len(by_task[t]))
        import subprocess
        gn = gm = 0
        print(f"task (subprocess-per-task)  {'n':>7s} {'forced':>13s}  "
              f"{'closed':>13s} {'unsup':>5s}  stop")
        print("-" * 84)
        for task in tasks:
            out = WORKSPACE / f"_replay_{task}.txt"
            with open(out, "w", encoding="utf-8") as fh:
                try:
                    subprocess.run(
                        [sys.executable, "-B", str(Path(__file__).resolve()),
                         task, "--oas", str(oas_repo)],
                        stdout=fh, stderr=subprocess.STDOUT, timeout=180)
                except subprocess.TimeoutExpired:
                    fh.write("TIMEOUT\n")
            line = None
            try:
                for ln in out.read_text(encoding="utf-8",
                                        errors="replace").splitlines():
                    if ln.startswith(task + " ") and "/" in ln:
                        line = ln
            except OSError:
                pass
            if line:
                print(line)
                # accumulate for the grand total
                import re
                m = re.search(r"(\d+)/(\d+) \(", line.split("forced")[0]
                              if "forced" in line else line)
                fm = re.search(r"(\d+)/(\d+) \(\d+\.\d+%\)", line)
                if fm:
                    gm += int(fm.group(1))
                    gn += int(fm.group(2))
            else:
                print(f"{task:26s} FAILED (see _replay_{task}.txt)")
        if gn:
            print("-" * 84)
            print(f"ALL forced: {gm}/{gn} ({gm / gn * 100:.1f}%)")
        return 0

    by_task = load_pairs_by_task(logs)
    tasks = [target] if by_task.get(target) else []
    if not tasks:
        print(f"no logged data for {target}")
        return 1

    print("forced = recorded state drives the model (machinery test);")
    print("closed = model tracks its own state (drift behaviour).")
    print(f"{'task':26s} {'n':>7s} {'forced':>13s} {'closed':>13s}  "
          f"{'unsup':>5s} {'abst':>4s}  stop")
    print("-" * 88)
    gn = gm = 0
    for task in tasks:
        t0 = time.time()
        try:
            # Chess/DraftDuel route to the specialist: pass model=None so
            # LiveRunner._setup picks models/chess_specialist; others use v2.
            m = None if task in ("Chess", "DraftDuel") else model
            r = run_task_replay(task, by_task[task], oas_repo, m)
        except Exception as exc:
            print(f"{task:26s} ERROR {type(exc).__name__}: {exc}")
            continue
        f, c = r["forced"], r["closed"]
        fr = f"{f['matched']}/{f['total']} ({f['matched'] / max(1, f['total']) * 100:.1f}%)"
        cr = f"{c['matched']}/{c['total']} ({c['matched'] / max(1, c['total']) * 100:.1f}%)"
        gn += f["total"]
        gm += f["matched"]
        print(f"{task:26s} {r['n']:7d} {fr:>13s} {cr:>13s} "
              f"{f['stats'].get('unsupported', 0):5d} "
              f"{f['stats'].get('abstain', 0):4d}  "
              f"{f['stats'].get('reason', '?')} ({time.time() - t0:.0f}s)")
    if gn:
        print("-" * 88)
        print(f"ALL forced: {gm}/{gn} ({gm / gn * 100:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
