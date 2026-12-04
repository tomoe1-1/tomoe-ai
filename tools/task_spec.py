"""Terminal task specs for Chess / DraftDuel collection.

The user types one natural-language line, for example::

    python tools/task_spec.py "百鬼棋局刷 5 把，进前四 3 次就停，最多 40 分钟"

The parser turns it into an explicit, printable plan.  Nothing is authorized or
started unless ``--execute --yes`` is present, so a typo in the sentence can
never silently start a game.  Execution only writes a one-shot authorization
window; the existing ``auto_chess`` supervisor still enforces OAS-idle checks
and never interrupts a task that is already running.

Usage:
    python tools/task_spec.py "百鬼棋局刷5把，进前四3次就停"
    python tools/task_spec.py --ask
    python tools/task_spec.py "协同对弈赢5把，胜率60%" --execute --yes
    python tools/task_spec.py "停止下棋" --execute
    python tools/task_spec.py "查看进度"
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
WORKSPACE = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import auto_chess as ac  # noqa: E402

CN_NUMBERS = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
TASK_LABELS = {"Chess": "百鬼棋局", "DraftDuel": "协同对弈"}
DEFAULT_AUTHORIZE_MINUTES = 60
MAX_AUTHORIZE_MINUTES = 180


@dataclass
class TaskSpec:
    action: str = "collect"          # collect | status | stop
    tasks: list[str] = field(default_factory=lambda: ["Chess"])
    max_games: int | None = None
    max_minutes: int | None = None
    authorize_minutes: int | None = None
    chess_target_top4_count: int | None = None
    chess_target_top4_rate: float | None = None
    chess_min_games_for_rate: int | None = None
    chess_max_avg_rank: float | None = None
    chess_max_non_top4_streak: int | None = None
    chess_max_bottom_rank_streak: int | None = None
    draft_target_wins: int | None = None
    draft_target_win_rate: float | None = None
    draft_min_win_rate: float | None = None
    draft_min_games_for_rate: int | None = None
    draft_max_loss_streak: int | None = None
    raw: str = ""


def _number(text: str, default: int | None = None) -> int | None:
    text = text.strip()
    if not text:
        return default
    if text.isdigit():
        return int(text)
    if text in CN_NUMBERS:
        return CN_NUMBERS[text]
    if text.startswith("十") and len(text) == 2:
        return 10 + CN_NUMBERS.get(text[1], 0)
    if text.endswith("十") and len(text) == 2:
        return CN_NUMBERS.get(text[0], 1) * 10
    return default


def _percent(text: str) -> float | None:
    return round(_number(text) / 100.0, 4) if _number(text) is not None else None


def parse_task_spec(text: str) -> TaskSpec:
    """Parse a small, explicit subset of Chinese/English task language."""
    raw = unicodedata.normalize("NFKC", text or "").strip()
    spec = TaskSpec(raw=raw)
    low = raw.lower()

    if re.search(r"(停止|停下|别下了|不要下了|收工|stop)", low):
        spec.action = "stop"
        return spec
    if re.search(r"(状态|进度|怎么样了|到哪了|status|progress)", low):
        spec.action = "status"
        return spec
    if not raw:
        return spec

    tasks: list[str] = []
    if re.search(r"(百鬼棋局|百鬼|棋局|下棋|chess)", low):
        tasks.append("Chess")
    if re.search(r"(协同对弈|协同|对弈|draft)", low):
        tasks.append("DraftDuel")
    if re.search(r"(两种|两个|两项|都练|都刷|both)", low):
        tasks = ["Chess", "DraftDuel"]
    spec.tasks = tasks or ["Chess"]

    # "5 把" / "三局" / "10 场" — only take the first quantity; a second
    # number almost always belongs to a stop condition.
    match = re.search(
        r"(\d+|[一二两三四五六七八九十])\s*(?:把|局|场|轮|次)(?!\s*(?:前四|前4|"
        r"top\s*4|没进|不进|未进))",
        raw, re.IGNORECASE,
    )
    if match:
        spec.max_games = _number(match.group(1))

    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:分钟|分|min(?:ute)?s?)", low)
    if match:
        spec.max_minutes = max(1, int(float(match.group(1))))
    elif re.search(r"(半小时|30分钟|30分)", low):
        spec.max_minutes = 30
    elif re.search(r"(一小时|1小时|60分钟)", low):
        spec.max_minutes = 60
    else:
        match = re.search(r"(\d+(?:\.\d+)?)\s*(?:小时|h|hour)", low)
        if match:
            spec.max_minutes = max(1, int(float(match.group(1)) * 60))

    match = re.search(r"(?:前四|前4|top\s*4)\D{0,6}"
                      r"(\d+|[一二两三四五六七八九十])\s*(?:次|把|局|场)?", raw)
    if match:
        spec.chess_target_top4_count = _number(match.group(1))
    elif re.search(r"(?:进前四|前四率|前4率|top\s*4)", low):
        spec.chess_target_top4_count = 3

    match = re.search(r"(?:前四率|前4率|top\s*4\s*率)\D{0,6}(\d+)\s*%", raw)
    if match:
        spec.chess_target_top4_rate = _percent(match.group(1))

    match = re.search(r"(?:平均名次|名次)\D{0,6}(\d+(?:\.\d+)?)", raw)
    if match:
        spec.chess_max_avg_rank = float(match.group(1))

    match = re.search(r"(?:连续|连着)\s*(\d+)\s*(?:把|局|场)?\s*"
                      r"(?:没进|不进|未进|没前四)", raw)
    if match:
        spec.chess_max_non_top4_streak = _number(match.group(1))
    match = re.search(r"(?:连续|连着)\s*(\d+)\s*(?:把|局|场)?\s*"
                      r"(?:后二|倒二|垫底|第七|第八|后两名)", raw)
    if match:
        spec.chess_max_bottom_rank_streak = _number(match.group(1))
    elif re.search(r"(连续后二|连续倒二|连败垫底)", low):
        spec.chess_max_bottom_rank_streak = 2

    match = re.search(r"(?:赢|胜)\s*(\d+|[一二两三四五六七八九十])\s*"
                      r"(?:把|局|场|次)?", raw)
    if not match:
        match = re.search(r"(\d+|[一二两三四五六七八九十])\s*胜", raw)
    if match:
        spec.draft_target_wins = _number(match.group(1))

    floor = re.search(r"(?:胜率|win\s*rate)\D{0,6}"
                      r"(?:低于|不到|少于|小于)\s*(\d+)\s*%", raw)
    if floor:
        spec.draft_min_win_rate = _percent(floor.group(1))
    else:
        match = re.search(r"(?:胜率|win\s*rate)\D{0,6}(\d+)\s*%", raw)
        if match:
            spec.draft_target_win_rate = _percent(match.group(1))

    match = re.search(r"(?:连败|输)\s*(\d+)\s*(?:把|局|场)?\s*(?:就|则)?\s*"
                      r"(?:停|收工)?", raw)
    if match and re.search(r"连败", raw):
        spec.draft_max_loss_streak = _number(match.group(1))

    if (spec.draft_target_win_rate is not None
            or spec.draft_min_win_rate is not None):
        spec.draft_min_games_for_rate = 8
    if spec.chess_target_top4_rate is not None:
        spec.chess_min_games_for_rate = 8

    if spec.max_minutes is not None:
        spec.authorize_minutes = min(
            MAX_AUTHORIZE_MINUTES,
            max(15, spec.max_minutes + 10),
        )
    else:
        games = spec.max_games or 12
        spec.authorize_minutes = min(
            MAX_AUTHORIZE_MINUTES,
            max(DEFAULT_AUTHORIZE_MINUTES, games * 8 + 15),
        )
    return spec


def plan_lines(spec: TaskSpec, policy: dict, now: datetime | None = None) -> list[str]:
    """Human-readable plan.  It always states the safety boundaries."""
    now = now or datetime.now()
    lines = ["任务计划", "=" * 40]
    if spec.action == "stop":
        lines.append("动作：立即停止授权并结束当前棋牌会话。")
        lines.append("安全：正在进行的单局会走 5 分钟宽限，不做中途强退。")
        return lines
    if spec.action == "status":
        lines.append("动作：只读查看授权、会话和停止条件，不启动任何任务。")
        return lines

    labels = "、".join(TASK_LABELS.get(t, t) for t in spec.tasks)
    lines.append(f"模式：{labels}")
    lines.append(
        f"一次性授权：{spec.authorize_minutes} 分钟"
        "（到期自动失效，不会回落到夜间窗口）"
    )
    if spec.max_games:
        lines.append(f"每项任务最多：{spec.max_games} 局")
    if spec.max_minutes:
        lines.append(f"本次时间上限：{spec.max_minutes} 分钟")

    chess = policy.get("chess", {})
    if "Chess" in spec.tasks:
        bits = [f"最多 {spec.max_games or chess.get('max_games', 12)} 局"]
        if spec.chess_target_top4_count is not None:
            bits.append(f"前四达到 {spec.chess_target_top4_count} 次即成功")
        else:
            bits.append(f"前四达到 {chess.get('target_top4_count', 3)} 次即成功")
        if spec.chess_target_top4_rate is not None:
            bits.append(f"前四率 >= {spec.chess_target_top4_rate:.0%}")
        if spec.chess_max_avg_rank is not None:
            bits.append(f"平均名次 <= {spec.chess_max_avg_rank}")
        bits.append("连续 3 局未进前四或连续 2 局后二则安全停止")
        lines.append("- 百鬼棋局：" + "；".join(bits))

    draft = policy.get("draft", {})
    if "DraftDuel" in spec.tasks:
        bits = [f"最多 {spec.max_games or draft.get('max_games', 12)} 局"]
        if spec.draft_target_wins is not None:
            bits.append(f"赢 {spec.draft_target_wins} 局即成功")
        else:
            bits.append(f"赢 {draft.get('target_wins', 5)} 局即成功")
        if spec.draft_target_win_rate is not None:
            bits.append(f"胜率 >= {spec.draft_target_win_rate:.0%}（至少 8 局）")
        if spec.draft_min_win_rate is not None:
            bits.append(f"胜率 < {spec.draft_min_win_rate:.0%} 时安全停止"
                        "（至少 8 局）")
        if spec.draft_max_loss_streak is not None:
            bits.append(f"连续 {spec.draft_max_loss_streak} 败安全停止")
        else:
            bits.append("连续 3 败安全停止")
        lines.append("- 协同对弈：" + "；".join(bits))

    limits = policy.get("limits", {})
    lines.append(
        f"会话硬上限：{limits.get('max_total_games', 20)} 局 / "
        f"{limits.get('max_session_minutes', 180)} 分钟"
    )
    lines.append("安全：OAS 有任务运行时只排队，绝不打断；结果按 OAS 日志结算。")
    lines.append(f"计划生成时间：{now:%Y-%m-%d %H:%M:%S}")
    return lines


def apply_spec(spec: TaskSpec, policy: dict) -> dict:
    """Return a policy copy with this spec's stop conditions applied."""
    out = json.loads(json.dumps(policy, ensure_ascii=False))
    out["enabled"] = True
    out["one_shot_only"] = True
    out["task_order"] = list(spec.tasks)
    out["chess"]["enabled"] = "Chess" in spec.tasks
    out["draft"]["enabled"] = "DraftDuel" in spec.tasks
    if spec.max_games:
        if "Chess" in spec.tasks:
            out["chess"]["max_games"] = int(spec.max_games)
        if "DraftDuel" in spec.tasks:
            out["draft"]["max_games"] = int(spec.max_games)
    if spec.max_minutes:
        out["limits"]["max_session_minutes"] = int(spec.max_minutes)
    if spec.chess_target_top4_count is not None:
        out["chess"]["target_top4_count"] = int(spec.chess_target_top4_count)
    if spec.chess_target_top4_rate is not None:
        out["chess"]["target_top4_rate"] = float(spec.chess_target_top4_rate)
    if spec.chess_min_games_for_rate is not None:
        out["chess"]["min_games_for_rate"] = int(spec.chess_min_games_for_rate)
    if spec.chess_max_avg_rank is not None:
        out["chess"]["max_avg_rank"] = float(spec.chess_max_avg_rank)
    if spec.chess_max_non_top4_streak is not None:
        out["chess"]["max_non_top4_streak"] = int(
            spec.chess_max_non_top4_streak)
    if spec.chess_max_bottom_rank_streak is not None:
        out["chess"]["max_bottom_rank_streak"] = int(
            spec.chess_max_bottom_rank_streak)
    if spec.draft_target_wins is not None:
        out["draft"]["target_wins"] = int(spec.draft_target_wins)
    if spec.draft_target_win_rate is not None:
        out["draft"]["target_win_rate"] = float(spec.draft_target_win_rate)
    if spec.draft_min_win_rate is not None:
        out["draft"]["min_win_rate"] = float(spec.draft_min_win_rate)
    if spec.draft_min_games_for_rate is not None:
        out["draft"]["min_games_for_rate"] = int(spec.draft_min_games_for_rate)
    if spec.draft_max_loss_streak is not None:
        out["draft"]["max_loss_streak"] = int(spec.draft_max_loss_streak)
    return out


def _supervisor_running() -> bool:
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Select-Object -ExpandProperty CommandLine"],
            capture_output=True, text=True, timeout=10,
            encoding="utf-8", errors="replace",
        )
        return "auto_chess.py" in (completed.stdout or "")
    except Exception:
        return False


def _ensure_supervisor(log_path: Path) -> None:
    if _supervisor_running():
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = 0
    if sys.platform == "win32":
        # 只新建进程组, 不用 DETACHED_PROCESS: 脱离控制台的控制台程序会
        # AllocConsole, Windows Terminal 随即弹「切换窗口」浮层刷屏。
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
    with open(log_path, "a", encoding="utf-8") as fh:
        subprocess.Popen(
            [sys.executable, "-B", "-u", str(TOOLS_DIR / "auto_chess.py"),
             "--interval", "60"],
            cwd=str(WORKSPACE), creationflags=flags,
            stdout=fh, stderr=subprocess.STDOUT, close_fds=True,
        )


def _oas_active_task() -> str | None:
    try:
        return ac.scheduler_state().get("active_task")
    except Exception:
        return None


def execute_spec(spec: TaskSpec, *, policy_path: Path = ac.POLICY_FILE,
                 state_path: Path = ac.STATE_FILE,
                 dry_run: bool = False) -> int:
    if spec.action == "status":
        ac._print_status(policy_path, state_path)
        return 0
    if spec.action == "stop":
        if dry_run:
            print("[dry-run] would disable authorization and stop the session")
            return 0
        ac._disable(policy_path, state_path)
        return 0

    if not spec.tasks:
        print("没有识别到棋局任务；请在句子里写明 百鬼棋局 或 协同对弈。",
              file=sys.stderr)
        return 2

    policy = ac.load_policy(policy_path)
    updated = apply_spec(spec, policy)
    minutes = int(spec.authorize_minutes or DEFAULT_AUTHORIZE_MINUTES)
    now = datetime.now()
    updated["authorization_started_at"] = now.isoformat(timespec="seconds")
    updated["one_shot_until"] = (
        now + ac.timedelta(minutes=minutes)
    ).isoformat(timespec="seconds")

    active = _oas_active_task()
    if active:
        print(f"注意：OAS 当前正在运行 `{active}`；本次授权只排队，不会打断。")
    if dry_run:
        print("[dry-run] policy that would be written:")
        print(json.dumps({
            "task_order": updated["task_order"],
            "one_shot_until": updated["one_shot_until"],
            "chess": updated["chess"],
            "draft": updated["draft"],
            "limits": updated["limits"],
        }, ensure_ascii=False, indent=2))
        return 0

    ac.save_json(policy_path, updated)
    state = ac.load_state(state_path)
    session = state.get("session")
    if not session or session.get("status") != "running":
        state["session"] = None
        state["cooldown_until"] = None
        ac.save_state(state, state_path)
    _ensure_supervisor(WORKSPACE / "models" / "auto_chess_log.txt")
    print(f"授权已写入：{updated['one_shot_until']}，任务 {updated['task_order']}")
    print("supervisor 会在 OAS 空闲后启动；用 `task_spec.py 查看进度` 跟踪。")
    return 0


def _confirm(prompt: str = "确认执行？[y/N] ") -> bool:
    try:
        answer = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in ("y", "yes", "是", "确认", "执行")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="*", help="natural-language task request")
    parser.add_argument("--ask", action="store_true", help="prompt for a line")
    parser.add_argument("--execute", action="store_true",
                        help="apply the plan (authorization/stop)")
    parser.add_argument("--yes", action="store_true", help="skip confirmation")
    parser.add_argument("--dry-run", action="store_true",
                        help="show the policy without writing it")
    parser.add_argument("--policy", type=Path, default=ac.POLICY_FILE)
    parser.add_argument("--state", type=Path, default=ac.STATE_FILE)
    args = parser.parse_args(argv)

    text = " ".join(args.text).strip()
    if args.ask or not text:
        try:
            text = input("请描述任务：").strip()
        except (EOFError, KeyboardInterrupt):
            return 2
    if not text:
        print("没有输入任务描述。", file=sys.stderr)
        return 2

    spec = parse_task_spec(text)
    policy = ac.load_policy(args.policy)
    print("\n".join(plan_lines(spec, policy)))
    if spec.action == "collect" and not spec.tasks:
        return 2

    if args.execute and not args.dry_run and not args.yes:
        if not _confirm():
            print("已取消，没有写入授权。")
            return 1
    if not args.execute:
        print("\n仅预览。确认后加 --execute --yes 才会写入授权。")
        return 0
    return execute_spec(spec, policy_path=args.policy,
                        state_path=args.state, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
