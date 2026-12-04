"""Tomoe AI 看门狗（纯标准库，无外部依赖）。

监控三个核心进程：推理服务 / 训练飞轮 / 棋牌自产守护。
- 进程消失 -> 按原始命令自动重启；
- 对推理服务额外做 HTTP 健康检查，进程在但卡死也重启。

被 start.ps1 用 toolkit python 以 detached 方式拉起，会话独立存活。
    python tools/watchdog.py [--interval 30]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

WS = str(Path(__file__).resolve().parents[1])
PY = sys.executable
# t83u_pythonw: prefer pythonw to avoid console flash on restart
try:
    _pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    if os.path.isfile(_pyw):
        PY = _pyw
except Exception:
    pass
LOG = str(Path(WS) / "models" / "watchdog.log")
HEALTH = "http://127.0.0.1:22271/tomoe-ai/health"

# 监控项：name 仅日志用；match 为命令行子串；args 为启动参数；
# health 存在时对服务做 HTTP 健康检查。
JOBS = [
    {
        "name": "server",
        "match": "run_server.py",
        "args": ["-B", "-u", f"{WS}\\run_server.py", "--host", "127.0.0.1", "--port", "22271"],
        "health": HEALTH,
    },
    {
        "name": "autotrain",
        "match": "autotrain.py",
        "args": ["-B", "-u", f"{WS}\\tools\\autotrain.py", "--interval", "900"],
    },
    {
        "name": "page_autotrain",
        "match": "page_autotrain.py",
        "args": ["-B", "-u", f"{WS}\\vision\\page_autotrain.py", "--interval", "900"],
    },
    {
        "name": "auto_chess",
        "match": "auto_chess.py",
        "args": ["-B", "-u", f"{WS}\\tools\\auto_chess.py", "--interval", "60"],
    },
    {
        "name": "collector",
        "match": "screenshot_capture.py",
        "args": ["-B", "-u", f"{WS}\\tools\\screenshot_capture.py"],
    },
]

# 只新建进程组 + 不分配控制台, **不**用 DETACHED_PROCESS / CREATE_NEW_CONSOLE:
# 这两种都会让子进程脱离/新建控制台, Windows Terminal 随即弹出
# 「Default: <命令行> ctrl+alt+1」的切换浮层(重启频繁时变成刷屏)。
# CREATE_NO_WINDOW 是双保险: 即使本进程自身没有控制台(如被 pythonw 拉起),
# 子进程也不会分配可见控制台。继承本进程(由 start.ps1 以隐藏窗口启动)的
# 控制台即可: 窗口隐藏、无新控制台。
DETACH = (subprocess.CREATE_NEW_PROCESS_GROUP
          | getattr(subprocess, "CREATE_NO_WINDOW", 0))


def log(msg: str) -> None:
    # 简易轮转：超过 2MB 备份为 .old
    try:
        import os
        if os.path.exists(LOG) and os.path.getsize(LOG) > 2 * 1024 * 1024:
            try:
                os.replace(LOG, LOG + ".old")
            except OSError:
                pass
    except Exception:
        pass
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts} {msg}"
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    try:
        print(line, flush=True)
    except Exception:
        # The launcher's stdout pipe may be gone (parent session ended);
        # the log file above is the durable record. Never die on a print.
        pass


def list_procs():
    """返回 [(pid, cmdline), ...]，仅 python.exe；枚举失败返回 None。

    关键：枚举失败和“进程确实不存在”必须区分。旧实现失败时返回 []，
    看门狗会误判所有任务死亡并重启，进而产生重复 autotrain/auto_chess。
    """
    try:
        out = subprocess.run(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=45,
            encoding="utf-8", errors="replace",
        )
        txt = (out.stdout or "").strip()
        if not txt:
            # 命令成功但没有 python.exe：这是“真的没有”，不是枚举失败。
            return []
        data = json.loads(txt)
        if isinstance(data, dict):
            data = [data]
        return [(int(d["ProcessId"]), d.get("CommandLine") or "") for d in data]
    except Exception as e:
        log(f"[WARN] 枚举进程失败: {e}")
        return None


def is_alive(job, procs):
    return any(job["match"] in cl for _, cl in procs)


def health_ok(url):
    try:
        with urllib.request.urlopen(url, timeout=4) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return data.get("status") == "ok"
    except Exception:
        return False


def restart(job):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            subprocess.Popen(
                [PY, *job["args"]],
                cwd=WS, creationflags=DETACH,
                stdout=f, stderr=subprocess.STDOUT,
                close_fds=True,
            )
        log(f"[RESTART] {job['name']} 已按原命令重启")
    except Exception as e:
        log(f"[ERROR] 重启 {job['name']} 失败: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interval", type=int, default=30)
    args = ap.parse_args()

    log(f"看门狗启动 (pid {sys.argv and __import__('os').getpid()}), "
        f"检查间隔 {args.interval}s, 监控: {', '.join(j['name'] for j in JOBS)}")

    while True:
        try:
            procs = list_procs()
            if procs is None:
                # 枚举失败时宁可少做一次检查，也不能把“没看见”当成“没运行”。
                log("[WARN] 进程枚举失败，跳过本轮检查（不重启，避免重复进程）")
                time.sleep(args.interval)
                continue
            for job in JOBS:
                alive = is_alive(job, procs)
                if alive and job.get("health"):
                    if health_ok(job["health"]):
                        continue
                    # 给一次重试机会，仍失败则杀掉重启
                    time.sleep(3)
                    if health_ok(job["health"]):
                        continue
                    log(f"[DEAD] {job['name']} 进程在但健康检查失败，杀掉重启")
                    for pid, cl in procs:
                        if job["match"] in cl:
                            try:
                                subprocess.run(
                                    ["taskkill", "/PID", str(pid), "/F"],
                                    capture_output=True, timeout=10,
                                )
                            except Exception:
                                pass
                    alive = False
                if not alive:
                    log(f"[MISSING] {job['name']} 未运行，尝试重启")
                    restart(job)
        except Exception as e:
            log(f"[ERROR] 循环异常: {e}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
