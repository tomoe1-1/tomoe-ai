"""chess_live_driver.py — 本地 Chess/DraftDuel 驱动进程（完全脱离 OAS REST）。

在 F:\\tomoe-ai\\oas_embedded 固化副本上运行 trace.live.LiveRunner 自主闭环：
截图 -> 页面识别 -> 模型决策 -> device.click。由 tools/auto_chess.py 以本地
subprocess 启停，不再依赖 OAS 目录（非 oas_embedded 副本）或 OAS 22288 服务。

运行期日志：OAS logger 会在初始化时把工作目录切到 <oas>/，并将 ScriptTask
输出写入 <oas>/log/<date>_<config>.txt；tools/auto_chess.py 的 LOG_DIR 已指向
该目录完成对局结果解析（"Chess game ended" 等行由 ScriptTask 产生）。

用法：
    python tools/chess_live_driver.py --task Chess --config tomoe1 \
        --oas F:\\tomoe-ai\\oas_embedded
    python tools/chess_live_driver.py --task DraftDuel --mode model
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OAS = WORKSPACE / "oas_embedded"


def _sink(ev: dict) -> None:
    """事件回调：与 run_task.cmd_execute 的 sink 保持一致，供 auto_chess
    日志归档与人工观察。"""
    t = ev.get("type")
    if t == "action":
        print(f"[{ev.get('i')}] page={ev.get('page')} pred={ev.get('label')} "
              f"conf={ev.get('conf')} src={ev.get('source')} -> {ev.get('tag')}",
              flush=True)
    elif t == "error":
        print(f"ERROR({ev.get('where')}): {ev.get('error')}", flush=True)
    elif t == "done":
        print(f"DRIVER_DONE reason={ev.get('reason')} "
              f"stats={json.dumps(ev.get('stats'), ensure_ascii=False)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Chess",
                        help="OAS 任务名（Chess / DraftDuel 等）")
    parser.add_argument("--config", default="tomoe1", help="OAS 脚本配置名")
    parser.add_argument("--oas", type=Path, default=DEFAULT_OAS,
                        help="固化的 OAS 副本目录（默认 oas_embedded）")
    parser.add_argument("--mode", choices=("model", "rule"), default="model",
                        help="model=LiveRunner 自主闭环；rule=委托 Script.run")
    parser.add_argument("--init-only", action="store_true",
                        help="仅构造 LiveRunner（拉起 image/ocr 服务并连接设备）后立即退出，用于健康检查")
    parser.add_argument("--max-actions", type=int, default=500,
                        help="model 模式最多执行的动作步数（试点收紧用）")
    args = parser.parse_args(argv)

    oas = args.oas.resolve()
    if not ((oas / "script.py").exists() or (oas / "script.pyc").exists()):
        print(f"oas embedded copy not found: {oas}", file=sys.stderr)
        return 2

    os.makedirs(oas / "log", exist_ok=True)
    sys.path.insert(0, str(WORKSPACE))

    if args.mode == "rule":
        os.chdir(oas)
        sys.path.insert(0, str(oas))
        from script import Script  # noqa: PLC0415
        Script(args.config).run(args.task)
        return 0

    if args.init_only:
        # 先诊断部署配置来源，再构造 LiveRunner 触发 image/ocr 自拉起
        try:
            os.chdir(oas)
            sys.path.insert(0, str(oas))
            from module.server.setting import State  # noqa: PLC0415
            import module.image.rpc as _irpc  # noqa: PLC0415
            print(f"DIAG cwd={os.getcwd()} StartImageServer={State.deploy_config.StartImageServer} "
                  f"image_rpc={_irpc.__file__} PYTHONPATH={os.environ.get('PYTHONPATH')}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"DIAG_ERROR {type(e).__name__}: {e}", flush=True)
            return 3

    from trace.live import LiveRunner  # noqa: PLC0415
    runner = LiveRunner(args.task, oas, args.config, sink=_sink)

    # 进入固化副本并确保 image/ocr 本地服务就绪（由 driver 进程自管拉起，
    # 完全脱离 OAS 服务；服务随 driver 退出而关闭）
    os.chdir(oas)
    if str(oas) not in sys.path:
        sys.path.insert(0, str(oas))
    try:
        from module.image.rpc import ensure_image_server_ready  # noqa: PLC0415
        from vision.ocr_bridge import install_tomoe_ocr_bridge  # noqa: PLC0415
        ensure_image_server_ready()
        ocr_info = install_tomoe_ocr_bridge()
        print(
            f"SERVICES_OK image=22269 ocr=tomoe_integrated({ocr_info.get('mode')}) "
            f"uses_oas_22268=False cwd={os.getcwd()}",
            flush=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"SERVICES_ERROR {type(e).__name__}: {e}", flush=True)
        return 3

    if args.init_only:
        print(f"INIT_OK task={args.task} config={args.config} oas={oas}", flush=True)
        return 0

    # Persistent mode: if run() ends with abstain / budget_exhausted
    # (low-confidence first frame or per-round action budget exhausted),
    # wait briefly and re-enter the next run() until task completion or
    # stop_event (watchdog) is set.
    import time as _time

    while True:
        stats = runner.run(max_actions=args.max_actions)
        reason = stats.get("reason")
        if reason not in ("abstain", "budget_exhausted"):
            break
        if runner.stop_event.is_set():
            print(f"DRIVER_DONE reason=stopped (stop_event set after {reason})", flush=True)
            break
        print(f"DRIVER_RETRY reason={reason} actions={stats.get('actions', 0)} "
              f"waiting 5s before next run", flush=True)
        _time.sleep(5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
