"""End-to-end API test: boots the service and exercises every endpoint
that does not need a live device. Live runs (POST .../run with mode=model)
are device-gated and intentionally NOT exercised here.

Usage:
    python tools/test_api.py [--port 22299]
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
PYTHON = DEFAULT_OAS / "toolkit" / "python.exe"

passed = failed = 0


def check(name: str, cond: bool, detail: str = ""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


def req(method: str, url: str, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}


def main() -> int:
    port = 22299
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    base = f"http://127.0.0.1:{port}"

    # server stdout MUST go to a file: a full PIPE buffer would block
    # uvicorn's access log and hang every request (learned the hard way).
    srv_log = WORKSPACE / "_test_api_server.log"
    srv_out = open(srv_log, "w")
    proc = subprocess.Popen(
        [str(PYTHON), "-B", str(WORKSPACE / "run_server.py"),
         "--host", "127.0.0.1", "--port", str(port)],
        stdout=srv_out, stderr=subprocess.STDOUT)
    try:
        # wait for health
        up = False
        for _ in range(40):
            try:
                code, body = req("GET", f"{base}/tomoe-ai/health")
                up = code == 200
                break
            except Exception:
                time.sleep(0.5)
        check("service starts and /health answers", up)
        if not up:
            print(srv_log.read_text(encoding="utf-8", errors="replace")[-2000:])
            return 1

        code, body = req("GET", f"{base}/tomoe-ai/tasks")
        check("GET /tasks -> 60 activities",
              code == 200 and len(body.get("tasks", [])) == 60
              and "counts" in body,
              f"code={code} n={len(body.get('tasks', []))} "
              f"counts={body.get('counts')}")
        ready = [t for t in body.get("tasks", []) if t["verdict"] == "READY"]
        check("gate verdicts present (READY >= 1)", len(ready) >= 1,
              f"ready={[t['task'] for t in ready]}")

        code, body = req("GET", f"{base}/tomoe-ai/tasks/KekkaiUtilize")
        check("GET /tasks/KekkaiUtilize -> READY",
              code == 200 and body.get("verdict") == "READY", str(body)[:120])

        code, body = req("POST", f"{base}/tomoe-ai/tasks/KekkaiUtilize/dry-run")
        check("POST dry-run KekkaiUtilize -> replay stats",
              code == 200 and body.get("n", 0) > 0 and body.get("top1"),
              str(body)[:160])

        code, body = req("POST", f"{base}/tomoe-ai/tasks/SixRealms/dry-run")
        check("POST dry-run SixRealms -> no-data note",
              code == 200 and body.get("n") == 0, str(body)[:160])

        code, body = req("GET", f"{base}/tomoe-ai/model")
        check("GET /model -> labels + metrics",
              code == 200 and body.get("n_labels", 0) > 0
              and "metrics" in body, str(body)[:160])

        code, body = req("GET", f"{base}/tomoe-ai/train/status")
        check("GET /train/status -> live flywheel state",
              code == 200
              and body.get("state") in ("starting", "running", "waiting",
                                        "delayed", "stopped")
              and body.get("interval_seconds", 0) > 0
              and isinstance(body.get("recent"), list)
              and "last_result" in body and "current" in body,
              str(body)[:160])

        code, body = req("GET", f"{base}/tomoe-ai/runs")
        check("GET /runs -> list", code == 200 and "runs" in body)

        code, body = req("GET", f"{base}/tomoe-ai/runs/nope")
        check("GET /runs/unknown -> 404", code == 404, f"code={code}")

        code, body = req("POST", f"{base}/tomoe-ai/tasks/NoSuchTask/run",
                         {"mode": "model"})
        check("POST run unknown task -> 404", code == 404, f"code={code}")

        code, body = req("POST", f"{base}/tomoe-ai/tasks/SixRealms/run",
                         {"mode": "model", "allow_experimental": False})
        check("uncertified model run blocked -> 403",
              code == 403, f"code={code} body={str(body)[:120]}")

        code, body = req("POST", f"{base}/tomoe-ai/tasks/SixRealms/run",
                         {"mode": "bogus"})
        check("invalid mode rejected", code >= 400, f"code={code}")

        code, body = req("GET", f"{base}/tomoe-ai/jobs/nope")
        check("GET /jobs/unknown -> 404", code == 404, f"code={code}")

        print(f"\n{passed} passed, {failed} failed")
        print("NOTE: live runs (POST .../run with mode=model/rule) are "
              "device-gated and verified only on a live emulator.")
        return 0 if failed == 0 else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
