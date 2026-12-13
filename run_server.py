"""Tomoe AI service entry point.

    python run_server.py [--host 127.0.0.1] [--port 22271]

Serves the FastAPI app in server/app.py. OAS's own web service uses port
22270; this one defaults to 22271 so both can run side by side.

All output (including uvicorn's) is tee'd to models/server.log by a logging
FileHandler — the launcher does not need to redirect anything, so the
service survives as a detached process.
"""
import argparse
import logging
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKSPACE))
# pythonw / WindowStyle Hidden may have stdout None (t87u-srv)
if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", newline="\n")
    except Exception:
        pass


def _inject_stack_venv() -> None:
    """Make the bundled runtime or stack venv importable regardless of who
    starts this process (launcher / watchdog / start.ps1 / portable zip).
    """
    import os
    candidates = [
        WORKSPACE / "runtime" / "python" / "Lib" / "site-packages",
        WORKSPACE / ".stackvenv-313" / "Lib" / "site-packages",
        Path(sys.executable).resolve().parent / "Lib" / "site-packages",
    ]
    sp = next((p for p in candidates if p.is_dir()), None)
    path_extras: list[str] = []
    bundled_adb_dir = WORKSPACE / "standalone" / "bin"
    if bundled_adb_dir.is_dir():
        path_extras.append(str(bundled_adb_dir))
    if sp is not None:
        for sub in ("", "win32", "win32\\lib", "pythonwin"):
            p = sp / sub if sub else sp
            ps = str(p)
            if p.is_dir() and ps not in sys.path:
                sys.path.insert(0, ps)
        for bin_sub in (sp / "adbutils" / "binaries", sp / "pywin32_system32"):
            if bin_sub.is_dir():
                path_extras.append(str(bin_sub))
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(str(bin_sub))
                    except OSError:
                        pass
    if path_extras:
        existing = os.environ.get("PATH", "")
        os.environ["PATH"] = ";".join(path_extras) + (";" + existing if existing else "")


def _ensure_stackvenv_interpreter() -> None:
    """Re-exec under bundled portable runtime or .stackvenv-313 on ABI mismatch."""
    import os
    exe = Path(sys.executable).resolve()
    prefer_windowless = exe.name.lower() == "pythonw.exe"
    for py_dir in (
        WORKSPACE / "runtime" / "python",
        WORKSPACE / ".stackvenv-313" / "Scripts",
    ):
        if not py_dir.is_dir():
            continue
        if exe.parent == py_dir.resolve():
            return
        pyw = py_dir / "pythonw.exe"
        py = py_dir / "python.exe"
        # Portable runtime respects caller's console/windowless choice; legacy stackvenv keeps pythonw
        if py_dir.name == "python":
            target = (pyw if prefer_windowless and pyw.is_file() else py)
        else:
            target = pyw if pyw.is_file() else py
        if target.is_file():
            os.execv(str(target), [str(target), "-B", str(Path(__file__).resolve()), *sys.argv[1:]])


_ensure_stackvenv_interpreter()

_inject_stack_venv()

LOG_PATH = WORKSPACE / "models" / "server.log"


def _attach_file_logging() -> None:
    """Mirror root-logger output to models/server.log (append)."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.getLogger().addHandler(fh)
    logging.getLogger().setLevel(logging.INFO)


def main():
    parser = argparse.ArgumentParser(description="Tomoe AI service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22271)
    args = parser.parse_args()

    _attach_file_logging()

    # Detach stdout from the launcher's pipe: when the starting session
    # ends, a broken pipe would kill the service on the next print (this
    # is what repeatedly took the whole stack down). All output already
    # goes to models/server.log via the FileHandler above.
    try:
        sys.stdout = open(LOG_PATH, "a", encoding="utf-8")
        sys.stderr = sys.stdout
    except OSError:
        pass

    import uvicorn
    from server.app import app
    try:
        from server.loop_control import reap_orphan_model_workers
        reaped = reap_orphan_model_workers(wait_s=3.0)
        if reaped:
            logging.getLogger(__name__).info(
                "Reaped %d orphaned model_run_worker process(es) from previous server instance: %s",
                len(reaped),
                [(r["pid"], r["config"]) for r in reaped],
            )
    except Exception as exc:
        logging.getLogger(__name__).warning("Orphan worker cleanup skipped: %s", exc)
    print(f"Tomoe AI service on http://{args.host}:{args.port}  "
          f"(docs: /docs)  log: {LOG_PATH}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
