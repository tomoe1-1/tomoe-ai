"""Screenshot collector for the vision-language-model data flywheel.

Tails the live OAS log directory and captures emulator frames at the moments
that matter for VLM training, writing each frame next to a JSONL index record
that aligns it with the symbolic event that triggered it:

    datasets/screenshots/<date>/<HHMMSS>_<event>_<task>_<hash8>.png
    datasets/screenshots/index-<date>.jsonl

Alignment contract (per index record):
    event_ts    wall-clock timestamp of the triggering log line (ms)
    capture_ts  wall-clock timestamp when the PNG bytes were received (ms)
    latency_ms  capture_ts - event_ts; keep small — this IS the alignment
                quality. Log lines are emitted by OAS right before/after the
                corresponding screen change, so a healthy latency is < 1s.

Why event-driven instead of periodic sampling: periodic frames inflate the
dataset with near-identical idle frames (the vision-line prep doc explicitly
warns against this). Trigger events are the moments the SYMBOLIC pipeline
already considers meaningful — task starts, page arrivals, OCR reads,
recoveries, detection misses — so every captured frame carries a label for
free (the event itself), and the union covers exactly the states the action
model and the VLM must agree on.

Design notes:
- Pure stdlib + adb.exe: no cv2/numpy, so it runs in any interpreter
  (.playvenv, .stackvenv base, plain python). The runtime policy stack keeps
  its own AdbClient in standalone/adb.py; this is an ops tool, so serial
  auto-detection from `adb devices` is allowed here.
- Never dies: adb failures back off and retry, new log files are picked up by
  re-globbing, and every spawn uses CREATE_NO_WINDOW (house rule — no black
  console windows).
- Dedup: a frame identical (sha256) to the immediately previous capture is
  skipped — repeated events on an unchanged screen (e.g. OCR retries while
  idle) would otherwise spam the dataset.

Usage:
    python tools/screenshot_capture.py                 # daemon, default triggers
    python tools/screenshot_capture.py --status        # show collector state
    python tools/screenshot_capture.py --triggers task_start,page_arrived,click
    python tools/screenshot_capture.py --from-start    # also cover existing logs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.parse import LINE_RE, classify          # noqa: E402
from trace.schema import LogLine                   # noqa: E402

MODEL_DIR = WORKSPACE / "models"
DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
DEFAULT_LOGS = DEFAULT_OAS / "log"
DEFAULT_OUT = WORKSPACE / "datasets" / "screenshots"
DEFAULT_ADB = WORKSPACE / "standalone" / "bin" / "adb.exe"
STATUS_FILE = MODEL_DIR / "screenshot_capture_status.json"
LOG_FILE = MODEL_DIR / "screenshot_capture.log"

# House rule: child processes must never allocate a visible console.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Trigger name -> default on/off. Names are stable identifiers stored in the
# index; the mapping from typed events to names lives in _trigger_of().
DEFAULT_TRIGGERS = (
    "task_start",      # task boundary — clean entry frame, best page labels
    "page_arrived",    # page inventory — the core page-classification set
    "page_switch",     # transition pairs (src -> dst)
    "ocr_read",        # text-heavy frames with known OCR ground truth
    "ocr_miss",        # frames where OCR failed — VLM can do better
    "recovery",        # error/recovery states — the 纠错 gold set
    "detect_miss",     # pages the symbolic pipeline could not identify
    "task_failed",     # failure states
    "decision",        # explicit policy decisions (chess etc.)
    "battle_stuck",    # stuck-guard frames
)
OPTIONAL_TRIGGERS = ("click", "click_outcome", "task_end")

_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def log(msg: str):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if LOG_FILE.exists() and LOG_FILE.stat().st_size > 2 * 1024 * 1024:
            os.replace(LOG_FILE, str(LOG_FILE) + ".old")
    except OSError:
        pass
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------ adb side
def detect_serial(adb: Path) -> str | None:
    """First adb device in state 'device' (ops tool: auto-detect allowed)."""
    try:
        out = subprocess.run([str(adb), "devices"], capture_output=True,
                             timeout=15, check=False, encoding="utf-8",
                             errors="replace", creationflags=_NO_WINDOW)
        for line in (out.stdout or "").splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                return parts[0]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


_SERIAL_RE = re.compile(r"AdbDevice\(serial=([A-Za-z0-9_.:-]+)\)")


def detect_serial_in_file(path: Path) -> str | None:
    """Most frequent AdbDevice(serial=...) in the tail of ONE log file.

    Two OAS instances may run side by side on different emulators
    (tomoe1 -> 127.0.0.1:16384, tomoe2 -> 127.0.0.1:16448); capturing an
    event from the wrong screen silently poisons the dataset, so the serial
    is resolved PER LOG FILE, never globally.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 2_000_000))
            if fh.tell() > 0:
                fh.readline()  # drop the partial first line
            tail = fh.read()
    except OSError:
        return None
    found = _SERIAL_RE.findall(tail)
    return Counter(found).most_common(1)[0][0] if found else None


def detect_serial_from_logs(logs_dir: Path) -> str | None:
    """Fallback serial when a log file carries no AdbDevice line."""
    for p in sorted(logs_dir.glob("*_tomoe*.txt"),
                    key=lambda p: p.stat().st_mtime if p.exists() else 0,
                    reverse=True)[:3]:
        found = detect_serial_in_file(p)
        if found:
            return found
    return None


def config_serial_for(log_name: str | None, logs_dir: Path) -> str | None:
    """Serial pinned in the OAS config that owns this log file.

    OAS writes logs as YYYY-MM-DD_<config>.txt and the SAME config pins its
    device at Alas.Emulator.serial in config/<config>.json. Sniffing
    AdbDevice(lines) drifts when a tail mixes both instances or the file was
    recreated mid-day (seen 2026-10-27: Chess frames captured from the other
    emulator), so the pin is authoritative; sniffing stays as fallback.
    """
    if not log_name:
        return None
    stem = Path(log_name).stem          # e.g. 2026-10-27_tomoe1
    cfg_name = stem.split("_", 1)[1] if "_" in stem else None
    if not cfg_name:
        return None
    cfg = Path(logs_dir).parent / "config" / f"{cfg_name}.json"
    try:
        data = json.loads(cfg.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None

    def _find_serial(node):
        """serial under script.device / Alas.Emulator / any similar block."""
        if isinstance(node, dict):
            for k, v in node.items():
                if k.lower() in ("device", "emulator") and isinstance(v, dict):
                    for k2, v2 in v.items():
                        if k2.lower() == "serial" and isinstance(v2, str) \
                                and v2:
                            return v2
                hit = _find_serial(v)
                if hit:
                    return hit
        return None

    return _find_serial(data)


def resolve_serial(adb: Path, logs_dir: Path) -> str | None:
    return (detect_serial_from_logs(logs_dir)
            or detect_serial(adb))


def screencap(adb: Path, serial: str, timeout: float = 20.0) -> bytes:
    out = subprocess.run([str(adb), "-s", serial, "exec-out", "screencap", "-p"],
                         capture_output=True, timeout=timeout, check=False,
                         creationflags=_NO_WINDOW)
    if out.returncode or not out.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError(f"screencap failed rc={out.returncode} "
                           f"len={len(out.stdout or b'')}")
    if len(out.stdout) > 32 * 1024 * 1024:
        raise RuntimeError("screencap exceeded 32MB bound")
    return out.stdout


def png_size(png: bytes) -> tuple:
    """(width, height) from the IHDR chunk; (0, 0) when unreadable."""
    if len(png) >= 24 and png[12:16] == b"IHDR":
        return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    return 0, 0


# --------------------------------------------------------------- event mapping
def _trigger_of(ev) -> str | None:
    """Typed trace event -> trigger name (None = not a capture trigger)."""
    name = type(ev).__name__
    if name == "TaskEvent":
        return {"start": "task_start", "sched_start": "task_start",
                "failed": "task_failed", "end": "task_end"}.get(ev.kind)
    if name == "PageArrived":
        return "page_arrived"
    if name == "PageSwitch":
        return "page_switch"
    if name == "OcrRead":
        return "ocr_read"
    if name == "OcrMiss":
        return "ocr_miss"
    if name == "Recovery":
        return "recovery"
    if name == "PageDetectMiss":
        return "detect_miss"
    if name == "Decision":
        return "decision"
    if name == "BattleStuck":
        return "battle_stuck"
    if name == "Click":
        return "click"
    if name == "ClickOutcome":
        return "click_outcome"
    return None


def _event_detail(ev) -> str:
    name = type(ev).__name__
    if name == "TaskEvent":
        return ev.task or ev.detail
    if name == "PageArrived":
        return ev.page
    if name == "PageSwitch":
        return f"{ev.src}>{ev.dst}"
    if name in ("OcrRead", "OcrMiss"):
        return ev.rule
    if name == "Recovery":
        return f"{ev.kind}:{ev.reason}"[:60]
    if name == "PageDetectMiss":
        return f"{ev.what}:{ev.scope}"
    if name == "Decision":
        return f"r{ev.round}:{ev.action}"
    if name == "BattleStuck":
        return ev.kind
    if name == "Click":
        return ev.target
    if name == "ClickOutcome":
        return ev.target
    return ""


# --------------------------------------------------------------------- status
def write_status(fields: dict, merge: bool = True):
    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        data = {}
        if merge and STATUS_FILE.exists():
            try:
                data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
        data.update(fields)
        data["updated_at"] = datetime.now().isoformat(timespec="seconds")
        tmp = STATUS_FILE.with_name(STATUS_FILE.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, STATUS_FILE)
    except OSError:
        pass  # status must never break collection


def read_status() -> dict:
    try:
        return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (TypeError, ValueError, OSError):
        return False


# -------------------------------------------------------------------- collector
class Collector:
    def __init__(self, args):
        self.args = args
        self.logs_dir = Path(args.logs)
        self.out_dir = Path(args.out)
        self.adb = Path(args.adb)
        self.triggers = set(t.strip() for t in args.triggers.split(",")
                            if t.strip())
        self.min_interval = float(args.min_interval)
        self.max_bytes = int(float(args.max_gb) * (1 << 30))
        self.poll = float(args.poll)
        self.serial = args.serial or resolve_serial(self.adb,
                                                    self.logs_dir)
        self.files = {}            # path -> byte offset already consumed
        self.file_serials = {}     # path -> serial of THAT instance's screen
        self.current_task = None
        self.last_hash = None
        self.last_capture_mono = 0.0
        self.stats = {"captured": 0, "skipped_dup": 0, "skipped_throttle": 0,
                      "errors": 0, "bytes": 0}
        self.counts = {}
        self.running = True

    # -- retention ---------------------------------------------------------
    def _enforce_retention(self):
        if self.max_bytes <= 0:
            return
        day_dirs = sorted((p for p in self.out_dir.glob("20*") if p.is_dir()),
                          key=lambda p: p.name)
        total = sum(f.stat().st_size for d in day_dirs for f in d.glob("*.png"))
        # never delete the newest day; stop as soon as we are under the cap
        for d in day_dirs[:-1] if len(day_dirs) > 1 else []:
            if total <= self.max_bytes:
                break
            size = sum(f.stat().st_size for f in d.glob("*.png"))
            for f in d.glob("*.png"):
                try:
                    f.unlink()
                except OSError:
                    pass
            try:
                d.rmdir()
            except OSError:
                pass
            total -= size
            log(f"retention: pruned {d.name} ({size / 1e6:.1f} MB)")

    # -- capture -----------------------------------------------------------
    def capture(self, ev, trigger: str, event_ts: datetime, offset: int,
                log_name: str, message: str, serial: str | None = None):
        now_mono = time.monotonic()
        if now_mono - self.last_capture_mono < self.min_interval:
            self.stats["skipped_throttle"] += 1
            return
        serial = serial or self.serial
        if not serial:
            serial = resolve_serial(self.adb, self.logs_dir)
            if not serial:
                self.stats["errors"] += 1
                log("no adb device in state 'device'; will retry")
                time.sleep(2.0)
                return
        try:
            png = screencap(self.adb, serial)
        except Exception as exc:  # noqa: BLE001
            self.stats["errors"] += 1
            log(f"screencap failed on {serial} ({exc}); re-detecting serial")
            fresh = config_serial_for(log_name, self.logs_dir) \
                or (detect_serial_in_file(self.logs_dir / log_name)
                    if log_name else None)
            serial = fresh or resolve_serial(self.adb, self.logs_dir)
            if not serial:
                return
            try:
                png = screencap(self.adb, serial)
            except Exception as exc2:  # noqa: BLE001
                self.stats["errors"] += 1
                log(f"screencap retry failed ({exc2}); dropping frame")
                return
        self.last_capture_mono = time.monotonic()

        digest = hashlib.sha256(png).hexdigest()
        if digest == self.last_hash:
            self.stats["skipped_dup"] += 1
            return
        self.last_hash = digest

        capture_dt = datetime.now()
        latency_ms = round((capture_dt - event_ts).total_seconds() * 1000)
        if latency_ms > 2000:
            log(f"alignment warning: latency {latency_ms}ms for {trigger}")
        day_dir = self.out_dir / f"{event_ts:%Y-%m-%d}"
        day_dir.mkdir(parents=True, exist_ok=True)
        task = _SAFE_NAME.sub("_", self.current_task or "none")[:24]
        fname = (f"{event_ts:%H%M%S}_{event_ts.microsecond // 1000:03d}"
                 f"_{trigger}_{task}_{digest[:8]}.png")
        path = day_dir / fname
        path.write_bytes(png)
        w, h = png_size(png)
        record = {
            "file": f"{day_dir.name}/{fname}",
            "event": trigger,
            "task": self.current_task,
            "detail": _event_detail(ev),
            "message": message[:200],
            "event_ts": event_ts.isoformat(timespec="milliseconds"),
            "capture_ts": capture_dt.isoformat(timespec="milliseconds"),
            "latency_ms": latency_ms,
            "log_file": log_name,
            "offset": offset,
            "sha256": digest,
            "bytes": len(png),
            "width": w,
            "height": h,
            "serial": serial,
        }
        index = self.out_dir / f"index-{day_dir.name}.jsonl"
        with open(index, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.stats["captured"] += 1
        self.stats["bytes"] += len(png)
        self.counts[trigger] = self.counts.get(trigger, 0) + 1
        write_status({
            "state": "running", "pid": os.getpid(),
            "last_capture_at": capture_dt.isoformat(timespec="seconds"),
            "last_capture": record["file"], "serial": serial,
            "current_task": self.current_task,
            "counts": self.counts, "stats": self.stats,
        })
        if self.stats["captured"] % 50 == 0:
            self._enforce_retention()
            write_status({"stats": self.stats, "counts": self.counts})

    # -- log tailing --------------------------------------------------------
    def _poll_files(self):
        """(Re)glob the log dir; open new files at EOF (or start)."""
        for p in sorted(self.logs_dir.glob("*_tomoe*.txt")):
            key = str(p)
            if key in self.files:
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            start = 0 if self.args.from_start else size
            self.files[key] = start
            # per-instance serial: tomoe1 and tomoe2 drive different screens.
            # The OAS config pin is authoritative (see config_serial_for);
            # AdbDevice-line sniffing remains as fallback for odd names.
            serial = config_serial_for(p.name, self.logs_dir) \
                or detect_serial_in_file(p)
            self.file_serials[key] = serial
            if serial:
                log(f"tailing {p.name} from offset {start} (serial={serial})"
                    f"{' [history included]' if start == 0 else ''}")
            else:
                log(f"tailing {p.name} from offset {start} "
                    f"(serial unknown — will use fallback)"
                    f"{' [history included]' if start == 0 else ''}")

    def _consume(self):
        for key, offset in list(self.files.items()):
            p = Path(key)
            try:
                if not p.exists():
                    del self.files[key]
                    continue
                size = p.stat().st_size
                if size < offset:      # rotated/truncated -> restart at 0
                    offset = 0
                if size == offset:
                    continue
                with open(p, "r", encoding="utf-8", errors="replace") as fh:
                    fh.seek(offset)
                    chunk = fh.read()
                    self.files[key] = fh.tell()
            except OSError as exc:
                self.stats["errors"] += 1
                log(f"read {p.name} failed: {exc}")
                continue
            base = offset
            for line in chunk.splitlines():
                base += len(line.encode("utf-8", "replace")) + 1
                m = LINE_RE.match(line)
                if not m:
                    continue
                try:
                    logline = LogLine(
                        ts=datetime.strptime(m.group("ts"),
                                             "%Y-%m-%d %H:%M:%S.%f"),
                        source=m.group("source"), level=m.group("level"),
                        message=m.group("msg"))
                    ev = classify(logline)
                except (ValueError, KeyError):
                    continue
                if ev is None:
                    continue
                if type(ev).__name__ == "TaskEvent" and ev.kind in (
                        "start", "sched_start") and ev.task:
                    self.current_task = ev.task
                trigger = _trigger_of(ev)
                if trigger and trigger in self.triggers:
                    self.capture(ev, trigger, logline.ts, base, p.name,
                                 logline.message,
                                 serial=self.file_serials.get(key))

    def run(self):
        if not self.logs_dir.is_dir():
            raise SystemExit(f"log directory not found: {self.logs_dir}")
        if not self.adb.is_file():
            raise SystemExit(f"adb not found: {self.adb} (use --adb)")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        write_status({
            "state": "running", "pid": os.getpid(),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "logs": str(self.logs_dir), "out": str(self.out_dir),
            "serial": self.serial, "triggers": sorted(self.triggers),
            "counts": self.counts, "stats": self.stats,
        })
        log(f"collector started (pid {os.getpid()}), serial={self.serial}, "
            f"triggers={sorted(self.triggers)}, out={self.out_dir}")
        if not self.serial:
            log("warning: no adb device detected yet; will keep retrying")
        while self.running:
            try:
                self._poll_files()
                self._consume()
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001 — never die
                self.stats["errors"] += 1
                log(f"loop error: {type(exc).__name__}: {exc}")
            time.sleep(self.poll)


def status_cmd():
    st = read_status()
    if not st:
        print("(no status file — collector has never run)")
        return
    print(json.dumps(st, ensure_ascii=False, indent=1))
    out = Path(st.get("out") or DEFAULT_OUT)
    if out.is_dir():
        n = sum(1 for _ in out.glob("20*/*.png"))
        print(f"\n frames on disk: {n}")
        idx = sorted(out.glob("index-*.jsonl"))
        print(f" index files: {[p.name for p in idx]}")


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Collect aligned screenshots for the VLM data flywheel",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("--status", action="store_true")
    p.add_argument("--logs", default=str(DEFAULT_LOGS),
                   help="OAS log directory to tail")
    p.add_argument("--out", default=str(DEFAULT_OUT),
                   help="output root (datasets/screenshots)")
    p.add_argument("--adb", default=str(DEFAULT_ADB),
                   help="path to adb.exe")
    p.add_argument("--serial", default=None,
                   help="adb serial (default: auto-detect first device)")
    p.add_argument("--triggers", default=",".join(DEFAULT_TRIGGERS),
                   help="comma-separated trigger set; optional: "
                        + ",".join(OPTIONAL_TRIGGERS))
    p.add_argument("--from-start", action="store_true",
                   help="also capture for events already in the logs")
    p.add_argument("--min-interval", type=float, default=0.4,
                   help="minimum seconds between captures")
    p.add_argument("--max-gb", type=float, default=10.0,
                   help="retention cap in GB (oldest days pruned; 0 = off)")
    p.add_argument("--poll", type=float, default=0.2,
                   help="log polling interval in seconds")
    args = p.parse_args(argv)
    if args.status:
        status_cmd()
        raise SystemExit(0)
    return args


def main(argv) -> int:
    args = parse_args(argv)
    st = read_status()
    if st.get("state") == "running" and _pid_alive(st.get("pid")):
        raise SystemExit(f"collector already running (pid {st['pid']})")
    Collector(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
