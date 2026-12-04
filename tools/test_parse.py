"""Guard tests for the trace parser.

Regression cases discovered while building the pipeline (2026-10-21):
- task-start banners are THREE rows; the middle row carries the task name
  (``──── MOMENTACTIVITY ────``) and must not be folded into the message
- wrapped messages (rule names, file paths) MUST still be folded
- ``Scheduler: Start task `X``` marks an episode boundary

Run: python tools/test_parse.py   (or: python -m unittest discover -s tools)
"""
import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.parse import (LINE_RE, _is_decoration, classify, iter_log_lines)
from trace.schema import (Click, LogLine, PageSwitch, TaskEvent)

_BANNER = "\u2550" * 96
_TASK_BANNER = "\u2500" * 20 + " MOMENTACTIVITY " + "\u2500" * 30


def _line(ts, source, level, msg):
    return f"{ts} | {source:>18} | {level:>8} | {msg}"


class TestDecorationGuard(unittest.TestCase):
    def test_pure_banner(self):
        self.assertTrue(_is_decoration(_BANNER))

    def test_banner_with_label(self):
        # the middle row of a task banner carries letters
        self.assertTrue(_is_decoration(_TASK_BANNER))

    def test_plain_continuation_is_not_banner(self):
        self.assertFalse(_is_decoration("UI_UI_BACK_YELLOW"))

    def test_path_continuation_is_not_banner(self):
        self.assertFalse(
            _is_decoration("C:\\Users\\x\\tasks\\Foo\\script_task.py, module_name: script_task"))


class TestFolding(unittest.TestCase):
    def _parse(self, text, tmp="mem"):
        import tempfile
        import os
        fd, path = tempfile.mkstemp(suffix=".txt", text=False)
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
        try:
            return list(iter_log_lines(path))
        finally:
            os.unlink(path)

    def test_wrapped_message_folds(self):
        text = (_line("2026-10-20 00:00:00.000", "navigator.py:0290", "WARNING",
                      "Navigation click fenced; reidentify after Android BACK: Click state unchanged; repeat blocked:")
                + "\nUI_UI_BACK_YELLOW\n")
        lines = self._parse(text)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].message.endswith("repeat blocked: UI_UI_BACK_YELLOW"))

    def test_task_banner_not_folded(self):
        text = ("\n".join([
            _line("2026-10-20 00:00:37.422", "script.py:0900", "INFO",
                  "Scheduler: Start task `MomentActivity`"),
            _BANNER,
            _TASK_BANNER,
            _BANNER,
            _line("2026-10-20 00:00:37.427", "config_model.py:0259", "INFO", "auto save config"),
        ]) + "\n")
        lines = self._parse(text)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0].message, "Scheduler: Start task `MomentActivity`")
        ev = classify(lines[0])
        self.assertIsInstance(ev, TaskEvent)
        self.assertEqual((ev.kind, ev.task), ("sched_start", "MomentActivity"))

    def test_module_path_continuation_folds(self):
        text = ("\n".join([
            _line("2026-10-20 00:00:37.623", "script.py:0697", "INFO", "module_path:"),
            "C:\\Users\\x\\tasks\\MomentActivity\\script_task.py, module_name: script_task",
        ]) + "\n")
        lines = self._parse(text)
        self.assertEqual(len(lines), 1)
        self.assertIn("module_name: script_task", lines[0].message)


class TestClassify(unittest.TestCase):
    def _cls(self, msg):
        return classify(LogLine(datetime(2026, 10, 20), "x.py:0001", "INFO", msg))

    def test_click(self):
        ev = self._cls("[0.14s] Click ( 156,  328) @ RS_RS_N")
        self.assertIsInstance(ev, Click)
        self.assertEqual((ev.target, ev.x, ev.y), ("RS_RS_N", 156, 328))

    def test_page_switch(self):
        ev = self._cls("Page switch: page_main -> page_town")
        self.assertIsInstance(ev, PageSwitch)
        self.assertEqual((ev.src, ev.dst), ("page_main", "page_town"))

    def test_sched_end(self):
        ev = self._cls("Scheduler: End task `WantedQuests`")
        self.assertIsInstance(ev, TaskEvent)
        self.assertEqual((ev.kind, ev.task), ("end", "WantedQuests"))

    def test_unknown_returns_none(self):
        self.assertIsNone(self._cls("some future log line we do not know"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
