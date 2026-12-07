"""Game guard: stop clicking when Onmyoji crashed / left foreground mid-run."""
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace import live  # noqa: E402
from server import emulator_manager as em  # noqa: E402


def _runner():
    r = object.__new__(live.LiveRunner)
    r.state_provider = None
    r.stats = {}
    r.events = []
    r._emit = lambda **ev: r.events.append(ev)
    r.runner = types.SimpleNamespace(device=types.SimpleNamespace(serial="127.0.0.1:16448"))
    r.config_name = "tomoe2"
    return r


class GameGuardTests(unittest.TestCase):
    def _probe(self, r, states):
        seq = list(states)
        clock = [1000.0]

        def fake_mono():
            clock[0] += 10.0  # always past the rate limit
            return clock[0]

        results = []
        with mock.patch.object(em, "inspect_game_state", side_effect=lambda s: {"game_state": seq.pop(0)}), \
                mock.patch.object(live.time, "monotonic", side_effect=fake_mono):
            for _ in range(len(states)):
                results.append(r._game_left_foreground())
        return results

    def test_requires_two_consecutive_non_foreground_readings(self):
        r = _runner()
        self.assertEqual(self._probe(r, ["not_running", "not_running"]), [False, True])
        self.assertEqual(r.stats["game_exited_state"], "not_running")
        self.assertEqual([e["event"] for e in r.events], ["not_foreground", "not_foreground"])

    def test_foreground_resets_and_never_alarms(self):
        r = _runner()
        self.assertEqual(self._probe(r, ["background", "foreground", "background", "foreground"]), [False] * 4)

    def test_rate_limited_and_env_disable(self):
        r = _runner()
        calls = []
        with mock.patch.object(em, "inspect_game_state", side_effect=lambda s: calls.append(s) or {"game_state": "not_running"}):
            r._game_left_foreground()
            r._game_left_foreground()  # within 8s -> skipped
        self.assertEqual(len(calls), 1)
        os.environ["TOMOE_GAME_GUARD"] = "0"
        try:
            self.assertFalse(_runner()._game_left_foreground())
        finally:
            os.environ.pop("TOMOE_GAME_GUARD", None)

    def test_no_serial_or_replay_is_noop(self):
        r = _runner()
        r.runner = types.SimpleNamespace(device=types.SimpleNamespace())
        self.assertFalse(r._game_left_foreground())
        r2 = _runner()
        r2.state_provider = lambda i: None
        self.assertFalse(r2._game_left_foreground())


if __name__ == "__main__":
    unittest.main()
