"""Tests for the autotrain auto-day fallback."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import experiment  # noqa: E402
from tools.experiment import choose_day_roles  # noqa: E402
from trace.episodes import Episode  # noqa: E402
from trace.schema import Click  # noqa: E402


def episode(day: int, click: bool = True) -> Episode:
    start = datetime(2026, 10, day, 12, 0, 0)
    events = [Click(start, "RULE_A", 10, 20, 0.1)] if click else []
    return Episode(task="TaskA", start=start, outcome="success", events=events)


class DayFallbackTests(unittest.TestCase):
    def test_skips_newest_day_without_evaluation_pairs(self):
        episodes = [
            episode(18), episode(19), episode(20), episode(21),
            episode(22, click=False),
        ]
        self.assertEqual(
            choose_day_roles(episodes),
            ("2026-10-20", ["2026-10-21"]),
        )

    def test_walks_back_multiple_empty_tail_days(self):
        episodes = [
            episode(18), episode(19), episode(20),
            episode(21, click=False), episode(22, click=False),
        ]
        self.assertEqual(
            choose_day_roles(episodes),
            ("2026-10-19", ["2026-10-20"]),
        )

    def test_auto_resolver_wraps_scalar_validation_day(self):
        with patch.object(
                experiment, "days_with_eval_data",
                return_value=("2026-10-21", ["2026-10-22"])):
            self.assertEqual(
                experiment.resolve_auto_days(Path(".")),
                (["2026-10-21"], ["2026-10-22"]),
            )

    def test_reports_when_no_split_has_data(self):
        episodes = [episode(day, click=False) for day in (18, 19, 20, 21)]
        with self.assertRaises(SystemExit):
            choose_day_roles(episodes)


if __name__ == "__main__":
    unittest.main()
