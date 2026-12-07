"""Idle backoff rules: empty runs must not repeat on short fixed intervals."""
import unittest

from server.teacher_student import IDLE_BACKOFF_RULES, idle_backoff_for


class IdleBackoffTests(unittest.TestCase):
    def test_delegation_nothing_to_do_backs_off_8h(self):
        self.assertEqual(idle_backoff_for("Delegation", "nothing_to_do", {}), (8 * 3600, "backoff_delegation_idle_8h"))

    def test_realm_raid_no_ticket_backs_off_3h_only_without_settled_battle(self):
        self.assertEqual(idle_backoff_for("RealmRaid", "account_blocked", {})[0], 3 * 3600)
        self.assertIsNone(idle_backoff_for("RealmRaid", "account_blocked", {"battle_settlement_observed": True}))

    def test_ryou_toppa_no_target_backs_off_2h_only_when_zero_battles(self):
        self.assertEqual(idle_backoff_for("RyouToppa", "no_attackable_targets", {"ryou_battles_fought": 0})[0], 2 * 3600)
        self.assertIsNone(idle_backoff_for("RyouToppa", "no_attackable_targets", {"ryou_battles_fought": 3}))

    def test_productive_or_unknown_runs_never_back_off(self):
        for task, reason in (
            ("RyouToppa", "ryou_tickets_exhausted"),
            ("RealmRaid", "battle_settled"),
            ("RealmRaid", "circuit_breaker"),
            ("Delegation", "claimed"),
            ("DailyTrifles", "nothing_to_do"),
            ("", None),
        ):
            self.assertIsNone(idle_backoff_for(task, reason, {}), (task, reason))

    def test_all_sources_are_backoff_prefixed_for_client_sync(self):
        for sec, src in IDLE_BACKOFF_RULES.values():
            self.assertTrue(src.startswith("backoff_"))
            self.assertGreaterEqual(sec, 3600)


if __name__ == "__main__":
    unittest.main()
