"""Instance isolation, non-raid ordering and multi-task scheduler regression."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import autotrain, liquid_auto, liquid_batch


class BatchTests(unittest.TestCase):
    def test_archive_excludes_tomoe1_and_selects_verified_tomoe2_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "datasets" / "snap-test"
            (snapshot / "logs").mkdir(parents=True)
            files = []
            for instance in ("tomoe1", "tomoe2"):
                name = f"2026-01-01_{instance}.txt"
                content = instance.encode()
                (snapshot / "logs" / name).write_bytes(content)
                files.append({"name": name, "size": len(content),
                              "sha256": hashlib.sha256(content).hexdigest()})
            (snapshot / "manifest.json").write_text(json.dumps(
                {"created_at": "2026-01-02T12:00:00", "files": files}))
            with patch.object(liquid_batch, "ROOT", root):
                selected, unavailable = liquid_batch.archive_contents("tomoe2")
            self.assertEqual(list(selected), ["2026-01-01_tomoe2.txt"])
            self.assertEqual(unavailable, [])

    def test_unverified_archive_never_becomes_expert_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "datasets" / "snap-test"
            (snapshot / "logs").mkdir(parents=True)
            name = "2026-01-01_tomoe2.txt"
            (snapshot / "logs" / name).write_bytes(b"tampered")
            (snapshot / "manifest.json").write_text(json.dumps({
                "created_at": "2026-01-02T12:00:00", "files": [
                    {"name": name, "size": 8, "sha256": "wrong"}]}))
            with patch.object(liquid_batch, "ROOT", root), self.assertRaises(ValueError):
                liquid_batch.archive_contents("tomoe2")

    def test_other_tasks_precede_both_raid_tasks(self):
        ordered = sorted(["RyouToppa", "RealmRaid", "DailyTrifles", "KekkaiUtilize", "Pets"],
                         key=liquid_batch.task_order)
        self.assertEqual(ordered[:2], ["DailyTrifles", "KekkaiUtilize"])
        self.assertEqual(set(ordered[-2:]), {"RyouToppa", "RealmRaid"})

    def test_public_report_excludes_private_training_arrays(self):
        result = liquid_batch.public_plans([{"task": "Pets", "status": "pending", "_prepared": object()}])
        self.assertEqual(result, [{"task": "Pets", "status": "pending"}])
        json.dumps(result)

    def test_profile_keeps_play_task_separate_from_all_task_training(self):
        config = liquid_auto.load_config()
        self.assertEqual(config["task"], "RyouToppa")
        self.assertEqual(config["training_scope"]["instance"], "tomoe2")
        self.assertEqual(config["training_scope"]["tasks"], "all")
        self.assertFalse(config["training_execute"])

    def test_scheduler_dispatches_instance_scoped_batch_not_single_raid(self):
        config = liquid_auto.load_config()
        with patch.object(liquid_auto, "load_config", return_value=config), \
                patch.object(autotrain, "run_multitask_cycle", return_value=True) as batch, \
                patch.object(autotrain, "_run_legacy_cycle") as legacy:
            self.assertTrue(autotrain.run_cycle(Path("oas"), [], {}))
            batch.assert_called_once()
            self.assertEqual(batch.call_args.args[0]["training_scope"]["instance"], "tomoe2")
            legacy.assert_not_called()

    def test_finished_initial_batch_is_adopted_without_retraining(self):
        config = liquid_auto.load_config()
        initial = config["training_scope"]["initial_batch"]
        result = {"run_id": initial, "instance": "tomoe2", "primary_model": "cfc",
                  "snapshot_id": "snapshot", "finished_at": "2026-01-01T12:00:00",
                  "execute": False, "promoted": False,
                  "counts": {"pending": 0, "trained": 1, "reused": 0, "failed": 0, "needs_data": 1},
                  "tasks": [{"task": "Pets", "status": "trained", "checkpoint": "experiments/test/cfc",
                             "offline_checks_passed": False, "metrics": {"n": 20, "top1": 0.8,
                                 "precision_at_conf": 0.9, "coverage_at_conf": 0.4}}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / initial).mkdir()
            (root / initial / "result.json").write_text(json.dumps(result))
            state = {"cycles": 5, "current_run": "serving"}
            with patch.object(autotrain, "EXPERIMENT_DIR", root), \
                    patch.object(autotrain, "HISTORY", root / "history.jsonl"), \
                    patch.object(autotrain, "save_state"), patch.object(autotrain, "_mark_waiting"), \
                    patch.object(autotrain, "log"), patch.object(autotrain.subprocess, "run") as spawn:
                self.assertFalse(autotrain.run_multitask_cycle(config, [], state))
                spawn.assert_not_called()
            self.assertEqual(state["current_run"], "serving")
            self.assertEqual(state["cycles"], 5)
            self.assertEqual(state["liquid_batches"]["tomoe2"]["checkpoints"]["Pets"], "experiments/test/cfc")


if __name__ == "__main__":
    unittest.main(verbosity=2)
