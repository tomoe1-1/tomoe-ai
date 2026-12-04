"""Automatic CfC routing/deduplication tests; no real training or model updates."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import autotrain, liquid_auto
from tools import liquid_experiment as liquid
from tools.test_liquid_policy import make_featurizer, make_sequence
from trace.liquid_data import TimeConfig, encode_sequences


def configuration():
    return liquid_auto.load_config()


def prepared_data(config):
    sequences = [make_sequence(day) for day in (1, 2, 3)]
    featurizer = make_featurizer(sequences[:1])
    time = TimeConfig()
    encoded = {role: encode_sequences([seq], featurizer, time)
               for role, seq in zip(("train", "val", "test"), sequences)}
    return {
        "config": time, "featurizer": featurizer, "encoded": encoded,
        "manifest": {"content_sha256": "frozen-content"},
        "data": {"time_config": asdict(time),
                 "episodes": {role: [seq.sequence.key] for role, items in encoded.items() for seq in items},
                 "audit": {"excluded": {}}},
    }


def completed_result(config, prepared, identity, run_id="liquid-fixture"):
    metrics = {"n": 250, "top1": 0.96, "macro_top1": 0.96,
               "precision_at_conf": 0.99, "coverage_at_conf": 0.9, "ece": 0.02,
               "unknown_labels": 0}
    return {
        "run_id": run_id, "task": config["task"], "snapshot_id": "snap-fixture",
        "snapshot_content_sha256": prepared["manifest"]["content_sha256"],
        "created_at": "2026-01-04T12:00:00", "training_identity": identity,
        "training_identity_version": 2,
        "hyperparams": {
            **{key: config[key] for key in liquid.TRAINING_OPTIONS},
            **{key: config[key] for key in liquid.EXTENDED_DEFAULTS if key in config},
        },
        "environment": {"device": config["device"]}, "data": deepcopy(prepared["data"]),
        "models": {"cfc": {"reload_verified": True, "weights_sha256": "pending",
                             "metrics": {"test": metrics}}},
        "cfc_gate": {"certified": 1, "eligible": 1},
        "deployment": {"mode": "shadow_only", "execute": False, "promoted": False,
                       "decision": "continue_read_only_shadow", "offline_checks_passed": True},
    }


class AutomaticPlanningTests(unittest.TestCase):
    def setUp(self):
        self.config = configuration()
        self.args = liquid_auto.training_args(self.config, ROOT / "datasets" / "fixture")
        self.prepared = prepared_data(self.config)
        self.identity = liquid.training_identity(self.prepared, self.args)

    def test_current_default_is_cfc_isolated_and_non_executing(self):
        self.assertEqual(self.config["primary_model"], "cfc")
        self.assertIn("training", self.config["python"])
        self.assertFalse(self.config["auto_promote"])
        self.assertFalse(self.config["training_execute"])
        self.assertTrue(self.config["reuse_completed_runs"])

    def test_training_command_never_contains_legacy_entrypoint_or_promote(self):
        command = liquid_auto.command(self.config, Path("snapshot"), "liquid-cycle-test")
        self.assertEqual(command[0], self.config["python"])
        self.assertEqual(Path(command[2]).name, "liquid_experiment.py")
        self.assertNotIn("--promote", command)
        self.assertNotIn("--execute", command)
        self.assertIn("--snapshot", command)

    def test_profile_cannot_select_softmax_or_enable_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            for change in ({"primary_model": "softmax"}, {"auto_promote": True},
                           {"training_execute": True}, {"mode": "execute"}):
                path.write_text(json.dumps(dict(self.config, **change)), encoding="utf-8")
                with self.assertRaises(ValueError):
                    liquid_auto.load_config(path)

    def test_independent_play_permission_never_enters_training_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps(dict(self.config, execute=True,
                                             play_model="existing/user/play/model")))
            config = liquid_auto.load_config(path)
            self.assertTrue(config["execute"])
            self.assertFalse(config["training_execute"])
            command = liquid_auto.command(config, Path("snapshot"), "liquid-cycle-test")
            self.assertNotIn("--execute", command)
            self.assertNotIn(config["play_model"], command)

    def test_missing_isolated_environment_is_not_a_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps(dict(self.config, python=str(Path(tmp) / "missing.exe"))))
            with self.assertRaisesRegex(ValueError, "isolated CfC Python is missing"):
                liquid_auto.load_config(path)

    def test_unrelated_audit_changes_do_not_retrain_the_same_task(self):
        changed = deepcopy(self.prepared)
        changed["data"]["audit"]["excluded"]["failed"] = 100
        changed["manifest"]["content_sha256"] = "other-task-log-growth"
        self.assertEqual(self.identity, liquid.training_identity(changed, self.args))

    def test_worker_hardware_change_does_not_retrain_portable_weights(self):
        args = deepcopy(self.args)
        args.device = "cuda" if args.device == "cpu" else "cpu"
        args.threads += 1
        self.assertEqual(self.identity, liquid.training_identity(self.prepared, args))

    def test_changed_causal_state_label_time_or_parameters_invalidates_identity(self):
        for field in ("features", "labels", "deltas", "resets"):
            changed = deepcopy(self.prepared)
            array = getattr(changed["encoded"]["train"][0], field)
            if field == "features":
                array[0, 0] += 1
            elif field == "resets":
                array[0] = not array[0]
            else:
                array[0] += 1
            self.assertNotEqual(self.identity, liquid.training_identity(changed, self.args))
        changed_args = deepcopy(self.args)
        changed_args.hidden += 1
        self.assertNotEqual(self.identity, liquid.training_identity(self.prepared, changed_args))

    def test_append_only_logs_keep_all_history_and_conflicts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index, data in enumerate((b"old\n", b"old\nnew\n", b"different\n")):
                parent = root / str(index)
                parent.mkdir()
                path = parent / "2026-01-01_tomoe1.txt"
                path.write_bytes(data)
                paths.append(path)
            chosen = liquid_auto.merge_log_contents(paths[:2])
            self.assertEqual(chosen[paths[0].name][1], b"old\nnew\n")
            self.assertEqual(liquid_auto.merge_log_contents(paths[1::-1])[paths[0].name][1], b"old\nnew\n")
            with self.assertRaisesRegex(ValueError, "non-append"):
                liquid_auto.merge_log_contents(paths)

    def test_snapshot_is_immutable_and_existing_split_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "2026-01-01_tomoe1.txt"
            source.write_bytes(b"expert trace")
            selected = liquid_auto.merge_log_contents([source])
            with patch.object(liquid_auto, "ROOT", root):
                snapshot = liquid_auto.freeze_contents(selected)
                liquid.verify_snapshot(snapshot)
                (snapshot / "split.json").write_text("user-owned split")
                manifest = (snapshot / "manifest.json").read_bytes()
                self.assertEqual(liquid_auto.freeze_contents(selected), snapshot)
                self.assertEqual((snapshot / "manifest.json").read_bytes(), manifest)
                self.assertEqual((snapshot / "split.json").read_text(), "user-owned split")

    def test_missing_live_logs_use_verified_frozen_history(self):
        with patch.object(liquid_auto, "_log_paths", return_value=[]), \
                patch.object(liquid, "resolve_snapshot", return_value=Path("history")), \
                patch.object(liquid, "verify_snapshot") as verify:
            self.assertEqual(liquid_auto.select_snapshot(self.config), Path("history"))
            verify.assert_called_once()

    def test_no_sources_returns_waiting_not_a_training_error(self):
        with patch.object(liquid_auto, "_log_paths", return_value=[]), \
                patch.object(liquid, "resolve_snapshot", side_effect=ValueError("no history")):
            self.assertIsNone(liquid_auto.select_snapshot(self.config))

    def write_candidate(self, directory):
        (directory / "cfc").mkdir(parents=True)
        weights = b"owned test checkpoint"
        (directory / "cfc" / "policy.pt").write_bytes(weights)
        checksum = hashlib.sha256(weights).hexdigest()
        result = completed_result(self.config, self.prepared, self.identity, directory.name)
        result["models"]["cfc"]["weights_sha256"] = checksum
        (directory / "result.json").write_text(json.dumps(result))
        meta = {"kind": "cfc", "format_version": 1, "mode": "shadow_only", "execute": False,
                "hidden": self.config["hidden"], "feature_dim": self.prepared["featurizer"].dim,
                "n_labels": len(self.prepared["featurizer"].vocabs["label"]),
                "featurizer": self.prepared["featurizer"].to_dict(),
                "time_config": self.prepared["data"]["time_config"], "weights_sha256": checksum,
                "data": {"tasks": [self.config["task"]]}}
        (directory / "cfc" / "policy.json").write_text(json.dumps(meta))
        return result

    def test_completed_run_is_reused_only_with_matching_inputs_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "liquid-fixture"
            self.write_candidate(directory)
            self.assertIsNotNone(liquid_auto._compatible_result(directory, self.config, self.prepared, self.identity))
            self.assertIsNone(liquid_auto._compatible_result(directory, self.config, self.prepared, "changed"))
            (directory / "cfc" / "policy.pt").write_bytes(b"tampered")
            self.assertIsNone(liquid_auto._compatible_result(directory, self.config, self.prepared, self.identity))

    def test_old_manual_pilot_can_be_adopted_without_fake_retraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "liquid-fixture"
            result = self.write_candidate(directory)
            result.pop("training_identity")
            result.pop("training_identity_version")
            (directory / "result.json").write_text(json.dumps(result))
            self.assertIsNotNone(liquid_auto._compatible_result(directory, self.config, self.prepared, self.identity))

    def test_existing_run_cycle_cfc_candidate_is_reused_but_legacy_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "experiments" / "run-cycle-existing-cfc"
            self.write_candidate(directory)
            legacy = root / "experiments" / "run-cycle-old-softmax"
            legacy.mkdir()
            (legacy / "result.json").write_text(json.dumps({"model": "softmax"}))
            with patch.object(liquid_auto, "ROOT", root):
                result = liquid_auto.find_completed(self.config, self.prepared, self.identity)
            self.assertEqual(result["run_id"], directory.name)


class SchedulerRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = configuration()
        self.config.pop("training_scope", None)
        self.prepared = prepared_data(self.config)
        self.args = liquid_auto.training_args(self.config, Path("snapshot"))
        self.identity = liquid.training_identity(self.prepared, self.args)
        self.result = completed_result(self.config, self.prepared, self.identity)
        self.state = {"cycles": 7, "current_run": "serving-run", "user_setting": "preserve"}
        self.patches = [
            patch.object(liquid_auto, "load_config", return_value=self.config),
            patch.object(liquid_auto, "select_snapshot", return_value=Path("snapshot")),
            patch.object(liquid, "prepare_dataset", return_value=self.prepared),
            patch.object(autotrain, "EXPERIMENT_DIR", self.root),
            patch.object(autotrain, "HISTORY", self.root / "history.jsonl"),
            patch.object(autotrain, "save_state"), patch.object(autotrain, "update_status"),
            patch.object(autotrain, "log"), patch.object(autotrain, "_mark_waiting"),
            patch.object(autotrain, "prune"), patch.object(autotrain, "_refresh_readiness"),
            patch.object(autotrain, "_run_legacy_cycle"),
        ]
        for item in self.patches:
            item.start()
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def assert_no_legacy_updates(self):
        autotrain._run_legacy_cycle.assert_not_called()
        autotrain.prune.assert_not_called()
        autotrain._refresh_readiness.assert_not_called()
        self.assertEqual(self.state["current_run"], "serving-run")
        self.assertEqual(self.state["user_setting"], "preserve")

    def test_unchanged_inputs_adopt_pilot_without_spawning_or_advancing_cycles(self):
        with patch.object(liquid_auto, "find_completed", return_value=self.result), \
                patch.object(autotrain.subprocess, "run") as spawn:
            self.assertFalse(autotrain.run_cycle(Path("oas"), [], self.state))
            spawn.assert_not_called()
        self.assertEqual(self.state["cycles"], 7)
        self.assertEqual(self.state["liquid_training"]["primary_model"], "cfc")
        self.assertFalse(self.state["liquid_training"]["execute"])
        first_history = autotrain.HISTORY.read_text()
        with patch.object(liquid_auto, "find_completed", return_value=self.result), \
                patch.object(autotrain.subprocess, "run") as spawn:
            self.assertFalse(autotrain.run_cycle(Path("oas"), [], self.state))
            spawn.assert_not_called()
        self.assertEqual(autotrain.HISTORY.read_text(), first_history)
        self.assert_no_legacy_updates()

    def test_new_task_data_runs_isolated_cfc_and_keeps_serving_pointer(self):
        def execute(command, **kwargs):
            self.result["run_id"] = command[command.index("--run-id") + 1]
            return SimpleNamespace(returncode=0, stdout="CfC trained", stderr="")
        with patch.object(liquid_auto, "find_completed", return_value=None), \
                patch.object(autotrain.subprocess, "run", side_effect=execute) as spawn, \
                patch.object(liquid_auto, "_compatible_result", side_effect=lambda *args: self.result):
            self.assertTrue(autotrain.run_cycle(Path("oas"), [], self.state))
        command = spawn.call_args.args[0]
        self.assertEqual(Path(command[2]).name, "liquid_experiment.py")
        self.assertEqual(command[0], self.config["python"])
        self.assertNotIn("--promote", command)
        self.assertEqual(self.state["cycles"], 8)
        self.assertFalse(self.state["liquid_training"]["promoted"])
        self.assert_no_legacy_updates()

    def test_force_explicitly_retrains_but_still_cannot_publish(self):
        with patch.object(liquid_auto, "find_completed") as find, \
                patch.object(autotrain.subprocess, "run", return_value=SimpleNamespace(
                    returncode=1, stdout="", stderr="test failure")):
            self.assertFalse(autotrain.run_cycle(Path("oas"), [], self.state, force=True))
            find.assert_not_called()
        self.assert_no_legacy_updates()

    def test_failure_or_timeout_never_falls_back_to_legacy_training(self):
        for response in (SimpleNamespace(returncode=1, stdout="", stderr="missing ncps"),
                         subprocess.TimeoutExpired("CfC", 3600)):
            context = (patch.object(autotrain.subprocess, "run", side_effect=response)
                       if isinstance(response, Exception) else
                       patch.object(autotrain.subprocess, "run", return_value=response))
            with patch.object(liquid_auto, "find_completed", return_value=None), context:
                self.assertFalse(autotrain.run_cycle(Path("oas"), [], self.state))
        self.assertEqual(self.state["cycles"], 7)
        self.assert_no_legacy_updates()

    def test_disabled_profile_does_not_read_data_or_spawn_training(self):
        self.config["enabled"] = False
        with patch.object(autotrain.subprocess, "run") as spawn:
            self.assertFalse(autotrain.run_cycle(Path("oas"), [], self.state))
            spawn.assert_not_called()
        liquid_auto.select_snapshot.assert_not_called()
        self.assert_no_legacy_updates()

    def test_bad_configuration_stops_instead_of_reverting_to_softmax(self):
        liquid_auto.load_config.side_effect = ValueError("bad profile")
        with self.assertRaises(ValueError):
            autotrain.run_cycle(Path("oas"), [], self.state)
        self.assert_no_legacy_updates()


if __name__ == "__main__":
    unittest.main(verbosity=2)
