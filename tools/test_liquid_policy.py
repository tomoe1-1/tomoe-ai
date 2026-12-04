"""Liquid-policy regression tests: isolation, causality, time and shadow safety."""
from __future__ import annotations

from contextlib import redirect_stderr
from dataclasses import replace
from datetime import datetime, timedelta
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from trace.episodes import Episode
from trace.features import RUNTIME_DROP, RUNTIME_DROP_CATS, build_featurizer
from trace.liquid_data import (TimeConfig, auto_days, encode_sequences, flatten,
                               load_sequences, sequence_from_episode, split_sequences)
from trace.schema import Click, PageArrived, PageSwitch
from tools.liquid_experiment import parse_args, shadow_checks, verify_snapshot
from tools.liquid_shadow import jsonl_records, pair_from_state

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NCPS = importlib.util.find_spec("ncps") is not None
T0 = datetime(2026, 1, 1, 12)


def make_episode(day=1, labels=("RULE_A", "RULE_B", "RULE_A"), outcome="success"):
    start = T0 + timedelta(days=day - 1)
    events = [PageArrived(start, "page_a")]
    events += [Click(start + timedelta(seconds=1 + i * 2), label, 10, 20, 0.1)
               for i, label in enumerate(labels)]
    return Episode("RyouToppa", start, events[-1].ts + timedelta(seconds=1), outcome, events)


def make_sequence(day=1, labels=("RULE_A", "RULE_B", "RULE_A"), source=None):
    return sequence_from_episode(make_episode(day, labels),
                                 source or f"2026-01-{day:02d}_tomoe1.txt")


def make_featurizer(sequences):
    return build_featurizer(flatten(sequences),
                            drop=tuple(RUNTIME_DROP) + tuple(RUNTIME_DROP_CATS))


class SequenceDataTests(unittest.TestCase):
    def test_same_start_on_two_devices_does_not_mix(self):
        one = make_sequence(source="2026-01-01_tomoe1.txt")
        two = make_sequence(source="2026-01-01_tomoe2.txt")
        self.assertNotEqual(one.key, two.key)
        self.assertEqual(one.device, "tomoe1")
        self.assertEqual(two.device, "tomoe2")
        self.assertTrue(all(p.episode == one.key for p in one.pairs))

    def test_timestamp_extraction_matches_actions_not_page_events(self):
        seq = make_sequence()
        self.assertEqual([int((t - T0).total_seconds()) for t in seq.timestamps], [1, 3, 5])
        self.assertEqual([p.episode_step for p in seq.pairs], [0, 1, 2])

    def test_navigation_destination_is_still_not_a_confirmed_page(self):
        ep = make_episode()
        ep.events.insert(1, PageSwitch(T0, "page_a", "page_b"))
        seq = sequence_from_episode(ep, "tomoe1.txt")
        self.assertEqual(seq.pairs[0].page, "page_a")
        self.assertEqual(seq.pairs[0].nav_goal, "page_b")
        fz = make_featurizer([seq])
        changed = replace(seq.pairs[0], nav_goal="page_future")
        np.testing.assert_array_equal(fz.vector(changed), fz.vector(seq.pairs[0]))

    def test_backwards_action_clock_is_rejected(self):
        ep = make_episode()
        ep.events[-1] = replace(ep.events[-1], ts=T0)
        with self.assertRaisesRegex(ValueError, "backwards"):
            sequence_from_episode(ep, "tomoe1.txt")

    def test_failed_open_and_empty_episodes_are_audited_not_experts(self):
        episodes = [make_episode(), make_episode(outcome="failed"),
                    make_episode(outcome="open"),
                    Episode("RyouToppa", T0, outcome="success")]
        with patch("trace.liquid_data.segment", return_value=episodes):
            seq, audit = load_sequences([ROOT / "test_tomoe1.txt"], ["RyouToppa"])
        self.assertEqual(len(seq), 1)
        self.assertEqual(audit["outcomes"], {"success": 2, "failed": 1, "open": 1})
        self.assertEqual(audit["excluded"]["failed"], 1)
        self.assertEqual(audit["excluded"]["invalid_or_empty_sequence"], 1)

    def test_conflicting_source_names_cannot_merge_memory(self):
        with patch("trace.liquid_data.segment", return_value=[]):
            with self.assertRaisesRegex(ValueError, "duplicate log basename"):
                load_sequences([ROOT / "a" / "same_tomoe1.txt", ROOT / "b" / "same_tomoe1.txt"],
                               ["RyouToppa"])

    def test_strict_split_excludes_unlisted_future_days(self):
        sequences = [make_sequence(day) for day in (1, 2, 3, 4)]
        roles, meta = split_sequences(sequences, ["2026-01-02"], ["2026-01-03"])
        self.assertEqual([s.day for s in roles["train"]], ["2026-01-01"])
        self.assertEqual(meta["excluded_boundary_or_unselected"], [sequences[-1].key])
        seen = [s.key for role in roles.values() for s in role]
        self.assertEqual(len(seen), len(set(seen)))

    def test_cross_midnight_role_boundary_is_not_split_or_leaked(self):
        crossing = make_sequence()
        crossing.end = datetime(2026, 1, 2, 0, 1)
        ordinary = make_sequence(source="2026-01-01_tomoe2.txt")
        roles, meta = split_sequences([crossing, ordinary, make_sequence(2), make_sequence(3)],
                                     ["2026-01-02"], ["2026-01-03"])
        self.assertEqual(roles["train"], [ordinary])
        self.assertIn(crossing.key, meta["excluded_boundary_or_unselected"])

    def test_overlap_reversed_days_and_duplicate_keys_are_rejected(self):
        sequences = [make_sequence(day) for day in (1, 2, 3)]
        for val, test in ((["2026-01-02"], ["2026-01-02"]),
                          (["2026-01-03"], ["2026-01-02"])):
            with self.assertRaises(ValueError):
                split_sequences(sequences, val, test)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            split_sequences(sequences + [sequences[0]], ["2026-01-02"], ["2026-01-03"])

    def test_auto_split_widens_thin_tail_without_using_train_days_as_test(self):
        sequences = [make_sequence(day) for day in (1, 2, 3, 4, 5)]
        val, test = auto_days(sequences, min_test_steps=6, min_test_episodes=2)
        self.assertEqual(val, ["2026-01-03"])
        self.assertEqual(test, ["2026-01-04", "2026-01-05"])
        with self.assertRaises(ValueError):
            auto_days(sequences[:2])

    def test_unknown_evaluation_label_does_not_extend_training_vocabulary(self):
        train = make_sequence(labels=("RULE_A",))
        val = make_sequence(2, labels=("UNSEEN",))
        fz = make_featurizer([train])
        n = len(fz.vocabs["label"])
        encoded = encode_sequences([val], fz, TimeConfig())
        self.assertEqual(encoded[0].labels.tolist(), [-1])
        self.assertEqual(len(fz.vocabs["label"]), n)

    def test_timing_clip_and_long_gap_reset_are_identical_to_streaming(self):
        seq = make_sequence(labels=("RULE_A",) * 4)
        seq.timestamps = [T0, T0, T0 + timedelta(seconds=90), T0 + timedelta(seconds=500)]
        encoded = encode_sequences([seq], make_featurizer([seq]), TimeConfig())[0]
        np.testing.assert_allclose(encoded.deltas, [1.0, 0.01, 60.0, 1.0])
        self.assertEqual(encoded.resets.tolist(), [True, False, False, True])

    def test_invalid_time_settings_cannot_produce_negative_or_nan_steps(self):
        for kwargs in ({"scale_s": 0}, {"max_delta_s": 0.5},
                       {"reset_gap_s": 10}, {"min_delta_s": float("nan")}):
            with self.assertRaises(ValueError):
                TimeConfig(**kwargs)
        with self.assertRaises(ValueError):
            TimeConfig().interval(10.0, 9.0)

    def test_current_answer_and_coordinates_are_never_input_features(self):
        seq = make_sequence()
        fz = make_featurizer([seq])
        original = seq.pairs[0]
        altered = replace(original, action_target="FUTURE_ANSWER", action_kind="swipe", x=999, y=888)
        np.testing.assert_array_equal(fz.vector(original), fz.vector(altered))


class InterfaceAndSnapshotTests(unittest.TestCase):
    def test_no_execution_promotion_or_path_traversal_flags(self):
        for argv in (["--promote"], ["--execute"], ["--run-id", "../models"],
                     ["--task", "../Chess"], ["--max-delta", "nan"], ["--unroll", "0"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)

    def test_stream_requires_actual_step_and_rejects_answer_fields(self):
        valid = {"task": "RyouToppa", "page": "page_a", "episode_step": 0}
        self.assertIsNone(pair_from_state(valid).action_target)
        for invalid in (dict(valid, action_target="ANSWER"), dict(valid, episode_step=True),
                        {"task": "RyouToppa"}, dict(valid, last_changed="True")):
            with self.assertRaises(ValueError):
                pair_from_state(invalid)

    def test_jsonl_preserves_device_session_and_timestamp(self):
        event = {"device": "tomoe1", "session": "ep-1", "timestamp": "2026-01-01T12:00:00+08:00",
                 "state": {"task": "RyouToppa", "page": "page_a", "episode_step": 0}}
        pair, context, extra = next(jsonl_records(io.StringIO(json.dumps(event))))
        self.assertEqual(context["session"], "ep-1")
        self.assertIsInstance(context["timestamp"], float)
        self.assertEqual(pair.episode_step, 0)
        self.assertEqual(extra["input_line"], 1)

    def test_snapshot_content_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir()
            log = root / "logs" / "2026-01-01_tomoe1.txt"
            log.write_bytes(b"frozen")
            digest = hashlib.sha256(log.read_bytes()).hexdigest()
            files = [{"name": log.name, "size": 6, "sha256": digest}]
            content = hashlib.sha256(json.dumps([(log.name, digest)]).encode()).hexdigest()
            (root / "manifest.json").write_text(json.dumps({"files": files, "content_sha256": content}))
            verify_snapshot(root)
            log.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "no longer match"):
                verify_snapshot(root)

    def test_good_offline_scores_never_grant_execution_or_promotion(self):
        metric = {"n": 250, "top1": 1.0, "precision_at_conf": 1.0,
                  "coverage_at_conf": 1.0, "ece": 0.0, "unknown_labels": 0}
        models = {k: {"metrics": {"test": metric}, "reload_verified": True}
                  for k in ("mlp", "gru", "cfc")}
        gate = shadow_checks(models, None, {"steps": {"test": 250},
                                            "episode_counts": {"test": 6}}, 0.85, 200, 5)
        self.assertTrue(gate["offline_checks_passed"])
        self.assertFalse(gate["execute"])
        self.assertFalse(gate["promoted"])
        self.assertFalse(gate["live_success_rate_verified"])


@unittest.skipUnless(HAS_TORCH and HAS_NCPS, "optional torch/ncps environment not installed")
class TemporalModelTests(unittest.TestCase):
    def setUp(self):
        import torch
        from trace.liquid_model import TemporalPolicy
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.torch, self.Policy = torch, TemporalPolicy
        self.sequences = [make_sequence(), make_sequence(2, ("RULE_B", "RULE_A"))]
        self.fz = make_featurizer(self.sequences)
        self.encoded = encode_sequences(self.sequences, self.fz, TimeConfig())

    def model(self, kind="cfc"):
        return self.Policy(kind, self.fz.dim, len(self.fz.vocabs["label"]), hidden=8).eval()

    def save(self, path, model=None, temperature=1.7):
        from trace.liquid_model import save_checkpoint
        return save_checkpoint(path, model or self.model(), self.fz, temperature,
                               {"tasks": ["RyouToppa"], "confidence": 0.85})

    def test_cfc_multi_device_batch_with_irregular_time_has_no_broadcast_bug(self):
        from trace.liquid_training import collate
        x, _, dt, rst, valid = collate(self.encoded, "cpu")
        logits, hidden = self.model()(x, dt, rst, valid=valid)
        self.assertEqual(tuple(logits.shape), (2, 3, len(self.fz.vocabs["label"])))
        self.assertEqual(tuple(hidden.shape), (2, 8))
        self.assertTrue(self.torch.isfinite(logits).all())

    def test_future_observations_cannot_change_past_predictions(self):
        from trace.liquid_training import collate
        x, _, dt, rst, valid = collate(self.encoded, "cpu")
        for kind in ("mlp", "gru", "cfc"):
            model = self.model(kind)
            original, _ = model(x, dt, rst, valid=valid)
            changed = x.clone()
            changed[:, 2] += 100
            altered, _ = model(changed, dt, rst, valid=valid)
            self.torch.testing.assert_close(original[:, :2], altered[:, :2])

    def test_chunking_preserves_memory_and_matches_full_sequence(self):
        from trace.liquid_training import probabilities
        for kind in ("mlp", "gru", "cfc"):
            model = self.model(kind)
            full = probabilities(model, self.encoded, unroll=32)
            stepped = probabilities(model, self.encoded, unroll=1)
            np.testing.assert_allclose(full, stepped, rtol=1e-5, atol=1e-6)

    def test_padding_never_changes_finished_episode_hidden_state(self):
        from trace.liquid_training import collate
        x, _, dt, rst, valid = collate(self.encoded, "cpu")
        for kind in ("gru", "cfc"):
            model = self.model(kind)
            _, batched = model(x, dt, rst, valid=valid)
            _, single = model(x[1:2, :2], dt[1:2, :2], rst[1:2, :2])
            self.torch.testing.assert_close(batched[1], single[0], atol=1e-6, rtol=1e-5)

    def test_cfc_uses_actual_elapsed_time(self):
        from trace.liquid_training import collate
        x, _, dt, rst, valid = collate(self.encoded, "cpu")
        model = self.model()
        first, _ = model(x, dt, rst, valid=valid)
        second, _ = model(x, dt * 5, rst, valid=valid)
        self.assertFalse(self.torch.allclose(first, second))

    def test_checkpoint_roundtrip_and_overwrite_protection(self):
        from trace.liquid_model import load_checkpoint
        from trace.liquid_training import probabilities
        model = self.model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            self.save(path, model)
            loaded, fz, meta = load_checkpoint(path)
            np.testing.assert_allclose(probabilities(model, self.encoded),
                                       probabilities(loaded, self.encoded), atol=1e-6)
            self.assertEqual(fz.dim, self.fz.dim)
            self.assertEqual(meta["temperature"], 1.7)
            with self.assertRaises(FileExistsError):
                self.save(path)

    def test_bad_weight_hash_is_rejected_before_deserialization(self):
        from trace.liquid_model import load_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            self.save(path)
            with (path / "policy.pt").open("ab") as destination:
                destination.write(b"tampered")
            with patch("torch.load", side_effect=AssertionError("must not deserialize")):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    load_checkpoint(path)

    def test_online_shadow_matches_batched_calibrated_predictions(self):
        from trace.liquid_model import ShadowPolicy
        from trace.liquid_training import probabilities
        from trace.training import apply_temperature
        model = self.model()
        expected = apply_temperature(probabilities(model, self.encoded), 1.7)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            self.save(path, model)
            shadow = ShadowPolicy(path)
            index = 0
            for seq in self.sequences:
                for pair, ts in zip(seq.pairs, seq.timestamps):
                    result = shadow.observe(pair, device=seq.device, session=seq.key, timestamp=ts.timestamp())
                    self.assertEqual(result["prediction"], shadow.labels[int(expected[index].argmax())])
                    self.assertAlmostEqual(result["confidence"], float(expected[index].max()), places=5)
                    self.assertFalse(result["execute"])
                    self.assertIsNone(result["action"])
                    index += 1

    def test_device_and_session_memory_is_isolated_and_bounded(self):
        from trace.liquid_model import ShadowPolicy
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            self.save(path)
            shadow = ShadowPolicy(path, max_streams=2)
            first = self.sequences[0].pairs[0]
            one = shadow.observe(first, device="one", session="s1", timestamp=10.0)
            two = shadow.observe(first, device="two", session="s1", timestamp=10.0)
            self.assertAlmostEqual(one["confidence"], two["confidence"], places=6)
            shadow.observe(self.sequences[0].pairs[1], device="one", session="s1", timestamp=12.0)
            reset = shadow.observe(first, device="one", session="s2", timestamp=13.0)
            self.assertTrue(reset["memory_reset"])
            self.assertAlmostEqual(one["confidence"], reset["confidence"], places=6)
            shadow.observe(first, device="three", session="s1", timestamp=10.0)
            self.assertEqual(len(shadow.memory), 2)
            self.assertNotIn("two", shadow.memory)

    def test_duplicate_regressed_clock_and_missing_steps_fail_safely(self):
        from trace.liquid_model import ShadowPolicy
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            self.save(path)
            shadow = ShadowPolicy(path)
            first, second = self.sequences[0].pairs[:2]
            shadow.observe(first, device="one", session="s", timestamp=10.0)
            old = shadow.memory["one"]["hidden"].clone()
            duplicate = shadow.observe(first, device="one", session="s", timestamp=11.0)
            self.assertEqual(duplicate["abstain_reason"], "duplicate_or_regressed_step")
            self.torch.testing.assert_close(old, shadow.memory["one"]["hidden"])
            missing = shadow.observe(replace(second, episode_step=3), device="one", session="s", timestamp=12.0)
            self.assertEqual(missing["reset_reason"], "missing_decision_steps")
            regressed = shadow.observe(replace(second, episode_step=4), device="one", session="s", timestamp=9.0)
            self.assertEqual(regressed["abstain_reason"], "timestamp_regressed")
            self.assertNotIn("one", shadow.memory)

    def test_long_observation_gap_resets_instead_of_carrying_stale_memory(self):
        from trace.liquid_model import ShadowPolicy
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            self.save(path)
            shadow = ShadowPolicy(path)
            first, second = self.sequences[0].pairs[:2]
            shadow.observe(first, device="one", session="s", timestamp=10.0)
            result = shadow.observe(second, device="one", session="s", timestamp=400.0)
            self.assertEqual(result["reset_reason"], "long_observation_gap")
            self.assertEqual(result["delta_s"], 1.0)

    def test_legal_confident_predictions_still_never_execute(self):
        from trace.liquid_model import ShadowPolicy
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            model = self.model()
            with self.torch.no_grad():
                model.head.bias[self.fz.vocabs["label"].index["click:RULE_A"]] = 100
            self.save(path, model)
            shadow = ShadowPolicy(path, confidence=0.0)
            first = self.sequences[0].pairs[0]
            result = shadow.observe(first, device="one", session="s", timestamp=10.0)
            self.assertFalse(result["would_accept"])
            accepted = shadow.observe(first, device="one", session="other", timestamp=10.0,
                                      legal_labels=shadow.labels)
            self.assertTrue(accepted["would_accept"])
            self.assertFalse(accepted["execute"])
            self.assertIsNone(accepted["action"])
            unknown = shadow.observe(replace(first, task="UnknownTask"), device="one", session="new", timestamp=11.0)
            self.assertEqual(unknown["abstain_reason"], "untrained_task")

    def test_training_uses_validation_and_saves_best_finite_checkpoint(self):
        from trace.liquid_training import fit_policy, probabilities
        model = self.model()
        result = fit_policy(model, self.encoded[:1], self.encoded[1:], epochs=2,
                            batch=1, unroll=1, patience=1)
        self.assertIn(result["best_epoch"], (1, 2))
        self.assertTrue(np.isfinite(result["best_val_loss"]))
        self.assertTrue(np.isfinite(probabilities(model, self.encoded)).all())

    def test_v2_cfc_causality_chunking_time_mask_and_roundtrip(self):
        from trace.liquid_model import load_checkpoint, save_checkpoint
        from trace.liquid_training import collate, fit_policy, probabilities
        model = self.Policy("cfc", self.fz.dim, len(self.fz.vocabs["label"]),
                            hidden=12, arch="v2", dropout=0.1, backbone_layers=2).eval()
        x, _, dt, rst, valid = collate(self.encoded, "cpu")
        # 1. Causality: future perturbation must not affect past steps
        orig, _ = model(x, dt, rst, valid=valid)
        changed = x.clone()
        changed[:, 2] += 100
        altered, _ = model(changed, dt, rst, valid=valid)
        self.torch.testing.assert_close(orig[:, :2], altered[:, :2])
        # 2. Chunking preserves hidden memory identically
        full = probabilities(model, self.encoded, unroll=32)
        stepped = probabilities(model, self.encoded, unroll=1)
        np.testing.assert_allclose(full, stepped, rtol=1e-5, atol=1e-6)
        # 3. Elapsed time changes output
        slow, _ = model(x, dt * 5, rst, valid=valid)
        self.assertFalse(self.torch.allclose(orig, slow))
        # 4. Unpacked area_mask bits produce strong distinct response
        masked = x.clone()
        masked[:, :, -1] = 3.0 / 255.0
        out_m, _ = model(masked, dt, rst, valid=valid)
        self.assertFalse(self.torch.allclose(orig, out_m))
        # 5. Fit with label_smoothing + cosine + adaptive_batch + roundtrip save/load
        fit = fit_policy(model, self.encoded[:1], self.encoded[1:], epochs=4,
                         batch=8, unroll=2, patience=3, label_smoothing=0.05,
                         scheduler="cosine", adaptive_batch=True, min_steps_per_epoch=2)
        self.assertTrue(np.isfinite(fit["best_val_loss"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            save_checkpoint(path, model, self.fz, 1.25, {"tasks": ["RyouToppa"], "confidence": 0.85})
            loaded, _, meta = load_checkpoint(path)
            self.assertEqual(meta.get("arch"), "v2")
            self.assertEqual(meta.get("backbone_layers"), 2)
            np.testing.assert_allclose(probabilities(model, self.encoded),
                                       probabilities(loaded, self.encoded), atol=1e-6)

    def test_v3_cfc_gated_fusion_ema_causality_and_roundtrip(self):
        from trace.liquid_model import load_checkpoint, save_checkpoint
        from trace.liquid_training import collate, fit_policy, probabilities
        model = self.Policy("cfc", self.fz.dim, len(self.fz.vocabs["label"]),
                            hidden=12, arch="v3", dropout=0.1, cfc_mode="no_gate",
                            backbone_layers=2).eval()
        x, _, dt, rst, valid = collate(self.encoded, "cpu")
        orig, _ = model(x, dt, rst, valid=valid)
        changed = x.clone()
        changed[:, 2] += 100
        altered, _ = model(changed, dt, rst, valid=valid)
        self.torch.testing.assert_close(orig[:, :2], altered[:, :2])
        np.testing.assert_allclose(probabilities(model, self.encoded, unroll=32),
                                   probabilities(model, self.encoded, unroll=1), rtol=1e-5, atol=1e-6)
        fit = fit_policy(model, self.encoded[:1], self.encoded[1:], epochs=5,
                         batch=8, unroll=2, patience=4, label_smoothing=0.04,
                         scheduler="cosine", adaptive_batch=True, min_steps_per_epoch=2,
                         ema_decay=0.9)
        self.assertTrue(np.isfinite(fit["best_val_loss"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            save_checkpoint(path, model, self.fz, 1.15, {"tasks": ["RyouToppa"], "confidence": 0.85})
            loaded, _, meta = load_checkpoint(path)
            self.assertEqual(meta.get("arch"), "v3")
            self.assertEqual(meta.get("cfc_mode"), "no_gate")
            np.testing.assert_allclose(probabilities(model, self.encoded),
                                       probabilities(loaded, self.encoded), atol=1e-6)

    def test_ensemble_cfc_causality_chunking_shadow_and_roundtrip(self):
        from trace.liquid_model import EnsembleTemporalPolicy, ShadowPolicy, load_checkpoint, save_checkpoint
        from trace.liquid_training import collate, probabilities
        from trace.training import apply_temperature
        m1 = self.Policy("cfc", self.fz.dim, len(self.fz.vocabs["label"]),
                         hidden=10, arch="v3", cfc_mode="default", backbone_layers=1).eval()
        m2 = self.Policy("cfc", self.fz.dim, len(self.fz.vocabs["label"]),
                         hidden=12, arch="v3", cfc_mode="no_gate", backbone_layers=2).eval()
        specs = [
            {"kind": "cfc", "hidden": 10, "arch": "v3", "dropout": 0.0,
             "cfc_mode": "default", "backbone_layers": 1, "temperature": 1.1, "weight": 0.5},
            {"kind": "cfc", "hidden": 12, "arch": "v3", "dropout": 0.0,
             "cfc_mode": "no_gate", "backbone_layers": 2, "temperature": 0.9, "weight": 0.5},
        ]
        ens = EnsembleTemporalPolicy([m1, m2], specs, self.fz.dim, len(self.fz.vocabs["label"])).eval()
        # 1. Exact Bayesian probability average matches manual calibrated blend
        p1 = apply_temperature(probabilities(m1, self.encoded), 1.1)
        p2 = apply_temperature(probabilities(m2, self.encoded), 0.9)
        p_ens = probabilities(ens, self.encoded, unroll=32)
        np.testing.assert_allclose(p_ens, 0.5 * (p1 + p2), rtol=1e-5, atol=1e-5)
        # 2. Chunking preserves per-member hidden states identically
        np.testing.assert_allclose(p_ens, probabilities(ens, self.encoded, unroll=1), rtol=1e-5, atol=1e-6)
        # 3. Causality: future perturbation must not affect past steps
        x, _, dt, rst, valid = collate(self.encoded, "cpu")
        orig, _ = ens(x, dt, rst, valid=valid)
        changed = x.clone()
        changed[:, 2] += 100
        altered, _ = ens(changed, dt, rst, valid=valid)
        self.torch.testing.assert_close(orig[:, :2], altered[:, :2])
        # 4. Save/load roundtrip + online ShadowPolicy equivalence + strict shadow contract
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfc"
            save_checkpoint(path, ens, self.fz, 1.05, {"tasks": ["RyouToppa"], "confidence": 0.85})
            loaded, _, meta = load_checkpoint(path)
            self.assertEqual(meta.get("arch"), "v3_ens")
            self.assertEqual(len(meta.get("ensemble_members") or []), 2)
            expected = apply_temperature(probabilities(loaded, self.encoded), 1.05)
            shadow = ShadowPolicy(path)
            idx = 0
            for seq in self.sequences:
                for pair, ts in zip(seq.pairs, seq.timestamps):
                    out = shadow.observe(pair, device=seq.device, session=seq.key, timestamp=ts.timestamp())
                    self.assertEqual(out["prediction"], shadow.labels[int(expected[idx].argmax())])
                    self.assertAlmostEqual(out["confidence"], float(expected[idx].max()), places=5)
                    self.assertFalse(out["execute"])
                    self.assertIsNone(out["action"])
                    idx += 1


if __name__ == "__main__":
    unittest.main(verbosity=2)
