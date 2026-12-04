"""Regression tests for the audited pipeline semantics.

Run: python tools/test_pipeline.py
Covers: causal page state, label canonicalisation, day-split isolation,
unknown labels, feature/model compatibility, temperature scaling, gate
verdicts and log-path collection.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

import numpy as np

from trace.episodes import Episode
from trace.features import RUNTIME_DROP, RUNTIME_DROP_CATS, build_featurizer
from trace.gate import build_gate_report, verdict_for, wilson_low
from trace.labels import canonical_target, merge_labels
from trace.model import PolicyModel
from trace.pairs import Pair, extract_pairs
from trace.schema import (Click, PageArrived, PageSwitch, TaskEvent)
from trace.training import (apply_temperature, collect_log_paths, day_split,
                            encode_labels, evaluate, expected_calibration_error,
                            fit_temperature, pairs_for)
from tools.experiment import decide_promotion

T0 = datetime(2026, 1, 1, 12, 0, 0)


def click(ts, target="RULE_A", x=10, y=20):
    return Click(ts=ts, target=target, x=x, y=y, duration=0.1)


def make_episode(task="TaskA", day=1, labels=("RULE_A", "RULE_B")):
    start = T0 + timedelta(days=day - 1)
    events = [TaskEvent(ts=start, kind="sched_start", task=task),
              PageArrived(ts=start + timedelta(seconds=1), page="page_a")]
    for i, lab in enumerate(labels):
        events.append(click(start + timedelta(seconds=2 + i), lab))
    return Episode(task=task, start=start, events=events, outcome="success")


def pair(task="TaskA", page="page_a", target="RULE_A", episode="ep",
         label_true=None):
    return Pair(task=task, page=page, prev_target=None, steps_in_page=1,
                last_changed=True, action_kind="click", action_target=target,
                x=1, y=2, episode=episode)


class TestCausalPage(unittest.TestCase):
    def test_page_switch_is_plan_not_observation(self):
        ep = Episode(task="TaskA", start=T0, events=[
            PageArrived(ts=T0, page="page_main"),
            PageSwitch(ts=T0 + timedelta(seconds=1),
                       src="page_main", dst="page_secret"),
            click(T0 + timedelta(seconds=2), "GOTO"),
            PageArrived(ts=T0 + timedelta(seconds=3), page="page_secret"),
            click(T0 + timedelta(seconds=4), "ENTER"),
        ])
        ps = extract_pairs(ep)
        self.assertEqual(ps[0].page, "page_main")       # plan is not observed
        self.assertEqual(ps[0].nav_goal, "page_secret")
        self.assertEqual(ps[1].page, "page_secret")     # confirmed arrival
        self.assertIsNone(ps[1].nav_goal)               # reset on page change
        self.assertEqual(ps[0].steps_in_page, 0)

    def test_unknown_page_bootstraps_from_src_only(self):
        ep = Episode(task="TaskA", start=T0, events=[
            PageSwitch(ts=T0, src="page_main", dst="page_next"),
            click(T0 + timedelta(seconds=1)),
        ])
        ps = extract_pairs(ep)
        self.assertEqual(ps[0].page, "page_main")
        self.assertEqual(ps[0].nav_goal, "page_next")

    def test_steps_reset_on_arrival(self):
        ep = Episode(task="TaskA", start=T0, events=[
            PageArrived(ts=T0, page="page_a"),
            click(T0 + timedelta(seconds=1)),
            click(T0 + timedelta(seconds=2)),
            PageArrived(ts=T0 + timedelta(seconds=3), page="page_b"),
            click(T0 + timedelta(seconds=4)),
        ])
        self.assertEqual([p.steps_in_page for p in extract_pairs(ep)], [0, 1, 0])


class TestLabels(unittest.TestCase):
    def test_handler_spellings_canonicalise(self):
        for lab in ("SECRET_RANK_CONTINUE", "SETTLEMENT_CONTINUE",
                    "SETTLEMENT_RESULT_CONTINUE"):
            self.assertEqual(canonical_target(lab), "SETTLEMENT_RESULT_CONTINUE")
        for lab in ("SEC_RANDOM_CLICK", "UI_RANDOM_CLICK"):
            self.assertEqual(canonical_target(lab), "RANDOM_CLICK")
        self.assertEqual(canonical_target("SE_SE_FIRE"), "SE_SE_FIRE")
        self.assertIsNone(canonical_target(None))

    def test_extract_pairs_uses_canonical_target(self):
        ep = Episode(task="Secret", start=T0, events=[
            PageArrived(ts=T0, page="page_battle_result"),
            click(T0 + timedelta(seconds=1), "SECRET_RANK_CONTINUE"),
            click(T0 + timedelta(seconds=2), "se_click_layer"),
        ])
        ps = extract_pairs(ep)
        self.assertEqual(ps[0].action_target, "SETTLEMENT_RESULT_CONTINUE")
        self.assertEqual(ps[1].prev_target, "SETTLEMENT_RESULT_CONTINUE")

    def test_merge_probs_collapses_spellings(self):
        train = [pair(target="SETTLEMENT_RESULT_CONTINUE"),
                 pair(target="SECRET_RANK_CONTINUE"),
                 pair(target="RULE_A")]
        fz = build_featurizer(train)
        probs = np.zeros((2, len(fz.vocabs["label"])), dtype=np.float32)
        i1 = fz.vocabs["label"].index[
            fz.label(pair(target="SETTLEMENT_RESULT_CONTINUE"))]
        i2 = fz.vocabs["label"].index[
            fz.label(pair(target="SECRET_RANK_CONTINUE"))]
        probs[:, i1] = 0.4
        probs[:, i2] = 0.3
        y = np.array([i2, i1])
        merged = merge_labels(y, fz)
        self.assertEqual(merged[0], merged[1])
        from trace.labels import merge_probs
        mp = merge_probs(probs, fz)
        self.assertAlmostEqual(float(mp[0, i1]), 0.7, places=6)
        self.assertEqual(float(mp[0, i2]), 0.0)


class TestSplitsAndUnknowns(unittest.TestCase):
    def test_day_split_is_episode_disjoint(self):
        eps = [make_episode(day=1), make_episode(day=2), make_episode(day=3)]
        split = day_split(eps, val_days=["2026-01-02"], test_days=["2026-01-03"])
        self.assertEqual(len(split["val"]), 1)
        self.assertEqual(len(split["test"]), 1)
        self.assertEqual(len(split["train"]), 1)
        seen = {id(e) for role in ("train", "val", "test") for e in split[role]}
        self.assertEqual(len(seen), 3)

    def test_day_in_both_roles_rejected(self):
        with self.assertRaises(ValueError):
            day_split([make_episode()], ["2026-01-01"], ["2026-01-01"])

    def test_unknown_label_encodes_minus_one(self):
        train = [pair(target="RULE_A"), pair(target="RULE_A")]
        fz = build_featurizer(train)
        y = encode_labels([pair(target="UNSEEN_RULE")], fz)
        self.assertEqual(int(y[0]), -1)

    def test_unknown_label_counts_as_miss(self):
        train = [pair(target="RULE_A"), pair(target="RULE_A")]
        fz = build_featurizer(train)
        test = [pair(target="UNSEEN_RULE")]
        y = encode_labels(test, fz)
        probs = np.ones((1, len(fz.vocabs["label"])), dtype=np.float32)
        metrics = evaluate(test, y, probs, fz)
        self.assertEqual(metrics["top1"], 0.0)
        self.assertEqual(metrics["unknown_labels"], 1)

    def test_collect_log_paths_expands_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2026-01-01_tomoe1.txt").write_text("x")
            (root / "2026-01-01_tomoe2.txt").write_text("x")
            (root / "notes.txt").write_text("x")
            (root / "sub").mkdir()
            paths = collect_log_paths([str(root)])
            self.assertEqual([p.name for p in paths],
                             ["2026-01-01_tomoe1.txt", "2026-01-01_tomoe2.txt"])


class TestFeaturesAndModel(unittest.TestCase):
    def setUp(self):
        self.train = [pair(target="RULE_A"), pair(target="RULE_B"),
                      pair(task="TaskB", page="page_b", target="RULE_B")]
        self.fz = build_featurizer(
            self.train, drop=tuple(RUNTIME_DROP) + tuple(RUNTIME_DROP_CATS))

    def test_vector_length_matches_dim_and_is_finite(self):
        for p in self.train:
            v = self.fz.vector(p)
            self.assertEqual(len(v), self.fz.dim)
            self.assertTrue(np.isfinite(v).all())

    def test_model_roundtrip_keeps_probabilities(self):
        W = np.zeros((len(self.fz.vocabs["label"]), self.fz.dim),
                     dtype=np.float32)
        b = np.zeros(W.shape[0], dtype=np.float32)
        model = PolicyModel(W, b, self.fz, temperature=1.7)
        with tempfile.TemporaryDirectory() as tmp:
            model.save(tmp, 2, {})
            loaded = PolicyModel.load(tmp, 2)
        self.assertAlmostEqual(loaded.temperature, 1.7)
        np.testing.assert_allclose(loaded.probs(self.train[0]),
                                   model.probs(self.train[0]), rtol=1e-6)

    def test_old_json_without_temperature_loads_at_one(self):
        W = np.zeros((len(self.fz.vocabs["label"]), self.fz.dim),
                     dtype=np.float32)
        b = np.zeros(W.shape[0], dtype=np.float32)
        model = PolicyModel(W, b, self.fz)
        with tempfile.TemporaryDirectory() as tmp:
            npz, js = model.save(tmp, 2, {})
            import json
            payload = json.loads(js.read_text(encoding="utf-8"))
            payload.pop("temperature", None)
            js.write_text(json.dumps(payload), encoding="utf-8")
            loaded = PolicyModel.load(tmp, 2)
        self.assertEqual(loaded.temperature, 1.0)


class TestCalibration(unittest.TestCase):
    def test_temperature_recovers_overconfidence(self):
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(4000, 3))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        y = np.array([rng.choice(3, p=row) for row in probs])
        # sharpen to simulate an overconfident model
        sharp = apply_temperature(probs, 0.5)
        t = fit_temperature(sharp, y)
        self.assertGreater(t, 1.5)
        self.assertLess(t, 2.5)

        def ece(q):
            return expected_calibration_error(q, q.argmax(axis=1) == y)

        self.assertLess(ece(apply_temperature(sharp, t)), ece(sharp))

    def test_temperature_preserves_argmax_and_normalises(self):
        rng = np.random.default_rng(1)
        p = rng.random((10, 4))
        p /= p.sum(axis=1, keepdims=True)
        q = apply_temperature(p, 2.5)
        np.testing.assert_array_equal(p.argmax(axis=1), q.argmax(axis=1))
        np.testing.assert_allclose(q.sum(axis=1), 1.0, rtol=1e-6)


class TestGate(unittest.TestCase):
    def test_verdict_thresholds(self):
        self.assertEqual(verdict_for(0.995, 0.6, 100), "READY")
        self.assertEqual(verdict_for(0.96, 0.4, 100), "PARTIAL")
        self.assertEqual(verdict_for(0.9, 0.9, 100), "NEEDS_WORK")
        self.assertEqual(verdict_for(0.99, 0.9, 10), "THIN")
        self.assertEqual(verdict_for(0.99, 0.9, 0), "NO_DATA")

    def test_wilson_low_is_conservative(self):
        self.assertLess(wilson_low(9, 10), 0.9)
        self.assertEqual(wilson_low(0, 0), 0.0)

    def test_gate_counts_episodes_and_unknowns(self):
        pairs = [pair(page="page_a", target="RULE_A", episode=f"ep{i % 6}")
                 for i in range(40)]
        pairs.append(pair(page="page_a", target="RULE_A", episode="ep0"))
        fz = build_featurizer(pairs)
        y = encode_labels(pairs, fz)
        probs = np.zeros((len(pairs), len(fz.vocabs["label"])), dtype=np.float32)
        probs[:, fz.vocabs["label"].index[fz.label(pairs[0])]] = 1.0
        report = build_gate_report(["TaskA"], pairs, y, probs, fz)
        self.assertEqual(report["tasks"]["TaskA"]["episodes"], 6)
        self.assertEqual(report["tasks"]["TaskA"]["verdict"], "READY")
        self.assertEqual(report["eligible"], 1)
        self.assertEqual(report["overall"]["unknown_labels"], 0)

    def test_gate_blocks_weak_precision(self):
        cand = {"overall": {"precision_at_conf": 0.90, "ece": 0.05,
                            "macro_top1": 0.9, "top1": 0.8},
                "certified": 5, "eligible": 3}
        cur = {"overall": {"precision_at_conf": 0.9, "ece": 0.05,
                           "macro_top1": 0.5, "top1": 0.5},
               "certified": 1, "eligible": 1}
        ok, checks = decide_promotion(cand, cur)
        self.assertFalse(ok)
        self.assertTrue(any(not passed for _, passed in checks))


if __name__ == "__main__":
    unittest.main(verbosity=2)
